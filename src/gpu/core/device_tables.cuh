// SPDX-License-Identifier: Apache-2.0
//
// Device-resident constant math tables and thin device/host wrappers delegating
// to the single-source mathematical evaluators in `src/engine/scalar_math_core.hpp`
// and POD table definitions in `src/engine/pod_tables.hpp`.

#pragma once

#include "core/cuda_common.cuh"
#include "engine/pod_tables.hpp"
#include "engine/scalar_math_core.hpp"
#include "gpu_table_bridge.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace libaoint::gpu::detail {

inline constexpr double kGpuPi = ::libaoint::engine::kPi;
inline constexpr double kGpuSqrtPi = ::libaoint::engine::kSqrtPi;
inline constexpr double kGpuTwoPi52 = ::libaoint::engine::kTwoPi52;

inline constexpr int kGpuMaxL = ::libaoint::engine::kEngineMaxL;
inline constexpr int kGpuGeneralMaxL = ::libaoint::engine::kGeneralMaxL;
inline constexpr int kGpuMaxHermiteOrder = ::libaoint::engine::kMaxHermiteOrder24;
inline constexpr int kGpuMaxHermiteTerms =
    ::libaoint::engine::num_tetrahedral_hermite(kGpuMaxHermiteOrder);
inline constexpr int kGpuBoysMaxM = ::libaoint::engine::kBoysMaxM;
inline constexpr int kGpuBoysOrder = ::libaoint::engine::kBoysOrder;
inline constexpr int kGpuBoysNGrid = ::libaoint::engine::kBoysNGrid;
inline constexpr double kGpuBoysInvDelta = ::libaoint::engine::kBoysInvDelta;
inline constexpr double kGpuBoysTMax = ::libaoint::engine::kBoysTMax;
inline constexpr double kGpuBoysExactMidTMax = ::libaoint::engine::kBoysExactMidRangeTMax;

inline constexpr double kGpuErfcxMaxX = ::libaoint::engine::kErfcxMaxX;
inline constexpr double kGpuErfcxInvStep = ::libaoint::engine::kErfcxInvStep;
inline constexpr int kGpuErfcxNGrid = ::libaoint::engine::kErfcxNGrid;
inline constexpr int kGpuErfcxGridOrder = ::libaoint::engine::kErfcxGridOrder;
inline constexpr int kGpuErfcxAsympOrder = ::libaoint::engine::kErfcxAsympOrder;

inline constexpr int kGpuRysNMax = ::libaoint::engine::kRysNMax;
inline constexpr int kGpuRysMSub = ::libaoint::engine::kRysMSub;
inline constexpr int kGpuRysOffRow = ::libaoint::engine::kRysOffRow;

using GpuAxisMode = ::libaoint::engine::ShellAxisMode;
using GpuCcaComp = ::libaoint::engine::CcaComponent;
using GpuRshParams = ::libaoint::engine::RshParams;

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_ncart(int l) noexcept
{
    return ::libaoint::engine::ncart(l);
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_axis_output_dim(int l, GpuAxisMode mode) noexcept
{
    return ::libaoint::engine::axis_output_dim(l, mode);
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_num_hermite(int order) noexcept
{
    return ::libaoint::engine::num_tetrahedral_hermite(order);
}

// Closed-form `O(1)` 3D tetrahedral Hermite flat index matching `TetrahedralHermiteTables::index[t][u][v]`
// (`0 <= t, u, v` with `s = t + u + v`) without touching global/L1 table memory.
LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_hermite_index(int t, int u, int v) noexcept
{
    const int s = t + u + v;
    const int uv = u + v;
    return (s * (s + 1) * (s + 2)) / 6 + ((uv * (uv + 1)) >> 1) + v;
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_tri_index(int n, int p, int q) noexcept
{
    return ::libaoint::engine::tri_index(n, p, q);
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_hess9_slot(int p, int q) noexcept
{
    const int lo = (p < q) ? p : q;
    const int hi = (p < q) ? q : p;
    return gpu_tri_index(9, lo, hi);
}

LIBAOINT_GPU_HOST_DEVICE constexpr GpuCcaComp gpu_cca_component(int l, int idx) noexcept
{
    return ::libaoint::engine::cca_component(l, idx);
}

struct GpuAuxSparseEHat;
template <int MaxAOs, int MaxNnz>
struct GpuPairTopCsrT;

// Compact Pinchon-Hoggan real SO(3) Wigner-D tables (`0 <= l <= kGpuMaxL`, ~15 KB).
struct GpuWignerSo3Tables {
    static constexpr int kMaxL = kGpuMaxL;          // 6
    static constexpr int kMaxDim = 2 * kMaxL + 1;   // 13
    static constexpr int kMaxSub = kMaxL + 1;       // 7
    double J_dense[kMaxL + 1][kMaxDim * kMaxDim]{};
    double J_even[kMaxL + 1][kMaxSub * kMaxSub]{};
    double J_odd[kMaxL + 1][kMaxSub * kMaxSub]{};
    std::uint8_t even_idx[kMaxL + 1][kMaxSub]{};
    std::uint8_t odd_idx[kMaxL + 1][kMaxSub]{};
    std::uint8_t neven[kMaxL + 1]{};
    std::uint8_t nodd[kMaxL + 1]{};
};

// Lightweight value struct of device pointers passed to CUDA kernels.
struct GpuMathTablesView {
    const double* boys_grid_cheb = nullptr;  // [320 * 16 * 8]
    const int* rys_tmax = nullptr;           // [182]
    const double* rys_m_over_tmax = nullptr; // [182]
    const double* rys_r2_hermite = nullptr;  // [182]
    const double* rys_w_hermite = nullptr;   // [182]
    const int* rys_off_u = nullptr;          // [28210]
    const int* rys_off_w = nullptr;          // [28210]
    const double* rys_dat_u = nullptr;
    const double* rys_dat_w = nullptr;
    const ::libaoint::detail::GpuFusedTransformTables* fused_xform = nullptr;
    const ::libaoint::detail::GpuHermiteTables12* hermite12 = nullptr;
    const ::libaoint::detail::GpuSpheMultipoleCsr* sphe_multipole_csr = nullptr;
    const ::libaoint::detail::GpuHermiteTables24* hermite24 = nullptr;
    const double* erfcx_grid_cheb = nullptr;  // [128 * 8]
    const double* erfcx_asymp_cheb = nullptr; // [9]
    const double* gl28_x = nullptr;           // [28]
    const double* gl28_w = nullptr;           // [28]
    const GpuPairTopCsrT<225, 784>* pair_top_csr = nullptr; // [20 * 20 = 400], unit scale
    const GpuAuxSparseEHat* aux_sparse_ehat = nullptr;      // [20], unsigned
    const std::uint8_t* hermite_tuv165 = nullptr;           // [165 * 3]
    const GpuWignerSo3Tables* wigner_so3 = nullptr;         // Pinchon-Hoggan SO(3) tables (l <= 6)
    bool all_pair_top_valid = false;
};

#if defined(__CUDACC__) || defined(__CUDA__) || defined(LIBAOINT_USE_CUDA_RUNTIME)
std::shared_ptr<const GpuMathTablesView> acquire_device_math_tables(int device_id);
#endif

// ---------------------------------------------------------------------------
// Thin wrappers forwarding directly to `libaoint::engine::scalar_math`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void boys_func_exact_device(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_cheb) noexcept
{
    ::libaoint::engine::scalar_math::boys_func_exact_table(T, max_m, F, boys_grid_cheb);
}

LIBAOINT_GPU_HOST_DEVICE inline void boys_core_integrals_device(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_cheb) noexcept
{
    ::libaoint::engine::scalar_math::boys_core_integrals_table(T, max_m, F, boys_grid_cheb);
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_kernel_terms_core_device(
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double rho,
    double T,
    int nmax,
    double scale,
    bool apply_hermite_rho_powers,
    const GpuMathTablesView& tables,
    double* __restrict__ G_out) noexcept
{
    ::libaoint::engine::scalar_math::eval_kernel_terms_core_table<kGpuMaxHermiteOrder>(
        terms, nterms, rho, T, nmax, scale, apply_hermite_rho_powers,
        tables.boys_grid_cheb, tables.erfcx_grid_cheb, tables.erfcx_asymp_cheb,
        tables.gl28_x, tables.gl28_w, G_out);
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_tetrahedral_hermite_r_inplace_serial_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables24& H,
    const double* __restrict__ G,
    const double PQ[3],
    double* __restrict__ R) noexcept
{
    ::libaoint::engine::scalar_math::eval_tetrahedral_hermite_r_inplace_scalar(L, H, G, PQ, R);
}

LIBAOINT_GPU_HOST_DEVICE inline const double* eval_tetrahedral_hermite_r_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables12& H,
    const double* __restrict__ G,
    const double PQ[3],
    double* __restrict__ buf_a,
    double* __restrict__ buf_b) noexcept
{
    return ::libaoint::engine::scalar_math::eval_tetrahedral_hermite_r_scalar(
        L, H, G, PQ, buf_a, buf_b);
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_coulomb_1e_charge_r000_device(
    int L,
    double zeta,
    const double pc[3],
    double mq,
    double charge_zeta,
    bool is_gauss,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r000) noexcept
{
    ::libaoint::engine::scalar_math::eval_coulomb_1e_r000_table(
        L, zeta, pc, mq, charge_zeta, is_gauss, rsh, tables.boys_grid_cheb, r000);
}

LIBAOINT_GPU_HOST_DEVICE inline const double* eval_coulomb_1e_grid_r_device(
    int L,
    double zeta,
    double wa,
    double wb,
    const double ac[3],
    const double bc[3],
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r_buf_a,
    double* __restrict__ r_buf_b) noexcept
{
    const double pc[3] = {
        std::fma(wa, ac[0], wb * bc[0]),
        std::fma(wa, ac[1], wb * bc[1]),
        std::fma(wa, ac[2], wb * bc[2]),
    };
    double r000[13]{};
    ::libaoint::engine::scalar_math::eval_coulomb_1e_r000_table(
        L, zeta, pc, /*mq=*/1.0, /*charge_zeta=*/0.0, /*is_gauss=*/false,
        rsh, tables.boys_grid_cheb, r000);
    return eval_tetrahedral_hermite_r_device(L, *tables.hermite12, r000, pc, r_buf_a, r_buf_b);
}

LIBAOINT_GPU_HOST_DEVICE inline const double* eval_coulomb_1e_charge_r_device(
    int L,
    double zeta,
    double wa,
    double wb,
    const double A[3],
    const double B[3],
    const double C[3],
    double mq,
    double charge_zeta,
    bool is_gauss,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r_buf_a,
    double* __restrict__ r_buf_b) noexcept
{
    const double pc[3] = {
        std::fma(wa, A[0] - C[0], wb * (B[0] - C[0])),
        std::fma(wa, A[1] - C[1], wb * (B[1] - C[1])),
        std::fma(wa, A[2] - C[2], wb * (B[2] - C[2])),
    };
    double r000[13]{};
    eval_coulomb_1e_charge_r000_device(
        L, zeta, pc, mq, charge_zeta, is_gauss, rsh, tables, r000);
    return eval_tetrahedral_hermite_r_device(L, *tables.hermite12, r000, pc, r_buf_a, r_buf_b);
}

LIBAOINT_GPU_HOST_DEVICE inline void rys_eval_single_root_device(
    int N,
    int alpha_zero_based,
    double T,
    const GpuMathTablesView& tables,
    double& t2_out,
    double& w_out) noexcept
{
    ::libaoint::engine::scalar_math::rys_eval_single_root_table(
        N, alpha_zero_based, T,
        tables.rys_tmax, tables.rys_m_over_tmax,
        tables.rys_r2_hermite, tables.rys_w_hermite,
        tables.rys_off_u, tables.rys_off_w,
        tables.rys_dat_u, tables.rys_dat_w,
        t2_out, w_out);
}

LIBAOINT_GPU_HOST_DEVICE inline void rys_roots_weights_device(
    int N,
    double T,
    const GpuMathTablesView& tables,
    double* __restrict__ t2_out,
    double* __restrict__ w_out) noexcept
{
    for (int a = 0; a < N; ++a) {
        rys_eval_single_root_device(N, a, T, tables, t2_out[a], w_out[a]);
    }
}

LIBAOINT_GPU_HOST_DEVICE inline int fill_rys_rsh_roots_device(
    int nroots,
    double T,
    double rho,
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (rsh.has_full) {
        rys_roots_weights_device(nroots, T, tables, t2_out + total, prefW_out + total);
        const double fp = rsh.full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        rys_roots_weights_device(nroots, theta2 * T, tables, t2_out + total, prefW_out + total);
        const double lp = rsh.erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

// ---------------------------------------------------------------------------
// Single-axis `xl_cartesian` <-> `GpuAxisMode` transformation helpers
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void transform_xl_axis_serial_device(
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

    if (::libaoint::engine::is_xl_axis_identity(l, mode)) {
        const int total = outer * dim_in * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int i = 0; i < total; ++i) dst[i] = src[i];
            }
        } else {
            for (int i = 0; i < total; ++i) dst[i] = scale * src[i];
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int o = 0; o < outer; ++o) {
            for (int c = 0; c < dim_in; ++c) {
                const double sc = scale * corr[c];
                const int base = (o * dim_in + c) * inner;
                for (int in = 0; in < inner; ++in) {
                    dst[base + in] = sc * src[base + in];
                }
            }
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int o = 0; o < outer; ++o) {
        const double* s_blk = src + o * dim_in * inner;
        double* d_blk = dst + o * dim_out * inner;
        for (int r = 0; r < dim_out; ++r) {
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            double* d_row = d_blk + r * inner;
            for (int in = 0; in < inner; ++in) {
                double sum = 0.0;
                for (int p = p0; p < p1; ++p) {
                    sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
                }
                d_row[in] = scale * sum;
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void transform_xl_axis_transpose_serial_device(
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

    if (::libaoint::engine::is_xl_axis_identity(l, mode)) {
        const int total = outer * dim_cart * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int i = 0; i < total; ++i) dst[i] = src[i];
            }
        } else {
            for (int i = 0; i < total; ++i) dst[i] = scale * src[i];
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int o = 0; o < outer; ++o) {
            for (int c = 0; c < dim_cart; ++c) {
                const double sc = scale * corr[c];
                const int base = (o * dim_cart + c) * inner;
                for (int in = 0; in < inner; ++in) {
                    dst[base + in] = sc * src[base + in];
                }
            }
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int o = 0; o < outer; ++o) {
        const double* s_blk = src + o * dim_out * inner;
        double* d_blk = dst + o * dim_cart * inner;
        for (int idx = 0; idx < dim_cart * inner; ++idx) {
            d_blk[idx] = 0.0;
        }
        for (int r = 0; r < dim_out; ++r) {
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            const double* s_row = s_blk + r * inner;
            for (int p = p0; p < p1; ++p) {
                const double sv = scale * csr.vals[p];
                double* d_col = d_blk + csr.cols[p] * inner;
                for (int in = 0; in < inner; ++in) {
                    d_col[in] = std::fma(sv, s_row[in], d_col[in]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared 1D McMurchie-Davidson Hermite expansion coefficients `E^{i,j}_t`
// (`stride_i = (jmax + 1) * stride_t`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void compute_e_coeffs_1d_device(
    int imax,
    int jmax,
    int stride_t,
    double sigma,
    double xpa,
    double xpb,
    double* __restrict__ E) noexcept
{
    const int stride_i = (jmax + 1) * stride_t;
    auto idx = [stride_i, stride_t](int i, int j, int t) noexcept {
        return i * stride_i + j * stride_t + t;
    };

    E[idx(0, 0, 0)] = 1.0;
    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double val = 0.0;
            if (t > 0) val += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) val += xpa * E[idx(i, 0, t)];
            if (t + 1 <= i) val += static_cast<double>(t + 1) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = val;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += sigma * E[idx(i, j, t - 1)];
                if (t <= i + j) val += xpb * E[idx(i, j, t)];
                if (t + 1 <= i + j) val += static_cast<double>(t + 1) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2-axis transposed weight transformation `[dim_a, dim_b]` -> `[na, nb]`
// (`W_cart = prescale * (T_a^T * W * T_b)`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_2axis_weight_transpose_serial_device(
    int la,
    int lb,
    GpuAxisMode ma,
    GpuAxisMode mb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int dim_a = gpu_axis_output_dim(la, ma);
    const int nb = gpu_ncart(lb);
    const bool xform_b = !::libaoint::engine::is_xl_axis_identity(lb, mb);
    const bool xform_a = !::libaoint::engine::is_xl_axis_identity(la, ma);

    double* cur = buf0;
    double* nxt = buf1;
    int cur_b = gpu_axis_output_dim(lb, mb);
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_transpose_serial_device(
            lb, mb, dim_a, 1, prescale, ftab, cur, nxt);
        cur_b = nb;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_transpose_serial_device(
            la, ma, 1, cur_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = gpu_ncart(la) * nb;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

#if defined(__CUDACC__) || defined(__CUDA__)
// Block-cooperative in-place tetrahedral Hermite recurrence `s_R[0 .. nherm(L)-1]`
// (`0 <= L <= 24`, works with both `GpuHermiteTables12` and `GpuHermiteTables24`).
template <typename HermiteTablesT>
__device__ inline void eval_tetrahedral_hermite_r_inplace_block_device(
    int L,
    const HermiteTablesT& H,
    const double* __restrict__ s_G,
    const double PQ[3],
    double* __restrict__ s_R) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    if (L <= 2) {
        if (tid == 0) {
            ::libaoint::engine::scalar_math::eval_tetrahedral_hermite_r_inplace_scalar(
                L, H, s_G, PQ, s_R);
        }
        __syncthreads();
        return;
    }

    if (tid == 0) s_R[0] = s_G[L];
    __syncthreads();

    for (int m = L - 1; m >= 0; --m) {
        const int s_max = L - m;
        for (int s = s_max; s >= 1; --s) {
            const int h_beg = gpu_num_hermite(s - 1);
            const int h_end = gpu_num_hermite(s);
            for (int h = h_beg + tid; h < h_end; h += bdim) {
                const int ax = static_cast<int>(H.axis[h]);
                const double cf = H.coef[h];
                if (cf != 0.0) {
                    s_R[h] = std::fma(PQ[ax], s_R[H.lower1[h]], cf * s_R[H.lower2[h]]);
                } else {
                    s_R[h] = PQ[ax] * s_R[H.lower1[h]];
                }
            }
            __syncthreads();
        }
        if (tid == 0) s_R[0] = s_G[m];
        __syncthreads();
    }
}
#endif

}  // namespace libaoint::gpu::detail
