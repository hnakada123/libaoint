// SPDX-License-Identifier: Apache-2.0

#include "axis_transform.hpp"

#include "math_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace libaoint::engine {

namespace {

struct RotationHeapScratch {
    std::vector<double> a;
    std::vector<double> b;
};

inline RotationHeapScratch& rotation_heap_scratch()
{
    static thread_local RotationHeapScratch s;
    return s;
}

// Unified raw geometric Cartesian rotation matrix builder for 1 <= l <= max_l.
// `d_raw[l]` points to a row-major buffer of size >= ncart(l) * ncart(l).
void build_d_raw_matrices_ptrs(
    const double rot[3][3],
    int max_l,
    bool need_1,
    bool need_2,
    double* const d_raw[]) noexcept
{
    if (max_l < 1) return;
    if (need_1) {
        double* d1 = d_raw[1];
        for (int g = 0; g < 3; ++g) {
            for (int r = 0; r < 3; ++r) {
                d1[g * 3 + r] = rot[r][g];
            }
        }
    }
    if (max_l < 2) return;
    if (need_2 || max_l >= 3) {
        static constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
        static constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
        double* d2 = d_raw[2];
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
    if (max_l < 3) return;
    const auto& tab = fused_transform_tables();
    for (int l = 3; l <= max_l; ++l) {
        const int n_prev = ncart(l - 1);
        const int n_cur = ncart(l);
        const double* prev = d_raw[l - 1];
        double* cur = d_raw[l];
        std::memset(cur, 0, static_cast<std::size_t>(n_cur * n_cur) * sizeof(double));
        const auto& p_idx = tab.parent_idx[static_cast<std::size_t>(l)];
        const auto& p_ax = tab.parent_axis[static_cast<std::size_t>(l)];
        const auto& scol = tab.shift_col[static_cast<std::size_t>(l - 1)];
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

// Fast register-resident 3x3 axis contraction (p shells, spherical & Cartesian).
inline void contract_axis_3x3(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat) noexcept
{
    const double m00 = mat[0], m01 = mat[1], m02 = mat[2];
    const double m10 = mat[3], m11 = mat[4], m12 = mat[5];
    const double m20 = mat[6], m21 = mat[7], m22 = mat[8];
    if (inner == 1) {
        for (int o = 0; o < outer; ++o) {
            const double s0 = src[0], s1 = src[1], s2 = src[2];
            dst[0] = m00 * s0 + m01 * s1 + m02 * s2;
            dst[1] = m10 * s0 + m11 * s1 + m12 * s2;
            dst[2] = m20 * s0 + m21 * s1 + m22 * s2;
            src += 3;
            dst += 3;
        }
        return;
    }
    const std::size_t block = static_cast<std::size_t>(3) * inner;
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d v00 = _mm256_set1_pd(m00), v01 = _mm256_set1_pd(m01), v02 = _mm256_set1_pd(m02);
    const __m256d v10 = _mm256_set1_pd(m10), v11 = _mm256_set1_pd(m11), v12 = _mm256_set1_pd(m12);
    const __m256d v20 = _mm256_set1_pd(m20), v21 = _mm256_set1_pd(m21), v22 = _mm256_set1_pd(m22);
#endif
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ s0 = src + static_cast<std::size_t>(o) * block;
        const double* __restrict__ s1 = s0 + inner;
        const double* __restrict__ s2 = s1 + inner;
        double* __restrict__ d0 = dst + static_cast<std::size_t>(o) * block;
        double* __restrict__ d1 = d0 + inner;
        double* __restrict__ d2 = d1 + inner;
        int idx = 0;
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
        for (; idx + 4 <= inner; idx += 4) {
            const __m256d x0 = _mm256_loadu_pd(s0 + idx);
            const __m256d x1 = _mm256_loadu_pd(s1 + idx);
            const __m256d x2 = _mm256_loadu_pd(s2 + idx);
            _mm256_storeu_pd(
                d0 + idx, libaoint_mm256_fmadd_pd(v02, x2, libaoint_mm256_fmadd_pd(v01, x1, _mm256_mul_pd(v00, x0))));
            _mm256_storeu_pd(
                d1 + idx, libaoint_mm256_fmadd_pd(v12, x2, libaoint_mm256_fmadd_pd(v11, x1, _mm256_mul_pd(v10, x0))));
            _mm256_storeu_pd(
                d2 + idx, libaoint_mm256_fmadd_pd(v22, x2, libaoint_mm256_fmadd_pd(v21, x1, _mm256_mul_pd(v20, x0))));
        }
#endif
        for (; idx < inner; ++idx) {
            const double x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
            d0[idx] = m00 * x0 + m01 * x1 + m02 * x2;
            d1[idx] = m10 * x0 + m11 * x1 + m12 * x2;
            d2[idx] = m20 * x0 + m21 * x1 + m22 * x2;
        }
    }
}

#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
// Shared AVX2 `inner == 1` transposed-matrix contraction for NV in {1, 2, 3, 4}
// (GStride = 4 * NV). Safe for unpadded output: writes `outer - 1` rows with
// overlapping vector stores (overwritten by the next row) and the final row
// through an aligned tail buffer.
template <int NV>
inline void contract_inner1_avx2_nv(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim_in,
    int dim_out,
    const double* __restrict__ mat_T) noexcept
{
    constexpr int GStride = 4 * NV;
    const int safe_outer = outer - 1;
    for (int o = 0; o < safe_outer; ++o) {
        const double* s = src + static_cast<std::size_t>(o) * dim_in;
        const __m256d s0 = _mm256_set1_pd(s[0]);
        __m256d acc[NV];
        for (int v = 0; v < NV; ++v) {
            acc[v] = _mm256_mul_pd(s0, _mm256_load_pd(mat_T + v * 4));
        }
        for (int r = 1; r < dim_in; ++r) {
            const __m256d sv = _mm256_set1_pd(s[r]);
            const double* tr = mat_T + r * GStride;
            for (int v = 0; v < NV; ++v) {
                acc[v] = libaoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr + v * 4), acc[v]);
            }
        }
        double* d = dst + static_cast<std::size_t>(o) * dim_out;
        for (int v = 0; v < NV; ++v) {
            _mm256_storeu_pd(d + v * 4, acc[v]);
        }
    }
    if (outer > 0) {
        const double* s = src + static_cast<std::size_t>(outer - 1) * dim_in;
        const __m256d s0 = _mm256_set1_pd(s[0]);
        __m256d acc[NV];
        for (int v = 0; v < NV; ++v) {
            acc[v] = _mm256_mul_pd(s0, _mm256_load_pd(mat_T + v * 4));
        }
        for (int r = 1; r < dim_in; ++r) {
            const __m256d sv = _mm256_set1_pd(s[r]);
            const double* tr = mat_T + r * GStride;
            for (int v = 0; v < NV; ++v) {
                acc[v] = libaoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr + v * 4), acc[v]);
            }
        }
        alignas(32) double tail[GStride];
        for (int v = 0; v < NV; ++v) {
            _mm256_store_pd(tail + v * 4, acc[v]);
        }
        double* d = dst + static_cast<std::size_t>(outer - 1) * dim_out;
        for (int g = 0; g < dim_out; ++g) d[g] = tail[g];
    }
}

inline void transpose_padded_mat(
    const double* __restrict__ mat,
    int dim_in,
    int dim_out,
    int g_stride,
    double* __restrict__ mat_T) noexcept
{
    for (int r = 0; r < dim_in; ++r) {
        double* trow = mat_T + r * g_stride;
        for (int g = 0; g < dim_out; ++g) trow[g] = mat[g * dim_in + r];
        for (int g = dim_out; g < g_stride; ++g) trow[g] = 0.0;
    }
}
#endif

// Compile-time unrolled axis contraction for d/f shells (<6,5>, <6,6>, <10,7>, <10,10>).
template <int DimIn, int DimOut>
inline void contract_axis_fixed(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    constexpr int GStride = (DimOut + 3) & ~3;
    constexpr int NV = GStride / 4;
    static_assert(NV == 2 || NV == 3);
    if (inner == 1) {
        alignas(32) double mat_T[DimIn * GStride];
        transpose_padded_mat(mat, DimIn, DimOut, GStride, mat_T);
        contract_inner1_avx2_nv<NV>(src, dst, outer, DimIn, DimOut, mat_T);
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= DimOut; g += 4) {
            const double* r0 = mat + (g + 0) * DimIn;
            const double* r1 = mat + (g + 1) * DimIn;
            const double* r2 = mat + (g + 2) * DimIn;
            const double* r3 = mat + (g + 3) * DimIn;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                const __m256d sv0 = _mm256_loadu_pd(sb + idx);
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(r0[0]), sv0);
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(r1[0]), sv0);
                __m256d a2 = _mm256_mul_pd(_mm256_set1_pd(r2[0]), sv0);
                __m256d a3 = _mm256_mul_pd(_mm256_set1_pd(r3[0]), sv0);
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = r0[0] * sb[idx], s1 = r1[0] * sb[idx];
                double s2 = r2[0] * sb[idx], s3 = r3[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv; s1 += r1[r] * sv;
                    s2 += r2[r] * sv; s3 += r3[r] * sv;
                }
                d0[idx] = s0; d1[idx] = s1; d2[idx] = s2; d3[idx] = s3;
            }
        }
        for (; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(rg[0]), _mm256_loadu_pd(sb + idx));
                for (int r = 1; r < DimIn; ++r) {
                    a0 = libaoint_mm256_fmadd_pd(
                        _mm256_set1_pd(rg[r]),
                        _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx), a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = rg[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < DimIn; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

// Register-resident square (2l+1)x(2l+1) solid-harmonic Wigner-D contraction
// for Dim in {5, 7, 9, 11, 13} (l = 2..6).
template <int Dim>
inline void contract_pure_axis_avx2(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    if (inner == 1) {
        constexpr int GStride = (Dim + 3) & ~3;
        constexpr int NV = GStride / 4;
        static_assert(NV == 2 || NV == 3 || NV == 4);
        alignas(32) double mat_T[Dim * GStride];
        transpose_padded_mat(mat, Dim, Dim, GStride, mat_T);
        contract_inner1_avx2_nv<NV>(src, dst, outer, Dim, Dim, mat_T);
        return;
    }

    const std::size_t block = static_cast<std::size_t>(Dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * block;
        int idx = 0;
        for (; idx + 4 <= inner; idx += 4) {
            __m256d s_reg[Dim];
            for (int r = 0; r < Dim; ++r) {
                s_reg[r] = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
            }
            for (int g = 0; g < Dim; ++g) {
                const double* mrow = mat + g * Dim;
                __m256d acc = _mm256_mul_pd(_mm256_set1_pd(mrow[0]), s_reg[0]);
                for (int r = 1; r < Dim; ++r) {
                    acc = libaoint_mm256_fmadd_pd(_mm256_set1_pd(mrow[r]), s_reg[r], acc);
                }
                _mm256_storeu_pd(db + static_cast<std::size_t>(g) * inner + idx, acc);
            }
        }
        for (; idx < inner; ++idx) {
            double s_sc[Dim];
            for (int r = 0; r < Dim; ++r) s_sc[r] = sb[static_cast<std::size_t>(r) * inner + idx];
            for (int g = 0; g < Dim; ++g) {
                const double* mrow = mat + g * Dim;
                double acc = mrow[0] * s_sc[0];
                for (int r = 1; r < Dim; ++r) acc += mrow[r] * s_sc[r];
                db[static_cast<std::size_t>(g) * inner + idx] = acc;
            }
        }
    }
#else
    const std::size_t block = static_cast<std::size_t>(Dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < Dim; ++g) {
            const double* mrow = mat + g * Dim;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < Dim; ++r) {
                    sum += mrow[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

inline void scale_axis_diag(
    const double* src,
    double* dst,
    int outer,
    int dim,
    int inner,
    const double* __restrict__ diag) noexcept
{
    const std::size_t block = static_cast<std::size_t>(dim) * inner;
    if (src == dst) {
        for (int o = 0; o < outer; ++o) {
            double* b = dst + static_cast<std::size_t>(o) * block;
            for (int g = 0; g < dim; ++g) {
                const double c = diag[g];
                double* row = b + static_cast<std::size_t>(g) * inner;
                for (int idx = 0; idx < inner; ++idx) row[idx] *= c;
            }
        }
        return;
    }
    for (int o = 0; o < outer; ++o) {
        const double* sb = src + static_cast<std::size_t>(o) * block;
        double* db = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < dim; ++g) {
            const double c = diag[g];
            const double* srow = sb + static_cast<std::size_t>(g) * inner;
            double* drow = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) drow[idx] = c * srow[idx];
        }
    }
}

void build_ph_axis_steps(
    const double* const d_raw[],
    double* const mat_buf[4],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    std::array<FusedAxisStep, 4>& steps) noexcept
{
    const auto& tab = fused_transform_tables();
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0) {
            st.kind = FusedAxisStep::Kind::identity;
            continue;
        }
        st.kind = FusedAxisStep::Kind::matrix;
        bool reused = false;
        for (int prev = 0; prev < k; ++prev) {
            if (l_arr[static_cast<std::size_t>(prev)] == l &&
                modes[static_cast<std::size_t>(prev)] == m) {
                st.ptr = steps[static_cast<std::size_t>(prev)].ptr;
                reused = true;
                break;
            }
        }
        if (reused) continue;

        const double* dr = d_raw[l];
        if (m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.ptr = dr;
            continue;
        }
        double* out_m = mat_buf[k];
        if (m == ShellAxisMode::uniform_cartesian) {
            const double* c = tab.corr[static_cast<std::size_t>(l)].data();
            for (int i = 0; i < st.dim_out; ++i) {
                const double ci = c[i];
                for (int r = 0; r < st.dim_in; ++r) {
                    out_m[i * st.dim_in + r] = ci * dr[i * st.dim_in + r];
                }
            }
        } else {
            std::memset(out_m, 0,
                        static_cast<std::size_t>(st.dim_out * st.dim_in) * sizeof(double));
            const auto& sp = (m == ShellAxisMode::pure_standard)
                                 ? tab.sparse_std[static_cast<std::size_t>(l)]
                                 : tab.sparse_gauss[static_cast<std::size_t>(l)];
            for (const auto& e : sp) {
                double* drow = out_m + e.row * st.dim_in;
                const double* srow = dr + e.col * st.dim_in;
                const double v = e.coef;
                for (int r = 0; r < st.dim_in; ++r) drow[r] += v * srow[r];
            }
        }
        st.ptr = out_m;
    }
}

FusedAxisStep make_uniform_cart_axis_step(int l, ShellAxisMode mode) noexcept
{
    const auto& tab = fused_transform_tables();
    FusedAxisStep st{};
    st.dim_in = ncart(l);
    st.dim_out = axis_output_dim(l, mode);
    if (l <= 0 || mode == ShellAxisMode::uniform_cartesian ||
        (l == 1 && mode == ShellAxisMode::xl_cartesian)) {
        st.kind = FusedAxisStep::Kind::identity;
    } else if (mode == ShellAxisMode::xl_cartesian) {
        st.kind = FusedAxisStep::Kind::diag;
        st.ptr = tab.inv_corr[static_cast<std::size_t>(l)].data();
    } else if (mode == ShellAxisMode::pure_standard) {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_std_over_corr[static_cast<std::size_t>(l)].data();
    } else {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_gauss_over_corr[static_cast<std::size_t>(l)].data();
    }
    return st;
}

}  // namespace

const FusedTransformTables& fused_transform_tables()
{
    static const FusedTransformTables tables = [] {
        FusedTransformTables t;
        auto cca_index = [](int l, int lx, int ly) {
            const int rem = l - lx;
            return rem * (rem + 1) / 2 + (rem - ly);
        };
        for (int l = 0; l <= FusedTransformTables::kMaxL; ++l) {
            const int nc = ncart(l);
            const double* c_ptr = cartesian_component_corrections(l);
            t.corr[static_cast<std::size_t>(l)].assign(c_ptr, c_ptr + nc);
            t.inv_corr[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(nc));
            for (int c = 0; c < nc; ++c) {
                t.inv_corr[static_cast<std::size_t>(l)][static_cast<std::size_t>(c)] =
                    1.0 / c_ptr[c];
            }
            if (l < FusedTransformTables::kMaxL) {
                int j = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++j) {
                        t.shift_col[static_cast<std::size_t>(l)][static_cast<std::size_t>(j)] = {
                            cca_index(l + 1, lx + 1, ly),
                            cca_index(l + 1, lx, ly + 1),
                            cca_index(l + 1, lx, ly),
                        };
                    }
                }
            }
            if (l >= 2) {
                int i = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++i) {
                        if (lx > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 0;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, lx - 1, ly);
                        } else if (ly > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 1;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, ly - 1);
                        } else {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 2;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, 0);
                        }
                    }
                }
            }
            if (l >= 1) {
                const int np = 2 * l + 1;
                const auto& C = cart2pure_standard(l);
                auto& d_std = t.dense_std[static_cast<std::size_t>(l)];
                auto& d_gau = t.dense_gauss[static_cast<std::size_t>(l)];
                auto& d_std_c = t.dense_std_over_corr[static_cast<std::size_t>(l)];
                auto& d_gau_c = t.dense_gauss_over_corr[static_cast<std::size_t>(l)];
                d_std.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_std_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                for (int row = 0; row < np; ++row) {
                    const int grow = standard_to_gaussian_row(l, row);
                    for (int c = 0; c < nc; ++c) {
                        const double v = C[static_cast<std::size_t>(row * nc + c)];
                        if (v == 0.0) continue;
                        const double vc = v / c_ptr[c];
                        d_std[static_cast<std::size_t>(row * nc + c)] = v;
                        d_gau[static_cast<std::size_t>(grow * nc + c)] = v;
                        d_std_c[static_cast<std::size_t>(row * nc + c)] = vc;
                        d_gau_c[static_cast<std::size_t>(grow * nc + c)] = vc;
                        t.sparse_std[static_cast<std::size_t>(l)].push_back({row, c, v});
                        t.sparse_gauss[static_cast<std::size_t>(l)].push_back({grow, c, v});
                    }
                }
            }
        }
        return t;
    }();
    return tables;
}

AxisTransformWork& axis_transform_work() noexcept
{
    static thread_local AxisTransformWork w;
    return w;
}

void build_d_raw_matrices(
    const double rot[3][3],
    int max_l,
    double d_raw[FusedTransformTables::kMaxL + 1]
                [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart]) noexcept
{
    double* ptrs[FusedTransformTables::kMaxL + 1];
    for (int l = 0; l <= FusedTransformTables::kMaxL; ++l) ptrs[l] = d_raw[l];
    build_d_raw_matrices_ptrs(rot, max_l, /*need_1=*/true, /*need_2=*/true, ptrs);
}

void contract_axis_rect(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim_in,
    int dim_out,
    int inner,
    const double* __restrict__ mat) noexcept
{
    if (dim_in == dim_out) {
        switch (dim_in) {
        case 3:  contract_axis_3x3(src, dst, outer, inner, mat); return;
        case 5:  contract_pure_axis_avx2<5>(src, dst, outer, inner, mat); return;
        case 7:  contract_pure_axis_avx2<7>(src, dst, outer, inner, mat); return;
        case 9:  contract_pure_axis_avx2<9>(src, dst, outer, inner, mat); return;
        case 11: contract_pure_axis_avx2<11>(src, dst, outer, inner, mat); return;
        case 13: contract_pure_axis_avx2<13>(src, dst, outer, inner, mat); return;
        default: break;
        }
    }
    if (dim_in == 6) {
        if (dim_out == 5) { contract_axis_fixed<6, 5>(src, dst, outer, inner, mat); return; }
        if (dim_out == 6) { contract_axis_fixed<6, 6>(src, dst, outer, inner, mat); return; }
    } else if (dim_in == 10) {
        if (dim_out == 7)  { contract_axis_fixed<10, 7>(src, dst, outer, inner, mat); return; }
        if (dim_out == 10) { contract_axis_fixed<10, 10>(src, dst, outer, inner, mat); return; }
    }
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    if (inner == 1 && dim_out >= 3) {
        const int g_stride = (dim_out + 3) & ~3;
        alignas(32) double mat_T_small[12 * 12];
        double* const mat_T =
            (dim_in <= 12 && g_stride <= 12) ? mat_T_small : axis_transform_work().mat_T_hi;
        transpose_padded_mat(mat, dim_in, dim_out, g_stride, mat_T);
        if (g_stride == 4) {
            contract_inner1_avx2_nv<1>(src, dst, outer, dim_in, dim_out, mat_T);
            return;
        }
        if (g_stride == 8) {
            contract_inner1_avx2_nv<2>(src, dst, outer, dim_in, dim_out, mat_T);
            return;
        }
        if (g_stride == 12) {
            contract_inner1_avx2_nv<3>(src, dst, outer, dim_in, dim_out, mat_T);
            return;
        }
        if (g_stride == 16) {
            contract_inner1_avx2_nv<4>(src, dst, outer, dim_in, dim_out, mat_T);
            return;
        }
        const int safe_outer = outer - 1;
        for (int o = 0; o < safe_outer; ++o) {
            const double* s = src + static_cast<std::size_t>(o) * dim_in;
            double* d = dst + static_cast<std::size_t>(o) * dim_out;
            for (int gb = 0; gb < g_stride; gb += 4) {
                __m256d acc = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc = libaoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                }
                _mm256_storeu_pd(d + gb, acc);
            }
        }
        if (outer > 0) {
            const int o = outer - 1;
            const double* s = src + static_cast<std::size_t>(o) * dim_in;
            alignas(32) double tail[FusedTransformTables::kMaxCartPadded];
            for (int gb = 0; gb < g_stride; gb += 4) {
                __m256d acc = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc = libaoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                }
                _mm256_store_pd(tail + gb, acc);
            }
            double* d = dst + static_cast<std::size_t>(o) * dim_out;
            for (int g = 0; g < dim_out; ++g) d[g] = tail[g];
        }
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= dim_out; g += 4) {
            const double* r0 = mat + (g + 0) * dim_in;
            const double* r1 = mat + (g + 1) * dim_in;
            const double* r2 = mat + (g + 2) * dim_in;
            const double* r3 = mat + (g + 3) * dim_in;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv;
                    s1 += r1[r] * sv;
                    s2 += r2[r] * sv;
                    s3 += r3[r] * sv;
                }
                d0[idx] = s0;
                d1[idx] = s1;
                d2[idx] = s2;
                d3[idx] = s3;
            }
        }
        for (; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = libaoint_mm256_fmadd_pd(_mm256_set1_pd(rg[r]), sv, a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

void project_axis_sparse_cart2pure(
    int l,
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner) noexcept
{
    if (l <= 0) {
        const std::size_t total = static_cast<std::size_t>(outer) * inner;
        if (src != dst) std::memcpy(dst, src, total * sizeof(double));
        return;
    }
    const int nc = ncart(l);
    const int np = 2 * l + 1;
    const auto& ftab = fused_transform_tables();
    if (inner == 1) {
        contract_axis_rect(src, dst, outer, nc, np, 1,
                           ftab.dense_std[static_cast<std::size_t>(l)].data());
        return;
    }
    const auto& sp = ftab.sparse_std[static_cast<std::size_t>(l)];
    const std::size_t in_block = static_cast<std::size_t>(nc) * inner;
    const std::size_t out_block = static_cast<std::size_t>(np) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        std::memset(db, 0, out_block * sizeof(double));
        for (const auto& e : sp) {
            const double c = e.coef;
            const double* __restrict__ srow = sb + static_cast<std::size_t>(e.col) * inner;
            double* __restrict__ drow = db + static_cast<std::size_t>(e.row) * inner;
            int idx = 0;
            const Vec4d cv(c);
            for (; idx + 4 <= inner; idx += 4) {
                vec4_fmadd(cv, Vec4d::loadu(srow + idx), Vec4d::loadu(drow + idx)).storeu(drow + idx);
            }
            for (; idx < inner; ++idx) drow[idx] += c * srow[idx];
        }
    }
}

void execute_4axis_steps(
    const std::array<FusedAxisStep, 4>& steps_in,
    double prescale,
    const double* src,
    double* dst)
{
    std::array<FusedAxisStep, 4> steps = steps_in;
    int remaining = 0;
    int first_active = -1;
    for (int k = 0; k < 4; ++k) {
        if (steps[static_cast<std::size_t>(k)].kind != FusedAxisStep::Kind::identity) {
            if (first_active < 0) first_active = k;
            ++remaining;
        }
    }

    const std::size_t total_in =
        static_cast<std::size_t>(steps[0].dim_in) * steps[1].dim_in *
        steps[2].dim_in * steps[3].dim_in;
    if (remaining == 0) {
        if (src != dst) {
            if (prescale == 1.0) {
                std::memcpy(dst, src, total_in * sizeof(double));
            } else {
                for (std::size_t i = 0; i < total_in; ++i) dst[i] = prescale * src[i];
            }
        } else if (prescale != 1.0) {
            for (std::size_t i = 0; i < total_in; ++i) dst[i] *= prescale;
        }
        return;
    }

    AxisTransformWork& hw = axis_transform_work();
    double scaled_op_small[100];
    if (prescale != 1.0) {
        auto& st = steps[static_cast<std::size_t>(first_active)];
        const int count = (st.kind == FusedAxisStep::Kind::diag)
                              ? st.dim_in
                              : (st.dim_out * st.dim_in);
        double* const sop = (count <= 100) ? scaled_op_small : hw.scaled_op_hi;
        for (int i = 0; i < count; ++i) sop[i] = prescale * st.ptr[i];
        st.ptr = sop;
    }

    std::array<int, 4> dims{steps[0].dim_in, steps[1].dim_in, steps[2].dim_in, steps[3].dim_in};
    const bool use_hot = total_in <= static_cast<std::size_t>(kAxisTransformHotSize);
    double* buf_a = hw.step_a;
    double* buf_b = hw.step_b;
    if (!use_hot) {
        auto& rs = rotation_heap_scratch();
        rs.a.resize(total_in);
        rs.b.resize(total_in);
        buf_a = rs.a.data();
        buf_b = rs.b.data();
    }

    const double* cur = src;
    for (int axis = 0; axis < 4; ++axis) {
        const auto& st = steps[static_cast<std::size_t>(axis)];
        if (st.kind == FusedAxisStep::Kind::identity) continue;
        --remaining;
        int outer = 1, inner = 1;
        for (int a = 0; a < axis; ++a) outer *= dims[static_cast<std::size_t>(a)];
        for (int a = axis + 1; a < 4; ++a) inner *= dims[static_cast<std::size_t>(a)];

        if (remaining == 0 && st.kind == FusedAxisStep::Kind::diag && cur == dst) {
            scale_axis_diag(dst, dst, outer, st.dim_in, inner, st.ptr);
            return;
        }
        double* target = (remaining == 0) ? dst : ((cur == buf_a) ? buf_b : buf_a);
        bool copy_back = false;
        if (target == cur) {
            target = buf_a;
            copy_back = true;
        }
        if (st.kind == FusedAxisStep::Kind::diag) {
            scale_axis_diag(cur, target, outer, st.dim_in, inner, st.ptr);
        } else {
            contract_axis_rect(cur, target, outer, st.dim_in, st.dim_out, inner, st.ptr);
        }
        dims[static_cast<std::size_t>(axis)] = st.dim_out;
        cur = target;
        if (copy_back) {
            const std::size_t total_out =
                static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
            std::memcpy(dst, target, total_out * sizeof(double));
            return;
        }
    }
}

void apply_global_xl_transform_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0 || m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.kind = FusedAxisStep::Kind::identity;
        } else if (m == ShellAxisMode::uniform_cartesian) {
            st.kind = FusedAxisStep::Kind::diag;
            st.ptr = tab.corr[static_cast<std::size_t>(l)].data();
        } else if (m == ShellAxisMode::pure_standard) {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_std[static_cast<std::size_t>(l)].data();
        } else {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_gauss[static_cast<std::size_t>(l)].data();
        }
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

void apply_ph_transform_to_modes(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* rotated,
    double* dst)
{
    if (rotation_is_identity(rot)) {
        apply_global_xl_transform_to_modes(l_arr, modes, prescale, rotated, dst);
        return;
    }

    const int max_l = std::max(std::max(l_arr[0], l_arr[1]), std::max(l_arr[2], l_arr[3]));
    if (max_l <= 0) {
        dst[0] = prescale * rotated[0];
        return;
    }

    std::array<FusedAxisStep, 4> steps{};
    if (max_l <= 3) {
        const bool need_1 = (l_arr[0] == 1 || l_arr[1] == 1 || l_arr[2] == 1 || l_arr[3] == 1);
        const bool need_2 = (l_arr[0] == 2 || l_arr[1] == 2 || l_arr[2] == 2 || l_arr[3] == 2);
        double d_raw3[4][100];
        double mat_buf3[4][100];
        double* d_ptrs[4] = {d_raw3[0], d_raw3[1], d_raw3[2], d_raw3[3]};
        double* m_ptrs[4] = {mat_buf3[0], mat_buf3[1], mat_buf3[2], mat_buf3[3]};
        build_d_raw_matrices_ptrs(rot, max_l, need_1, need_2, d_ptrs);
        build_ph_axis_steps(d_ptrs, m_ptrs, l_arr, modes, steps);
        execute_4axis_steps(steps, prescale, rotated, dst);
        return;
    }

    AxisTransformWork& hw = axis_transform_work();
    double* d_ptrs[FusedTransformTables::kMaxL + 1];
    for (int l = 0; l <= FusedTransformTables::kMaxL; ++l) d_ptrs[l] = hw.d_raw_hi[l];
    double* m_ptrs[4] = {hw.mat_buf_hi[0], hw.mat_buf_hi[1], hw.mat_buf_hi[2], hw.mat_buf_hi[3]};
    build_d_raw_matrices_ptrs(rot, max_l, /*need_1=*/true, /*need_2=*/true, d_ptrs);
    build_ph_axis_steps(d_ptrs, m_ptrs, l_arr, modes, steps);
    execute_4axis_steps(steps, prescale, rotated, dst);
}

void convert_uniform_cart_quartet_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        steps[static_cast<std::size_t>(k)] =
            make_uniform_cart_axis_step(l_arr[static_cast<std::size_t>(k)],
                                        modes[static_cast<std::size_t>(k)]);
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

void transform_uniform_cart_single_axis(
    const double* src,
    double* dst,
    int outer,
    int l,
    int inner,
    ShellAxisMode mode,
    double prescale)
{
    std::array<FusedAxisStep, 4> steps{};
    steps[0] = {FusedAxisStep::Kind::identity, outer, outer, nullptr};
    steps[1] = make_uniform_cart_axis_step(l, mode);
    steps[2] = {FusedAxisStep::Kind::identity, inner, inner, nullptr};
    steps[3] = {FusedAxisStep::Kind::identity, 1, 1, nullptr};
    execute_4axis_steps(steps, prescale, src, dst);
}

void transform_uniform_cart_pair_to_modes(
    int la, int lb,
    ShellAxisMode mode_a, ShellAxisMode mode_b,
    double prescale,
    const double* src,
    double* dst)
{
    convert_uniform_cart_quartet_to_modes(
        {la, lb, 0, 0},
        {mode_a, mode_b, ShellAxisMode::uniform_cartesian, ShellAxisMode::uniform_cartesian},
        prescale, src, dst);
}

}  // namespace libaoint::engine
