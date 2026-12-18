// SPDX-License-Identifier: Apache-2.0
//
// Unified SIMD CSR sparse-matrix times dense-row / strided-vector contraction
// primitives shared across axis_transform, Direct Rys PH-CYL projection,
// 2c/3c DF single-center Hermite contraction, and spherical multipoles.

#pragma once

#include "simd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace libaoint::engine {

// Computes `dst[r, 0..row_len) = (+)= scale * sum_{p in row r} vals[p] * src[cols[p], 0..row_len)`
// with unrolled Vec4d paths for `nnz in {1, 2, 3, 4}` and 16-wide Vec4d loops for general `nnz`.
template <bool Overwrite = true, typename ColT = int>
inline void csr_times_dense_rows(
    int num_rows,
    const int* __restrict__ row_ptr,
    const ColT* __restrict__ cols,
    const double* __restrict__ vals,
    const double* __restrict__ src,
    std::size_t row_len,
    double* __restrict__ dst,
    double scale = 1.0) noexcept
{
    if (num_rows <= 0 || row_len == 0) return;

    if constexpr (!Overwrite) {
        for (int r = 0; r < num_rows; ++r) {
            double* __restrict__ drow = dst + static_cast<std::size_t>(r) * row_len;
            const int p0 = row_ptr[r];
            const int p1 = row_ptr[r + 1];
            for (int p = p0; p < p1; ++p) {
                const double ck = scale * vals[p];
                const double* __restrict__ srow =
                    src + static_cast<std::size_t>(cols[p]) * row_len;
                const Vec4d vck(ck);
                std::size_t m = 0;
                for (; m + 4 <= row_len; m += 4) {
                    vec4_fmadd(vck, Vec4d::loadu(srow + m), Vec4d::loadu(drow + m))
                        .storeu(drow + m);
                }
                for (; m < row_len; ++m) drow[m] += ck * srow[m];
            }
        }
        return;
    }

    for (int r = 0; r < num_rows; ++r) {
        double* __restrict__ drow = dst + static_cast<std::size_t>(r) * row_len;
        const int p0 = row_ptr[r];
        const int p1 = row_ptr[r + 1];
        const int nnz = p1 - p0;
        if (nnz <= 0) {
            std::fill_n(drow, row_len, 0.0);
            continue;
        }
        if (nnz == 1) {
            const double c0 = scale * vals[p0];
            const double* __restrict__ s0 =
                src + static_cast<std::size_t>(cols[p0]) * row_len;
            if (c0 == 1.0) {
                std::memcpy(drow, s0, row_len * sizeof(double));
            } else {
                const Vec4d vc0(c0);
                std::size_t idx = 0;
                for (; idx + 4 <= row_len; idx += 4) {
                    (vc0 * Vec4d::loadu(s0 + idx)).storeu(drow + idx);
                }
                for (; idx < row_len; ++idx) drow[idx] = c0 * s0[idx];
            }
        } else if (nnz == 2) {
            const double c0 = scale * vals[p0];
            const double c1 = scale * vals[p0 + 1];
            const double* __restrict__ s0 =
                src + static_cast<std::size_t>(cols[p0]) * row_len;
            const double* __restrict__ s1 =
                src + static_cast<std::size_t>(cols[p0 + 1]) * row_len;
            const Vec4d vc0(c0), vc1(c1);
            std::size_t idx = 0;
            for (; idx + 4 <= row_len; idx += 4) {
                vec4_fmadd(vc1, Vec4d::loadu(s1 + idx), vc0 * Vec4d::loadu(s0 + idx))
                    .storeu(drow + idx);
            }
            for (; idx < row_len; ++idx) drow[idx] = c0 * s0[idx] + c1 * s1[idx];
        } else if (nnz == 3) {
            const double c0 = scale * vals[p0];
            const double c1 = scale * vals[p0 + 1];
            const double c2 = scale * vals[p0 + 2];
            const double* __restrict__ s0 =
                src + static_cast<std::size_t>(cols[p0]) * row_len;
            const double* __restrict__ s1 =
                src + static_cast<std::size_t>(cols[p0 + 1]) * row_len;
            const double* __restrict__ s2 =
                src + static_cast<std::size_t>(cols[p0 + 2]) * row_len;
            const Vec4d vc0(c0), vc1(c1), vc2(c2);
            std::size_t idx = 0;
            for (; idx + 4 <= row_len; idx += 4) {
                const Vec4d a0 =
                    vec4_fmadd(vc1, Vec4d::loadu(s1 + idx), vc0 * Vec4d::loadu(s0 + idx));
                vec4_fmadd(vc2, Vec4d::loadu(s2 + idx), a0).storeu(drow + idx);
            }
            for (; idx < row_len; ++idx) {
                drow[idx] = c0 * s0[idx] + c1 * s1[idx] + c2 * s2[idx];
            }
        } else if (nnz == 4) {
            const double c0 = scale * vals[p0];
            const double c1 = scale * vals[p0 + 1];
            const double c2 = scale * vals[p0 + 2];
            const double c3 = scale * vals[p0 + 3];
            const double* __restrict__ s0 =
                src + static_cast<std::size_t>(cols[p0]) * row_len;
            const double* __restrict__ s1 =
                src + static_cast<std::size_t>(cols[p0 + 1]) * row_len;
            const double* __restrict__ s2 =
                src + static_cast<std::size_t>(cols[p0 + 2]) * row_len;
            const double* __restrict__ s3 =
                src + static_cast<std::size_t>(cols[p0 + 3]) * row_len;
            const Vec4d vc0(c0), vc1(c1), vc2(c2), vc3(c3);
            std::size_t idx = 0;
            for (; idx + 4 <= row_len; idx += 4) {
                const Vec4d a0 =
                    vec4_fmadd(vc1, Vec4d::loadu(s1 + idx), vc0 * Vec4d::loadu(s0 + idx));
                const Vec4d a1 = vec4_fmadd(vc2, Vec4d::loadu(s2 + idx), a0);
                vec4_fmadd(vc3, Vec4d::loadu(s3 + idx), a1).storeu(drow + idx);
            }
            for (; idx < row_len; ++idx) {
                drow[idx] = c0 * s0[idx] + c1 * s1[idx] + c2 * s2[idx] + c3 * s3[idx];
            }
        } else {
            std::size_t idx = 0;
            const double c0 = scale * vals[p0];
            const double* __restrict__ s0 =
                src + static_cast<std::size_t>(cols[p0]) * row_len;
            const Vec4d vc0(c0);
            for (; idx + 16 <= row_len; idx += 16) {
                Vec4d a0 = vc0 * Vec4d::loadu(s0 + idx);
                Vec4d a1 = vc0 * Vec4d::loadu(s0 + idx + 4);
                Vec4d a2 = vc0 * Vec4d::loadu(s0 + idx + 8);
                Vec4d a3 = vc0 * Vec4d::loadu(s0 + idx + 12);
                for (int p = p0 + 1; p < p1; ++p) {
                    const Vec4d vck(scale * vals[p]);
                    const double* __restrict__ sk =
                        src + static_cast<std::size_t>(cols[p]) * row_len + idx;
                    a0 = vec4_fmadd(vck, Vec4d::loadu(sk), a0);
                    a1 = vec4_fmadd(vck, Vec4d::loadu(sk + 4), a1);
                    a2 = vec4_fmadd(vck, Vec4d::loadu(sk + 8), a2);
                    a3 = vec4_fmadd(vck, Vec4d::loadu(sk + 12), a3);
                }
                a0.storeu(drow + idx);
                a1.storeu(drow + idx + 4);
                a2.storeu(drow + idx + 8);
                a3.storeu(drow + idx + 12);
            }
            for (; idx + 4 <= row_len; idx += 4) {
                Vec4d acc = vc0 * Vec4d::loadu(s0 + idx);
                for (int p = p0 + 1; p < p1; ++p) {
                    acc = vec4_fmadd(
                        Vec4d(scale * vals[p]),
                        Vec4d::loadu(src + static_cast<std::size_t>(cols[p]) * row_len + idx),
                        acc);
                }
                acc.storeu(drow + idx);
            }
            for (; idx < row_len; ++idx) {
                double acc = c0 * s0[idx];
                for (int p = p0 + 1; p < p1; ++p) {
                    acc += (scale * vals[p]) *
                           src[static_cast<std::size_t>(cols[p]) * row_len + idx];
                }
                drow[idx] = acc;
            }
        }
    }
}

// Computes `dst[o, r] = scale * sum_{p in row r} vals[p] * src[o, cols[p]]` (`inner == 1`)
// using 4-outer-row `Vec4d` batching across `o in [0, num_outer)`.
template <typename ColT = int>
inline void csr_dot_outer_rows(
    int num_outer,
    std::size_t src_stride,
    int num_rows,
    std::size_t dst_stride,
    const int* __restrict__ row_ptr,
    const ColT* __restrict__ cols,
    const double* __restrict__ vals,
    const double* __restrict__ src,
    double* __restrict__ dst,
    double scale = 1.0) noexcept
{
    int o = 0;
    const Vec4d vscale(scale);
    for (; o + 4 <= num_outer; o += 4) {
        const double* __restrict__ s0 = src + static_cast<std::size_t>(o + 0) * src_stride;
        const double* __restrict__ s1 = src + static_cast<std::size_t>(o + 1) * src_stride;
        const double* __restrict__ s2 = src + static_cast<std::size_t>(o + 2) * src_stride;
        const double* __restrict__ s3 = src + static_cast<std::size_t>(o + 3) * src_stride;
        double* __restrict__ d0 = dst + static_cast<std::size_t>(o + 0) * dst_stride;
        double* __restrict__ d1 = dst + static_cast<std::size_t>(o + 1) * dst_stride;
        double* __restrict__ d2 = dst + static_cast<std::size_t>(o + 2) * dst_stride;
        double* __restrict__ d3 = dst + static_cast<std::size_t>(o + 3) * dst_stride;
        for (int r = 0; r < num_rows; ++r) {
            const int p0 = row_ptr[r];
            const int p1 = row_ptr[r + 1];
            Vec4d acc(0.0);
            for (int p = p0; p < p1; ++p) {
                const auto c = cols[p];
                acc = vec4_fmadd(Vec4d(vals[p]), Vec4d::make(s0[c], s1[c], s2[c], s3[c]), acc);
            }
            if (scale != 1.0) acc *= vscale;
            alignas(32) double lanes[4];
            acc.store(lanes);
            d0[r] = lanes[0];
            d1[r] = lanes[1];
            d2[r] = lanes[2];
            d3[r] = lanes[3];
        }
    }
    for (; o < num_outer; ++o) {
        const double* __restrict__ srow = src + static_cast<std::size_t>(o) * src_stride;
        double* __restrict__ drow = dst + static_cast<std::size_t>(o) * dst_stride;
        for (int r = 0; r < num_rows; ++r) {
            const int p0 = row_ptr[r];
            const int p1 = row_ptr[r + 1];
            double acc = 0.0;
            for (int p = p0; p < p1; ++p) {
                acc += vals[p] * srow[cols[p]];
            }
            drow[r] = scale * acc;
        }
    }
}

}  // namespace libaoint::engine
