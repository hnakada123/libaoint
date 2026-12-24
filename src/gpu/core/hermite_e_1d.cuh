// SPDX-License-Identifier: Apache-2.0
//
// Bottom-layer host/device 1D Hermite expansion `E^{ij}_t` and derivative-shifted
// `E^{(d1,d2)}_{i,j,t}` evaluators shared across AO-Hermite MD, derivative, and
// general two-body CUDA kernels.

#pragma once

#include "core/cuda_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// For `0 <= i <= 4, 0 <= j <= 4, 0 <= t <= 8`, `gen_hermite_e_offset(4, 4, 8) == 188 < 192`.
inline constexpr int kSmallHermiteEAxisStride4 = 192;

// Compact triangular storage size for 1D Hermite expansion `E_raw[i][j][t]`
// covering both `0 <= i <= 6, 0 <= j <= 6, 0 <= t <= i + j` (offsets `0..342`)
// and `i == 7, j == 0, 0 <= t <= 7` (offsets `343..350`, for `l_aux + deriv <= 7`).
inline constexpr int kGenHermiteEAxisSize = 351;

LIBAOINT_GPU_HOST_DEVICE constexpr int gen_hermite_e_offset(int i, int j, int t) noexcept
{
    return (i == 7)
               ? (343 + t)
               : (28 * i + ((7 * i * (i - 1)) >> 1) + j * (i + 1) + ((j * (j - 1)) >> 1) + t);
}

// Builds unit-normalized 1D Hermite coefficients `E_raw[i][j][t]` (`E[0][0][0] = 1.0`,
// since `GpuRysPreparedPair::pref` already carries `c_a * c_b * exp(-mu * |AB|^2) / zeta`)
// along one Cartesian axis for `0 <= i <= l1_ext`, `0 <= j <= l2_ext`, `0 <= t <= i + j`.
LIBAOINT_GPU_HOST_DEVICE inline void build_gen_hermite_e_axis_device(
    int l1_ext,
    int l2_ext,
    double half_inv,
    double PA,
    double PB,
    double* __restrict__ E_ax) noexcept
{
    E_ax[gen_hermite_e_offset(0, 0, 0)] = 1.0;
    for (int i = 0; i < l1_ext; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double v = 0.0;
            if (t > 0) v += half_inv * E_ax[gen_hermite_e_offset(i, 0, t - 1)];
            if (t <= i) v = std::fma(PA, E_ax[gen_hermite_e_offset(i, 0, t)], v);
            if (t + 1 <= i) {
                v = std::fma(
                    static_cast<double>(t + 1), E_ax[gen_hermite_e_offset(i, 0, t + 1)], v);
            }
            E_ax[gen_hermite_e_offset(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= l1_ext; ++i) {
        for (int j = 0; j < l2_ext; ++j) {
            const int ij = i + j;
            for (int t = 0; t <= ij + 1; ++t) {
                double v = 0.0;
                if (t > 0) v += half_inv * E_ax[gen_hermite_e_offset(i, j, t - 1)];
                if (t <= ij) v = std::fma(PB, E_ax[gen_hermite_e_offset(i, j, t)], v);
                if (t + 1 <= ij) {
                    v = std::fma(
                        static_cast<double>(t + 1), E_ax[gen_hermite_e_offset(i, j, t + 1)], v);
                }
                E_ax[gen_hermite_e_offset(i, j + 1, t)] = v;
            }
        }
    }
}

// Evaluates 1D derivative-shifted Hermite coefficient `E^{(d1, d2)}_{i, j, t}`
// (`0 <= d1 + d2 <= 2`, `0 <= t <= i + j + d1 + d2`), optionally multiplied by
// `(-1)^t` when `ket_sign == true`.
LIBAOINT_GPU_HOST_DEVICE inline double eval_gen_hermite_e_deriv_device(
    const double* __restrict__ E_ax,
    int i,
    int j,
    int d1,
    int d2,
    double two_a,
    double two_b,
    int t,
    bool ket_sign) noexcept
{
    const int ij = i + j;
    if (t < 0 || t > ij + d1 + d2) return 0.0;

    double v = 0.0;
    if (d1 == 0 && d2 == 0) {
        v = E_ax[gen_hermite_e_offset(i, j, t)];
    } else if (d1 == 1 && d2 == 0) {
        v = two_a * E_ax[gen_hermite_e_offset(i + 1, j, t)];
        if (i > 0 && t <= ij - 1) {
            v -= static_cast<double>(i) * E_ax[gen_hermite_e_offset(i - 1, j, t)];
        }
    } else if (d1 == 0 && d2 == 1) {
        v = two_b * E_ax[gen_hermite_e_offset(i, j + 1, t)];
        if (j > 0 && t <= ij - 1) {
            v -= static_cast<double>(j) * E_ax[gen_hermite_e_offset(i, j - 1, t)];
        }
    } else if (d1 == 2 && d2 == 0) {
        if (i == 0 && j == 0 && t == 0) {
            const double g_a = two_a * E_ax[gen_hermite_e_offset(1, 0, 0)];
            v = std::fma(g_a, g_a, -(two_a * two_b * E_ax[gen_hermite_e_offset(1, 0, 1)]));
        } else {
            v = (two_a * two_a) * E_ax[gen_hermite_e_offset(i + 2, j, t)];
            if (t <= ij) {
                v -= (two_a * static_cast<double>(2 * i + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
            }
            if (i >= 2 && t <= ij - 2) {
                v += static_cast<double>(i * (i - 1)) * E_ax[gen_hermite_e_offset(i - 2, j, t)];
            }
        }
    } else if (d1 == 0 && d2 == 2) {
        if (i == 0 && j == 0 && t == 0) {
            const double g_b = two_b * E_ax[gen_hermite_e_offset(0, 1, 0)];
            v = std::fma(g_b, g_b, -(two_a * two_b * E_ax[gen_hermite_e_offset(0, 1, 1)]));
        } else {
            v = (two_b * two_b) * E_ax[gen_hermite_e_offset(i, j + 2, t)];
            if (t <= ij) {
                v -= (two_b * static_cast<double>(2 * j + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
            }
            if (j >= 2 && t <= ij - 2) {
                v += static_cast<double>(j * (j - 1)) * E_ax[gen_hermite_e_offset(i, j - 2, t)];
            }
        }
    } else {
        // d1 == 1 && d2 == 1
        v = (two_a * two_b) * E_ax[gen_hermite_e_offset(i + 1, j + 1, t)];
        if (j > 0 && t <= ij) {
            v -= (two_a * static_cast<double>(j)) * E_ax[gen_hermite_e_offset(i + 1, j - 1, t)];
        }
        if (i > 0 && t <= ij) {
            v -= (two_b * static_cast<double>(i)) * E_ax[gen_hermite_e_offset(i - 1, j + 1, t)];
        }
        if (i > 0 && j > 0 && t <= ij - 2) {
            v += static_cast<double>(i * j) * E_ax[gen_hermite_e_offset(i - 1, j - 1, t)];
        }
    }
    return (ket_sign && ((t & 1) != 0)) ? -v : v;
}


}  // namespace libaoint::gpu::detail
