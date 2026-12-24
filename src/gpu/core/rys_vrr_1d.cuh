// SPDX-License-Identifier: Apache-2.0
//
// Bottom-layer in-place HRR-free 1D Obara-Saika Rys VRR builders shared across
// 2c/3c DF and 4c Rys CUDA kernels without pulling in Fock scatter or PH-CYL
// block-Rys helpers.

#pragma once

#include "core/device_tables.cuh"

#include <cmath>
#include <cstddef>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// In-place 4-center HRR-free Obara-Saika 1D Rys VRR
// Builds `buf` of shape `[ld + 1][lc + 1][lb + 1][la + 1]`
// (`la..ld <= MaxAxisL`) with zero temporary stack buffers.
// ---------------------------------------------------------------------------
template <int MaxAxisL = kGpuGeneralMaxL>
LIBAOINT_GPU_HOST_DEVICE inline void build_rys_vrr_1d_device(
    int la, int lb, int lc, int ld,
    double seed,
    double cC, double cD,
    double cA, double cB,
    double b10, double b00, double bp01,
    double* __restrict__ buf) noexcept
{
    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;

    const int max_ab = (la > lb) ? la : lb;
    const int max_cd = (lc > ld) ? lc : ld;

    double mb10[MaxAxisL + 1];
    double mb00[MaxAxisL + 1];
    double mbp01[MaxAxisL + 1];
    mb10[0] = 0.0;
    mb00[0] = 0.0;
    for (int n = 1; n <= max_cd; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = 0.0;
    for (int m = 1; m <= max_ab; ++m) {
        mbp01[m] = mbp01[m - 1] + bp01;
    }

    for (int l = 0; l <= ld; ++l) {
        const double fl_b10 = mb10[l];
        const double fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            double* blk = buf + l * s_l + k * s_k;
            const double fk_b00 = mb00[k];

            double v0 = 0.0;
            if (k == 0) {
                if (l == 0) {
                    v0 = seed;
                } else if (l == 1) {
                    v0 = cD * (blk - s_l)[0];
                } else {
                    v0 = std::fma(cD, (blk - s_l)[0], mb10[l - 1] * (blk - 2 * s_l)[0]);
                }
            } else {
                v0 = cC * (blk - s_k)[0];
                if (k >= 2) v0 = std::fma(mb10[k - 1], (blk - 2 * s_k)[0], v0);
                if (l >= 1) v0 = std::fma(fl_b10, (blk - s_l - s_k)[0], v0);
            }
            blk[0] = v0;

            if (la >= 1) {
                double v_im2 = v0;
                double v_im1 = cA * v0;
                if (l > 0) v_im1 = std::fma(fl_b00, (blk - s_l)[0], v_im1);
                if (k > 0) v_im1 = std::fma(fk_b00, (blk - s_k)[0], v_im1);
                blk[1] = v_im1;
                for (int i = 2; i <= la; ++i) {
                    double v = std::fma(cA, v_im1, mbp01[i - 1] * v_im2);
                    if (k > 0) v = std::fma(fk_b00, (blk - s_k)[i - 1], v);
                    if (l > 0) v = std::fma(fl_b00, (blk - s_l)[i - 1], v);
                    blk[i] = v;
                    v_im2 = v_im1;
                    v_im1 = v;
                }
            }

            for (int j = 1; j <= lb; ++j) {
                double* row = blk + j * s_j;
                const double* row_jm1 = row - s_j;
                const double fj_bp01 = mbp01[j];

                double vj0 = cB * row_jm1[0];
                if (j >= 2) vj0 = std::fma(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                if (k > 0) vj0 = std::fma(fk_b00, (row_jm1 - s_k)[0], vj0);
                if (l > 0) vj0 = std::fma(fl_b00, (row_jm1 - s_l)[0], vj0);
                row[0] = vj0;

                if (la >= 1) {
                    double v_im2 = vj0;
                    double v_im1 = std::fma(cA, vj0, fj_bp01 * row_jm1[0]);
                    if (k > 0) v_im1 = std::fma(fk_b00, (row - s_k)[0], v_im1);
                    if (l > 0) v_im1 = std::fma(fl_b00, (row - s_l)[0], v_im1);
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        double v = std::fma(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = std::fma(mbp01[i - 1], v_im2, v);
                        if (k > 0) v = std::fma(fk_b00, (row - s_k)[i - 1], v);
                        if (l > 0) v = std::fma(fl_b00, (row - s_l)[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            }
        }
    }
}

// Extended 1D Rys VRR builder supporting Pople-Hehre merged cylindrical angular
// momenta `0 <= la, lb, lc, ld <= 16` (`la + lb <= 16`, `lc + ld <= 16`).
LIBAOINT_GPU_HOST_DEVICE inline void build_rys_vrr_1d_ph_device(
    int la, int lb, int lc, int ld,
    double seed,
    double cC, double cD,
    double cA, double cB,
    double b10, double b00, double bp01,
    double* __restrict__ buf) noexcept
{
    build_rys_vrr_1d_device<16>(
        la, lb, lc, ld, seed, cC, cD, cA, cB, b10, b00, bp01, buf);
}

}  // namespace libaoint::gpu::detail
