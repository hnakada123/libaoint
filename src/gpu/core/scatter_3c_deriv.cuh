// SPDX-License-Identifier: Apache-2.0
//
// Shared 3-centre `d1` gradient and `d2` Hessian atomic scatterers with
// translational-invariance recovery, used by both 3c DF contractions and
// 3c 1-electron overlap contractions without coupling overlap_3c to DF Rys headers.

#pragma once

#include "core/device_tables.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// `d1` & `d2` 3c DF contracted atomic scatterers (zero-guarded)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_d1_contracted_grad_atomic_device(
    int atom_k0,
    int atom_k1,
    int atom_dr,
    const double (&acc6)[6],
    double* __restrict__ d_grad) noexcept
{
    for (int ax = 0; ax < 3; ++ax) {
        const double g0 = acc6[ax];
        const double g1 = acc6[3 + ax];
        const double gd = -(g0 + g1);
        if (atom_k0 >= 0 && g0 != 0.0) gpu_atomic_add_f64(d_grad + 3 * atom_k0 + ax, g0);
        if (atom_k1 >= 0 && g1 != 0.0) gpu_atomic_add_f64(d_grad + 3 * atom_k1 + ax, g1);
        if (atom_dr >= 0 && gd != 0.0) gpu_atomic_add_f64(d_grad + 3 * atom_dr + ax, gd);
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_hess_same_center_atomic_device(
    int atom,
    std::size_t ncoords,
    const double (&h6)[6],
    double* __restrict__ d_hess) noexcept
{
    if (atom < 0) return;
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            const double val = h6[uv];
            if (val == 0.0) continue;
            const std::size_t i1 = static_cast<std::size_t>(3 * atom + i);
            const std::size_t i2 = static_cast<std::size_t>(3 * atom + j);
            gpu_atomic_add_f64(d_hess + i1 * ncoords + i2, val);
            if (i != j) {
                gpu_atomic_add_f64(d_hess + i2 * ncoords + i1, val);
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_hess_cross_center_atomic_device(
    int atom_a,
    int atom_b,
    std::size_t ncoords,
    const double (&h9)[9],
    double* __restrict__ d_hess) noexcept
{
    if (atom_a < 0 || atom_b < 0) return;
    for (int i = 0; i < 3; ++i) {
        const std::size_t i1 = static_cast<std::size_t>(3 * atom_a + i);
        for (int j = 0; j < 3; ++j) {
            const double val = h9[3 * i + j];
            if (val == 0.0) continue;
            const std::size_t i2 = static_cast<std::size_t>(3 * atom_b + j);
            gpu_atomic_add_f64(d_hess + i1 * ncoords + i2, val);
            gpu_atomic_add_f64(d_hess + i2 * ncoords + i1, val);
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_d2_contracted_hess_atomic_device(
    int atom_k0,
    int atom_k1,
    int atom_dr,
    std::size_t ncoords,
    const double (&acc21)[21],
    double* __restrict__ d_hess) noexcept
{
    double hxx[6];
    double hyy[6];
    double hxy[9];
    for (int k = 0; k < 6; ++k) {
        hxx[k] = acc21[k];
        hyy[k] = acc21[6 + k];
    }
    for (int k = 0; k < 9; ++k) {
        hxy[k] = acc21[12 + k];
    }

    auto sym3 = [](const double (&h6)[6], int i, int j) noexcept -> double {
        const int lo = (i < j) ? i : j;
        const int hi = (i < j) ? j : i;
        return h6[gpu_tri_index(3, lo, hi)];
    };

    double hxz[9];
    double hyz[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxz[3 * i + j] = -(sym3(hxx, i, j) + hxy[3 * i + j]);
            hyz[3 * i + j] = -(hxy[3 * j + i] + sym3(hyy, i, j));
        }
    }
    double hzz[6];
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            hzz[uv] = -(hxz[3 * i + j] + hyz[3 * i + j]);
        }
    }

    scatter_df3c_hess_same_center_atomic_device(atom_k0, ncoords, hxx, d_hess);
    scatter_df3c_hess_same_center_atomic_device(atom_k1, ncoords, hyy, d_hess);
    scatter_df3c_hess_same_center_atomic_device(atom_dr, ncoords, hzz, d_hess);

    scatter_df3c_hess_cross_center_atomic_device(atom_k0, atom_k1, ncoords, hxy, d_hess);
    scatter_df3c_hess_cross_center_atomic_device(atom_k0, atom_dr, ncoords, hxz, d_hess);
    scatter_df3c_hess_cross_center_atomic_device(atom_k1, atom_dr, ncoords, hyz, d_hess);
}

}  // namespace libaoint::gpu::detail
