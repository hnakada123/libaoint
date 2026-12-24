// SPDX-License-Identifier: Apache-2.0
//
// Operator-independent 8-fold `J` / `K` atomic scatter of a 4-centre AO
// integral, shared by the `eri4c` and `general_2body` Fock and CPHF kernels.

#pragma once

#include "core/cuda_common.cuh"

#include <cmath>
#include <cstddef>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// 8-fold Fock scatter for one quartet element `(a, b, c, d)` with weight `g`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_fock_element_atomic_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    double g,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J,
    double* __restrict__ K,
    double* __restrict__ j_ij_accum_opt = nullptr) noexcept
{
    if (g == 0.0) return;

    if (J != nullptr) {
        const double d_ij_sum =
            d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                     : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
        const double d_kl_sum =
            d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                     : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
        if (j_ij_accum_opt != nullptr) {
            *j_ij_accum_opt = std::fma(g, d_kl_sum, *j_ij_accum_opt);
        } else {
            gpu_atomic_add_f64(J + mu * nbf + nu, g * d_kl_sum);
        }
        gpu_atomic_add_f64(J + kap * nbf + lam, g * d_ij_sum);
    }

    if (K != nullptr) {
        gpu_atomic_add_f64(K + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
        gpu_atomic_add_f64(K + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
        gpu_atomic_add_f64(K + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
        gpu_atomic_add_f64(K + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
        if (!d_is_sym) {
            gpu_atomic_add_f64(K + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
            gpu_atomic_add_f64(K + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
            gpu_atomic_add_f64(K + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
            gpu_atomic_add_f64(K + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
        }
    }
}

}  // namespace libaoint::gpu::detail
