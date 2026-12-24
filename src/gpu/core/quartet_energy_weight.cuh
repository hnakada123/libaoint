// SPDX-License-Identifier: Apache-2.0
//
// Operator-independent RHF / UHF quartet energy weights `W[a, b, c, d]`
// (`J` and `K` density products) for 4-centre nuclear energy derivative
// contractions, shared by the `eri4c` and `general_2body` kernels.

#pragma once

#include "core/cuda_common.cuh"

#include <cmath>
#include <cstddef>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Single-element quartet energy weight `W[a, b, c, d]` evaluator
// Exact match with `libaoint::engine::build_quartet_energy_weights`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double compute_quartet_energy_weight_elem_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    const double* __restrict__ D,
    bool d_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k) noexcept
{
    double w = 0.0;
    if (has_j) {
        const double d_ij_sym =
            d_is_sym ? gpu_ldg(D + mu * nbf + nu)
                     : (0.5 * (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu)));
        const double d_kl_sym =
            d_is_sym ? gpu_ldg(D + kap * nbf + lam)
                     : (0.5 * (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap)));
        w += c_j * d_ij_sym * d_kl_sym;
    }
    if (has_k) {
        const double d_mu_kap = gpu_ldg(D + mu * nbf + kap);
        const double d_nu_lam = gpu_ldg(D + nu * nbf + lam);
        const double d_mu_lam = gpu_ldg(D + mu * nbf + lam);
        const double d_nu_kap = gpu_ldg(D + nu * nbf + kap);
        if (d_is_sym) {
            w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
        } else {
            const double d_kap_mu = gpu_ldg(D + kap * nbf + mu);
            const double d_lam_nu = gpu_ldg(D + lam * nbf + nu);
            const double d_lam_mu = gpu_ldg(D + lam * nbf + mu);
            const double d_kap_nu = gpu_ldg(D + kap * nbf + nu);
            w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                            d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
        }
    }
    return w;
}

LIBAOINT_GPU_HOST_DEVICE inline double compute_uhf_quartet_energy_weight_elem_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k) noexcept
{
    if (D_beta == nullptr) {
        return compute_quartet_energy_weight_elem_device(
            nbf, mu, nu, kap, lam, D_alpha, da_is_sym,
            c_j, c_k_sym, c_k_gen, has_j, has_k);
    }
    double w = 0.0;
    if (has_j) {
        const double da_ij =
            da_is_sym ? gpu_ldg(D_alpha + mu * nbf + nu)
                      : (0.5 * (gpu_ldg(D_alpha + mu * nbf + nu) +
                                gpu_ldg(D_alpha + nu * nbf + mu)));
        const double db_ij =
            db_is_sym ? gpu_ldg(D_beta + mu * nbf + nu)
                      : (0.5 * (gpu_ldg(D_beta + mu * nbf + nu) +
                                gpu_ldg(D_beta + nu * nbf + mu)));
        const double da_kl =
            da_is_sym ? gpu_ldg(D_alpha + kap * nbf + lam)
                      : (0.5 * (gpu_ldg(D_alpha + kap * nbf + lam) +
                                gpu_ldg(D_alpha + lam * nbf + kap)));
        const double db_kl =
            db_is_sym ? gpu_ldg(D_beta + kap * nbf + lam)
                      : (0.5 * (gpu_ldg(D_beta + kap * nbf + lam) +
                                gpu_ldg(D_beta + lam * nbf + kap)));
        w += c_j * (da_ij + db_ij) * (da_kl + db_kl);
    }
    if (has_k) {
        {
            const double d_mu_kap = gpu_ldg(D_alpha + mu * nbf + kap);
            const double d_nu_lam = gpu_ldg(D_alpha + nu * nbf + lam);
            const double d_mu_lam = gpu_ldg(D_alpha + mu * nbf + lam);
            const double d_nu_kap = gpu_ldg(D_alpha + nu * nbf + kap);
            if (da_is_sym) {
                w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
            } else {
                const double d_kap_mu = gpu_ldg(D_alpha + kap * nbf + mu);
                const double d_lam_nu = gpu_ldg(D_alpha + lam * nbf + nu);
                const double d_lam_mu = gpu_ldg(D_alpha + lam * nbf + mu);
                const double d_kap_nu = gpu_ldg(D_alpha + kap * nbf + nu);
                w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                                d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
            }
        }
        {
            const double d_mu_kap = gpu_ldg(D_beta + mu * nbf + kap);
            const double d_nu_lam = gpu_ldg(D_beta + nu * nbf + lam);
            const double d_mu_lam = gpu_ldg(D_beta + mu * nbf + lam);
            const double d_nu_kap = gpu_ldg(D_beta + nu * nbf + kap);
            if (db_is_sym) {
                w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
            } else {
                const double d_kap_mu = gpu_ldg(D_beta + kap * nbf + mu);
                const double d_lam_nu = gpu_ldg(D_beta + lam * nbf + nu);
                const double d_lam_mu = gpu_ldg(D_beta + lam * nbf + mu);
                const double d_kap_nu = gpu_ldg(D_beta + kap * nbf + nu);
                w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                                d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
            }
        }
    }
    return w;
}

LIBAOINT_GPU_HOST_DEVICE inline double build_quartet_energy_weights_serial_device(
    std::size_t nbf,
    int ni, int nj, int nk, int nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double mult,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ w_out) noexcept
{
    const double c_j = 0.5 * mult * j_scale;
    const double c_k_sym = -0.25 * mult * k_scale;
    const double c_k_gen = -0.125 * mult * k_scale;
    const bool has_j = (c_j != 0.0);
    const bool has_k = (k_scale != 0.0);

    double l1_sum = 0.0;
    int m = 0;
    for (int a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + static_cast<std::size_t>(a);
        for (int b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + static_cast<std::size_t>(b);
            for (int c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                for (int d = 0; d < nl; ++d, ++m) {
                    const std::size_t lam = off_l + static_cast<std::size_t>(d);
                    const double w = compute_uhf_quartet_energy_weight_elem_device(
                        nbf, mu, nu, kap, lam,
                        D_alpha, da_is_sym, D_beta, db_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k);
                    w_out[m] = w;
                    l1_sum += std::abs(w);
                }
            }
        }
    }
    return l1_sum;
}

}  // namespace libaoint::gpu::detail
