// SPDX-License-Identifier: Apache-2.0

#include "contraction_kernels.hpp"

#include "simd512.hpp"

#include <cmath>

namespace libaoint::engine {

double dot_contiguous_simd(
    const double* __restrict__ w,
    const double* __restrict__ x,
    std::size_t n) noexcept
{
    Vec8d acc8(0.0);
    std::size_t idx = 0;
    for (; idx + 8 <= n; idx += 8) {
        acc8 = vec8_fmadd(Vec8d::loadu(w + idx), Vec8d::loadu(x + idx), acc8);
    }
    double sum = hsum(acc8);
    for (; idx < n; ++idx) sum += w[idx] * x[idx];
    return sum;
}

double build_quartet_energy_weights(
    std::size_t nbf,
    std::size_t ni, std::size_t nj, std::size_t nk, std::size_t nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double mult,
    const double* __restrict__ D,
    bool d_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ W_out) noexcept
{
    const double c_j = 0.5 * mult * j_scale;
    const double c_k_sym = -0.25 * mult * k_scale;
    const double c_k_gen = -0.125 * mult * k_scale;
    const bool has_j = (c_j != 0.0);
    const bool has_k = (k_scale != 0.0);

    double l1_sum = 0.0;
    std::size_t m = 0;
    for (std::size_t a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + a;
        const double* __restrict__ d_mu = D + mu * nbf;
        for (std::size_t b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + b;
            const double* __restrict__ d_nu = D + nu * nbf;
            const double d_ij_sym =
                d_is_sym ? d_mu[nu] : (0.5 * (d_mu[nu] + d_nu[mu]));
            const double cj_dij = c_j * d_ij_sym;

            for (std::size_t c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + c;
                const double* __restrict__ d_kap = D + kap * nbf;
                const double d_mu_kap = d_mu[kap];
                const double d_nu_kap = d_nu[kap];
                const double d_kap_mu = d_is_sym ? d_mu_kap : d_kap[mu];
                const double d_kap_nu = d_is_sym ? d_nu_kap : d_kap[nu];

                for (std::size_t d = 0; d < nl; ++d, ++m) {
                    const std::size_t lam = off_l + d;
                    double w = 0.0;
                    if (has_j) {
                        const double d_kl_sym =
                            d_is_sym ? d_kap[lam] : (0.5 * (d_kap[lam] + D[lam * nbf + kap]));
                        w += cj_dij * d_kl_sym;
                    }
                    if (has_k) {
                        if (d_is_sym) {
                            w += c_k_sym * (d_mu_kap * d_nu[lam] + d_mu[lam] * d_nu_kap);
                        } else {
                            const double* __restrict__ d_lam = D + lam * nbf;
                            w += c_k_gen * (d_mu_kap * d_nu[lam] + d_kap_mu * d_lam[nu] +
                                            d_mu[lam] * d_nu_kap + d_lam[mu] * d_kap_nu);
                        }
                    }
                    W_out[m] = w;
                    l1_sum += std::abs(w);
                }
            }
        }
    }
    return l1_sum;
}

void scatter_fock_quartet(
    std::size_t nbf,
    std::size_t ni, std::size_t nj, std::size_t nk, std::size_t nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double deg,
    const double* __restrict__ eri_buf,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J,
    double* __restrict__ K) noexcept
{
    const bool want_J = (J != nullptr);
    const bool want_K = (K != nullptr);

    std::size_t m = 0;
    for (std::size_t a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + a;
        for (std::size_t b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + b;
            const double d_ij_sum =
                d_is_sym ? (2.0 * D[mu * nbf + nu]) : (D[mu * nbf + nu] + D[nu * nbf + mu]);
            double j_ij_acc = 0.0;

            for (std::size_t c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + c;
                for (std::size_t d = 0; d < nl; ++d, ++m) {
                    const double g = deg * eri_buf[m];
                    if (g == 0.0) continue;
                    const std::size_t lam = off_l + d;

                    if (want_J) {
                        const double d_kl_sum =
                            d_is_sym ? (2.0 * D[kap * nbf + lam])
                                     : (D[kap * nbf + lam] + D[lam * nbf + kap]);
                        j_ij_acc += g * d_kl_sum;
                        J[kap * nbf + lam] += g * d_ij_sum;
                    }
                    if (want_K) {
                        K[mu * nbf + kap] += g * D[nu * nbf + lam];
                        K[nu * nbf + kap] += g * D[mu * nbf + lam];
                        K[mu * nbf + lam] += g * D[nu * nbf + kap];
                        K[nu * nbf + lam] += g * D[mu * nbf + kap];
                        if (!d_is_sym) {
                            K[kap * nbf + mu] += g * D[lam * nbf + nu];
                            K[lam * nbf + mu] += g * D[kap * nbf + nu];
                            K[kap * nbf + nu] += g * D[lam * nbf + mu];
                            K[lam * nbf + nu] += g * D[kap * nbf + mu];
                        }
                    }
                }
            }
            if (want_J) {
                J[mu * nbf + nu] += j_ij_acc;
            }
        }
    }
}

void symmetrize_folded_fock_matrix(std::size_t nbf, double* __restrict__ M) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        M[p * nbf + p] *= 2.0;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            const double s = M[p * nbf + q] + M[q * nbf + p];
            M[p * nbf + q] = s;
            M[q * nbf + p] = s;
        }
    }
}

void recover_skipped_atom_grad(
    int group_count,
    int skipped_group,
    double (&g_grad)[4][3]) noexcept
{
    if (skipped_group < 0 || skipped_group >= group_count) return;
    for (int ax = 0; ax < 3; ++ax) {
        double s = 0.0;
        for (int g = 0; g < group_count; ++g) {
            if (g != skipped_group) s += g_grad[g][ax];
        }
        g_grad[skipped_group][ax] = -s;
    }
}

void recover_skipped_atom_hess(
    int group_count,
    int skipped_group,
    double (&h_grp)[12][12]) noexcept
{
    if (skipped_group < 0 || skipped_group >= group_count) return;
    const int ncoord = 3 * group_count;
    for (int p = 0; p < ncoord; ++p) {
        if ((p / 3) == skipped_group) continue;
        for (int ax2 = 0; ax2 < 3; ++ax2) {
            double s = 0.0;
            for (int g2 = 0; g2 < group_count; ++g2) {
                if (g2 != skipped_group) s += h_grp[p][3 * g2 + ax2];
            }
            const int s2 = 3 * skipped_group + ax2;
            h_grp[p][s2] = -s;
            h_grp[s2][p] = -s;
        }
    }
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const int s1 = 3 * skipped_group + ax1;
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const int s2 = 3 * skipped_group + ax2;
            double sum1 = 0.0;
            double sum2 = 0.0;
            for (int g1 = 0; g1 < group_count; ++g1) {
                if (g1 != skipped_group) {
                    sum1 += h_grp[3 * g1 + ax1][s2];
                    sum2 += h_grp[3 * g1 + ax2][s1];
                }
            }
            const double val = -0.5 * (sum1 + sum2);
            h_grp[s1][s2] = val;
            h_grp[s2][s1] = val;
        }
    }
}

}  // namespace libaoint::engine
