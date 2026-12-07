// SPDX-License-Identifier: Apache-2.0

#pragma once

// Direct Rys quadrature backend: Global Direct, Pople-Hehre Cylindrical Direct,
// and 1-pass SIMD 1st/2nd derivative evaluators.

#include "engine_types.hpp"
#include "pair_cache.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace libaoint::engine {

inline bool use_ph_direct_rys(int la, int lb, int lc, int ld) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum && (lmax >= 3 || lsum >= 6);
}

inline bool use_full_direct_rys(int la, int lb, int lc, int ld) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum &&
           (lmax >= 3 || lsum >= 6) &&
           lsum >= 3;
}

inline bool rys_uses_direct_backend(
    int la, int lb, int lc, int ld, bool rys_hrr_only) noexcept
{
    return !rys_hrr_only && use_full_direct_rys(la, lb, lc, ld);
}

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc);

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ global_acc);

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out);

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out);

}  // namespace libaoint::engine
