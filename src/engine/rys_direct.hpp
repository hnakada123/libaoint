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
    return lmax <= kGeneralMaxL && (lsum / 2 + 1) <= rys::N_RYS_MAX && (lmax >= 3 || lsum >= 6);
}

// Returns true when `kernel` consists purely of 1-root-per-term separable
// Gaussian / Dirac-delta terms (`cgtg`, `delta`).
bool is_1root_per_term_rys_kernel(const TwoBodyKernel* kernel) noexcept;

// Returns exact total Rys roots required by `config` (0 if identically zero,
// or -1 if `config.kernel` is not Rys-representable or exceeds `2 * N_RYS_MAX`).
int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair = false) noexcept;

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

// SIMD-batched 3-centre DF `d0` evaluator for `n_aux` (`2..4`) single-primitive
// auxiliary shells sharing the same angular momentum `lP`, `mode_P`, and center,
// evaluated jointly against orbital pair `(s_obs1, s_obs2)`.
bool compute_df_3center_aux_batch_d0(
    const QuartetConfig& config,
    const md_eri::Shell* const* aux_shells,
    int n_aux,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* const* out_ptrs);

}  // namespace libaoint::engine
