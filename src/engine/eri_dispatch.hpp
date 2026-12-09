// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified ERI dispatch heuristics, cost-envelope models (PH+MD vs Global Direct
// Rys vs PH-CYL Direct Rys + SO(3)), 1-pass Direct Rys derivative thresholds,
// and translational-invariance dropped-center selection.

#include "engine_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::engine {

// Shared thresholds between dropped-center selection and derivative dispatch.
inline constexpr std::size_t kDirectRysDeriv1HighLNonCoplanarK4Limit = 8u;
inline constexpr std::size_t kDirectRysDeriv1AllK4Limit = 64u;
inline constexpr std::size_t kDirectRysDeriv1SeparableK4Limit = 256u;
inline constexpr std::size_t kDirectRysDeriv1NonPhmdK4Limit = 1024u;
inline constexpr std::size_t kDirectRysDeriv2MixedK4Limit = 16u;
inline constexpr std::size_t kDirectRysDeriv2HighLMixedK4Limit = 48u;
inline constexpr std::size_t kDirectRysDeriv2SeparableK4Limit = 128u;
inline constexpr std::size_t kDirectRysDeriv2AllNonPhmdK4Limit = 128u;

inline constexpr int kPhmdPairMaxLTotal = 8;

inline constexpr int phmd_f_ltotal_limit(int /*basis_lmax*/) noexcept
{
    return 7;
}

// (K_bra, K_ket) linear cost-envelope choice for Direct Rys
// (Global Direct vs Pople-Hehre Cylindrical Direct + SO(3) Wigner-D, noswap vs swap).
struct RysDirectCostChoice {
    bool use_ph_cyl = false;
    bool swap_braket = false;
    double best_cost_ns = 0.0;
};

RysDirectCostChoice evaluate_rys_direct_cost_envelope(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    int k_bra, int k_ket,
    const std::array<ShellAxisMode, 4>& modes,
    int n_op_passes = 1) noexcept;

bool use_f_phmd_kernels_for_quartet(
    int basis_lmax, int la, int lb, int lc, int ld) noexcept;

bool use_phmd_quartet(
    const QuartetConfig& config, const std::array<int, 4>& l) noexcept;

// Returns true when a batched raised+lowered PH+MD pair kernel exists for
// shifting position `pos` up to `l_raised` (independent of whether a single
// undifferentiated PH+MD kernel is generated for `l_raised`).
bool use_phmd_deriv_pair(const std::array<int, 4>& l_raised, int pos) noexcept;

bool prefer_phmd_quartet_k(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d);

// Choose which active centre (0..3) to omit and recover by translational
// invariance during 1st/2nd ERI derivative evaluation, or -1 if fewer than
// two active centres are requested (or deriv_order < 1).
int choose_derivative_dropped_center(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    unsigned center_mask) noexcept;

// Choose which atom group `g` in `[0, group_count)` (whose member slots are
// encoded in `center_mask_of_group[g]`) to omit via translational invariance.
int choose_derivative_dropped_atom_group(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    int group_count,
    const std::array<std::uint8_t, 4>& center_mask_of_group) noexcept;

}  // namespace libaoint::engine
