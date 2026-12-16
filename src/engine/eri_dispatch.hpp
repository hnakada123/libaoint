// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified ERI dispatch heuristics, cost-envelope models (PH+MD vs Global Direct
// Rys vs PH-CYL Direct Rys + SO(3)), 1-pass Direct Rys derivative thresholds,
// unified derivative dispatch planning, and translational-invariance
// dropped-center selection.

#include "engine_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::engine {

// Shared thresholds between dropped-center selection and derivative dispatch.
inline constexpr std::size_t kDirectRysDeriv1HighLNonCoplanarK4Limit = 8u;
inline constexpr std::size_t kDirectRysDeriv1AllK4Limit = 64u;
inline constexpr std::size_t kDirectRysDeriv13cK4Limit = 3u;
inline constexpr std::size_t kDirectRysDeriv1SeparableK4Limit = 256u;
inline constexpr std::size_t kDirectRysDeriv1NonPhmdK4Limit = 1024u;
inline constexpr std::size_t kDirectRysDeriv2MixedK4Limit = 16u;
inline constexpr std::size_t kDirectRysDeriv2HighLMixedK4Limit = 48u;
inline constexpr std::size_t kDirectRysDeriv23cK4Limit = 3u;
inline constexpr std::size_t kDirectRysDeriv2SeparableK4Limit = 128u;
inline constexpr std::size_t kDirectRysDeriv2AllNonPhmdK4Limit = 128u;

inline constexpr int kPhmdPairMaxLTotal = 8;
inline constexpr int kPhmdFLTotalLimit = 7;

// Bitmask of non-unit shells in `shells[0..3]`.
unsigned real_shell_mask(const std::array<const md_eri::Shell*, 4>& shells) noexcept;

// Overflow-safe unscreened primitive-quartet product `prod_i shells[i]->primitives.size()`.
std::size_t quartet_primitive_k4(const std::array<const md_eri::Shell*, 4>& shells) noexcept;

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

bool use_phmd_quartet(const std::array<int, 4>& l) noexcept;

// Returns true when a batched raised+lowered PH+MD pair kernel exists for
// shifting position `pos` up to `l_raised` (independent of whether a single
// undifferentiated PH+MD kernel is generated for `l_raised`).
bool use_phmd_deriv_pair(const std::array<int, 4>& l_raised, int pos) noexcept;

bool prefer_phmd_quartet_k(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d);

// Unified fast-backend dispatch plan for 1st and 2nd ERI nuclear derivatives.
struct DerivDispatchPlan {
    unsigned real_mask = 0;                 // non-unit centers in shells[0..3]
    unsigned unit_zero_mask = 0;            // requested unit centers to zero-fill
    unsigned active_mask = 0;               // requested non-unit centers (eval_mask & real_mask)
    unsigned non_phmd_mask = 0;             // d1 centers lacking generated PH+MD coverage
    bool is_df_2center = false;             // (a,1|c,1) 2-center DF layout
    bool try_hermite_ss_side = false;       // (ab|ss) or (ss|cd) 1-pass Hermite candidate
    std::size_t rys_before_ss_k4_limit = 0; // >0: try 1-pass Direct Rys before Hermite (s,s)
    std::size_t rys_full_k4_limit = 0;      // >0: try 1-pass Direct Rys on active_mask
    unsigned rys_partial_mask = 0;          // d1 partial non-PH+MD mask
    std::size_t rys_partial_k4_limit = 0;   // >0: try 1-pass Direct Rys on rys_partial_mask
    bool use_general_md_d1 = false;         // 1-pass general MD d1 fallback for custom kernel
};

DerivDispatchPlan plan_eri_deriv_dispatch(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    unsigned eval_mask) noexcept;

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
