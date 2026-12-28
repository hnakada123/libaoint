// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal bridge between public `libaoint::Shell` / derivative layout
// conventions and internal `libaoint::engine` types and evaluators.
// Kept independent of `libaoint/engine.h` so `BasisContext` and screening caches
// do not pull in the full `Engine` class hierarchy.

#include "libaoint/shell.h"

#include "engine/engine_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace libaoint::engine {
enum class OneBodyOperator;
struct OneBodyParams;
}  // namespace libaoint::engine

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint::detail {

// Whether `s` is the constant function 1: `Shell::unit()`, at any centre.
bool is_unit_shell(const Shell& s) noexcept;

// Validate a public `Shell` (single contraction, finite coordinates/primitives,
// non-negative `l`, and optionally non-empty / strictly positive exponents).
void validate_public_shell(
    const Shell& s,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller);

// Convert an already-validated single-contraction `Shell` into `md_eri::Shell`.
void convert_shell_unchecked(
    const Shell& s,
    engine::ShellId id,
    engine::md_eri::Shell& out);

// Validate and convert a public `Shell` in one step.
void validate_and_convert_shell(
    const Shell& s,
    engine::ShellId id,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller,
    engine::md_eri::Shell& out);

// Initialize a constant unit s-shell (single primitive: exponent 0, coeff 1)
// positioned at `center`.
void make_unit_shell(
    const std::array<double, 3>& center,
    engine::md_eri::Shell& out);

// Attach 1st-derivative shifted shells (`l+1`, `l-1`) to `base`.
void attach_shifted_shells_d1(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1);

// Attach 2nd-derivative shifted shells (`l+2`, shared `l`, `l-2`) to `base`
// (requires `attach_shifted_shells_d1` to have been run on `base`).
void attach_shifted_shells_d2(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1,
    engine::md_eri::Shell& up2,
    engine::md_eri::Shell& mid2,
    engine::md_eri::Shell& dn2);

// Shared libint2-compatible heuristic quartet pair-estimate test in log domain.
inline constexpr bool pass_pair_ln_screening(
    double bra_est, double ket_est, double ln_cutoff) noexcept
{
    return bra_est >= ln_cutoff && ket_est >= ln_cutoff && (bra_est + ket_est > ln_cutoff);
}

// Map upper-triangle Hessian coordinate pair `(P, Q)` (`0 <= P <= Q < 6 + 3*ncharges`)
// of a 1-body point-charge operator (`nuclear` family / `opVop`) to its compact
// engine derivative index, or `kVanishingDeriv2Index` for identically-vanishing
// cross-charge blocks.
inline constexpr std::size_t kVanishingDeriv2Index =
    std::numeric_limits<std::size_t>::max();

std::size_t nuclear_deriv2_compact_index(std::size_t P, std::size_t Q) noexcept;

// Visit every upper-triangle output shell-set slot `(out_slot, compact_slot)`
// of a 2nd-derivative 1-body point-charge operator (`compact_slot` is
// `kVanishingDeriv2Index` when the cross-charge block vanishes identically).
template <class Fn>
inline void for_each_nuclear_deriv2_slot(
    std::size_t ncharges, std::size_t ncomp, Fn&& fn)
{
    const std::size_t ncoord = 6 + 3 * ncharges;
    std::size_t t = 0;
    for (std::size_t P = 0; P < ncoord; ++P) {
        for (std::size_t Q = P; Q < ncoord; ++Q, ++t) {
            const std::size_t d_eng = nuclear_deriv2_compact_index(P, Q);
            for (std::size_t m = 0; m < ncomp; ++m) {
                const std::size_t out_slot = t * ncomp + m;
                const std::size_t compact_slot =
                    (d_eng == kVanishingDeriv2Index) ? kVanishingDeriv2Index
                                                     : (d_eng * ncomp + m);
                fn(out_slot, compact_slot);
            }
        }
    }
}

// 1-body shell-pair compact set count and evaluation (translating internal
// `engine::am_limit_exceeded` into public `Engine::lmax_exceeded`).
std::size_t one_body_compact_set_count(
    engine::OneBodyOperator oper,
    int deriv_order,
    const engine::OneBodyParams& params);

void evaluate_one_body_pair(
    engine::OneBodyOperator oper,
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const engine::OneBodyParams& params,
    double* out);

// Arbitrary-grid 1-body electrostatic potential evaluation bridge.
std::size_t grid_potential_set_count(int deriv_order);

void evaluate_grid_potential_pair(
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double full_scale,
    double erf_scale,
    double omega,
    const std::array<engine::ShellAxisMode, 2>& axis_modes,
    double prescale,
    double* out);

// 3-center 1-electron overlap evaluation bridge.
int overlap_3c_max_am(int deriv_order) noexcept;
std::size_t overlap_3c_set_count(int deriv_order);

void evaluate_overlap_3c_triplet(
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const engine::md_eri::Shell& sh3,
    const std::array<engine::ShellAxisMode, 3>& axis_modes,
    double prescale,
    double* out);

// Evaluate a 2-centre DF (`BraKet::xs_xs`) shell pair `(shP, shQ)` at
// `deriv_order` (0, 1, or 2) directly into contiguous libint2-layout blocks.
void evaluate_df_2center_full(
    const engine::QuartetConfig& cfg,
    int deriv_order,
    bool zero_operator,
    const engine::md_eri::Shell& shP,
    const engine::md_eri::Shell& shQ,
    std::size_t nsets,
    std::size_t out_size,
    double* out);

// Dispatch a full 2-body evaluation (deriv_order 0, 1, or 2) into contiguous
// libint2-layout blocks starting at `out`.
void evaluate_two_body_full(
    const engine::QuartetConfig& cfg,
    int deriv_order,
    bool zero_operator,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    const std::array<int, 4>& center_of_pos,
    unsigned center_mask,
    int ncenter,
    std::size_t nsets,
    std::size_t out_size,
    double* out);

// Dispatch a contiguous auxiliary-shell slice `[0, count)` against fixed orbital
// shells `(s_obs1, s_obs2)` for 3-centre 2-body (`BraKet::xs_xx` / `xx_xs`),
// automatically grouping eligible `deriv_order == 0` single-primitive runs into
// 4-lane SIMD Direct Rys batches (`df_3center.hpp`) and zero-filling screened slots.
std::size_t evaluate_two_body_3c_batch(
    const engine::QuartetConfig& base_cfg,
    int deriv_order,
    bool zero_operator,
    const engine::md_eri::Shell* aux_shells_begin,
    const engine::ShellAxisMode* aux_modes_begin,
    const std::size_t* aux_shell_sizes_begin,
    int count,
    const std::uint8_t* pass_flags,
    const std::size_t* out_offs,
    const engine::md_eri::Shell& s_obs1,
    engine::ShellAxisMode mode_obs1,
    const engine::md_eri::Shell& s_obs2,
    engine::ShellAxisMode mode_obs2,
    std::size_t obs_pair_sz,
    std::size_t nsets,
    bool p_on_bra,
    engine::md_eri::Shell& unit_shell_scratch,
    double* out,
    std::uint8_t* nonzero_flags);

// Translational-invariance dropped-center / atom-group cost-model queries and
// masked 1st / 2nd 2-body derivative evaluation bridges.
int choose_dropped_center_2body(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    int deriv_order,
    unsigned center_mask) noexcept;

int choose_dropped_atom_group_2body(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    int deriv_order,
    int group_count,
    const std::array<std::uint8_t, 4>& center_mask_of_group) noexcept;

void evaluate_two_body_deriv1_masked(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    unsigned eval_center_mask,
    const std::array<double*, 12>& slot_ptrs);

void evaluate_two_body_deriv2_masked(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    unsigned eval_center_mask,
    const std::array<double*, 144>& slot_ptrs);

}  // namespace libaoint::detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
