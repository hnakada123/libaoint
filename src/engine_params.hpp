// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified internal helpers for operator classification, angular-momentum
// limits, parameter slot validation, public-to-internal shell conversion,
// derivative-shifted shell attachment, and output layout assembly shared across
// `Engine`, `Evaluator`, `BasisContext`, `GridPotentialEngine`, and
// `ThreeCenterOverlapEngine`.

#include "libaoint/engine.h"

#include "engine/engine_types.hpp"
#include "engine/one_electron.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace libaoint::detail {

bool is_coulomb_family(Operator oper) noexcept;
bool is_1body_operator(Operator oper) noexcept;
bool is_nuclear_family(Operator oper) noexcept;
bool is_multipole(Operator oper) noexcept;
int multipole_order(Operator oper) noexcept;
unsigned int operator_components(Operator oper) noexcept;
bool is_2body_braket(BraKet b) noexcept;
bool is_fitting_position(BraKet braket, int pos) noexcept;
int largest_l(Operator oper, BraKet braket, int deriv_order) noexcept;
std::string task_name(Operator oper, BraKet braket, int deriv_order);
[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested);
std::array<bool, 4> unit_positions(BraKet b) noexcept;
std::size_t checked_mul(std::size_t a, std::size_t b, const char* context);
std::size_t checked_nshellsets(Operator oper, BraKet braket, int deriv_order,
                               std::size_t ncharges);

struct ShellConvention {
    bool uniform_cartesian = false;  // CartesianShellNormalization::uniform
    bool gaussian_order = false;     // SHGShellOrdering_Gaussian
};

engine::ShellAxisMode to_shell_axis_mode(int l, bool pure,
                                         const ShellConvention& convention) noexcept;

// Normalize range-separated attenuation parameters `(full_scale, erf_scale, omega)`
// for negative, zero, or infinite `omega`.
inline void normalize_attenuation(
    double& full_scale, double& erf_scale, double& omega) noexcept
{
    if (omega < 0.0) {
        omega = -omega;
        erf_scale = -erf_scale;
    }
    if (omega == 0.0) erf_scale = 0.0;
    if (std::isinf(omega)) {
        full_scale += erf_scale;
        erf_scale = 0.0;
        omega = 0.0;
    }
    if (erf_scale == 0.0) omega = 0.0;
}

// Unified validation status for `OperatorParamSlot` across `Engine` and `Evaluator`.
enum class ParamErrorKind {
    none,
    bad_params,
    missing_charges,
    invalid_value,
};

struct ParamValidationStatus {
    ParamErrorKind kind = ParamErrorKind::none;
    std::string message;

    explicit constexpr operator bool() const noexcept
    {
        return kind == ParamErrorKind::none;
    }

    [[noreturn]] void rethrow() const;
};

ParamValidationStatus validate_operator_params(
    Operator oper,
    const OperatorParamSlot& slot,
    double prescale,
    bool check_values,
    const char* caller);

// Translate a public two-body operator and its `OperatorParamSlot` into
// `QuartetConfig` (populating `kernel_storage` when a non-Coulomb kernel is
// active).  Note: sets `config.kernel = &kernel_storage` when general.
// Returns true if the resulting operator is identically zero.
bool populate_two_body_operator(
    Operator oper,
    const OperatorParamSlot& slot,
    engine::TwoBodyKernel& kernel_storage,
    engine::QuartetConfig& config);

// Translate a public one-body operator and its `OperatorParamSlot` into
// internal `OneBodyOperator` + `OneBodyParams`, copying point charges into
// `charge_storage` and binding `params.charges = charge_storage.data()`.
engine::OneBodyOperator populate_one_body_operator(
    Operator oper,
    const OperatorParamSlot& slot,
    std::vector<engine::PointCharge>& charge_storage,
    engine::OneBodyParams& params);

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
    std::uint64_t uid,
    engine::md_eri::Shell& out);

// Validate and convert a public `Shell` in one step.
void validate_and_convert_shell(
    const Shell& s,
    std::uint64_t uid,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller,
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

// Map upper-triangle Hessian coordinate pair `(P, Q)` (`0 <= P <= Q < 6 + 3*ncharges`)
// of a 1-body point-charge operator (`nuclear` family / `opVop`) to its compact
// engine derivative index, or `std::numeric_limits<std::size_t>::max()` for
// identically-vanishing cross-charge blocks.
std::size_t nuclear_deriv2_compact_index(std::size_t P, std::size_t Q) noexcept;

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

}  // namespace libaoint::detail
