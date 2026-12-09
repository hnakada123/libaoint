// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified operator classification, angular-momentum limits, `OperatorParamSlot`
// validation, and public-to-engine operator configuration translation shared
// across `Engine`, `Evaluator`, and `SchwarzBounds`.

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

}  // namespace libaoint::detail
