// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified operator classification, angular-momentum limits, `OperatorParamSlot`
// validation, and public-to-engine operator configuration translation shared
// across `Engine`, `Evaluator`, and `SchwarzBounds`.

#include "libaoint/engine.h"

#include "engine/engine_types.hpp"
#include "engine/one_electron.hpp"
#include "engine/two_body_core.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace libaoint::detail {

bool is_1body_operator(Operator oper) noexcept;
bool is_nuclear_family(Operator oper) noexcept;
bool is_multipole(Operator oper) noexcept;
unsigned int operator_components(Operator oper) noexcept;
bool is_2body_braket(BraKet b) noexcept;
bool is_fitting_position(BraKet braket, int pos) noexcept;
int largest_l(Operator oper, BraKet braket, int deriv_order) noexcept;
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
    (void)engine::normalize_rsh_scales(full_scale, erf_scale, omega);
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

// Pre-validated and pre-baked operator configuration shared by `Engine` and
// `Evaluator` so `compute*` never re-validates, allocates `PointCharge`
// vectors, or sorts/merges geminal terms per shell pair / quartet.
struct BakedOperatorState {
    ParamValidationStatus validation_status;

    engine::TwoBodyKernel two_body_kernel;
    engine::QuartetConfig base_qconfig;
    bool use_general_two_body_kernel = false;
    bool zero_two_body = false;

    engine::OneBodyOperator one_body_oper = engine::OneBodyOperator::overlap;
    std::vector<engine::PointCharge> engine_charges;
    engine::OneBodyParams base_one_body_params;

    void bake(Operator oper, const OperatorParamSlot& slot,
              double precision, double prescale, const char* caller);

    void ensure_ready() const
    {
        if (validation_status) [[likely]] return;
        validation_status.rethrow();
    }

    engine::QuartetConfig make_quartet_config(
        const std::array<engine::ShellAxisMode, 4>& modes,
        double precision_override) const noexcept
    {
        engine::QuartetConfig cfg = base_qconfig;
        cfg.precision = precision_override;
        cfg.axis_modes = modes;
        cfg.kernel = use_general_two_body_kernel ? &two_body_kernel : nullptr;
        return cfg;
    }

    engine::OneBodyParams make_one_body_params(
        const std::array<engine::ShellAxisMode, 2>& modes) const noexcept
    {
        engine::OneBodyParams p = base_one_body_params;
        p.axis_modes = modes;
        p.charges = engine_charges.empty() ? nullptr : engine_charges.data();
        return p;
    }
};

}  // namespace libaoint::detail
