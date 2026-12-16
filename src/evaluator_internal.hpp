// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal Pimpl state definitions shared across `src/evaluator.cpp`,
// `src/evaluator_deriv.cpp`, and `src/evaluator_matrix.cpp`.

#include "libaoint/evaluator.h"
#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "initialize_internal.hpp"
#include "internal_access.hpp"
#include "shell_screening_cache.hpp"
#include "workspace_internal.hpp"

#include "engine/engine_scratch.hpp"
#include "engine/engine_types.hpp"

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint {

#if defined(__GNUC__) || defined(__clang__)
struct __attribute__((visibility("hidden"))) Evaluator::Impl {
#else
struct Evaluator::Impl {
#endif
    BasisContext bra_basis;
    BasisContext ket_basis;
    Operator oper = Operator::invalid;
    BraKet braket = BraKet::invalid;
    int deriv_order = 0;

    double precision = 0.0;
    double ln_precision = std::numeric_limits<double>::lowest();
    double prescale = 1.0;
    ScreeningMethod screening_method = ScreeningMethod::Invalid;
    std::optional<SchwarzBounds> held_schwarz_bounds;

    const SchwarzBounds* schwarz_bounds() const noexcept
    {
        return held_schwarz_bounds ? &(*held_schwarz_bounds) : nullptr;
    }

    CartesianShellNormalization cartesian_norm = CartesianShellNormalization::standard;
    SHGShellOrdering shg_ordering = SHGShellOrdering_Standard;

    detail::OperatorParamSlot params;
    detail::BakedOperatorState baked;

    std::vector<engine::ShellAxisMode> bra_modes;
    std::vector<engine::ShellAxisMode> ket_modes;

    engine::QuartetConfig make_quartet_config(
        const std::array<engine::ShellAxisMode, 4>& modes) const noexcept
    {
        return baked.make_quartet_config(modes, precision);
    }

    engine::OneBodyParams make_one_body_params(
        const std::array<engine::ShellAxisMode, 2>& modes) const noexcept
    {
        return baked.make_one_body_params(modes);
    }

    void rebuild_axis_modes();
    void validate_params_and_bake(bool from_ctor);
    void validate_schwarz_bounds(
        const SchwarzBounds& bounds, const char* caller, int required_deriv = -1) const;

    void ensure_ready_for_compute() const
    {
        baked.ensure_ready();
    }

    bool pass_2body_screening(
        int s0, int s1, int s2, int s3,
        double cutoff,
        WorkspaceImpl& ws_impl) const;
};

using EvaluatorImpl = detail::ImplOf<Evaluator>;

inline EvaluatorImpl& require_evaluator_impl(const std::unique_ptr<EvaluatorImpl>& p)
{
    if (!p) {
        throw std::logic_error("libaoint::Evaluator: operation on moved-from Evaluator");
    }
    return *p;
}

}  // namespace libaoint

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
