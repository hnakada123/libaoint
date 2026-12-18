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
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint {

struct TwoBodySlotView {
    unsigned real_mask = 0xFu;
    int ncenter = 4;
    std::array<int, 4> center_of_pos{{0, 1, 2, 3}};
    std::array<int, 4> atoms{{-1, -1, -1, -1}};
    std::array<const engine::md_eri::Shell*, 4> kshells{};
    std::array<engine::ShellAxisMode, 4> modes{};
    std::size_t out_size = 1u;
};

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
    detail::IntegralConventions conv;
    ScreeningMethod screening_method = ScreeningMethod::Invalid;
    std::optional<SchwarzBounds> held_schwarz_bounds;
    int held_schwarz_valid_deriv = -1;

    const SchwarzBounds* schwarz_bounds() const noexcept
    {
        return held_schwarz_bounds ? &(*held_schwarz_bounds) : nullptr;
    }

    void reset_schwarz_bounds() noexcept
    {
        held_schwarz_bounds.reset();
        held_schwarz_valid_deriv = -1;
    }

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
    void apply_param_slot_impl(
        detail::OperatorParamSlot slot, bool strict_empty_oper, const char* caller);
    void validate_schwarz_bounds(
        const SchwarzBounds& bounds, const char* caller, int required_deriv = -1) const;
    int compute_max_valid_schwarz_deriv(const SchwarzBounds& bounds) const noexcept;

    TwoBodySlotView resolve_two_body_slots(
        int i, int j, int k, int l,
        engine::md_eri::Shell& unit_bra,
        engine::md_eri::Shell& unit_ket,
        const char* caller) const;

    std::array<int, 4> map_3c_slots(int s1, int s2, int s3, const char* caller) const;
    std::array<int, 4> map_2c_slots(int p, int q, const char* caller) const;

    void ensure_schwarz_bounds_valid(
        const SchwarzBounds& bounds, const char* caller, int required_deriv) const
    {
        const int req_d = (required_deriv >= 0) ? required_deriv : deriv_order;
        if (held_schwarz_bounds &&
            &detail::impl_of(bounds) == &detail::impl_of(*held_schwarz_bounds) &&
            req_d <= held_schwarz_valid_deriv) {
            return;
        }
        validate_schwarz_bounds(bounds, caller, req_d);
    }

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
