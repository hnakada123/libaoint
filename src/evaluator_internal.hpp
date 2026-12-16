// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal Pimpl state definitions shared across `src/evaluator.cpp`,
// `src/evaluator_deriv.cpp`, and `src/evaluator_matrix.cpp`.

#include "libaoint/evaluator.h"
#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include "engine/engine_scratch.hpp"
#include "engine/engine_types.hpp"
#include "engine/one_electron.hpp"
#include "engine/two_body_core.hpp"

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace libaoint {

struct Workspace::Impl {
    std::vector<double> scratch;
    std::vector<double> contract_scratch;
    std::array<engine::md_eri::Shell, 2> unit_shells;
    detail::UidPairScrCache pair_scr_cache;
    engine::EngineScratch engine_scratch;

    Impl() { init_unit_shells(); }

    Impl(const Impl& other)
    {
        scratch.reserve(other.scratch.capacity());
        contract_scratch.reserve(other.contract_scratch.capacity());
        init_unit_shells();
    }

    Impl& operator=(const Impl& other)
    {
        if (this != &other) {
            scratch.clear();
            scratch.reserve(other.scratch.capacity());
            contract_scratch.clear();
            contract_scratch.reserve(other.contract_scratch.capacity());
            pair_scr_cache.clear();
            engine_scratch.release();
            init_unit_shells();
        }
        return *this;
    }

    Impl(Impl&&) noexcept = default;
    Impl& operator=(Impl&&) noexcept = default;

    void init_unit_shells()
    {
        for (auto& u : unit_shells) {
            detail::make_unit_shell({0.0, 0.0, 0.0}, u);
        }
    }
};

struct Evaluator::Impl {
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
    void validate_schwarz_bounds(const SchwarzBounds& bounds, const char* caller) const;

    void ensure_ready_for_compute() const
    {
        baked.ensure_ready();
    }

    bool pass_2body_screening(
        int s0, int s1, int s2, int s3,
        double cutoff,
        Workspace::Impl& ws_impl) const;
};

inline Evaluator::Impl& require_evaluator_impl(const std::unique_ptr<Evaluator::Impl>& p)
{
    if (!p) {
        throw std::logic_error("libaoint::Evaluator: operation on moved-from Evaluator");
    }
    return *p;
}

}  // namespace libaoint
