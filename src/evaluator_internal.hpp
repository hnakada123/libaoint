// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal Pimpl state definitions shared across `src/evaluator.cpp`,
// `src/evaluator_deriv.cpp`, and `src/evaluator_matrix.cpp`.

#include "libaoint/evaluator.h"
#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"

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
    detail::ParamValidationStatus validation_status;

    std::vector<engine::ShellAxisMode> bra_modes;
    std::vector<engine::ShellAxisMode> ket_modes;

    // Pre-baked value-type internal descriptors (zero self-referential raw pointers)
    engine::TwoBodyKernel two_body_kernel;
    engine::QuartetConfig base_qconfig;
    bool use_general_two_body_kernel = false;
    bool zero_two_body = false;

    engine::OneBodyOperator one_body_oper = engine::OneBodyOperator::overlap;
    std::vector<engine::PointCharge> engine_charges;
    engine::OneBodyParams base_one_body_params;

    engine::QuartetConfig make_quartet_config(
        const std::array<engine::ShellAxisMode, 4>& modes) const noexcept
    {
        engine::QuartetConfig cfg = base_qconfig;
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

    void rebuild_axis_modes();
    void validate_params_and_bake(bool from_ctor);

    void ensure_ready_for_compute() const
    {
        if (validation_status) [[likely]] return;
        validation_status.rethrow();
    }

    bool pass_2body_screening(
        int s0, int s1, int s2, int s3,
        double cutoff) const;
};

inline Evaluator::Impl& require_evaluator_impl(const std::unique_ptr<Evaluator::Impl>& p)
{
    if (!p) {
        throw std::logic_error("libaoint::Evaluator: operation on moved-from Evaluator");
    }
    return *p;
}

}  // namespace libaoint
