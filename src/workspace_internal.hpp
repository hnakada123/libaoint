// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal representation of `libaoint::Workspace` shared across `Evaluator`,
// `contraction.cpp`, `GridPotentialEngine`, and `ThreeCenterOverlapEngine`.

#include "libaoint/schwarz.h"
#include "libaoint/workspace.h"

#include "engine_bridge.hpp"
#include "internal_access.hpp"
#include "shell_screening_cache.hpp"

#include "engine/engine_scratch.hpp"
#include "engine/engine_types.hpp"

#include <array>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint {

#if defined(__GNUC__) || defined(__clang__)
struct __attribute__((visibility("hidden"))) Workspace::Impl {
#else
struct Workspace::Impl {
#endif
    std::vector<double> scratch;
    std::vector<double> contract_scratch;
    std::array<engine::md_eri::Shell, 2> unit_shells;
    std::array<engine::md_eri::Shell, 3> converted_shells;
    detail::UidPairScrCache pair_scr_cache;
    engine::EngineScratch engine_scratch;
    Deriv1ScreenerScratch d1_screener_scratch;
    Deriv2ScreenerScratch d2_screener_scratch;
    std::vector<Deriv1QuartetCandidate> d1_row_scratch;
    std::vector<Deriv2QuartetCandidate> d2_row_scratch;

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
            release();
            scratch.reserve(other.scratch.capacity());
            contract_scratch.reserve(other.contract_scratch.capacity());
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

    void release() noexcept
    {
        std::vector<double>().swap(scratch);
        std::vector<double>().swap(contract_scratch);
        for (auto& s : converted_shells) {
            std::vector<engine::md_eri::Primitive>().swap(s.primitives);
        }
        pair_scr_cache.clear();
        engine_scratch.release();
        d1_screener_scratch.reset();
        d2_screener_scratch.reset();
        std::vector<Deriv1QuartetCandidate>().swap(d1_row_scratch);
        std::vector<Deriv2QuartetCandidate>().swap(d2_row_scratch);
        init_unit_shells();
    }
};

using WorkspaceImpl = detail::ImplOf<Workspace>;

}  // namespace libaoint

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
