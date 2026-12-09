// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-thread Shell UID registry, shell-pair screening estimate caches, and
// Engine call scratch buffers (managing safe rollover of engine pair caches).

#include "libaoint/shell.h"
#include "libaoint/shellpair.h"

#include "engine/md_1e.hpp"
#include "engine/md_eri.hpp"
#include "engine/two_body_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::detail {

// Convert a public Shell (single contraction) to an internal md_eri::Shell.
void to_engine_shell(const Shell& s, engine::md_eri::Shell& out);

// Populate a unit shell at `center`.
void make_unit_shell(const std::array<double, 3>& center, engine::md_eri::Shell& out);

// Largest screening estimate (`ln_scr`) among primitive pairs of a ShellPair.
double largest_pair_estimate(const ShellPair& pair) noexcept;

// Thread-local UID registry, screening caches, and Engine call scratch.
class EngineThreadCache {
public:
    EngineThreadCache();
    ~EngineThreadCache();

    // Reset UID tables and underlying engine primitive-pair caches if near
    // capacity, before processing a new quartet/pair.
    void maybe_reset_uid_caches() noexcept;

    // Assign or look up a verified collision-free UID for `s` (0 if full,
    // multi-contraction, or non-positive/non-finite primitives).
    std::uint32_t get_or_assign_uid(const Shell& s);

    // Return a cached internal `md_eri::Shell` for `(s, uid)` with pre-attached
    // 1st- and (when `deriv_order >= 2`) 2nd-derivative shifted shells.
    const engine::md_eri::Shell& get_engine_shell(
        const Shell& s, std::uint32_t uid, int deriv_order, std::size_t fallback_slot);

    // Return a pre-sized unit shell positioned at `center`.
    const engine::md_eri::Shell& get_unit_shell(
        const std::array<double, 3>& center, std::size_t slot) noexcept;

    // Estimate the largest primitive-pair `ln_scr` for `(s1, s2)` using the
    // UID cache when available, falling back to content-hashed screening cache.
    double estimate_pair_screening(
        const Shell& s1, const Shell& s2,
        bool is_unit_1, bool is_unit_2,
        ScreeningMethod method,
        std::uint64_t uid1, std::uint64_t uid2);

    std::array<engine::md_eri::Shell, 4> shells;
    std::vector<engine::md_1e::PointCharge> charges;
    engine::TwoBodyKernel kernel;

private:
    struct Impl;
    Impl* impl_;
};

EngineThreadCache& engine_thread_cache();
void release_engine_thread_cache() noexcept;

}  // namespace libaoint::detail
