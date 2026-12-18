// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-thread Shell UID registry, shell-pair screening estimate caches, and
// Engine call scratch buffers (managing safe rollover of engine pair caches).

#include "libaoint/shell.h"
#include "libaoint/shellpair.h"

#include "engine/md_eri.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace libaoint::detail {

// Largest screening estimate (`ln_scr`) among primitive pairs of a ShellPair.
double largest_pair_estimate(const ShellPair& pair) noexcept;

// Lazy direct-mapped `ShellId` pair-screening cache (zero heap allocation until
// non-trivial pair screening is invoked; suitable for `Workspace` and TLS).
class UidPairScrCache {
public:
    bool lookup(std::uint64_t k1, std::uint64_t k2, double& out) const noexcept;
    void insert(std::uint64_t k1, std::uint64_t k2, double best);
    void clear() noexcept;

private:
    struct Slot {
        std::uint64_t key1 = 0;
        std::uint64_t key2 = 0;
        double best = 0.0;
    };
    static constexpr std::size_t kSlots = 4096;
    std::vector<Slot> slots_;
};

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

// Estimate largest primitive-pair `ln_scr` for `(s1, s2)` using `uid_cache`
// when `id1` and `id2` are valid (e.g. `BasisContext` shells inside `Workspace`).
double estimate_pair_screening_uid(
    const Shell& s1, const Shell& s2,
    bool is_unit_1, bool is_unit_2,
    ScreeningMethod method,
    engine::ShellId id1, engine::ShellId id2,
    UidPairScrCache& uid_cache);

// Thread-local UID registry, screening caches, and Engine call scratch.
class EngineThreadCache {
public:
    EngineThreadCache();
    EngineThreadCache(const EngineThreadCache&) = delete;
    EngineThreadCache& operator=(const EngineThreadCache&) = delete;
    EngineThreadCache(EngineThreadCache&&) noexcept;
    EngineThreadCache& operator=(EngineThreadCache&&) noexcept;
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
        engine::ShellId id1, engine::ShellId id2);

    std::array<engine::md_eri::Shell, 4> shells;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

EngineThreadCache& engine_thread_cache();
void release_engine_thread_cache() noexcept;

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

}  // namespace libaoint::detail
