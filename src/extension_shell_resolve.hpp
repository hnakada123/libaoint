// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shell resolution helper for extension engines (`GridPotentialEngine`,
// `ThreeCenterOverlapEngine`), separated from `engine_params.hpp` so callers
// that only need operator metadata or baking do not pull in
// `shell_screening_cache.hpp` or `engine_bridge.hpp`.

#include "libaoint/initialize.h"
#include "libaoint/shell.h"

#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::detail {

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

template <std::size_t N>
struct ResolvedExtensionShells {
    std::array<const engine::md_eri::Shell*, N> kshells{};
    std::array<engine::ShellAxisMode, N> axis_modes{};
};

// Resolve `N` public `Shell` objects for extension engines (`GridPotentialEngine`,
// `ThreeCenterOverlapEngine`), reusing per-thread UID-cached `md_eri::Shell`
// instances whenever valid and falling back to full validation on uncached or
// mutated shells.
template <std::size_t N>
inline ResolvedExtensionShells<N> resolve_extension_shells(
    const std::array<const Shell*, N>& in,
    EngineThreadCache& cache,
    engine::md_eri::Shell* fallback_shells,
    int max_l,
    const ShellConvention& convention,
    const char* task_name,
    const char* caller)
{
    cache.maybe_reset_uid_caches();
    ResolvedExtensionShells<N> res{};
    for (std::size_t p = 0; p < N; ++p) {
        const Shell& s = *in[p];
        const std::uint32_t suid = cache.get_or_assign_uid(s);
        if (suid == 0) [[unlikely]] {
            validate_and_convert_shell(
                s, engine::ShellId{},
                /*require_positive_exponents=*/true,
                /*require_nonempty=*/true,
                caller,
                fallback_shells[p]);
            const int l = fallback_shells[p].l;
            if (l > max_l) {
                throw lmax_exceeded(task_name, static_cast<std::size_t>(max_l + 1),
                                    static_cast<std::size_t>(l));
            }
            res.kshells[p] = &fallback_shells[p];
            res.axis_modes[p] = to_shell_axis_mode(l, s.contr[0].pure, convention);
            continue;
        }
        const int l = s.contr[0].l;
        if (l > max_l) {
            throw lmax_exceeded(task_name, static_cast<std::size_t>(max_l + 1),
                                static_cast<std::size_t>(l));
        }
        res.kshells[p] = &cache.get_engine_shell(s, suid, /*deriv_order=*/0, p);
        res.axis_modes[p] = to_shell_axis_mode(l, s.contr[0].pure, convention);
    }
    return res;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

}  // namespace libaoint::detail
