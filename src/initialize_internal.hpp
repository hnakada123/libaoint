// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "libaoint/initialize.h"

#include <stdexcept>
#include <string>

namespace libaoint::detail {

/// Writes one diagnostic line to verbose_stream() under the initialization
/// mutex when verbose() is true (safe for concurrent callers).
void write_verbose_line(const std::string& message);

/// Validates that `sho` is a recognized `SHGShellOrdering` enumerator.
inline void validate_shg_ordering(SHGShellOrdering sho, const char* caller)
{
    if (sho != SHGShellOrdering_Standard &&
        sho != SHGShellOrdering_Gaussian &&
        sho != SHGShellOrdering_MOLDEN) {
        throw std::invalid_argument(
            std::string(caller) + ": not a solid harmonics ordering");
    }
}

/// Maps `SHGShellOrdering_MOLDEN` and `SHGShellOrdering_Gaussian` to the same
/// canonical representation (`SHGShellOrdering_Gaussian`) since both order
/// `m = 0, +1, -1, ..., +l, -l`.
inline constexpr SHGShellOrdering canonical_shg_ordering(SHGShellOrdering sho) noexcept
{
    return (sho == SHGShellOrdering_Standard) ? SHGShellOrdering_Standard
                                              : SHGShellOrdering_Gaussian;
}

}  // namespace libaoint::detail
