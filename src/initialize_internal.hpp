// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "libaoint/initialize.h"
#include "libaoint/operator_params.h"

#include <stdexcept>
#include <string>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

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

/// Validates that `norm` is a recognized `CartesianShellNormalization` enumerator.
inline void validate_cartesian_normalization(
    CartesianShellNormalization norm, const char* caller)
{
    if (norm != CartesianShellNormalization::standard &&
        norm != CartesianShellNormalization::uniform) {
        throw std::invalid_argument(
            std::string(caller) + ": invalid CartesianShellNormalization");
    }
}

/// Validates that `sm` is a recognized `ScreeningMethod` enumerator.
inline void validate_screening_method(ScreeningMethod sm, const char* caller)
{
    switch (sm) {
    case ScreeningMethod::Original:
    case ScreeningMethod::Conservative:
    case ScreeningMethod::Schwarz:
    case ScreeningMethod::SchwarzInf:
    case ScreeningMethod::Invalid:
        return;
    }
    throw std::invalid_argument(std::string(caller) + ": invalid ScreeningMethod");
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

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
