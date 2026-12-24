// SPDX-License-Identifier: Apache-2.0

#pragma once

// Lightweight overflow-checked size arithmetic shared across API TUs without
// dragging in operator-baking or engine headers.

#include <cstddef>

namespace libaoint::detail {

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

std::size_t checked_mul(std::size_t a, std::size_t b, const char* context);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

}  // namespace libaoint::detail
