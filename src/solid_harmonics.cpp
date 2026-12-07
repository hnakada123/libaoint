// SPDX-License-Identifier: Apache-2.0
//
// Public Cartesian -> real solid harmonic transformation matrix entry point.
// The underlying table lives in the internal engine layer (math_tables.hpp /
// md_eri_helpers.cpp) so the engine never depends upward on public headers.

#include "libaoint/solidharmonics.h"

#include "engine/math_tables.hpp"

namespace libaoint::detail {

const std::vector<double>& cart2pure(int l)
{
    return engine::cart2pure_standard(l);
}

}  // namespace libaoint::detail
