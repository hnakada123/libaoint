// SPDX-License-Identifier: Apache-2.0

#pragma once

// Auto-generated PH+MD single, coplanar, and batched-pair kernel declarations,
// `kPhmdMaxGeneratedQuartetSize`, and unified dispatchers (generated from
// `tools/phmd_codegen/manifest.py`).
// Separated from `md_eri_simd.hpp` so only `eri_dispatch.cpp` and
// `eri_quartet.cpp` parse the ~540 lines of generated dispatch declarations.

#include "phmd_types.hpp"

namespace libaoint::engine {

#include "generated/phmd_coplanar_dispatch.inc"
#include "generated/phmd_single_dispatch.inc"
#include "generated/phmd_pair_dispatch.inc"

}  // namespace libaoint::engine
