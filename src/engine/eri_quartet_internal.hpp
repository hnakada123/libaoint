// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helpers shared strictly between eri_quartet.cpp and eri_deriv.cpp.

#include "axis_transform.hpp"
#include "engine_types.hpp"
#include "ph_frame.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace libaoint::engine::detail {

// Per-quartet cache of Pople-Hehre coplanar frames and geometric Cartesian
// rotation matrices `d_raw[1..3]`, shared across all shifted sub-quartets of
// a 1st- or 2nd-derivative evaluation (whose 4 centre coordinates never change).
struct QuartetPhCacheEntry {
    std::uint8_t key = 0xFFu;
    bool is_identity_rot = false;
    int built_max_l = 0;
    PhRotation ph;
    double d_raw_1[9];
    double d_raw_2[36];
    double d_raw_3[100];
};

struct QuartetPhCache {
    static constexpr int kMaxEntries = 8;
    int count = 0;
    std::array<QuartetPhCacheEntry, kMaxEntries> entries;
};

void compute_quartet_with_ph_cache(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out,
    QuartetPhCache* ph_cache);

// Jointly evaluate a raised (l+1) and lowered (l-1) shell quartet at position
// `pos` using a single batched PH+MD pair kernel when available.
bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered,
    QuartetPhCache* ph_cache = nullptr,
    bool trusted_same_exponents = false);

}  // namespace libaoint::engine::detail
