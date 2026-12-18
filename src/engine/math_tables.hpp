// SPDX-License-Identifier: Apache-2.0

#pragma once

// Small constexpr combinatorial, constant, hashing, and harmonic ordering
// helpers shared across the internal integral engines and the API facade.
// Core C++17 POD tables and combinatorics live in `pod_tables.hpp`.

#include "pod_tables.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace libaoint::engine {

// Zero-overhead constexpr view of CCA-ordered (lx, ly, lz) triples for 0 <= l <= 8.
inline constexpr std::span<const CcaComponent> cca_components(int l) noexcept
{
    const int off = detail_cca::kCcaTable.offsets[static_cast<std::size_t>(l)];
    const int len = detail_cca::kCcaTable.offsets[static_cast<std::size_t>(l + 1)] - off;
    return {detail_cca::kCcaTable.comps.data() + off, static_cast<std::size_t>(len)};
}

// Bit-level IEEE-754 representation and 64-bit hash mixing shared across the
// shell UID registry, screening cache, and primitive-pair pool caches.
inline std::uint64_t double_bits(double x) noexcept
{
    std::uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

inline std::uint64_t hash_mix(std::uint64_t h, std::uint64_t v) noexcept
{
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdULL;
    return h ^ (h >> 33);
}

inline bool rotation_is_identity(const double rot[3][3]) noexcept
{
    constexpr double eps = 1.0e-14;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            if (std::abs(rot[i][j] - target) > eps) return false;
        }
    }
    return true;
}

// Per-component normalization factor N(lx,ly,lz) / N(l,0,0) =
// sqrt((2l-1)!! / ((2lx-1)!! (2ly-1)!! (2lz-1)!!)), indexed by
// `cca_components(l)`.
const double* cartesian_component_corrections(int l);

// Row-major (2l+1) x ncart(l) Cartesian -> real solid harmonic matrix in
// standard ordering (m = -l .. +l), normalized against x^l-normalized
// Cartesian Gaussians (0 <= l <= 8).
const std::vector<double>& cart2pure_standard(int l);

}  // namespace libaoint::engine
