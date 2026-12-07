// SPDX-License-Identifier: Apache-2.0

#pragma once

// Small constexpr combinatorial, constant, hashing, and harmonic ordering
// helpers shared across the internal integral engines and the API facade.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace libaoint::engine {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi52 = 34.98683665524973;  // 2 * pi^2.5

// Number of Cartesian functions in a shell of angular momentum l.
inline constexpr int ncart(int l) noexcept
{
    return (l + 1) * (l + 2) / 2;
}

// Row-major index of (p, q), p <= q, in the upper triangle of an n x n matrix.
inline constexpr int tri_index(int n, int p, int q) noexcept
{
    return p * n - p * (p - 1) / 2 + (q - p);
}

// (2n - 1)!! for n >= 0 (with (-1)!! = 1). Exact as int up to n = 10.
inline constexpr int odd_double_factorial(int n) noexcept
{
    int result = 1;
    for (int k = 2 * n - 1; k > 1; k -= 2) {
        result *= k;
    }
    return result;
}

// Floating-point (2n - 1)!! for arbitrary n >= 0.
inline constexpr double odd_double_factorial_d(int n) noexcept
{
    double result = 1.0;
    for (int k = 2 * n - 1; k > 1; k -= 2) {
        result *= static_cast<double>(k);
    }
    return result;
}

// Map standard solid-harmonic row index `row` (corresponding to m = row - l,
// row in [0, 2l]) to Gaussian ordering: m = 0, +1, -1, +2, -2, ..., +l, -l.
inline constexpr int standard_to_gaussian_row(int l, int row) noexcept
{
    const int m = row - l;
    return m == 0 ? 0 : (m > 0 ? 2 * m - 1 : -2 * m);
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
// `md_eri::cartesian_components(l)`.
const double* cartesian_component_corrections(int l);

// Row-major (2l+1) x ncart(l) Cartesian -> real solid harmonic matrix in
// standard ordering (m = -l .. +l), normalized against x^l-normalized
// Cartesian Gaussians (0 <= l <= 8).
const std::vector<double>& cart2pure_standard(int l);

}  // namespace libaoint::engine
