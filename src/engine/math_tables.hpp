// SPDX-License-Identifier: Apache-2.0

#pragma once

// Small constexpr combinatorial & harmonic ordering helpers shared across the
// integral engines (derivative shifts, axis transforms, SO(3) Wigner tables,
// general MD kernels, and the public engine layer).

namespace gtoint::engine {

// Number of Cartesian functions in a shell of angular momentum l.
inline constexpr int ncart(int l) noexcept
{
    return (l + 1) * (l + 2) / 2;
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

// Per-component normalization factor N(lx,ly,lz) / N(l,0,0) =
// sqrt((2l-1)!! / ((2lx-1)!! (2ly-1)!! (2lz-1)!!)), indexed by
// `md_eri::cartesian_components(l)`.
const double* cartesian_component_corrections(int l);

}  // namespace gtoint::engine
