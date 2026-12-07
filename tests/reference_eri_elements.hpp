// SPDX-License-Identifier: Apache-2.0
//
// Single elements of two-electron shell sets from the __float128 reference
// (reference_eri.hpp), in the layout of libint2 and libaoint: solid harmonics
// expanded with libaoint's coefficients, derivative shell sets in libint2's
// order.  Used by test_reference and, to settle disagreements with libint2,
// by test_vs_libint2.

#pragma once

#include "reference_eri.hpp"
#include "test_common.hpp"

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace ref {

inline std::size_t nfunc(const libaoint_test::ShellSpec& s)
{
    return s.pure ? static_cast<std::size_t>(2 * s.l + 1)
                  : static_cast<std::size_t>((s.l + 1) * (s.l + 2) / 2);
}

// derivative coordinates (position, axis) of libint2 shell set t; centre_pos
// lists the positions of the real (non-unit) shells
inline std::vector<std::pair<int, int>> deriv_coords(int deriv, unsigned t,
                                                     const std::vector<int>& centre_pos)
{
    const int ncoord = 3 * static_cast<int>(centre_pos.size());
    auto coord = [&](int P) {
        return std::make_pair(centre_pos[static_cast<std::size_t>(P / 3)], P % 3);
    };
    if (deriv == 0) return {};
    if (deriv == 1) return {coord(static_cast<int>(t))};
    int P = 0;
    unsigned rem = t;
    while (rem >= static_cast<unsigned>(ncoord - P)) {
        rem -= static_cast<unsigned>(ncoord - P);
        ++P;
    }
    return {coord(P), coord(P + static_cast<int>(rem))};
}

// function `f` of a shell as a combination of its Cartesian components
// (solid harmonics expanded)
inline std::vector<std::pair<int, double>> cartesian_terms(const libaoint_test::ShellSpec& s, int f)
{
    if (!s.pure) return {{f, 1.0}};
    std::vector<std::pair<int, double>> terms;
    const int nc = (s.l + 1) * (s.l + 2) / 2;
    const auto& C = libaoint::detail::cart2pure(s.l);
    for (int c = 0; c < nc; ++c) {
        const double w = C[static_cast<std::size_t>(f * nc + c)];
        if (w != 0.0) terms.push_back({c, w});
    }
    return terms;
}

// reference value of output element `idx` (solid harmonics expanded)
inline double element(Engine& re, const std::array<libaoint_test::ShellSpec, 4>& q,
                      const std::array<bool, 4>& unit, std::size_t idx,
                      const std::vector<std::pair<int, int>>& derivs)
{
    std::array<std::size_t, 4> n{};
    for (std::size_t p = 0; p < 4; ++p) n[p] = unit[p] ? 1 : nfunc(q[p]);
    std::array<int, 4> f{};
    f[3] = static_cast<int>(idx % n[3]);
    f[2] = static_cast<int>(idx / n[3] % n[2]);
    f[1] = static_cast<int>(idx / (n[3] * n[2]) % n[1]);
    f[0] = static_cast<int>(idx / (n[3] * n[2] * n[1]));
    std::array<std::vector<std::pair<int, double>>, 4> terms;
    for (std::size_t p = 0; p < 4; ++p) {
        if (unit[p]) {
            terms[p] = {{f[p], 1.0}};
        } else {
            terms[p] = cartesian_terms(q[p], f[p]);
        }
    }
    real sum = 0;
    for (const auto& a : terms[0])
        for (const auto& b : terms[1])
            for (const auto& c : terms[2])
                for (const auto& d : terms[3]) {
                    sum += real(a.second * b.second * c.second * d.second) *
                           re.cart({a.first, b.first, c.first, d.first}, derivs);
                }
    return static_cast<double>(sum);
}

}  // namespace ref
