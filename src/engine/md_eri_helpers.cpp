// SPDX-License-Identifier: Apache-2.0

// Cartesian shell ordering and component-normalization tables shared by the
// internal integral engines.

#include "math_tables.hpp"
#include "md_eri.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gtoint::engine {

namespace md_eri {

const std::vector<AngularIndex>& cartesian_components(int l)
{
    static const auto table = [] {
        std::vector<std::vector<AngularIndex>> result(kMaxShellL + 1);
        for (int am = 0; am <= kMaxShellL; ++am) {
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    result[static_cast<std::size_t>(am)].push_back({lx, ly, am - lx - ly});
                }
            }
        }
        return result;
    }();

    if (l < 0 || l > kMaxShellL) {
        throw std::out_of_range("angular momentum out of range");
    }
    return table[static_cast<std::size_t>(l)];
}

}  // namespace md_eri

const double* cartesian_component_corrections(int l)
{
    static const auto table = [] {
        std::array<std::array<double, md_eri::kMaxShellCartesian>, md_eri::kMaxShellL + 1> t{};
        for (int ll = 0; ll < static_cast<int>(t.size()); ++ll) {
            const double num = odd_double_factorial_d(ll);
            std::size_t idx = 0;
            for (int lx = ll; lx >= 0; --lx) {
                for (int ly = ll - lx; ly >= 0; --ly) {
                    const int lz = ll - lx - ly;
                    const double corr =
                        (ll >= 2)
                            ? std::sqrt(num / (odd_double_factorial_d(lx) *
                                               odd_double_factorial_d(ly) *
                                               odd_double_factorial_d(lz)))
                            : 1.0;
                    t[static_cast<std::size_t>(ll)][idx++] = corr;
                }
            }
        }
        return t;
    }();
    if (l < 0 || l > md_eri::kMaxShellL) {
        throw std::out_of_range("gtoint: Cartesian corrections requested for unsupported l");
    }
    return table[static_cast<std::size_t>(l)].data();
}

}  // namespace gtoint::engine
