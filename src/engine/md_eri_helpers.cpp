// SPDX-License-Identifier: Apache-2.0

// Cartesian shell ordering helpers shared by the internal integral engines.

#include "md_eri.hpp"

#include <stdexcept>
#include <vector>

namespace gtoint::engine::md_eri {

int num_cartesian(int l)
{
    return (l + 1) * (l + 2) / 2;
}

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

}  // namespace gtoint::engine::md_eri
