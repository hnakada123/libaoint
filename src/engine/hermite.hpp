// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared 3D Hermite Coulomb integral recurrence R_tuv(PQ) for t + u + v <= L,
// stored at [(t * (L + 1) + u) * (L + 1) + v] from base[n] = R^n_000.
// Used by the general McMurchie-Davidson quartet path (`md_general.cpp`) and
// the 2-centre density-fitting evaluator (`df_2center.cpp`).

#include <cstddef>
#include <utility>
#include <vector>

namespace libaoint::engine {

inline void build_hermite_r_tuv(
    int L,
    const double* __restrict__ base,
    const double* __restrict__ PQ,
    std::vector<double>& R,
    std::vector<double>& next)
{
    const std::size_t S = static_cast<std::size_t>(L) + 1;
    const std::size_t size = S * S * S;
    if (R.size() < size) {
        R.resize(size);
        next.resize(size);
    }
    auto at = [S](int t, int u, int v) noexcept {
        return (static_cast<std::size_t>(t) * S + static_cast<std::size_t>(u)) * S +
               static_cast<std::size_t>(v);
    };
    double* cur = R.data();
    double* nxt = next.data();
    cur[0] = base[L];
    for (int n = L - 1; n >= 0; --n) {
        const int order = L - n;
        nxt[0] = base[n];
        for (int v = 0; v < order; ++v) {
            nxt[at(0, 0, v + 1)] =
                PQ[2] * cur[at(0, 0, v)] + (v > 0 ? v * cur[at(0, 0, v - 1)] : 0.0);
        }
        for (int u = 0; u < order; ++u) {
            for (int v = 0; u + v < order; ++v) {
                nxt[at(0, u + 1, v)] =
                    PQ[1] * cur[at(0, u, v)] + (u > 0 ? u * cur[at(0, u - 1, v)] : 0.0);
            }
        }
        for (int t = 0; t < order; ++t) {
            for (int u = 0; t + u < order; ++u) {
                for (int v = 0; t + u + v < order; ++v) {
                    nxt[at(t + 1, u, v)] =
                        PQ[0] * cur[at(t, u, v)] + (t > 0 ? t * cur[at(t - 1, u, v)] : 0.0);
                }
            }
        }
        std::swap(cur, nxt);
    }
    if (cur != R.data()) R.swap(next);
}

}  // namespace libaoint::engine
