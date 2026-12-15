// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pinchon-Hoggan real SO(3) Wigner-D rotation matrices and 4-axis solid-harmonic
// tensor rotation (pure representation-theory layer, independent of Direct Rys).

#include "engine_types.hpp"

#include <array>
#include <cstddef>

namespace libaoint::engine {

inline constexpr int kMaxPureSo3L = kGeneralMaxL;

inline bool modes_all_pure_so3(
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[k];
        if (l > kMaxPureSo3L) return false;
        if (l >= 1 &&
            modes[static_cast<std::size_t>(k)] != ShellAxisMode::pure_standard &&
            modes[static_cast<std::size_t>(k)] != ShellAxisMode::pure_gaussian) {
            return false;
        }
    }
    return true;
}

// Rotate a 4-index rotated-frame standard solid-harmonic tensor
// `rot_pure[(2la+1) x (2lb+1) x (2lc+1) x (2ld+1)]` into the global frame via
// Pinchon-Hoggan real SO(3) Wigner-D matrices, applying per-axis
// `pure_standard` / `pure_gaussian` ordering and multiplicative `prescale`.
void rotate_pure_quartet_so3(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rot_pure,
    double* __restrict__ global_acc);

void rotate_pure_quartet_so3_batch(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    int batch_count,
    double prescale,
    const double* __restrict__ rot_pure,
    double* __restrict__ global_acc);

}  // namespace libaoint::engine
