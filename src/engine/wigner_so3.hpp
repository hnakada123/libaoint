// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pinchon-Hoggan real SO(3) Wigner-D rotation and sparse azimuthal CYL
// projection for Pople-Hehre Cylindrical Direct Rys solid-harmonic quartets.

#include "eri_quartet.hpp"
#include "md_eri_simd.hpp"
#include "rys_direct.hpp"

#include <array>
#include <cstddef>

namespace gtoint::engine {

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

// Direct CYL rep_buf[nRepAB x nRepCD] -> rotated solid harmonics -> SO(3) Wigner-D
// into global_acc (supports both pure_standard and pure_gaussian per axis).
void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const CompactDirectRysPlan& plan,
    bool reduce_ab_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    double* __restrict__ global_acc);

}  // namespace gtoint::engine
