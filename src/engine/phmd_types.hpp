// SPDX-License-Identifier: Apache-2.0

#pragma once

// Lightweight leaf types shared by PH+MD frame geometry, pair caches, and
// generated PH+MD kernels without pulling in SIMD, Boys, or generated kernel
// dispatch declarations.

#include <cmath>

namespace libaoint::engine {

struct TwoBodyKernel;

// Core-integral parameters for the PH+MD generated kernels, carried explicitly
// inside `PhRotation::core` (no thread-local global).  In the default state
// (`has_custom == false`), `boys_func_maybe_lr*` reduces directly to plain
// 1/r12 Coulomb Boys evaluation.  When `has_custom == true`, a single pass
// through any PH+MD kernel evaluates either:
//   * a general isotropic two-body kernel (`kernel != nullptr`), or
//   * a range-separated Coulomb combination
//       full_scale / r12 + erf_scale * erf(omega * r12) / r12.
struct PhmdCoreParams {
    bool has_custom = false;
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    const TwoBodyKernel* kernel = nullptr;
};

// Pople-Hehre (PH) primitive-pair struct. Holds precomputed scalar combinations
// of the primitive exponents (`exi` on center A, `exj` on center B) and the
// radial prefactor (`scale = ci * cj * exp(-ea)`, without the pi^2.5 factor
// applied once per quartet) so generated PH+MD kernels do not repeat divisions.
struct PrimPairD {
    double zeta;                  // exi + exj
    double inv_zeta;              // 1 / zeta
    double exj_over_zeta;         // exj / zeta
    double scale_norm_over_zeta;  // scale / zeta
};

// PhRotation: per-quartet rotation data and core-integral parameters. Shell
// centers A (i-center) and C (k-center) are translated so A is at the origin
// of the rotated frame. In that frame: I = (0,0,0), J = (0,0,rij), K = xyzik,
// L = K + KL_rotated where KL_rotated = (xzkl[0], 0, xzkl[1]) since KL has no
// y-component by construction. `rot` is the global->rotated rotation matrix in
// row-major convention: its rows are the new x, y, z axes expressed in the
// global frame, so v_rotated[a] = sum_b rot[a][b] * v_global[b].
//
// To rotate integrals back to the global frame (and optionally contract to
// spherical harmonics), see apply_ph_transform_to_modes in axis_transform.hpp.
struct PhRotation {
    double rot[3][3];    // 3x3 global->rotated rotation (rows = new axes)
    double xyzik[3];     // I->K vector in rotated frame (xyzik[1] != 0 in general)
    double xzkl[2];      // KL in rotated frame: (rkl*sinph, rkl*cosph)
    double rij;          // |IJ|
    double rkl;          // |KL|
    PhmdCoreParams core{};
};

inline bool ph_is_coplanar(const PhRotation& ph) noexcept
{
    const double scale = 1.0 + std::abs(ph.rij) + std::abs(ph.rkl) +
                         std::abs(ph.xyzik[0]) + std::abs(ph.xyzik[2]);
    return std::abs(ph.xyzik[1]) <= 1.0e-15 * scale;
}

}  // namespace libaoint::engine
