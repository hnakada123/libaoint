// SPDX-License-Identifier: Apache-2.0
//
// Fundamental scalar aliases and finite Gaussian nuclear charge parameters
// shared across <libaoint/atom.h> and <libaoint/braket.h>.

#pragma once

#include <array>
#include <vector>

namespace libaoint {

using value_type = double;   ///< type of the integrals
using scalar_type = double;  ///< type of exponents, coefficients, parameters

/// libaoint extension: nuclear charge with optional finite Gaussian charge
/// distribution rho_c(r) = charge * (zeta / pi)^(3/2) * exp(-zeta |r - center|^2).
/// zeta == 0 (or +inf) represents a point charge; zeta > 0 represents a
/// Gaussian nuclear charge whose potential is -charge * erf(sqrt(zeta) r) / r.
struct GaussianCharge {
    scalar_type charge = 0;
    std::array<scalar_type, 3> center{{0, 0, 0}};
    scalar_type zeta = 0;
};
using GaussianCharges = std::vector<GaussianCharge>;

}  // namespace libaoint
