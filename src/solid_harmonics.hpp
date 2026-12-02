// SPDX-License-Identifier: Apache-2.0
//
// Cartesian -> real solid harmonic transformation in libint2's convention.

#pragma once

#include <vector>

namespace liberi::detail {

/// Row-major (2l+1) x ncart(l) matrix C with
///     pure_m = sum_c C[m][c] * cart_c,
/// where cart_c are Cartesian Gaussians in the libint2 normalization (every
/// component carries the normalization of x^l) in CCA order, and pure_m are
/// unit-normalized real solid harmonics ordered m = -l..l, with
///     m > 0 : Re[(x + i y)^m]   * Pi_l^m(z, r^2)
///     m = 0 :                     Pi_l^0(z, r^2)
///     m < 0 : Im[(x + i y)^|m|] * Pi_l^|m|(z, r^2)
/// (no Condon-Shortley phase; Pi_l^m from the associated Legendre function).
const std::vector<double>& cart2pure(int l);

}  // namespace liberi::detail
