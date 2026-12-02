// SPDX-License-Identifier: Apache-2.0

// rys_quad.hpp
//
// Public interface to the Rys-quadrature engine.  For an order-N quadrature
// (N = 1..13) and parameter T >= 0, returns the N positive squared roots
// t_alpha^2 in (0, 1) and the corresponding weights W_alpha.
//
// Internally branches per-alpha:
//   - T >= T_MAX[N][alpha]:  Hermite-asymptotic formula (eqs 130, 124, 140).
//   - T <  T_MAX[N][alpha]:  P-th degree Chebyshev interpolation evaluated
//                            by Clenshaw recurrence; coefficients from
//                            rys_cheb_coeffs.{hpp,cpp}.
//
// Both branches return values that agree with the exact direct-Newton
// reference to within double-precision machine epsilon (DBL_EPSILON).
//
// Caller-provided arrays t2_out and W_out must have at least N elements.

#pragma once

namespace gtoint::engine::rys {

// Maximum supported quadrature order (matches rys::cheb::N_MAX).
inline constexpr int N_MAX = 13;

// Compute t_alpha^2 and W_alpha for alpha = 1..N at the given T.
//
// N: Rys quadrature order, 1 <= N <= N_MAX.
// T: parameter, >= 0.  Typically T = rho * |P - Q|^2.
// t2_out, W_out: arrays of length >= N (1-indexed alpha is at index 0..N-1).
void roots_weights(int N, double T, double* t2_out, double* W_out);

// Fixed-order low-L helpers used by the specialized s/p primitive kernels.
void roots_weights_1(double T, double* t2_out, double* W_out);
void roots_weights_2(double T, double* t2_out, double* W_out);
void roots_weights_3(double T, double* t2_out, double* W_out);

}  // namespace gtoint::engine::rys
