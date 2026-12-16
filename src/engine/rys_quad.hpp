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

namespace libaoint::engine::rys {

// Maximum angular momentum supported by the Direct Rys backend (i shells)
// and matching maximum quadrature order (matches rys::cheb::N_MAX).
inline constexpr int L_MAX = 6;                    // i shells supported
inline constexpr int LSUM_MAX = 4 * L_MAX;         // 24
inline constexpr int N_RYS_MAX = LSUM_MAX / 2 + 1; // 13
inline constexpr int N_MAX = N_RYS_MAX;

// Primitive-pair data for contracted Rys evaluation.
// For a pair (x, y):
//   zeta      = exponent sum
//   center    = weighted product center P or Q
//   exp_scale = exp(-ax*ay/zeta * |X - Y|^2)
struct PrimitivePairData {
    double zeta = 0.0;
    double inv_zeta = 0.0;
    double center[3]{};
    double exp_scale = 0.0;
};

// Primitive-pair data plus its contraction coefficient and primitive exponents
// (used by the Direct Rys derivative evaluators).
struct PrimitivePairContraction {
    PrimitivePairData pair;
    double coef = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

// Compute t_alpha^2 and W_alpha for alpha = 1..N at the given T.
//
// N: Rys quadrature order, 1 <= N <= N_MAX.
// T: parameter, >= 0.  Typically T = rho * |P - Q|^2.
// t2_out, W_out: arrays of length >= N (1-indexed alpha is at index 0..N-1).
void roots_weights(int N, double T, double* t2_out, double* W_out);

// Direct entry point to the built-in Chebyshev/Hermite evaluator, allowing
// link-time diagnostic overrides of `roots_weights` (compiled with
// `-DLIBAOINT_OMIT_RYS_ROOTS_WEIGHTS_WRAPPER`) without `#include "rys_quad.cpp"`.
void roots_weights_builtin(int N, double T, double* t2_out, double* W_out);

}  // namespace libaoint::engine::rys
