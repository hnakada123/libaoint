// SPDX-License-Identifier: Apache-2.0

// rys_cheb_coeffs.hpp
//
// Declarations for the auto-generated Chebyshev-coefficient table used by
// the Rys-quadrature engine.  The bodies live in rys_cheb_coeffs.cpp,
// produced by `tools/rys/rys_chebyshev --codegen=cpp --Msub=154` and embedded in .rodata
// at link time (no runtime file I/O).
//
// Layout
// ------
//   T_MAX_TABLE [(N_MAX+1) * N_MAX]   integer T_MAX (Hermite-asymptotic
//                                     branch threshold)  -- (N, alpha-1)
//   R2_HERMITE  [(N_MAX+1) * N_MAX]   r_alpha^2  for Hermite branch
//   W_HERMITE   [(N_MAX+1) * N_MAX]   w_alpha    for Hermite branch
//
// Variable-length Chebyshev coefficients are stored flat:
//   OFF_U[(N * N_MAX + (alpha-1)) * (M_SUB+1) + i]   -- prefix sum
//   DAT_U[OFF_U[...]]                                 -- coefficients
// Same for W.  P+1 = end - start; the actual P_min may differ per
// (N, alpha, sub-interval).

#pragma once
#include <cstddef>
#include <cstdlib>

namespace libaoint::engine::rys::cheb {

inline constexpr int N_MAX = 13;
inline constexpr int M_SUB = 154;
inline constexpr int OFF_ROW = M_SUB + 1;     // per (N, alpha) row length

extern const int    T_MAX_TABLE[(N_MAX + 1) * N_MAX];
extern const double R2_HERMITE [(N_MAX + 1) * N_MAX];
extern const double W_HERMITE  [(N_MAX + 1) * N_MAX];

extern const int    OFF_U[(N_MAX + 1) * N_MAX * (M_SUB + 1)];
extern const int    OFF_W[(N_MAX + 1) * N_MAX * (M_SUB + 1)];

extern const std::size_t DAT_U_LEN;
extern const std::size_t DAT_W_LEN;
extern const double DAT_U[];
extern const double DAT_W[];

// ------------------------------------------------------------------------
// Inline accessors
// ------------------------------------------------------------------------
// Hermite asymptotic branch (T >= T_MAX): take r^2 and w from the small
// fixed tables.
inline int    tmax(int N, int alpha)   { return T_MAX_TABLE[N * N_MAX + (alpha - 1)]; }
inline double r2  (int N, int alpha)   { return R2_HERMITE [N * N_MAX + (alpha - 1)]; }
inline double wH  (int N, int alpha)   { return W_HERMITE  [N * N_MAX + (alpha - 1)]; }

// Chebyshev branch (T < T_MAX): variable-length coefficients per
// (N, alpha, sub-interval i in 1..M_SUB).
inline int   off_u_begin(int N, int alpha, int i) { return OFF_U[(N * N_MAX + (alpha - 1)) * OFF_ROW + (i - 1)]; }
inline int   off_u_end  (int N, int alpha, int i) { return OFF_U[(N * N_MAX + (alpha - 1)) * OFF_ROW +  i     ]; }
inline int   off_w_begin(int N, int alpha, int i) { return OFF_W[(N * N_MAX + (alpha - 1)) * OFF_ROW + (i - 1)]; }
inline int   off_w_end  (int N, int alpha, int i) { return OFF_W[(N * N_MAX + (alpha - 1)) * OFF_ROW +  i     ]; }

inline const double* coeffs_u(int N, int alpha, int i) { return DAT_U + off_u_begin(N, alpha, i); }
inline const double* coeffs_w(int N, int alpha, int i) { return DAT_W + off_w_begin(N, alpha, i); }
inline int           coeffs_u_len(int N, int alpha, int i) { return off_u_end(N, alpha, i) - off_u_begin(N, alpha, i); }
inline int           coeffs_w_len(int N, int alpha, int i) { return off_w_end(N, alpha, i) - off_w_begin(N, alpha, i); }

}  // namespace libaoint::engine::rys::cheb
