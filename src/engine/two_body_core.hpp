// SPDX-License-Identifier: Apache-2.0

#pragma once

// General isotropic two-body kernel definitions (`TwoBodyKernel`) and core
// integral evaluators G_n(rho, T) (Coulomb / Boys, erf, Gaussian geminals,
// delta, r12, Yukawa, Slater) for both scalar and 4-lane SIMD paths.

#include "simd.hpp"

#include <vector>

namespace libaoint::engine {

// g(r) of one term of a kernel; `param` is omega, gamma or zeta.
enum class KernelKind {
    coulomb,           // 1 / r
    erf_coulomb,       // erf(omega r) / r
    gaussian,          // exp(-gamma r^2)
    gaussian_coulomb,  // exp(-gamma r^2) / r
    r2_gaussian,       // r^2 exp(-gamma r^2)
    delta,             // delta(r), the three-dimensional delta function
    r12,               // r
    yukawa,            // exp(-zeta r) / r
    slater,            // exp(-zeta r)
};

struct KernelTerm {
    KernelKind kind = KernelKind::coulomb;
    double coef = 1.0;
    double param = 0.0;
};

// g(r12) = sum of coef * (term).
struct TwoBodyKernel {
    std::vector<KernelTerm> terms;
};

// ---------------------------------------------------------------------------
// Core integrals.  For two spherical Gaussian charge distributions with
// exponents p and q at distance R, rho = p q / (p + q) and T = rho R^2,
//     int int exp(-p r1P^2) exp(-q r2Q^2) g(r12)
//         = 2 pi^(5/2) / (p q sqrt(p + q)) * G_0(T),
// and G_n(T) = (-d/dT)^n G_0(T).  For the Coulomb kernel G_n is the Boys
// function F_n.
// ---------------------------------------------------------------------------

// F[m] = F_m(T) for m = 0..mmax; T >= 0, any mmax >= 0.
void boys_core_integrals(double T, int mmax, double* F);

// G[m + 1] = G_m(T, U) for m = -1..mmax, where
//     G_m(T, U) = int_0^1 t^(2m) exp(-T t^2 + U (1 - 1/t^2)) dt;
// T >= 0, U > 0.  The Yukawa kernel exp(-zeta r)/r has G_n = G_n(T, U) with
// U = zeta^2 / (4 rho), the Slater kernel exp(-zeta r) has
// (zeta / (2 rho)) (G_(n-1) - G_n).
void yukawa_core_integrals(double T, double U, int mmax, double* G);

// G[n] = G_n(T) of the whole kernel for n = 0..nmax.
void kernel_core_integrals(const TwoBodyKernel& kernel, double rho, double T, int nmax,
                           double* G);

// 4-lane SIMD variant used by generated PH+MD kernels.
void kernel_core_integrals_phmd4(const TwoBodyKernel& kernel, Vec4d rho_v, Vec4d T_v,
                                 int nmax, Vec4d* __restrict__ F_out);

}  // namespace libaoint::engine
