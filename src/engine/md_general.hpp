// SPDX-License-Identifier: Apache-2.0
//
// Two-electron integrals over a general kernel g(r12) by the
// McMurchie-Davidson scheme, for shells of any angular momentum up to
// kGeneralMaxL.
//
// This is the engine's general path: it evaluates what the optimized
// Coulomb kernels (PH+MD, Rys) do not cover -- the Gaussian geminal, Slater,
// Yukawa, r12 and delta kernels, and Coulomb-type integrals with a shell
// beyond l = 6 (the fitting shells of 3- and 2-centre integrals).  It is
// written for generality, not speed.
//
// Conventions are those of eri_quartet.hpp: shell coefficients without the
// primitive normalization, Cartesian output in row-major (a, b, c, d) order
// with every component individually normalized.  A primitive with exponent 0
// is the constant function 1 (the unit shell of 3- and 2-centre integrals).

#pragma once

#include "md_eri.hpp"

#include <vector>

namespace gtoint::engine {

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

// Largest angular momentum of a shell of compute_quartet_general.
inline constexpr int kGeneralMaxL = 8;

// (ab|g|cd) for contracted Cartesian shells; `out` receives
// ncart(la) * ncart(lb) * ncart(lc) * ncart(ld) values.  Primitive pairs
// with |c_a N_a c_b N_b| exp(-mu |AB|^2) < precision are skipped.
void compute_quartet_general(
    const TwoBodyKernel& kernel,
    double precision,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out);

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

}  // namespace gtoint::engine
