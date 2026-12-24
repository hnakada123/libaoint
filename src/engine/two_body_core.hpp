// SPDX-License-Identifier: Apache-2.0

#pragma once

// General isotropic two-body kernel definitions (`TwoBodyKernel`) and core
// integral evaluators G_n(rho, T) (Coulomb / Boys, erf, Gaussian geminals,
// delta, r12, Yukawa, Slater) for both scalar and 4-lane SIMD paths.

#include "pod_tables.hpp"
#include "simd.hpp"

#include <cstddef>
#include <vector>

namespace libaoint::engine {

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

// G[n] = G_n(T) of the whole kernel for n = 0..nmax.
void kernel_core_integrals(const TwoBodyKernel& kernel, double rho, double T, int nmax,
                           double* G);

// Read-only view of the Chebyshev `erfcx` tables compiled into `two_body_core.cpp`,
// shared with the GPU table bridge without duplicating `.inc` static data.
struct ErfcxTableView {
    const double* grid_cheb = nullptr;
    std::size_t grid_doubles = 0;
    const double* asymp_cheb = nullptr;
    std::size_t asymp_doubles = 0;
};

ErfcxTableView erfcx_table_view() noexcept;

// 4-lane SIMD variant used by generated PH+MD kernels.
void kernel_core_integrals_phmd4(const TwoBodyKernel& kernel, Vec4d rho_v, Vec4d T_v,
                                 int nmax, Vec4d* __restrict__ F_out);

}  // namespace libaoint::engine
