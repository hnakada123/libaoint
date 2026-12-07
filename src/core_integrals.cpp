// SPDX-License-Identifier: Apache-2.0
//
// Core integrals of the two-body kernels for the public evaluators of
// libaoint/boys.h (TennoGmEval, GaussianGmEval, GenericGmEval).  The core
// integrals themselves are implemented in the engine layer
// (engine/two_body_core.{hpp,cpp}); Gaussian-sum Slater fits live in slater_fit.cpp.

#include "libaoint/boys.h"

#include "engine/two_body_core.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace libaoint::detail {

namespace {

using engine::KernelKind;
using engine::KernelTerm;
using engine::TwoBodyKernel;

void check_arguments(double rho, double T, int mmax)
{
    if (!(rho > 0.0) || !std::isfinite(rho) || !(T >= 0.0) || !std::isfinite(T) ||
        mmax < 0 || mmax > boys_max_m) {
        throw std::invalid_argument(
            "libaoint: core integrals need finite rho > 0, T >= 0 and 0 <= m <= 128");
    }
}

void evaluate(KernelKind kind, double param, double rho, double T, int mmax, double* G)
{
    check_arguments(rho, T, mmax);
    static thread_local TwoBodyKernel kernel{{KernelTerm{}}};
    kernel.terms.resize(1);
    kernel.terms[0] = KernelTerm{kind, 1.0, param};
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

}  // namespace

void yukawa_core_integrals(double zeta, double rho, double T, int mmax, double* G)
{
    if (!(zeta >= 0.0) || !std::isfinite(zeta)) {
        throw std::invalid_argument("libaoint: the Yukawa kernel needs finite zeta >= 0");
    }
    evaluate(KernelKind::yukawa, zeta, rho, T, mmax, G);
}

void slater_core_integrals(double zeta, double rho, double T, int mmax, double* G)
{
    if (!(zeta >= 0.0) || !std::isfinite(zeta)) {
        throw std::invalid_argument("libaoint: the Slater kernel needs finite zeta >= 0");
    }
    evaluate(KernelKind::slater, zeta, rho, T, mmax, G);
}

void geminal_core_integrals(int k, std::size_t n, const double* exponents,
                            const double* coefficients, double rho, double T, int mmax,
                            double* G)
{
    check_arguments(rho, T, mmax);
    if (k != -1 && k != 0 && k != 2) {
        throw std::invalid_argument("libaoint: Gaussian geminal kernels r12^k need k = -1, 0 or 2");
    }
    const KernelKind kind = k == -1  ? KernelKind::gaussian_coulomb
                            : k == 0 ? KernelKind::gaussian
                                     : KernelKind::r2_gaussian;
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(exponents[i] >= 0.0) || !std::isfinite(exponents[i]) ||
            !std::isfinite(coefficients[i])) {
            throw std::invalid_argument(
                "libaoint: Gaussian geminals need finite exponents >= 0 and finite coefficients");
        }
        kernel.terms[i] = KernelTerm{kind, coefficients[i], exponents[i]};
    }
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

void delta_core_integrals(double rho, double T, int mmax, double* G)
{
    evaluate(KernelKind::delta, 0.0, rho, T, mmax, G);
}

void r12_core_integrals(double rho, double T, int mmax, double* G)
{
    evaluate(KernelKind::r12, 0.0, rho, T, mmax, G);
}

void erfx_coulomb_core_integrals(double omega, double lambda, double sigma, double rho, double T,
                                 int mmax, double* G)
{
    check_arguments(rho, T, mmax);
    if (!(omega >= 0.0) || !std::isfinite(lambda) || !std::isfinite(sigma)) {
        throw std::invalid_argument(
            "libaoint: erf kernels need omega >= 0 and finite lambda, sigma");
    }
    // (lambda erf + sigma erfc) / r = ((lambda - sigma) erf + sigma) / r
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(2);
    kernel.terms[0] = KernelTerm{KernelKind::erf_coulomb, lambda - sigma, omega};
    kernel.terms[1] = KernelTerm{KernelKind::coulomb, sigma, 0.0};
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

}  // namespace libaoint::detail
