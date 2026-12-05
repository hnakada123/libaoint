// SPDX-License-Identifier: Apache-2.0
//
// Core integrals of the two-body kernels for the public evaluators of
// gtoint/boys.h (TennoGmEval, GaussianGmEval, GenericGmEval), and the two
// representations of a Slater function by Gaussians.  The core integrals
// themselves are those of the engine's general path (engine/md_general.cpp).

#include "gtoint/boys.h"

#include "engine/md_general.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gtoint::detail {

namespace {

using engine::KernelKind;
using engine::KernelTerm;
using engine::TwoBodyKernel;

void check_arguments(double rho, double T, int mmax)
{
    if (!(rho > 0.0) || !(T >= 0.0) || mmax < 0 || mmax > boys_max_m) {
        throw std::invalid_argument(
            "gtoint: core integrals need rho > 0, T >= 0 and 0 <= m <= 128");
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
    if (!(zeta >= 0.0)) throw std::invalid_argument("gtoint: the Yukawa kernel needs zeta >= 0");
    evaluate(KernelKind::yukawa, zeta, rho, T, mmax, G);
}

void slater_core_integrals(double zeta, double rho, double T, int mmax, double* G)
{
    if (!(zeta >= 0.0)) throw std::invalid_argument("gtoint: the Slater kernel needs zeta >= 0");
    evaluate(KernelKind::slater, zeta, rho, T, mmax, G);
}

void geminal_core_integrals(int k, std::size_t n, const double* exponents,
                            const double* coefficients, double rho, double T, int mmax,
                            double* G)
{
    check_arguments(rho, T, mmax);
    if (k != -1 && k != 0 && k != 2) {
        throw std::invalid_argument("gtoint: Gaussian geminal kernels r12^k need k = -1, 0 or 2");
    }
    const KernelKind kind = k == -1  ? KernelKind::gaussian_coulomb
                            : k == 0 ? KernelKind::gaussian
                                     : KernelKind::r2_gaussian;
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(exponents[i] >= 0.0)) {
            throw std::invalid_argument("gtoint: Gaussian geminals need exponents >= 0");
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
    if (!(omega >= 0.0)) throw std::invalid_argument("gtoint: erf kernels need omega >= 0");
    // (lambda erf + sigma erfc) / r = ((lambda - sigma) erf + sigma) / r
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(2);
    kernel.terms[0] = KernelTerm{KernelKind::erf_coulomb, lambda - sigma, omega};
    kernel.terms[1] = KernelTerm{KernelKind::coulomb, sigma, 0.0};
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

// ---------------------------------------------------------------------------
// exp(-zeta r) as an integral over Gaussians,
//     exp(-zeta r) = zeta / (2 sqrt(pi)) int_0^inf t^(-3/2) exp(-zeta^2 / (4 t)) exp(-t r^2) dt
//                  = zeta / (2 sqrt(pi)) int exp(-s/2 - zeta^2 exp(-s) / 4 - r^2 exp(s)) ds,
// discretized by the trapezoidal rule in s = ln t.  The integrand is analytic
// in the strip |Im s| < pi/2, so the rule with step h is in error by about
// exp(-pi^2 / h); the ends are cut where the neglected tails are below eps:
//   * small exponents: the tail below s is at most erfc(zeta exp(-s/2) / 2)
//     for every r;
//   * large exponents: the tail above s is at most
//     zeta / (2 sqrt(pi)) exp(-s/2) min(2, exp(-lo^2 e^s) / (lo^2 e^s))
//     for r >= lo.
// ---------------------------------------------------------------------------
std::vector<std::pair<double, double>> slater_as_gaussians(double zeta, double lo, double hi,
                                                           double eps)
{
    if (!(zeta > 0.0) || !(lo >= 0.0) || !(hi >= lo) || !(eps > 0.0) || !(eps < 1.0)) {
        throw std::invalid_argument(
            "gtoint: fit_slater needs zeta > 0, 0 <= lo <= hi and 0 < eps < 1");
    }
    const double pi = std::acos(-1.0);
    const double prefactor = zeta / (2.0 * std::sqrt(pi));
    const double h = pi * pi / (std::log(1.0 / eps) + 4.0);
    const double tail = 0.25 * eps;

    long first = 0;
    while (std::erfc(0.5 * zeta * std::exp(-0.5 * (static_cast<double>(first) * h))) > tail) --first;
    while (std::erfc(0.5 * zeta * std::exp(-0.5 * (static_cast<double>(first + 1) * h))) <= tail) {
        ++first;
    }
    const auto upper_tail = [&](long k) {
        const double s = static_cast<double>(k) * h;
        const double x = lo * lo * std::exp(s);
        const double decay = x > 0.0 ? std::min(2.0, std::exp(-x) / x) : 2.0;
        return prefactor * std::exp(-0.5 * s) * decay;
    };
    long last = std::max(first, 0L);
    while (upper_tail(last) > tail) ++last;

    std::vector<std::pair<double, double>> gaussians;
    gaussians.reserve(static_cast<std::size_t>(last - first + 1));
    for (long k = first; k <= last; ++k) {
        const double s = static_cast<double>(k) * h;
        const double coefficient =
            h * prefactor * std::exp(-0.5 * s - 0.25 * zeta * zeta * std::exp(-s));
        gaussians.emplace_back(std::exp(s), coefficient);
    }
    return gaussians;
}

// ---------------------------------------------------------------------------
// Least-squares fit of -exp(-zeta x) / zeta by n Gaussians.
// ---------------------------------------------------------------------------
namespace {

// Minimizes |A y - b| for the rows x cols matrix A (row-major, overwritten)
// by Householder reflections; b is overwritten, y has `cols` elements.
// Columns that turn out linearly dependent get y = 0.
void least_squares(std::vector<double>& A, std::vector<double>& b, std::size_t rows,
                   std::size_t cols, std::vector<double>& y)
{
    std::vector<double> diagonal(cols, 0.0);
    double largest = 0.0;
    for (std::size_t j = 0; j < cols; ++j) {
        double norm2 = 0.0;
        for (std::size_t i = j; i < rows; ++i) norm2 += A[i * cols + j] * A[i * cols + j];
        const double norm = std::sqrt(norm2);
        if (norm == 0.0) continue;
        const double alpha = A[j * cols + j] > 0.0 ? -norm : norm;
        // v = column - alpha e_j, kept in the column; H = 1 - 2 v v^T / (v^T v)
        A[j * cols + j] -= alpha;
        const double vtv = norm2 - alpha * (A[j * cols + j] + alpha) ;
        if (vtv > 0.0) {
            for (std::size_t c = j + 1; c < cols; ++c) {
                double dot = 0.0;
                for (std::size_t i = j; i < rows; ++i) dot += A[i * cols + j] * A[i * cols + c];
                const double f = dot / vtv;
                for (std::size_t i = j; i < rows; ++i) A[i * cols + c] -= f * A[i * cols + j];
            }
            double dot = 0.0;
            for (std::size_t i = j; i < rows; ++i) dot += A[i * cols + j] * b[i];
            const double f = dot / vtv;
            for (std::size_t i = j; i < rows; ++i) b[i] -= f * A[i * cols + j];
        }
        diagonal[j] = alpha;
        largest = std::max(largest, std::abs(alpha));
    }
    y.assign(cols, 0.0);
    for (std::size_t jj = cols; jj-- > 0;) {
        if (std::abs(diagonal[jj]) <= 1e-14 * largest) continue;
        double sum = b[jj];
        for (std::size_t c = jj + 1; c < cols; ++c) sum -= A[jj * cols + c] * y[c];
        y[jj] = sum / diagonal[jj];
    }
}

struct SlaterFit {
    std::vector<double> x2;      // squares of the grid points
    std::vector<double> sqrt_w;  // square roots of the weights
    std::vector<double> target;  // sqrt(w) * (-exp(-zeta x) / zeta)

    // the best coefficients for the exponents exp(b) and the weighted error
    double project(const std::vector<double>& b, std::vector<double>& c) const
    {
        const std::size_t n = b.size();
        const std::size_t m = x2.size();
        std::vector<double> A(m * n), rhs(target);
        for (std::size_t i = 0; i < n; ++i) {
            const double a = std::exp(b[i]);
            for (std::size_t k = 0; k < m; ++k) A[k * n + i] = sqrt_w[k] * std::exp(-a * x2[k]);
        }
        least_squares(A, rhs, m, n, c);
        return error(b, c);
    }

    double error(const std::vector<double>& b, const std::vector<double>& c) const
    {
        double sum = 0.0;
        for (std::size_t k = 0; k < x2.size(); ++k) {
            double value = -target[k];
            for (std::size_t i = 0; i < b.size(); ++i) {
                value += sqrt_w[k] * c[i] * std::exp(-std::exp(b[i]) * x2[k]);
            }
            sum += value * value;
        }
        return sum;
    }

    // Levenberg-Marquardt in (c, b = ln a), the coefficients re-optimized
    // after every step; returns whether it converged
    bool minimize(std::vector<double>& b, std::vector<double>& c) const
    {
        const std::size_t n = b.size();
        const std::size_t m = x2.size();
        const std::size_t p = 2 * n;
        double err = project(b, c);
        double damping = 1e-3;
        std::vector<double> J((m + p) * p), rhs(m + p), step, trial_b(n), trial_c(n);
        std::vector<double> column_scale(p);
        for (int iteration = 0; iteration < 2000; ++iteration) {
            // the Jacobian and the residual
            std::vector<double> jac(m * p), residual(m);
            for (std::size_t k = 0; k < m; ++k) {
                double value = -target[k];
                for (std::size_t i = 0; i < n; ++i) {
                    const double a = std::exp(b[i]);
                    const double g = sqrt_w[k] * std::exp(-a * x2[k]);
                    jac[k * p + i] = g;
                    jac[k * p + n + i] = -c[i] * a * x2[k] * g;
                    value += c[i] * g;
                }
                residual[k] = value;
            }
            double gradient = 0.0;
            for (std::size_t j = 0; j < p; ++j) {
                double dot = 0.0, norm2 = 0.0;
                for (std::size_t k = 0; k < m; ++k) {
                    dot += jac[k * p + j] * residual[k];
                    norm2 += jac[k * p + j] * jac[k * p + j];
                }
                column_scale[j] = std::sqrt(norm2);
                if (norm2 > 0.0) gradient = std::max(gradient, std::abs(dot) / std::sqrt(norm2));
            }
            // residual orthogonal to the tangent space to rounding accuracy
            if (gradient <= 1e-12 * std::max(std::sqrt(err), 1e-30)) return true;

            bool improved = false;
            for (int attempt = 0; attempt < 60; ++attempt) {
                // [J; sqrt(damping) D] step = [-residual; 0]
                std::fill(J.begin(), J.end(), 0.0);
                std::copy(jac.begin(), jac.end(), J.begin());
                for (std::size_t k = 0; k < m; ++k) rhs[k] = -residual[k];
                for (std::size_t j = 0; j < p; ++j) {
                    J[(m + j) * p + j] = std::sqrt(damping) * column_scale[j];
                    rhs[m + j] = 0.0;
                }
                least_squares(J, rhs, m + p, p, step);
                bool usable = true;
                for (std::size_t i = 0; i < n; ++i) {
                    trial_b[i] = b[i] + step[n + i];
                    if (!std::isfinite(trial_b[i]) || std::abs(step[n + i]) > 3.0) usable = false;
                }
                if (usable) {
                    const double trial = project(trial_b, trial_c);
                    if (std::isfinite(trial) && trial < err) {
                        const double gain = err - trial;
                        b = trial_b;
                        c = trial_c;
                        err = trial;
                        damping = std::max(damping / 5.0, 1e-12);
                        improved = true;
                        if (gain <= 1e-30 * err && damping <= 1e-12) return true;
                        break;
                    }
                }
                damping *= 4.0;
            }
            if (!improved) {
                // no step lowers the error any more: at a minimum within
                // rounding if the gradient is small, stuck otherwise
                return gradient <= 1e-7 * std::max(std::sqrt(err), 1e-30);
            }
        }
        return false;
    }
};

}  // namespace

void fit_slater_least_squares(unsigned int n, double zeta, double xmin, double xmax,
                              unsigned int npts, std::pair<double, double>* geminal)
{
    if (n == 0) return;
    if (!(zeta > 0.0) || !(xmax > xmin) || !(xmin >= 0.0) || npts < 2 * n) {
        throw std::invalid_argument("gtoint: stg_ng_fit needs zeta > 0, 0 <= xmin < xmax "
                                    "and at least 2 n grid points");
    }
    SlaterFit fit;
    fit.x2.resize(npts);
    fit.sqrt_w.resize(npts);
    fit.target.resize(npts);
    for (unsigned int k = 0; k < npts; ++k) {
        const double x = xmin + (xmax - xmin) * k / (npts - 1);
        const double x2 = x * x;
        fit.x2[k] = x2;
        fit.sqrt_w[k] = std::exp(-0.0025 * x2 * x2 * x2);  // w = exp(-0.005 x^6)
        fit.target[k] = fit.sqrt_w[k] * (-std::exp(-zeta * x) / zeta);
    }

    // one Gaussian: scan the exponent, then refine; each further Gaussian
    // starts above the largest exponent of the fit before
    std::vector<double> b(1), c(1);
    {
        double best = std::numeric_limits<double>::infinity();
        std::vector<double> trial_b(1), trial_c(1);
        for (int k = 0; k <= 120; ++k) {
            trial_b[0] = std::log(1e-4) + k * (std::log(1e4) - std::log(1e-4)) / 120.0;
            const double err = fit.project(trial_b, trial_c);
            if (err < best) {
                best = err;
                b = trial_b;
            }
        }
    }
    bool converged = fit.minimize(b, c);
    for (unsigned int size = 2; size <= n; ++size) {
        b.push_back(b.back() + std::log(6.0));
        c.push_back(0.0);
        converged = fit.minimize(b, c);
    }
    if (!converged) {
        throw std::runtime_error("gtoint: stg_ng_fit did not converge");
    }
    // by increasing exponent
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&b](std::size_t i, std::size_t j) { return b[i] < b[j]; });
    for (std::size_t i = 0; i < n; ++i) {
        geminal[i] = std::make_pair(std::exp(b[order[i]]), c[order[i]]);
    }
}

}  // namespace gtoint::detail
