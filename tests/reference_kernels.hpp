// SPDX-License-Identifier: Apache-2.0
//
// Quadruple-precision (__float128) core integrals of isotropic two-body
// kernels g(r12), for the reference engine of reference_eri.hpp.
//
// For a kernel g(r) and a spherical Gaussian exp(-rho |r - R|^2),
//     I(rho, R) = int exp(-rho |r - R|^2) g(r) d^3r = (2 pi / rho) G_0(T),
//     T = rho R^2,   G_n(T) = (-d/dT)^n G_0(T),
// so that the integral over two Gaussian charge distributions with exponents
// p and q is 2 pi^(5/2) / (p q sqrt(p + q)) G_0(T) with rho = p q / (p + q).
// The G_n below were derived for this file from the integral representations
// noted at each kernel and are evaluated by methods chosen to differ from
// the library's (src/engine/two_body_core.cpp): power series and erf for
// the Boys function, closed forms for the Gaussian kernels, and tanh-sinh
// quadrature of the Ten-no integrals for the Yukawa and Slater kernels (the
// library uses interpolation tables and erfcx recursions).
//
//   coulomb            1/r                G_n = F_n(T)
//   erf_coulomb        erf(w r)/r         G_n = s^(n+1/2) F_n(s T),
//                                         s = w^2 / (rho + w^2)
//   gaussian           exp(-g r^2)        G_n = a^n (rho/2pi) (pi/(rho+g))^(3/2) e^(-aT),
//                                         a = g / (rho + g)
//   gaussian_coulomb   exp(-g r^2)/r      G_n = b sum_k C(n,k) a^(n-k) e^(-aT) b^k F_k(bT),
//                                         b = rho / (rho + g)
//   r2_gaussian        r^2 exp(-g r^2)    -d/dg of the gaussian kernel
//   delta              delta^3(r)         G_n = (rho/2pi) e^(-T)
//   r12                r                  -d/dg of gaussian_coulomb at g = 0:
//                                         G_0 = [(1 + T) F_0 - T F_1] / rho
//   yukawa             exp(-z r)/r        G_n = J_n,
//   slater             exp(-z r)          G_n = (z / 2 rho) (J_(n-1) - J_n),
//       J_k(T, U) = int_0^1 t^(2k) exp(-T t^2 + U (1 - 1/t^2)) dt,  U = z^2 / (4 rho)
//       (from exp(-z r)/r = (2/sqrt(pi)) int_0^inf exp(-u^2 r^2 - z^2/(4u^2)) du
//        with t^2 = u^2 / (rho + u^2); Slater is -d/dz of Yukawa).

#pragma once

#include "reference_eri.hpp"

#include <quadmath.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace ref {

enum class KernelKind {
    coulomb,
    erf_coulomb,
    gaussian,
    gaussian_coulomb,
    r2_gaussian,
    delta,
    r12,
    yukawa,
    slater,
};

struct KernelTerm {
    KernelKind kind = KernelKind::coulomb;
    real coef = 1;
    real param = 0;  // omega, gamma or zeta
};

// g(r) = sum of coef * (term)
using Kernel = std::vector<KernelTerm>;

namespace detail {

// Nodes of the tanh-sinh rule on (0, 1): s = 1 / (1 + exp(-2u)),
// u = (pi/2) sinh(x), x = j h.  Level 0 has h = 1/8 and every j; level m > 0
// has h = 2^-(3+m) and the odd j only (the points added by halving h).
// `w` is ds/dx without the factor h.
struct TanhSinhNode {
    real s;    // abscissa
    real oms;  // 1 - s, without cancellation
    real w;
};

inline const std::vector<std::vector<TanhSinhNode>>& tanh_sinh_levels()
{
    static const std::vector<std::vector<TanhSinhNode>> levels = [] {
        const int nlevels = 10;  // h from 1/8 down to 1/4096
        const real xmax = real(4.15);  // (pi/2) sinh(4.15) = 49.8: exp(-2u) ~ 5e-44
        const real half_pi = acosq(real(-1)) / 2;
        std::vector<std::vector<TanhSinhNode>> out(static_cast<std::size_t>(nlevels));
        for (int m = 0; m < nlevels; ++m) {
            const real h = scalbnq(real(1), -(3 + m));
            const long jmax = static_cast<long>(xmax / h);
            for (long j = -jmax; j <= jmax; ++j) {
                if (m > 0 && j % 2 == 0) continue;
                const real x = j * h;
                const real u = half_pi * sinhq(x);
                const real e = expq(-2 * u);
                TanhSinhNode nd;
                nd.s = 1 / (1 + e);
                nd.oms = 1 / (1 + 1 / e);
                nd.w = 2 * half_pi * coshq(x) * nd.s * nd.oms;
                out[static_cast<std::size_t>(m)].push_back(nd);
            }
        }
        return out;
    }();
    return levels;
}

}  // namespace detail

// J[k - kmin] = int_0^1 t^(2k) exp(-T t^2 + U (1 - 1/t^2)) dt for k = kmin..kmax
// (kmin = -1 or 0; U > 0 if kmin < 0), to about 1e-29 relative.
//
// The integrand is log-concave in t with its maximum at
// t*^2 = (k + sqrt(k^2 + 4 T U)) / (2 T) (or at t = 1).  The upper limit is
// lowered to the point b where the integrand of the largest k has dropped by
// exp(-110) from its maximum, and the tanh-sinh rule is applied on (0, b)
// with h halved until two successive results agree.
inline void tenno_integrals(int kmin, int kmax, real T, real U, std::vector<real>& J)
{
    const std::size_t nk = static_cast<std::size_t>(kmax - kmin + 1);
    J.assign(nk, 0);
    auto phi = [&](real t) {  // log of the integrand for k = kmax
        return -T * t * t + U * (1 - 1 / (t * t)) + 2 * kmax * logq(t);
    };
    real b = 1;
    if (T > 0) {
        const real k = kmax;
        const real ts2 = (k + sqrtq(k * k + 4 * T * U)) / (2 * T);
        if (ts2 < 1) {
            const real ts = sqrtq(ts2);
            const real target = phi(ts) - 110;
            if (phi(real(1)) < target) {
                real lo = ts, hi = 1;
                for (int it = 0; it < 200; ++it) {
                    const real mid = (lo + hi) / 2;
                    if (phi(mid) < target) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                    if (hi - lo < hi * real(1e-6)) break;
                }
                b = hi;
            }
        }
    }
    const auto& levels = detail::tanh_sinh_levels();
    std::vector<real> sum(nk, 0), prev(nk, 0);
    for (std::size_t m = 0; m < levels.size(); ++m) {
        for (const auto& nd : levels[m]) {
            const real t = b * nd.s;
            if (t == 0) continue;
            const real omt = (b == 1) ? nd.oms : 1 - t;
            const real t2 = t * t;
            // 1 - 1/t^2 = -(1 - t)(1 + t)/t^2
            const real ex = -T * t2 - U * omt * (1 + t) / t2;
            if (ex < -11000) continue;
            real f = nd.w * expq(ex);
            if (kmin < 0) f /= t2;
            for (std::size_t k = 0; k < nk; ++k) {
                sum[k] += f;
                f *= t2;
            }
        }
        const real h = scalbnq(real(1), -(3 + static_cast<int>(m)));
        bool converged = m > 0;
        for (std::size_t k = 0; k < nk; ++k) {
            J[k] = b * h * sum[k];
            if (m > 0 && fabsq(J[k] - prev[k]) > real(1e-29) * fabsq(J[k])) converged = false;
            prev[k] = J[k];
        }
        if (converged) return;
    }
    throw std::runtime_error("ref::tenno_integrals: tanh-sinh quadrature did not converge");
}

// G[n] += coef * G_n(rho, T) of one kernel term, n = 0..nmax
inline void add_core_term(const KernelTerm& term, int nmax, real rho, real T,
                          std::vector<real>& G)
{
    const real pi = acosq(real(-1));
    const real c = term.coef;
    std::vector<real> F;
    switch (term.kind) {
    case KernelKind::coulomb: {
        boys(nmax, T, F);
        for (int n = 0; n <= nmax; ++n) G[static_cast<std::size_t>(n)] += c * F[static_cast<std::size_t>(n)];
        break;
    }
    case KernelKind::erf_coulomb: {
        const real w2 = term.param * term.param;
        const real s = w2 / (rho + w2);
        boys(nmax, s * T, F);
        real pw = sqrtq(s);
        for (int n = 0; n <= nmax; ++n) {
            G[static_cast<std::size_t>(n)] += c * pw * F[static_cast<std::size_t>(n)];
            pw *= s;
        }
        break;
    }
    case KernelKind::gaussian: {
        const real g = term.param;
        const real a = g / (rho + g);
        real v = rho / (2 * pi) * powq(pi / (rho + g), real(1.5)) * expq(-a * T);
        for (int n = 0; n <= nmax; ++n) {
            G[static_cast<std::size_t>(n)] += c * v;
            v *= a;
        }
        break;
    }
    case KernelKind::gaussian_coulomb: {
        const real g = term.param;
        const real a = g / (rho + g);
        const real b = rho / (rho + g);
        boys(nmax, b * T, F);
        const real e = expq(-a * T);
        // (-d/dT)^n [e^(-aT) F_0(bT)] = sum_k C(n,k) a^(n-k) e^(-aT) b^k F_k(bT)
        for (int n = 0; n <= nmax; ++n) {
            real sum = 0;
            real binom = 1;
            for (int k = 0; k <= n; ++k) {
                sum += binom * powq(a, n - k) * powq(b, k) * F[static_cast<std::size_t>(k)];
                binom = binom * (n - k) / (k + 1);
            }
            G[static_cast<std::size_t>(n)] += c * b * e * sum;
        }
        break;
    }
    case KernelKind::r2_gaussian: {
        const real g = term.param;
        const real a = g / (rho + g);
        const real pref = rho / (2 * pi) * powq(pi / (rho + g), real(1.5)) * expq(-a * T);
        const real c0 = real(1.5) / (rho + g);
        const real c1 = rho / ((rho + g) * (rho + g));
        // (-d/dT)^n [(c0 + c1 T) e^(-aT)] = [a^n (c0 + c1 T) - n a^(n-1) c1] e^(-aT)
        for (int n = 0; n <= nmax; ++n) {
            real v = powq(a, n) * (c0 + c1 * T);
            if (n > 0) v -= n * powq(a, n - 1) * c1;
            G[static_cast<std::size_t>(n)] += c * pref * v;
        }
        break;
    }
    case KernelKind::delta: {
        const real v = rho / (2 * pi) * expq(-T);
        for (int n = 0; n <= nmax; ++n) G[static_cast<std::size_t>(n)] += c * v;
        break;
    }
    case KernelKind::r12: {
        boys(nmax + 1, T, F);
        for (int n = 0; n <= nmax; ++n) {
            const auto ns = static_cast<std::size_t>(n);
            real v = (1 + T) * F[ns] - T * F[ns + 1] + n * F[ns];
            if (n > 0) v -= n * F[ns - 1];
            G[ns] += c * v / rho;
        }
        break;
    }
    case KernelKind::yukawa: {
        const real U = term.param * term.param / (4 * rho);
        std::vector<real> J;
        tenno_integrals(0, nmax, T, U, J);
        for (int n = 0; n <= nmax; ++n) G[static_cast<std::size_t>(n)] += c * J[static_cast<std::size_t>(n)];
        break;
    }
    case KernelKind::slater: {
        const real U = term.param * term.param / (4 * rho);
        std::vector<real> J;
        tenno_integrals(-1, nmax, T, U, J);  // J[k + 1] = J_k
        const real f = term.param / (2 * rho);
        for (int n = 0; n <= nmax; ++n) {
            const auto ns = static_cast<std::size_t>(n);
            G[ns] += c * f * (J[ns] - J[ns + 1]);
        }
        break;
    }
    }
}

// G[n] = G_n(rho, T) of the whole kernel, n = 0..nmax
inline void kernel_core(const Kernel& kernel, int nmax, real rho, real T, std::vector<real>& G)
{
    G.assign(static_cast<std::size_t>(nmax + 1), 0);
    for (const auto& term : kernel) add_core_term(term, nmax, rho, T, G);
}

// The core integrals of `kernel` in the form Engine (reference_eri.hpp) takes.
inline CoreFn make_core(Kernel kernel)
{
    return [k = std::move(kernel)](int nmax, real rho, real T, std::vector<real>& G) {
        kernel_core(k, nmax, rho, T, G);
    };
}

}  // namespace ref
