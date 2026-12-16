// SPDX-License-Identifier: Apache-2.0

#include "libaoint/shellpair.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace libaoint {

ShellPair::ShellPair(std::size_t max_nprim)
{
    primpairs.reserve(checked_square(max_nprim));
}

void ShellPair::reset() noexcept
{
    primpairs.clear();
    AB[0] = AB[1] = AB[2] = 0;
    ln_prec = std::numeric_limits<real_t>::lowest();
    screening_method_ = ScreeningMethod::Invalid;
}

void ShellPair::resize(std::size_t max_nprim)
{
    const std::size_t n = checked_square(max_nprim);
    if (n > primpairs.size()) primpairs.resize(n);
}

void ShellPair::init_non_schwarz(
    const Shell& s1,
    const Shell& s2,
    real_t ln_prec_,
    ScreeningMethod screening_method)
{
    if (screening_method != ScreeningMethod::Original &&
        screening_method != ScreeningMethod::Conservative) {
        throw std::invalid_argument(
            "libaoint::ShellPair: ScreeningMethod::Schwarz and ::SchwarzInf need a "
            "Schwarz factor evaluator; without one use Original or Conservative");
    }
    const bool conservative = screening_method == ScreeningMethod::Conservative;
    const real_t ln_npair =
        conservative
            ? std::log(static_cast<real_t>(s1.nprim()) * static_cast<real_t>(s2.nprim()))
            : real_t(0);
    build(s1, s2, ln_prec_, screening_method,
          [&](std::size_t p1, std::size_t p2, real_t decay, real_t inv_exp_sum,
              const real_t* P, real_t& nonsph) {
              real_t ln_scr = decay + max_ln_coeff(s1, p1) + max_ln_coeff(s2, p2);
              if (conservative) {
                  nonsph = polynomial_factor(s1, s2, P, inv_exp_sum);
                  ln_scr += std::log(prefactor() * inv_exp_sum) +
                            std::log(std::max(nonsph, real_t(1))) +
                            ln_npair;
              }
              return ln_scr;
          });
}

ShellPair::real_t ShellPair::max_ln_scr_estimate(
    const Shell& s1, const Shell& s2, real_t AB2, bool conservative) noexcept
{
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    real_t best = std::numeric_limits<real_t>::lowest();
    if (n1 == 0 || n2 == 0) return best;

    if (!conservative) {
        for (std::size_t p1 = 0; p1 < n1; ++p1) {
            const real_t c1 = max_ln_coeff(s1, p1);
            const real_t a1 = s1.alpha[p1];
            for (std::size_t p2 = 0; p2 < n2; ++p2) {
                const real_t c2 = max_ln_coeff(s2, p2);
                const real_t a2 = s2.alpha[p2];
                const real_t sum = a1 + a2;
                if (!(sum > real_t(0))) continue;
                best = std::max(best, -a1 * a2 / sum * AB2 + c1 + c2);
            }
        }
        return best;
    }

    const real_t factorials = pair_am_factorials(s1, s2);
    const int l1 = shell_max_am(s1);
    const int l2 = shell_max_am(s2);
    const real_t ln_npair = std::log(static_cast<real_t>(n1) * static_cast<real_t>(n2));
    const bool one_centre = (AB2 == real_t(0));
    for (std::size_t p1 = 0; p1 < n1; ++p1) {
        const real_t exp1 = s1.alpha[p1];
        const real_t c1 = max_ln_coeff(s1, p1);
        for (std::size_t p2 = 0; p2 < n2; ++p2) {
            const real_t exp2 = s2.alpha[p2];
            const real_t exp_sum = exp1 + exp2;
            if (!(exp_sum > real_t(0))) continue;
            const real_t inv_exp_sum = real_t(1) / exp_sum;
            const real_t decay = -exp1 * exp2 * inv_exp_sum * AB2;
            real_t P[3];
            for (int k = 0; k < 3; ++k) {
                P[k] = one_centre ? s1.O[static_cast<std::size_t>(k)]
                                  : (exp1 * s1.O[static_cast<std::size_t>(k)] +
                                     exp2 * s2.O[static_cast<std::size_t>(k)]) *
                                        inv_exp_sum;
            }
            const real_t nonsph =
                polynomial_factor_precomp(s1, s2, l1, l2, factorials, P, inv_exp_sum);
            const real_t ln_scr =
                decay + c1 + max_ln_coeff(s2, p2) +
                std::log(prefactor() * inv_exp_sum) +
                std::log(std::max(nonsph, real_t(1))) +
                ln_npair;
            if (!std::isnan(ln_scr)) {
                best = std::max(best, ln_scr);
            }
        }
    }
    return best;
}

void ShellPair::validate_inputs(const Shell& s1, const Shell& s2, real_t ln_prec_)
{
    if (std::isnan(ln_prec_)) {
        throw std::invalid_argument("libaoint::ShellPair: ln_prec must not be NaN");
    }
    auto check_shell = [](const Shell& s) {
        if (s.alpha.size() > max_shell_nprim) {
            throw std::invalid_argument(
                "libaoint::ShellPair: shell primitive count exceeds max_shell_nprim");
        }
        if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
            throw std::invalid_argument("libaoint::ShellPair: shell center must be finite");
        }
        for (const real_t a : s.alpha) {
            if (!(a >= real_t(0)) || !std::isfinite(a)) {
                throw std::invalid_argument(
                    "libaoint::ShellPair: primitive exponents must be finite and non-negative");
            }
        }
        for (const auto& c : s.contr) {
            if (c.l < 0 || c.l > max_shell_am) {
                throw std::invalid_argument(
                    "libaoint::ShellPair: angular momentum out of valid range");
            }
            for (const real_t coef : c.coeff) {
                if (!std::isfinite(coef)) {
                    throw std::invalid_argument(
                        "libaoint::ShellPair: contraction coefficients must be finite");
                }
            }
        }
    };
    check_shell(s1);
    check_shell(s2);
}

std::size_t ShellPair::checked_square(std::size_t n)
{
    if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
        throw std::overflow_error("libaoint::ShellPair: max_nprim^2 size overflow");
    }
    return n * n;
}

int ShellPair::shell_max_am(const Shell& s) noexcept
{
    int l = 0;
    for (const auto& c : s.contr) l = std::max(l, c.l);
    return l;
}

ShellPair::real_t ShellPair::pair_am_factorials(const Shell& s1, const Shell& s2) noexcept
{
    const int l1 = shell_max_am(s1);
    const int l2 = shell_max_am(s2);
    real_t factorials = 1;
    for (int k = 2; k <= l1; ++k) factorials *= k;
    for (int k = 2; k <= l2; ++k) factorials *= k;
    return factorials;
}

ShellPair::real_t ShellPair::polynomial_factor_precomp(
    const Shell& s1, const Shell& s2,
    int l1, int l2, real_t factorials,
    const real_t* P, real_t inv_exp_sum) noexcept
{
    real_t max_PA = 0, max_PB = 0;
    for (int k = 0; k < 3; ++k) {
        max_PA = std::max(max_PA, std::abs(P[k] - s1.O[k]));
        max_PB = std::max(max_PB, std::abs(P[k] - s2.O[k]));
    }
    return std::max(std::pow(max_PA, l1) * std::pow(max_PB, l2),
                    factorials * std::pow(inv_exp_sum, l1 + l2));
}

ShellPair::real_t ShellPair::polynomial_factor(
    const Shell& s1, const Shell& s2, const real_t* P, real_t inv_exp_sum) noexcept
{
    return polynomial_factor_precomp(
        s1, s2, shell_max_am(s1), shell_max_am(s2),
        pair_am_factorials(s1, s2), P, inv_exp_sum);
}

}  // namespace libaoint
