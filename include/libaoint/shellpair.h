// SPDX-License-Identifier: Apache-2.0
//
// Primitive shell-pair data, with the layout and the screening estimates of
// libint2::ShellPair.
//
// libaoint's Engine evaluates every quartet from the shells themselves; a
// ShellPair passed to Engine::compute2 is used only to skip quartets one of
// whose pairs has no significant primitive pair.  The data are nevertheless
// complete, for client code that reads them.

#pragma once

#include "libaoint/shell.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint {

/// How the primitive pairs of a ShellPair are screened.
enum class ScreeningMethod {
    /// estimate exp(-rho |AB|^2) times the largest coefficients
    Original = 0x0001,
    /// bound of the integrals over the pair: also the prefactor, the
    /// polynomial part and the number of primitive pairs
    Conservative = 0x0010,
    /// Schwarz bound over the two-norm of the primitive integrals, supplied
    /// by the caller
    Schwarz = 0x0100,
    /// Schwarz bound over the infinity-norm, supplied by the caller
    SchwarzInf = 0x1000,
    Invalid = 0x0000
};

/// The screening method new Engine and ShellPair objects use unless told
/// otherwise (ScreeningMethod::Original until changed).
ScreeningMethod default_screening_method();
void default_screening_method(ScreeningMethod screening_method);

struct ShellPair {
    using real_t = Shell::real_t;

    struct PrimPairData {
        real_t P[3] = {0, 0, 0};   ///< Gaussian product centre
        real_t K = 0;              ///< sqrt(2) pi^(5/4) exp(-rho |AB|^2) / gamma
        real_t one_over_gamma = 0; ///< 1 / (alpha1 + alpha2)
        real_t nonsph_screen_fac = 0;  ///< polynomial factor of the Conservative
                                       ///< estimate (0 for the other methods)
        real_t ln_scr = 0;         ///< natural logarithm of the screening
                                   ///< estimate; its definition depends on
                                   ///< the screening method
        int p1 = 0;                ///< primitive index on the first shell
        int p2 = 0;                ///< primitive index on the second shell
    };

    std::vector<PrimPairData> primpairs;
    real_t AB[3] = {0, 0, 0};
    real_t ln_prec = std::numeric_limits<real_t>::lowest();
    ScreeningMethod screening_method_ = ScreeningMethod::Invalid;

    ShellPair() = default;

    /// Reserves room for the pairs of two shells of `max_nprim` primitives.
    ShellPair(std::size_t max_nprim) { primpairs.reserve(checked_square(max_nprim)); }

    /// Builds the pairs with the Original or the Conservative estimate.
    template <typename Real>
    ShellPair(const Shell& s1, const Shell& s2, Real ln_prec_,
              ScreeningMethod screening_method = default_screening_method())
    {
        init(s1, s2, ln_prec_, screening_method);
    }

    /// Builds the pairs with a Schwarz estimate:
    /// schwarz_factor_evaluator(s1, p1, s2, p2) is the bound of the
    /// integrals over primitives p1 of s1 and p2 of s2.
    template <typename Real, typename SchwarzFactorEvaluator>
    ShellPair(const Shell& s1, const Shell& s2, Real ln_prec_, ScreeningMethod screening_method,
              SchwarzFactorEvaluator&& schwarz_factor_evaluator)
    {
        init(s1, s2, ln_prec_, screening_method,
             std::forward<SchwarzFactorEvaluator>(schwarz_factor_evaluator));
    }

    /// Returns to the default-constructed state (keeps the allocation).
    void reset()
    {
        primpairs.clear();
        AB[0] = AB[1] = AB[2] = 0;
        ln_prec = std::numeric_limits<real_t>::lowest();
        screening_method_ = ScreeningMethod::Invalid;
    }

    /// Makes room for max_nprim^2 pairs if there are fewer.
    void resize(std::size_t max_nprim)
    {
        const std::size_t n = checked_square(max_nprim);
        if (n > primpairs.size()) primpairs.resize(n);
    }

    /// Builds the primitive pairs of (s1, s2) whose estimate is not below
    /// exp(ln_prec_), with ScreeningMethod::Original or ::Conservative:
    ///   Original:      ln_scr = -rho |AB|^2 + ln|c1|max + ln|c2|max
    ///   Conservative:  ... + ln(sqrt(2) pi^(5/4) / gamma) + ln max(1, f)
    ///                      + ln(nprim1 nprim2)
    /// with gamma = alpha1 + alpha2, rho = alpha1 alpha2 / gamma and
    ///   f = max( max_i|PA_i|^l1 max_i|PB_i|^l2, l1! l2! / gamma^(l1+l2) ).
    /// @throw std::invalid_argument for a Schwarz method (they need the
    ///        evaluator) or ScreeningMethod::Invalid
    template <typename Real>
    void init(const Shell& s1, const Shell& s2, Real ln_prec_,
              ScreeningMethod screening_method = default_screening_method())
    {
        if (screening_method != ScreeningMethod::Original &&
            screening_method != ScreeningMethod::Conservative) {
            throw std::invalid_argument(
                "libaoint::ShellPair: ScreeningMethod::Schwarz and ::SchwarzInf need a "
                "Schwarz factor evaluator; without one use Original or Conservative");
        }
        const bool conservative = screening_method == ScreeningMethod::Conservative;
        build(s1, s2, static_cast<real_t>(ln_prec_), screening_method,
              [&](std::size_t p1, std::size_t p2, real_t decay, real_t inv_exp_sum,
                  const real_t* P, real_t& nonsph) {
                  real_t ln_scr = decay + max_ln_coeff(s1, p1) + max_ln_coeff(s2, p2);
                  if (conservative) {
                      nonsph = polynomial_factor(s1, s2, P, inv_exp_sum);
                      ln_scr += std::log(prefactor() * inv_exp_sum) +
                                std::log(std::max(nonsph, real_t(1))) +
                                std::log(static_cast<real_t>(s1.nprim() * s2.nprim()));
                  }
                  return ln_scr;
              });
    }

    /// Builds the primitive pairs with a Schwarz method:
    ///   ln_scr = ln(nprim1 nprim2 schwarz_factor_evaluator(s1, p1, s2, p2))
    ///            + ln|c1|max + ln|c2|max
    template <typename Real, typename SchwarzFactorEvaluator>
    void init(const Shell& s1, const Shell& s2, Real ln_prec_, ScreeningMethod screening_method,
              SchwarzFactorEvaluator&& schwarz_factor_evaluator)
    {
        if (screening_method != ScreeningMethod::Schwarz &&
            screening_method != ScreeningMethod::SchwarzInf) {
            // the evaluator is not needed
            init(s1, s2, ln_prec_, screening_method);
            return;
        }
        build(s1, s2, static_cast<real_t>(ln_prec_), screening_method,
              [&](std::size_t p1, std::size_t p2, real_t, real_t, const real_t*, real_t&) {
                  const real_t bound = static_cast<real_t>(schwarz_factor_evaluator(s1, p1, s2, p2));
                  return std::log(static_cast<real_t>(s1.nprim() * s2.nprim()) * bound) +
                         max_ln_coeff(s1, p1) + max_ln_coeff(s2, p2);
              });
    }

private:
    static std::size_t checked_square(std::size_t n)
    {
        if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
            throw std::overflow_error("libaoint::ShellPair: max_nprim^2 size overflow");
        }
        return n * n;
    }

    static real_t prefactor()
    {
        // sqrt(2) pi^(5/4)
        return real_t(5.9149671727956128778234784350536);
    }

    static real_t max_ln_coeff(const Shell& s, std::size_t p)
    {
        return p < s.max_ln_coeff.size() ? s.max_ln_coeff[p] : real_t(0);
    }

    static real_t polynomial_factor(const Shell& s1, const Shell& s2, const real_t* P,
                                    real_t inv_exp_sum)
    {
        int l1 = 0, l2 = 0;
        for (const auto& c : s1.contr) l1 = std::max(l1, c.l);
        for (const auto& c : s2.contr) l2 = std::max(l2, c.l);
        real_t max_PA = 0, max_PB = 0;
        for (int k = 0; k < 3; ++k) {
            max_PA = std::max(max_PA, std::abs(P[k] - s1.O[k]));
            max_PB = std::max(max_PB, std::abs(P[k] - s2.O[k]));
        }
        real_t factorials = 1;
        for (int k = 2; k <= l1; ++k) factorials *= k;
        for (int k = 2; k <= l2; ++k) factorials *= k;
        return std::max(std::pow(max_PA, l1) * std::pow(max_PB, l2),
                        factorials * std::pow(inv_exp_sum, l1 + l2));
    }

    template <typename Estimate>
    void build(const Shell& s1, const Shell& s2, real_t ln_prec_, ScreeningMethod screening_method,
               Estimate&& estimate)
    {
        primpairs.clear();
        ln_prec = ln_prec_;
        screening_method_ = screening_method;
        for (int k = 0; k < 3; ++k) AB[k] = s1.O[k] - s2.O[k];
        const real_t AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
        // two shells on one centre: the centre of every product is that centre
        // itself, which the weighted mean below would only give to rounding
        const bool one_centre = AB2 == 0;
        for (std::size_t p1 = 0; p1 < s1.alpha.size(); ++p1) {
            for (std::size_t p2 = 0; p2 < s2.alpha.size(); ++p2) {
                const real_t exp1 = s1.alpha[p1];
                const real_t exp2 = s2.alpha[p2];
                const real_t exp_sum = exp1 + exp2;
                if (!(exp_sum > real_t(0))) continue;
                const real_t inv_exp_sum = real_t(1) / exp_sum;
                // -rho |AB|^2, the exponent of the Gaussian product prefactor
                const real_t decay = -exp1 * exp2 * inv_exp_sum * AB2;
                PrimPairData d;
                for (int k = 0; k < 3; ++k) {
                    d.P[k] = one_centre ? s1.O[k]
                                        : (exp1 * s1.O[k] + exp2 * s2.O[k]) * inv_exp_sum;
                }
                d.nonsph_screen_fac = 0;
                d.ln_scr = estimate(p1, p2, decay, inv_exp_sum, d.P, d.nonsph_screen_fac);
                if (std::isnan(d.ln_scr) || d.ln_scr < ln_prec) continue;
                d.K = prefactor() * std::exp(decay) * inv_exp_sum;
                d.one_over_gamma = inv_exp_sum;
                if (p1 > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                    p2 > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw std::overflow_error("libaoint::ShellPair: primitive index exceeds int limit");
                }
                d.p1 = static_cast<int>(p1);
                d.p2 = static_cast<int>(p2);
                primpairs.push_back(d);
            }
        }
    }
};

}  // namespace libaoint
