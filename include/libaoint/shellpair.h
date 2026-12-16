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

#include "libaoint/operator_params.h"
#include "libaoint/shell.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint {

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
    explicit ShellPair(std::size_t max_nprim);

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
    void reset() noexcept;

    /// Makes room for max_nprim^2 pairs if there are fewer.
    void resize(std::size_t max_nprim);

    /// Builds the primitive pairs of (s1, s2) whose estimate is not below
    /// exp(ln_prec_), with ScreeningMethod::Original or ::Conservative.
    /// @throw std::invalid_argument for a Schwarz method (they need the
    ///        evaluator) or ScreeningMethod::Invalid
    template <typename Real>
    void init(const Shell& s1, const Shell& s2, Real ln_prec_,
              ScreeningMethod screening_method = default_screening_method())
    {
        init_non_schwarz(s1, s2, static_cast<real_t>(ln_prec_), screening_method);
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
            init(s1, s2, ln_prec_, screening_method);
            return;
        }
        build(s1, s2, static_cast<real_t>(ln_prec_), screening_method,
              [&](std::size_t p1, std::size_t p2, real_t, real_t, const real_t*, real_t&) {
                  const real_t bound = static_cast<real_t>(schwarz_factor_evaluator(s1, p1, s2, p2));
                  const real_t npair =
                      static_cast<real_t>(s1.nprim()) * static_cast<real_t>(s2.nprim());
                  return std::log(npair * bound) +
                         max_ln_coeff(s1, p1) + max_ln_coeff(s2, p2);
              });
    }

    /// Allocation-free maximum `ln_scr` across all primitive pairs of `(s1, s2)`
    /// for `ScreeningMethod::Original` (`conservative == false`) or
    /// `ScreeningMethod::Conservative` (`conservative == true`), sharing the
    /// exact formula of `ShellPair::init()`.
    static real_t max_ln_scr_estimate(
        const Shell& s1, const Shell& s2, real_t AB2, bool conservative) noexcept;

private:
    void init_non_schwarz(
        const Shell& s1, const Shell& s2, real_t ln_prec_, ScreeningMethod screening_method);

    static std::size_t checked_square(std::size_t n);

    static constexpr real_t prefactor() noexcept
    {
        // sqrt(2) pi^(5/4)
        return real_t(5.9149671727956128778234784350536);
    }

    static real_t max_ln_coeff(const Shell& s, std::size_t p) noexcept
    {
        if (s.max_ln_coeff.size() == s.alpha.size() && p < s.max_ln_coeff.size()) [[likely]] {
            return s.max_ln_coeff[p];
        }
        if (s.contr.empty()) return real_t(0);
        real_t m = 0;
        bool any = false;
        for (const auto& c : s.contr) {
            if (p < c.coeff.size()) {
                m = std::max(m, std::abs(c.coeff[p]));
                any = true;
            }
        }
        if (!any) return real_t(0);
        return m > 0 ? std::log(m) : -std::numeric_limits<real_t>::infinity();
    }

    static void validate_inputs(const Shell& s1, const Shell& s2, real_t ln_prec_);

    static int shell_max_am(const Shell& s) noexcept;
    static real_t pair_am_factorials(const Shell& s1, const Shell& s2) noexcept;
    static real_t polynomial_factor_precomp(
        const Shell& s1, const Shell& s2,
        int l1, int l2, real_t factorials,
        const real_t* P, real_t inv_exp_sum) noexcept;
    static real_t polynomial_factor(
        const Shell& s1, const Shell& s2, const real_t* P, real_t inv_exp_sum) noexcept;

    template <typename Estimate>
    void build(const Shell& s1, const Shell& s2, real_t ln_prec_, ScreeningMethod screening_method,
               Estimate&& estimate)
    {
        validate_inputs(s1, s2, ln_prec_);
        primpairs.clear();
        ln_prec = ln_prec_;
        screening_method_ = screening_method;
        for (int k = 0; k < 3; ++k) AB[k] = s1.O[k] - s2.O[k];
        const real_t AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
        const bool one_centre = AB2 == 0;
        for (std::size_t p1 = 0; p1 < s1.alpha.size(); ++p1) {
            for (std::size_t p2 = 0; p2 < s2.alpha.size(); ++p2) {
                const real_t exp1 = s1.alpha[p1];
                const real_t exp2 = s2.alpha[p2];
                const real_t exp_sum = exp1 + exp2;
                if (!(exp_sum > real_t(0))) continue;
                if (!std::isfinite(exp_sum)) {
                    throw std::invalid_argument(
                        "libaoint::ShellPair: primitive exponent sum overflowed");
                }
                const real_t inv_exp_sum = real_t(1) / exp_sum;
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
