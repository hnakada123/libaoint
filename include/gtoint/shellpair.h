// SPDX-License-Identifier: Apache-2.0
//
// Primitive shell-pair data, modelled on libint2::ShellPair.
//
// gtoint's Engine evaluates every quartet from the shells themselves; a
// ShellPair passed to Engine::compute2 is accepted for source compatibility
// and used only to skip quartets whose pairs are completely screened.

#pragma once

#include "gtoint/shell.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace gtoint {

struct ShellPair {
    using real_t = Shell::real_t;

    struct PrimPairData {
        real_t P[3];            ///< Gaussian product centre
        real_t K;               ///< prefactor (includes max coefficients)
        real_t one_over_gamma;  ///< 1 / (alpha1 + alpha2)
        real_t scr;             ///< ln of the screening estimate
        int p1;                 ///< primitive index on the first shell
        int p2;                 ///< primitive index on the second shell
    };

    std::vector<PrimPairData> primpairs;
    real_t AB[3] = {0, 0, 0};
    real_t ln_prec = 0;

    ShellPair() = default;
    ShellPair(const Shell& s1, const Shell& s2, real_t ln_prec)
    {
        init(s1, s2, ln_prec);
    }

    void reset()
    {
        primpairs.clear();
        AB[0] = AB[1] = AB[2] = 0;
        ln_prec = 0;
    }

    /// Builds the primitive pairs of (s1, s2) whose estimated magnitude
    /// exceeds exp(ln_prec).
    void init(const Shell& s1, const Shell& s2, real_t ln_prec_)
    {
        reset();
        ln_prec = ln_prec_;
        for (int k = 0; k < 3; ++k) AB[k] = s1.O[k] - s2.O[k];
        const real_t AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
        for (std::size_t p1 = 0; p1 < s1.alpha.size(); ++p1) {
            for (std::size_t p2 = 0; p2 < s2.alpha.size(); ++p2) {
                const real_t a1 = s1.alpha[p1];
                const real_t a2 = s2.alpha[p2];
                const real_t gamma = a1 + a2;
                const real_t oogamma = 1 / gamma;
                const real_t rho = a1 * a2 * oogamma;
                const real_t ln_c1 = s1.max_ln_coeff.empty() ? 0 : s1.max_ln_coeff[p1];
                const real_t ln_c2 = s2.max_ln_coeff.empty() ? 0 : s2.max_ln_coeff[p2];
                const real_t ln_scr = ln_c1 + ln_c2 - rho * AB2;
                if (ln_scr <= ln_prec) continue;
                PrimPairData d;
                for (int k = 0; k < 3; ++k) {
                    d.P[k] = (a1 * s1.O[k] + a2 * s2.O[k]) * oogamma;
                }
                d.K = std::exp(-rho * AB2) * oogamma;
                d.one_over_gamma = oogamma;
                d.scr = ln_scr;
                d.p1 = static_cast<int>(p1);
                d.p2 = static_cast<int>(p2);
                primpairs.push_back(d);
            }
        }
    }
};

}  // namespace gtoint
