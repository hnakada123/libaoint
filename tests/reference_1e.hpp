// SPDX-License-Identifier: Apache-2.0
//
// Independent quadruple-precision (__float128) reference for one-electron
// integrals -- overlap, kinetic energy and the potential of point charges --
// and their geometrical derivatives, used to validate libaoint.
//
// Method: McMurchie-Davidson with the building blocks of reference_eri.hpp
// (Hermite E coefficients, R_tuv integrals, Boys function), all in
// __float128, and formulas chosen to differ from the library's:
//   * kinetic energy in its symmetric form, T = 1/2 <grad a | grad b>;
//   * derivatives with respect to the shell centres from the exact identity
//       d/dA_i g_a = 2 alpha g_{a+e_i} - a_i g_{a-e_i};
//   * derivatives with respect to the position of a point charge by raising
//     the Hermite index of R_tuv (d/dC_i R_tuv = -R_{tuv+e_i}), not by
//     translational invariance.
// Shells follow libint2's convention (every Cartesian component uses the
// coefficients of the x^l component).

#pragma once

#include "reference_eri.hpp"

#include <array>
#include <map>
#include <utility>
#include <vector>

namespace ref {

enum class OneBody { overlap, kinetic, nuclear };

struct Charge {
    real q = 0;
    std::array<real, 3> C{};
};

class OneBodyEngine {
public:
    OneBodyEngine(OneBody op, Shell a, Shell b, std::vector<Charge> charges, int max_deriv)
        : op_(op),
          a_(std::move(a)),
          b_(std::move(b)),
          charges_(std::move(charges)),
          max_deriv_(max_deriv)
    {
    }

    // Contracted Cartesian (libint2 convention) integral of components
    // (ia, ib), differentiated with respect to the listed (centre, axis)
    // coordinates: centre 0 is that of a, 1 that of b, 2 + c the position of
    // charge c.
    real cart(int ia, int ib, const std::vector<std::pair<int, int>>& derivs)
    {
        const auto ca = cart_components(a_.l);
        const auto cb = cart_components(b_.l);
        std::vector<Term> ta{Term{ca[static_cast<std::size_t>(ia)], 1, 0}};
        std::vector<Term> tb{Term{cb[static_cast<std::size_t>(ib)], 1, 0}};
        int charge = -1;  // the charge whose position is differentiated
        std::array<int, 3> nc{0, 0, 0};
        for (const auto& [centre, axis] : derivs) {
            if (centre == 0) {
                ta = differentiate(ta, axis);
            } else if (centre == 1) {
                tb = differentiate(tb, axis);
            } else {
                if (op_ != OneBody::nuclear) return 0;
                // the potential is a sum of one-charge terms
                if (charge >= 0 && charge != centre - 2) return 0;
                charge = centre - 2;
                ++nc[static_cast<std::size_t>(axis)];
            }
        }
        real sum = 0;
        for (std::size_t pa = 0; pa < a_.alpha.size(); ++pa)
        for (std::size_t pb = 0; pb < b_.alpha.size(); ++pb) {
            const real coef = a_.coeff[pa] * b_.coeff[pb];
            for (const auto& x : ta)
            for (const auto& y : tb) {
                const real f = x.factor * y.factor *
                               powq(2 * a_.alpha[pa], x.alpha_pow) *
                               powq(2 * b_.alpha[pb], y.alpha_pow);
                sum += coef * f * primitive(x.pw, y.pw, pa, pb, charge, nc);
            }
        }
        return sum;
    }

private:
    using PairE = std::array<E1D, 3>;

    const PairE& pair_e(std::size_t pa, std::size_t pb)
    {
        const auto key = std::make_pair(pa, pb);
        auto it = e_.find(key);
        if (it != e_.end()) return it->second;
        PairE e;
        for (int x = 0; x < 3; ++x) {
            const auto xs = static_cast<std::size_t>(x);
            // + 1: the kinetic energy differentiates both functions once more
            e[xs].build(a_.l + max_deriv_ + 1, b_.l + max_deriv_ + 1, a_.alpha[pa],
                        b_.alpha[pb], a_.O[xs], b_.O[xs]);
        }
        return e_.emplace(key, std::move(e)).first->second;
    }

    const RTensor& r_tensor(std::size_t pa, std::size_t pb, std::size_t c)
    {
        const std::array<std::size_t, 3> key{pa, pb, c};
        auto it = r_.find(key);
        if (it != r_.end()) return it->second;
        const real p = a_.alpha[pa] + b_.alpha[pb];
        std::array<real, 3> PC;
        for (int x = 0; x < 3; ++x) {
            const auto xs = static_cast<std::size_t>(x);
            PC[xs] = (a_.alpha[pa] * a_.O[xs] + b_.alpha[pb] * b_.O[xs]) / p -
                     charges_[c].C[xs];
        }
        RTensor R;
        R.build(a_.l + b_.l + max_deriv_, p, PC[0], PC[1], PC[2]);
        return r_.emplace(key, std::move(R)).first->second;
    }

    real primitive(const std::array<int, 3>& i, const std::array<int, 3>& j, std::size_t pa,
                   std::size_t pb, int charge, const std::array<int, 3>& nc)
    {
        const PairE& E = pair_e(pa, pb);
        const real alpha = a_.alpha[pa];
        const real beta = b_.alpha[pb];
        const real p = alpha + beta;
        const real pi = acosq(real(-1));
        // 1D overlap (without sqrt(pi/p)); zero for negative powers
        auto s = [&](int x, int m, int n) -> real {
            if (m < 0 || n < 0) return 0;
            return E[static_cast<std::size_t>(x)].get(m, n, 0);
        };
        if (op_ == OneBody::overlap) {
            return powq(pi / p, real(1.5)) * s(0, i[0], j[0]) * s(1, i[1], j[1]) *
                   s(2, i[2], j[2]);
        }
        if (op_ == OneBody::kinetic) {
            // <d/dx (x_A^m e^{-alpha x_A^2}) | d/dx (x_B^n e^{-beta x_B^2})>
            auto k = [&](int x) -> real {
                const int m = i[static_cast<std::size_t>(x)];
                const int n = j[static_cast<std::size_t>(x)];
                return m * n * s(x, m - 1, n - 1) - 2 * beta * m * s(x, m - 1, n + 1) -
                       2 * alpha * n * s(x, m + 1, n - 1) +
                       4 * alpha * beta * s(x, m + 1, n + 1);
            };
            const real s0 = s(0, i[0], j[0]);
            const real s1 = s(1, i[1], j[1]);
            const real s2 = s(2, i[2], j[2]);
            return real(0.5) * powq(pi / p, real(1.5)) *
                   (k(0) * s1 * s2 + s0 * k(1) * s2 + s0 * s1 * k(2));
        }
        // nuclear: -q (2 pi / p) sum_tuv E_t E_u E_v R_tuv(p, P - C)
        real total = 0;
        const real sign = ((nc[0] + nc[1] + nc[2]) % 2 == 0) ? 1 : -1;
        for (std::size_t c = 0; c < charges_.size(); ++c) {
            if (charge >= 0 && static_cast<std::size_t>(charge) != c) continue;
            const RTensor& R = r_tensor(pa, pb, c);
            real sum = 0;
            for (int t = 0; t <= i[0] + j[0]; ++t)
            for (int u = 0; u <= i[1] + j[1]; ++u)
            for (int v = 0; v <= i[2] + j[2]; ++v) {
                const real e = E[0].get(i[0], j[0], t) * E[1].get(i[1], j[1], u) *
                               E[2].get(i[2], j[2], v);
                if (e == 0) continue;
                sum += e * R.get(t + nc[0], u + nc[1], v + nc[2]);
            }
            total += -charges_[c].q * sign * sum;
        }
        return 2 * pi / p * total;
    }

    OneBody op_;
    Shell a_;
    Shell b_;
    std::vector<Charge> charges_;
    int max_deriv_ = 0;
    std::map<std::pair<std::size_t, std::size_t>, PairE> e_;
    std::map<std::array<std::size_t, 3>, RTensor> r_;
};

}  // namespace ref
