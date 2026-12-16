// SPDX-License-Identifier: Apache-2.0

#include "libaoint/shell.h"

#include "engine/math_tables.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint {

namespace {

// Norm of the primitive x^l exp(-alpha r^2):
//   N = (2 alpha / pi)^(3/4) (4 alpha)^(l/2) / sqrt((2l-1)!!)
double primitive_norm(double alpha, int l)
{
    return std::pow(2.0 * alpha / engine::kPi, 0.75) * std::pow(4.0 * alpha, 0.5 * l) /
           std::sqrt(engine::odd_double_factorial_d(l));
}

}  // namespace

Shell::Shell(svector<real_t> _alpha,
             svector<Contraction> _contr,
             std::array<real_t, 3> _O,
             bool embed_normalization_into_coefficients)
    : Shell(std::move(_alpha),
            std::move(_contr),
            _O,
            embed_normalization_into_coefficients,
            do_enforce_unit_normalization())
{
}

Shell::Shell(svector<real_t> _alpha,
             svector<Contraction> _contr,
             std::array<real_t, 3> _O,
             bool embed_normalization_into_coefficients,
             bool enforce_unit_normalization)
    : alpha(std::move(_alpha)), contr(std::move(_contr)), O(_O)
{
    if (!std::isfinite(O[0]) || !std::isfinite(O[1]) || !std::isfinite(O[2])) {
        throw std::invalid_argument("libaoint::Shell: center coordinates must be finite");
    }
    if (alpha.size() > max_shell_nprim) {
        throw std::invalid_argument(
            "libaoint::Shell: primitive count exceeds max_shell_nprim");
    }
    for (const auto& c : contr) {
        if (c.coeff.size() != alpha.size()) {
            throw std::invalid_argument(
                "libaoint::Shell: number of coefficients != number of exponents");
        }
        if (c.l < 0 || c.l > max_shell_am) {
            throw std::invalid_argument("libaoint::Shell: angular momentum out of valid range");
        }
        for (const real_t coef : c.coeff) {
            if (!std::isfinite(coef)) {
                throw std::invalid_argument("libaoint::Shell: contraction coefficients must be finite");
            }
        }
    }
    if (embed_normalization_into_coefficients) {
        renorm(enforce_unit_normalization);
    } else {
        for (const real_t a : alpha) {
            if (!(a >= 0.0) || !std::isfinite(a)) {
                throw std::invalid_argument(
                    "libaoint::Shell: primitive exponents must be finite and non-negative");
            }
        }
        max_ln_coeff.resize(alpha.size());
        for (std::size_t p = 0; p < alpha.size(); ++p) {
            real_t m = 0;
            for (const auto& c : contr) m = std::max(m, std::abs(c.coeff[p]));
            max_ln_coeff[p] = m > 0 ? std::log(m) : -std::numeric_limits<real_t>::infinity();
        }
    }
}

void Shell::renorm(bool enforce_unit)
{
    if (!std::isfinite(O[0]) || !std::isfinite(O[1]) || !std::isfinite(O[2])) {
        throw std::invalid_argument("libaoint::Shell: center coordinates must be finite");
    }
    if (alpha.size() > max_shell_nprim) {
        throw std::invalid_argument(
            "libaoint::Shell: primitive count exceeds max_shell_nprim");
    }
    const std::size_t np = alpha.size();
    if (np > max_shell_nprim) {
        throw std::invalid_argument(
            "libaoint::Shell: primitive count exceeds max_shell_nprim");
    }
    for (std::size_t p = 0; p < np; ++p) {
        if (!(alpha[p] > 0.0) || !std::isfinite(alpha[p])) {
            throw std::invalid_argument("libaoint::Shell: primitive exponents must be positive");
        }
    }
    for (const auto& c : contr) {
        if (c.coeff.size() != np) {
            throw std::invalid_argument(
                "libaoint::Shell: number of coefficients != number of exponents");
        }
        if (c.l < 0 || c.l > max_shell_am) {
            throw std::invalid_argument("libaoint::Shell: angular momentum out of valid range");
        }
        for (const real_t coef : c.coeff) {
            if (!std::isfinite(coef)) {
                throw std::invalid_argument("libaoint::Shell: contraction coefficients must be finite");
            }
        }
    }
    for (auto& c : contr) {
        const int l = c.l;
        double scale = 1.0;
        if (enforce_unit) {
            // <phi|phi> for phi = sum_p c_p x^l exp(-a_p r^2); with the
            // normalized-primitive overlap S_pq = (2 sqrt(a_p a_q)/(a_p+a_q))^(l+3/2)
            double norm2 = 0.0;
            for (std::size_t p = 0; p < np; ++p) {
                const double cp = c.coeff[p];
                norm2 += cp * cp;
                for (std::size_t q = p + 1; q < np; ++q) {
                    const double sum_pq = alpha[p] + alpha[q];
                    const double s = std::isfinite(sum_pq)
                                         ? std::pow(2.0 * std::sqrt(alpha[p] / sum_pq) *
                                                        std::sqrt(alpha[q] / sum_pq),
                                                    l + 1.5)
                                         : 0.0;
                    norm2 += 2.0 * cp * c.coeff[q] * s;
                }
            }
            if (!std::isfinite(norm2)) {
                throw std::invalid_argument(
                    "libaoint::Shell: contraction norm overflowed to non-finite value");
            }
            if (norm2 > 0.0) scale = 1.0 / std::sqrt(norm2);
        }
        // coefficients of normalized primitives -> unnormalized primitives
        for (std::size_t p = 0; p < np; ++p) {
            const double pnorm = primitive_norm(alpha[p], l);
            if (!(pnorm > 0.0) || !std::isfinite(pnorm) || !std::isfinite(scale)) {
                throw std::invalid_argument(
                    "libaoint::Shell: primitive normalization overflowed or underflowed");
            }
            c.coeff[p] *= scale * pnorm;
            if (!std::isfinite(c.coeff[p])) {
                throw std::invalid_argument(
                    "libaoint::Shell: normalized contraction coefficient overflowed");
            }
        }
    }
    max_ln_coeff.resize(np);
    for (std::size_t p = 0; p < np; ++p) {
        real_t m = 0;
        for (const auto& c : contr) m = std::max(m, std::abs(c.coeff[p]));
        max_ln_coeff[p] = m > 0 ? std::log(m) : -std::numeric_limits<real_t>::infinity();
    }
}

std::size_t Shell::cartesian_size() const
{
    std::size_t n = 0;
    for (const auto& c : contr) n += c.cartesian_size();
    return n;
}

std::size_t Shell::size() const
{
    std::size_t n = 0;
    for (const auto& c : contr) n += c.size();
    return n;
}

const Shell& Shell::unit()
{
    // the constant function 1: one s primitive of exponent 0 and coefficient
    // 1 at the origin, taken as it is (it cannot be normalized)
    static const Shell constant_one{
        svector<real_t>{0.0},
        svector<Contraction>{Contraction{0, false, svector<real_t>{1.0}}},
        std::array<real_t, 3>{{0.0, 0.0, 0.0}},
        false};
    return constant_one;
}

Shell::real_t Shell::coeff_normalized(std::size_t c, std::size_t p) const
{
    const int l = contr.at(c).l;
    if (l < 0 || l > max_shell_am) {
        throw std::invalid_argument(
            "libaoint::Shell::coeff_normalized: angular momentum out of valid range");
    }
    const double a = alpha.at(p);
    if (!(a > 0.0) || !std::isfinite(a)) {
        throw std::invalid_argument(
            "libaoint::Shell::coeff_normalized: primitive exponent must be positive and finite");
    }
    const double pnorm = primitive_norm(a, l);
    if (!(pnorm > 0.0) || !std::isfinite(pnorm)) {
        throw std::invalid_argument(
            "libaoint::Shell::coeff_normalized: primitive normalization overflowed or underflowed");
    }
    return contr.at(c).coeff.at(p) / pnorm;
}

Shell Shell::extract_primitive(std::size_t p, bool unit_normalized) const
{
    if (p >= nprim()) {
        throw std::out_of_range("libaoint::Shell::extract_primitive: no such primitive");
    }
    // the contractions keep l and pure/Cartesian; each is left with the one
    // primitive, of coefficient 1
    svector<Contraction> single(contr.begin(), contr.end());
    for (auto& c : single) c.coeff.assign(1, real_t(1));
    return Shell(svector<real_t>(1, alpha[p]), std::move(single), O, unit_normalized);
}

namespace {
// no 'j': the letters follow the spectroscopic convention
constexpr char kAmSymbols[] = "spdfghiklmnoqrtuvwxyz";
constexpr std::size_t kNumAmSymbols = sizeof(kAmSymbols) - 1;
}  // namespace

char Shell::am_symbol(std::size_t l)
{
    if (l >= kNumAmSymbols) {
        throw std::out_of_range("libaoint::Shell::am_symbol: l too large");
    }
    return kAmSymbols[l];
}

unsigned short Shell::am_symbol_to_l(char am_symbol)
{
    const char c = static_cast<char>(
        (am_symbol >= 'A' && am_symbol <= 'Z') ? am_symbol - 'A' + 'a' : am_symbol);
    for (std::size_t l = 0; l < kNumAmSymbols; ++l) {
        if (kAmSymbols[l] == c) return static_cast<unsigned short>(l);
    }
    throw std::invalid_argument(
        std::string("libaoint::Shell::am_symbol_to_l: invalid symbol ") + am_symbol);
}

// One line with the centre and the contractions, then one line per
// primitive with its exponent and its coefficient in every contraction:
//   Shell at (x, y, z): s(cart) p(cart)
//     exponent s-coefficient p-coefficient
//     ...
std::ostream& operator<<(std::ostream& os, const Shell& shell)
{
    os << "Shell at (" << shell.O[0] << ", " << shell.O[1] << ", " << shell.O[2] << "):";
    for (const auto& c : shell.contr) {
        os << ' ';
        if (c.l >= 0 && static_cast<std::size_t>(c.l) < kNumAmSymbols) {
            os << Shell::am_symbol(static_cast<std::size_t>(c.l));
        } else {
            os << "l=" << c.l;
        }
        os << (c.pure ? "(pure)" : "(cart)");
    }
    for (std::size_t p = 0; p < shell.nprim(); ++p) {
        os << "\n  " << shell.alpha[p];
        for (const auto& c : shell.contr) {
            if (p < c.coeff.size()) {
                os << ' ' << c.coeff[p];
            } else {
                os << " <missing>";
            }
        }
    }
    return os;
}

}  // namespace libaoint
