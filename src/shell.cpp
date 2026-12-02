// SPDX-License-Identifier: Apache-2.0

#include "liberi/shell.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace liberi {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::atomic<bool>& enforce_unit_normalization_flag()
{
    static std::atomic<bool> flag{true};
    return flag;
}

// (2n-1)!! with (-1)!! = 1
double odd_double_factorial(int n)
{
    double r = 1.0;
    for (int k = 2 * n - 1; k > 1; k -= 2) r *= k;
    return r;
}

// Norm of the primitive x^l exp(-alpha r^2):
//   N = (2 alpha / pi)^(3/4) (4 alpha)^(l/2) / sqrt((2l-1)!!)
double primitive_norm(double alpha, int l)
{
    return std::pow(2.0 * alpha / kPi, 0.75) * std::pow(4.0 * alpha, 0.5 * l) /
           std::sqrt(odd_double_factorial(l));
}

}  // namespace

Shell::Shell(svector<real_t> _alpha,
             svector<Contraction> _contr,
             std::array<real_t, 3> _O,
             bool embed_normalization_into_coefficients)
    : alpha(std::move(_alpha)), contr(std::move(_contr)), O(_O)
{
    for (const auto& c : contr) {
        if (c.coeff.size() != alpha.size()) {
            throw std::invalid_argument(
                "liberi::Shell: number of coefficients != number of exponents");
        }
        if (c.l < 0) {
            throw std::invalid_argument("liberi::Shell: negative angular momentum");
        }
    }
    if (embed_normalization_into_coefficients) {
        renorm();
    } else {
        max_ln_coeff.resize(alpha.size());
        for (std::size_t p = 0; p < alpha.size(); ++p) {
            real_t m = 0;
            for (const auto& c : contr) m = std::max(m, std::abs(c.coeff[p]));
            max_ln_coeff[p] = m > 0 ? std::log(m) : -std::numeric_limits<real_t>::infinity();
        }
    }
}

void Shell::renorm()
{
    const std::size_t np = alpha.size();
    for (auto& c : contr) {
        const int l = c.l;
        // coefficients of normalized primitives -> unnormalized primitives
        for (std::size_t p = 0; p < np; ++p) {
            c.coeff[p] *= primitive_norm(alpha[p], l);
        }
        if (do_enforce_unit_normalization()) {
            // <phi|phi> for phi = sum_p c_p x^l exp(-a_p r^2); with the
            // normalized-primitive overlap S_pq = (2 sqrt(a_p a_q)/(a_p+a_q))^(l+3/2)
            double norm2 = 0.0;
            for (std::size_t p = 0; p < np; ++p) {
                for (std::size_t q = 0; q < np; ++q) {
                    const double cp = c.coeff[p] / primitive_norm(alpha[p], l);
                    const double cq = c.coeff[q] / primitive_norm(alpha[q], l);
                    const double s = std::pow(
                        2.0 * std::sqrt(alpha[p] * alpha[q]) / (alpha[p] + alpha[q]),
                        l + 1.5);
                    norm2 += cp * cq * s;
                }
            }
            const double scale = 1.0 / std::sqrt(norm2);
            for (auto& v : c.coeff) v *= scale;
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
    static const Shell unitshell{
        svector<real_t>{0.0},
        svector<Contraction>{Contraction{0, false, svector<real_t>{1.0}}},
        std::array<real_t, 3>{{0.0, 0.0, 0.0}},
        false};
    return unitshell;
}

Shell::real_t Shell::coeff_normalized(std::size_t c, std::size_t p) const
{
    const int l = contr.at(c).l;
    return contr.at(c).coeff.at(p) / primitive_norm(alpha.at(p), l);
}

bool Shell::do_enforce_unit_normalization(bool flag)
{
    return enforce_unit_normalization_flag().exchange(flag);
}

bool Shell::do_enforce_unit_normalization()
{
    return enforce_unit_normalization_flag().load();
}

char Shell::am_symbol(std::size_t l)
{
    static const char lsymb[] = "spdfghikmnoqrtuvwxyz";
    if (l >= sizeof(lsymb) - 1) {
        throw std::out_of_range("liberi::Shell::am_symbol: l too large");
    }
    return lsymb[l];
}

unsigned short Shell::am_symbol_to_l(char am_symbol)
{
    const char c = static_cast<char>(
        (am_symbol >= 'A' && am_symbol <= 'Z') ? am_symbol - 'A' + 'a' : am_symbol);
    switch (c) {
    case 's': return 0;
    case 'p': return 1;
    case 'd': return 2;
    case 'f': return 3;
    case 'g': return 4;
    case 'h': return 5;
    case 'i': return 6;
    case 'k': return 7;
    case 'm': return 8;
    case 'n': return 9;
    case 'o': return 10;
    case 'q': return 11;
    case 'r': return 12;
    case 't': return 13;
    case 'u': return 14;
    case 'v': return 15;
    case 'w': return 16;
    case 'x': return 17;
    case 'y': return 18;
    case 'z': return 19;
    default:
        throw std::invalid_argument(
            std::string("liberi::Shell::am_symbol_to_l: invalid symbol ") + am_symbol);
    }
}

std::ostream& operator<<(std::ostream& os, const Shell& sh)
{
    os << "Shell:( O={" << sh.O[0] << "," << sh.O[1] << "," << sh.O[2] << "}\n";
    os << "  ";
    for (const auto& c : sh.contr) {
        os << " " << Shell::am_symbol(static_cast<std::size_t>(c.l))
           << "(" << (c.pure ? "pure" : "cart") << ")";
    }
    os << "\n";
    for (std::size_t p = 0; p < sh.nprim(); ++p) {
        os << "  " << sh.alpha[p];
        for (const auto& c : sh.contr) os << " " << c.coeff[p];
        os << "\n";
    }
    os << ")";
    return os;
}

}  // namespace liberi
