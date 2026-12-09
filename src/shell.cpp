// SPDX-License-Identifier: Apache-2.0

#include "libaoint/shell.h"
#include "libaoint/shellpair.h"

#include "engine/math_tables.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint {

namespace {

std::atomic<bool>& enforce_unit_normalization_flag()
{
    static std::atomic<bool> flag{true};
    return flag;
}

std::atomic<ScreeningMethod>& default_screening_method_flag()
{
    static std::atomic<ScreeningMethod> method{ScreeningMethod::Original};
    return method;
}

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
    : alpha(std::move(_alpha)), contr(std::move(_contr)), O(_O)
{
    if (!std::isfinite(O[0]) || !std::isfinite(O[1]) || !std::isfinite(O[2])) {
        throw std::invalid_argument("libaoint::Shell: center coordinates must be finite");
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
        renorm();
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

void Shell::renorm()
{
    if (!std::isfinite(O[0]) || !std::isfinite(O[1]) || !std::isfinite(O[2])) {
        throw std::invalid_argument("libaoint::Shell: center coordinates must be finite");
    }
    const std::size_t np = alpha.size();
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
    const bool enforce_unit = do_enforce_unit_normalization();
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
    enforce_unit_normalization_flag().store(flag);
    return flag;
}

bool Shell::do_enforce_unit_normalization()
{
    return enforce_unit_normalization_flag().load();
}

ScreeningMethod default_screening_method()
{
    return default_screening_method_flag().load(std::memory_order_acquire);
}

void default_screening_method(ScreeningMethod screening_method)
{
    default_screening_method_flag().store(screening_method, std::memory_order_release);
}

Shell Shell::extract_primitive(std::size_t p, bool unit_normalized) const
{
    if (p >= nprim()) {
        throw std::out_of_range("libaoint::Shell::extract_primitive: no such primitive");
    }
    svector<Contraction> prim_contr;
    prim_contr.reserve(contr.size());
    for (const auto& c : contr) prim_contr.push_back(Contraction{c.l, c.pure, svector<real_t>{1.0}});
    return Shell(svector<real_t>{alpha[p]}, std::move(prim_contr), O, unit_normalized);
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

std::ostream& operator<<(std::ostream& os, const Shell& sh)
{
    os << "Shell:( O={" << sh.O[0] << "," << sh.O[1] << "," << sh.O[2] << "}\n";
    os << "  ";
    for (const auto& c : sh.contr) {
        os << " ";
        if (c.l >= 0 && static_cast<std::size_t>(c.l) < kNumAmSymbols) {
            os << Shell::am_symbol(static_cast<std::size_t>(c.l));
        } else {
            os << "l=" << c.l;
        }
        os << "(" << (c.pure ? "pure" : "cart") << ")";
    }
    os << "\n";
    for (std::size_t p = 0; p < sh.nprim(); ++p) {
        os << "  " << sh.alpha[p];
        for (const auto& c : sh.contr) {
            if (p < c.coeff.size()) {
                os << " " << c.coeff[p];
            } else {
                os << " <missing>";
            }
        }
        os << "\n";
    }
    os << ")";
    return os;
}

}  // namespace libaoint
