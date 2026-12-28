// SPDX-License-Identifier: Apache-2.0
//
// Behaviour of the libint2-style API surface, through libaoint's own headers.
// What libint2 itself does is pinned down by test_libint2_api.cpp, which is
// also built against the real libint2; this file adds libaoint's extensions and
// the places where libaoint is deliberately more lenient.

#include "test_common.hpp"

#include <libaoint.hpp>
#include <libaoint/deriv_map.h>
#include <libaoint/tensor.h>

#include <any>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <ios>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool cond, const std::string& what)
{
    std::printf("  [%s] %s\n", cond ? " ok " : "FAIL", what.c_str());
    if (!cond) ++g_failed;
}

template <class E>
bool throws(const std::function<void()>& f)
{
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

libaoint::Shell shell(int l, bool pure, std::array<double, 3> O)
{
    return libaoint::Shell{{3.0, 0.6}, {{l, pure, {0.4, 0.7}}}, O};
}

void set_env(const char* name, const std::string& value)
{
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) {
        unsetenv(name);
    } else {
        setenv(name, value.c_str(), 1);
    }
#endif
}

struct EnvGuard {
    std::string name;
    bool had_value = false;
    std::string previous;

    explicit EnvGuard(const char* var) : name(var)
    {
        if (const char* v = std::getenv(var); v != nullptr) {
            had_value = true;
            previous = v;
        }
    }
    ~EnvGuard() { set_env(name.c_str(), had_value ? previous : std::string()); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(const std::string& prefix)
    {
        std::random_device rd;
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            const auto candidate = base / (prefix + "_" + std::to_string(rd()) + "_" +
                                           std::to_string(attempt));
            std::error_code ec;
            if (std::filesystem::create_directories(candidate, ec)) {
                path = candidate;
                return;
            }
        }
        throw std::runtime_error("failed to create unique temporary directory");
    }
    ~TempDir()
    {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

}  // namespace

int main()
{
    libaoint::initialize();
    expect(libaoint::initialized(), "initialize()");

    // --- Shell -------------------------------------------------------------
    {
        const auto s = shell(2, true, {0, 0, 0});
        expect(s.size() == 5 && s.cartesian_size() == 6 && s.nprim() == 2 && s.ncontr() == 1,
               "Shell sizes (pure d)");
        // unit normalization: sum_pq c_p c_q S_pq = 1 with normalized-primitive overlap
        double norm2 = 0;
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t q = 0; q < 2; ++q)
                norm2 += s.coeff_normalized(0, p) * s.coeff_normalized(0, q) *
                         std::pow(2 * std::sqrt(s.alpha[p] * s.alpha[q]) / (s.alpha[p] + s.alpha[q]), 3.5);
        expect(std::abs(norm2 - 1.0) < 1e-14, "Shell contraction is unit-normalized");
        const auto& u = libaoint::Shell::unit();
        expect(u.alpha.size() == 1 && u.alpha[0] == 0.0 && u.contr[0].coeff[0] == 1.0,
               "Shell::unit()");
        expect(libaoint::Shell::am_symbol(4) == 'g' && libaoint::Shell::am_symbol_to_l('H') == 5,
               "am_symbol / am_symbol_to_l");
    }

    // --- Engine construction --------------------------------------------------
    {
        libaoint::Engine e(libaoint::Operator::coulomb, 2, 4, 1);
        expect(e.nshellsets() == 12, "deriv1 xx_xx -> 12 shell sets");
        libaoint::Engine e2(libaoint::Operator::coulomb, 2, 4, 2);
        expect(e2.nshellsets() == 78, "deriv2 xx_xx -> 78 shell sets");
        libaoint::Engine e3(libaoint::Operator::coulomb, 2, 4, 2, 1e-12,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xs_xx);
        expect(e3.nshellsets() == 45, "deriv2 xs_xx -> 45 shell sets");
        libaoint::Engine e4(libaoint::Operator::coulomb, 2, 4, 1, 1e-12,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xs_xs);
        expect(e4.nshellsets() == 6, "deriv1 xs_xs -> 6 shell sets");
        expect(throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::Engine x(libaoint::Operator::coulomb, 2, 5, 2);
               }),
               "max_l above the deriv-2 limit throws lmax_exceeded");
        expect(throws<std::invalid_argument>([] {
                   libaoint::Engine x(static_cast<libaoint::Operator>(1000), 2, 2, 0);
               }),
               "a value that is not an operator is rejected");
        {
            libaoint::Engine op1(libaoint::Operator::opVop, 2, 4, 1);
            libaoint::Engine op2(libaoint::Operator::opVop, 2, 3, 2);
            expect(op1.nshellsets() == 24 && op2.nshellsets() == 84 &&
                       throws<libaoint::Engine::lmax_exceeded>([] {
                           libaoint::Engine x(libaoint::Operator::opVop, 2, 5, 1);
                       }) &&
                       throws<libaoint::Engine::lmax_exceeded>([] {
                           libaoint::Engine x(libaoint::Operator::opVop, 2, 4, 2);
                       }),
                   "opVop derivatives (d1 up to l=4, d2 up to l=3) are supported and enforce limits");
        }
        expect(throws<libaoint::Engine::using_default_initialized>([] {
                   libaoint::Engine x;
                   const auto s = shell(0, false, {0, 0, 0});
                   (void)x.compute(s, s, s, s);
               }),
               "default-constructed Engine throws on compute");
        expect(throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::Engine x(libaoint::Operator::coulomb, 2, 1, 0);
                   const auto s = shell(2, false, {0, 0, 0});
                   (void)x.compute(s, s, s, s);
               }),
               "shell above the engine's max_l throws lmax_exceeded");
        expect(throws<std::logic_error>([] {
                   libaoint::Engine x(libaoint::Operator::coulomb, 2, 1, 0);
                   const auto s = shell(0, false, {0, 0, 0});
                   (void)x.compute2<libaoint::Operator::coulomb, libaoint::BraKet::xx_xx, 1>(s, s, s, s);
               }),
               "compute2 template arguments must match the engine");
    }

    // --- values, prescale, copies, operators -----------------------------------
    {
        const auto a = shell(1, false, {0, 0, 0});
        const auto b = shell(2, true, {0.5, -0.3, 0.8});
        const auto c = shell(0, false, {1.1, 0.4, -0.2});
        const auto d = shell(3, true, {-0.6, 0.9, 0.1});
        const std::size_t n = a.size() * b.size() * c.size() * d.size();
        libaoint::Engine e(libaoint::Operator::coulomb, 2, 3, 0);
        std::vector<double> ref(e.compute(a, b, c, d)[0], e.compute(a, b, c, d)[0] + n);
        libaoint::Engine copy = e;
        const auto& rc = copy.compute(a, b, c, d);
        bool same = true;
        for (std::size_t i = 0; i < n; ++i) same = same && rc[0][i] == ref[i];
        expect(same, "copied Engine gives identical results");
        e.prescale_by(2.5);
        const auto& rs = e.compute(a, b, c, d);
        bool scaled = true;
        for (std::size_t i = 0; i < n; ++i) scaled = scaled && std::abs(rs[0][i] - 2.5 * ref[i]) < 1e-15;
        expect(scaled, "prescale_by scales the results");

        libaoint::Engine erf0(libaoint::Operator::erf_coulomb, 2, 3, 0, 1e-15, 0.0);
        const auto& z = erf0.compute(a, b, c, d);
        bool zero = true;
        for (std::size_t i = 0; i < n; ++i) zero = zero && z[0][i] == 0.0;
        expect(zero, "erf_coulomb with omega = 0 is zero");
        libaoint::Engine erfc0(libaoint::Operator::erfc_coulomb, 2, 3, 0, 1e-15, 0.0);
        const auto& w = erfc0.compute(a, b, c, d);
        bool coul = true;
        for (std::size_t i = 0; i < n; ++i) coul = coul && std::abs(w[0][i] - ref[i]) < 1e-15;
        expect(coul, "erfc_coulomb with omega = 0 equals coulomb");

        libaoint::Engine erf(libaoint::Operator::erf_coulomb, 2, 3, 0, 1e-15, 0.3);
        libaoint::Engine erfc(libaoint::Operator::erfc_coulomb, 2, 3, 0, 1e-15, 0.3);
        std::vector<double> ve(erf.compute(a, b, c, d)[0], erf.compute(a, b, c, d)[0] + n);
        const auto& vc = erfc.compute(a, b, c, d);
        double maxdiff = 0;
        for (std::size_t i = 0; i < n; ++i) maxdiff = std::max(maxdiff, std::abs(ve[i] + vc[0][i] - ref[i]));
        expect(maxdiff < 1e-14, "erf + erfc = coulomb");

        libaoint::ShellPair empty;  // no primitive pairs: fully screened
        const auto& rnull =
            e.compute2<libaoint::Operator::coulomb, libaoint::BraKet::xx_xx, 0>(a, b, c, d, &empty, nullptr);
        expect(rnull.size() == 1 && rnull[0] == nullptr,
               "screened shell pair gives results()[0] == nullptr");
        libaoint::ShellPair sp(a, b, std::log(1e-12));
        expect(!sp.primpairs.empty(), "ShellPair keeps significant primitive pairs");
    }

    // --- 2- and 3-centre call forms ---------------------------------------------
    {
        const auto x = shell(2, true, {0.1, 0.2, 0.3});
        const auto a = shell(1, false, {0.5, -0.3, 0.8});
        const auto b = shell(0, false, {-0.4, 0.1, 0.6});
        libaoint::Engine e3(libaoint::Operator::coulomb, 2, 2, 0, 1e-15,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xs_xx);
        const std::size_t n3 = x.size() * a.size() * b.size();
        std::vector<double> v3(e3.compute(x, a, b)[0], e3.compute(x, a, b)[0] + n3);
        const auto& v4 = e3.compute(x, libaoint::Shell::unit(), a, b);
        bool same = true;
        for (std::size_t i = 0; i < n3; ++i) same = same && v3[i] == v4[0][i];
        expect(same, "3-shell and 4-shell (with unit) forms agree");
        libaoint::Engine e2(libaoint::Operator::coulomb, 2, 2, 0, 1e-15,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xs_xs);
        const auto& v2 = e2.compute(x, a);
        expect(v2.size() == 1 && v2[0] != nullptr, "2-shell form for xs_xs");
        expect(throws<std::invalid_argument>([&] {
                   libaoint::Engine e(libaoint::Operator::coulomb, 2, 2, 0);
                   (void)e.compute(x, a, b);
               }),
               "3 shells rejected for xx_xx");
    }

    // --- one-body operators ---------------------------------------------------------
    {
        using libaoint::Operator;
        const double pi = std::acos(-1.0);
        libaoint::Engine s0(Operator::overlap, 2, 2, 0);
        expect(s0.braket() == libaoint::BraKet::x_x && s0.nshellsets() == 1 && s0.num_parameter_sets() == 1,
               "overlap: braket x_x, 1 shell set");
        expect(libaoint::Engine(Operator::kinetic, 2, 2, 1).nshellsets() == 6 &&
                   libaoint::Engine(Operator::kinetic, 2, 2, 2).nshellsets() == 21,
               "kinetic deriv1 / deriv2 -> 6 / 21 shell sets");
        expect(throws<std::invalid_argument>([] {
                   libaoint::Engine x(Operator::overlap, 2, 2, 0, 1e-12, 0.0, libaoint::BraKet::xx_xx);
               }),
               "two-body braket rejected for a one-body operator");
        expect(throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::Engine x(Operator::overlap, 2, 6, 1);
               }),
               "one-body max_l above the deriv-1 limit throws lmax_exceeded");

        // one normalized primitive s function with exponent a, charge Z on it:
        // S = 1, T = 3a/2, V = -2 Z sqrt(2a/pi)
        const double a = 0.9;
        const libaoint::Shell s{{a}, {{0, false, {1.0}}}, {{0.3, -0.1, 0.2}}};
        const std::vector<libaoint::Atom> atoms{{8, 0.3, -0.1, 0.2}, {1, 1.0, 2.0, -0.5}};
        const auto charges = libaoint::make_point_charges(atoms);
        expect(charges.size() == 2 && charges[0].first == 8.0 &&
                   charges[0].second == std::array<double, 3>{0.3, -0.1, 0.2} &&
                   charges[1].first == 1.0 &&
                   charges[1].second == std::array<double, 3>{1.0, 2.0, -0.5},
               "make_point_charges");
        libaoint::Engine t0(Operator::kinetic, 1, 0, 0);
        libaoint::Engine v0(Operator::nuclear, 1, 0, 0);
        expect(throws<std::logic_error>([&] { (void)v0.compute(s, s); }),
               "nuclear without point charges throws on compute");
        v0.set_params(libaoint::Engine::point_charges_type{charges[0]});
        expect(v0.num_parameter_sets() == 1 && v0.point_charges().size() == 1, "set_params(point charges)");
        expect(std::abs(s0.compute(s, s)[0][0] - 1.0) < 1e-14 &&
                   std::abs(t0.compute(s, s)[0][0] - 1.5 * a) < 1e-14 &&
                   std::abs(v0.compute(s, s)[0][0] + 16.0 * std::sqrt(2 * a / pi)) < 1e-12,
               "S, T, V of a normalized s function");

        // contracted shells: unit normalization, bra/ket symmetry
        const auto d = shell(2, true, {0.1, 0.2, 0.3});
        const auto f = shell(3, false, {0.5, -0.3, 0.8});
        {
            const auto& r = s0.compute(d, d);
            double dev = 0;
            for (std::size_t i = 0; i < 5; ++i)
                for (std::size_t j = 0; j < 5; ++j)
                    dev = std::max(dev, std::abs(r[0][i * 5 + j] - (i == j ? 1.0 : 0.0)));
            expect(dev < 1e-14, "overlap of a pure d shell with itself is the unit matrix");
        }
        {
            libaoint::Engine e(Operator::kinetic, 2, 3, 0);
            const std::size_t nd = d.size(), nf = f.size();
            std::vector<double> df(e.compute(d, f)[0], e.compute(d, f)[0] + nd * nf);
            const auto& fd = e.compute1(f, d);
            double dev = 0;
            for (std::size_t i = 0; i < nd; ++i)
                for (std::size_t j = 0; j < nf; ++j)
                    dev = std::max(dev, std::abs(df[i * nf + j] - fd[0][j * nd + i]));
            expect(dev < 1e-13, "kinetic (a|T|b) = (b|T|a); compute1 = compute");
            expect(throws<std::invalid_argument>([&] { (void)e.compute(d, f, d); }) &&
                       throws<std::invalid_argument>([&] { (void)e.compute(d, f, d, f); }),
                   "3 or 4 shells rejected for a one-body operator");
            expect(throws<std::logic_error>([&] {
                       (void)e.compute2<Operator::kinetic, libaoint::BraKet::x_x, 0>(d, f, d, f);
                   }),
                   "compute2 rejected for a one-body operator");
            expect(throws<libaoint::Engine::lmax_exceeded>(
                       [&] { (void)e.compute(d, shell(4, true, {0, 0, 0})); }),
                   "one-body shell above the engine's max_l throws lmax_exceeded");
        }

        // nuclear: shell sets, parameters in the constructor, copies, prescale
        {
            libaoint::Engine v1(Operator::nuclear, 2, 3, 1, 1e-15, charges);
            libaoint::Engine v2(Operator::nuclear, 2, 3, 2, 1e-15, charges);
            expect(v1.num_parameter_sets() == 2 && v1.nshellsets() == 12 && v2.nshellsets() == 78,
                   "nuclear with 2 charges: deriv1 / deriv2 -> 12 / 78 shell sets");
            const std::size_t n = d.size() * f.size();
            const auto& r1 = v1.compute(d, f);
            double sum_max = 0;
            for (std::size_t x = 0; x < 3; ++x)
                for (std::size_t i = 0; i < n; ++i)
                    sum_max = std::max(sum_max, std::abs(r1[x][i] + r1[3 + x][i] + r1[6 + x][i] +
                                                         r1[9 + x][i]));
            expect(r1.size() == 12 && sum_max < 1e-12,
                   "nuclear deriv1: shell and charge derivatives sum to zero");
            const auto& r2 = v2.compute(d, f);
            // coordinates 6..8 belong to charge 0 and 9..11 to charge 1; the
            // upper triangle over 12 coordinates stores (P, Q) at
            // P (25 - P) / 2 + Q - P
            bool cross_zero = r2.size() == 78;
            for (std::size_t P = 6; P < 9 && cross_zero; ++P)
                for (std::size_t Q = 9; Q < 12 && cross_zero; ++Q)
                    for (std::size_t i = 0; i < n && cross_zero; ++i)
                        cross_zero = r2[P * (25 - P) / 2 + Q - P][i] == 0.0;
            expect(cross_zero, "nuclear deriv2: sets of two different charges are zero");

            libaoint::Engine v(Operator::nuclear, 2, 3, 0, 1e-15, charges);
            std::vector<double> ref(v.compute(d, f)[0], v.compute(d, f)[0] + n);
            libaoint::Engine copy = v;
            const auto& rc = copy.compute(d, f);
            bool same = copy.num_parameter_sets() == 2;
            for (std::size_t i = 0; i < n; ++i) same = same && rc[0][i] == ref[i];
            expect(same, "copied nuclear Engine keeps its charges");
            v.prescale_by(-2.0);
            const auto& rs = v.compute(d, f);
            bool scaled = true;
            for (std::size_t i = 0; i < n; ++i)
                scaled = scaled && std::abs(rs[0][i] + 2.0 * ref[i]) < 1e-14;
            expect(scaled, "prescale_by scales one-body results");

            // set(Operator) switches between one- and two-body operators
            libaoint::Engine sw(Operator::overlap, 2, 3, 1);
            sw.set(Operator::coulomb);
            const bool two_body = sw.braket() == libaoint::BraKet::xx_xx && sw.nshellsets() == 12;
            sw.set_params(charges).set(Operator::nuclear);
            expect(two_body && sw.braket() == libaoint::BraKet::x_x && sw.nshellsets() == 12 &&
                       sw.compute(d, f).size() == 12,
                   "set(Operator) switches between one- and two-body operators");
        }
    }

    // --- Shell::unit() in the place of an ordinary shell ------------------------------
    {
        using libaoint::BraKet;
        using libaoint::Engine;
        using libaoint::Operator;
        const libaoint::Shell& unit = libaoint::Shell::unit();
        const auto x = shell(2, true, {0.1, 0.2, 0.3});
        const auto y = shell(1, false, {0.5, -0.3, 0.8});
        const auto z = shell(1, false, {-0.4, 0.1, 0.6});
        const std::size_t nyz = y.size() * z.size();
        const std::size_t n = x.size() * nyz;
        const auto close_sets = [](const std::vector<double>& a, const std::vector<double>& b) {
            double largest = 0.0, diff = 0.0;
            for (std::size_t i = 0; i < b.size(); ++i) {
                largest = std::max(largest, std::abs(b[i]));
                diff = std::max(diff, std::abs(a[i] - b[i]));
            }
            return a.size() == b.size() && diff <= 1e-12 * std::max(1.0, largest);
        };
        const std::vector<double> zeros(n, 0.0);

        // Every two-body operator: the four-shell call of a 4-centre engine
        // gives the sets of the 3-centre engine, and zeros for the unit shell.
        const libaoint::ContractedGaussianGeminal geminal{{0.3, 0.7}, {1.4, -0.2}};
        const std::vector<std::pair<Operator, libaoint::any>> kernels{
            {Operator::coulomb, libaoint::default_params(Operator::coulomb)},
            {Operator::erf_coulomb, 0.4},
            {Operator::erfc_coulomb, 0.4},
            {Operator::erfx_coulomb, std::array<double, 3>{0.4, 0.3, 0.7}},
            {Operator::cgtg, geminal},
            {Operator::cgtg_x_coulomb, geminal},
            {Operator::delcgtg2, geminal},
            {Operator::delta, libaoint::default_params(Operator::delta)},
            {Operator::r12, libaoint::default_params(Operator::r12)},
            {Operator::stg, 0.9},
            {Operator::stg_x_coulomb, 0.9},
        };
        for (int deriv = 0; deriv <= 2; ++deriv) {
            bool ok = true;
            for (const auto& [oper, params] : kernels) {
                Engine e4(oper, 2, 2, deriv, 1e-15, params, BraKet::xx_xx);
                Engine e3(oper, 2, 2, deriv, 1e-15, params, BraKet::xs_xx);
                const auto ref = libaoint_test::copy_sets(e3.compute(x, y, z), n);
                for (const std::size_t unit_centre : {std::size_t{1}, std::size_t{0}}) {
                    const auto out = libaoint_test::copy_sets(
                        unit_centre == 1 ? e4.compute(x, unit, y, z) : e4.compute(unit, x, y, z), n);
                    // coordinate of the 4-centre engine -> of the 3-centre one
                    const auto coord = [&](std::size_t P) {
                        const std::size_t c = P / 3;
                        return 3 * (c - (c > unit_centre ? 1 : 0)) + P % 3;
                    };
                    const auto is_unit = [&](std::size_t P) { return P / 3 == unit_centre; };
                    if (deriv == 0) {
                        ok = ok && out.size() == 1 && close_sets(out[0], ref[0]);
                    } else if (deriv == 1) {
                        ok = ok && out.size() == 12;
                        for (std::size_t P = 0; ok && P < 12; ++P) {
                            ok = is_unit(P) ? out[P] == zeros : close_sets(out[P], ref[coord(P)]);
                        }
                    } else {
                        ok = ok && out.size() == 78;
                        std::size_t t = 0;
                        for (std::size_t P = 0; P < 12; ++P) {
                            for (std::size_t Q = P; ok && Q < 12; ++Q, ++t) {
                                const std::size_t p = coord(P), q = coord(Q);
                                ok = is_unit(P) || is_unit(Q)
                                         ? out[t] == zeros
                                         : close_sets(out[t], ref[p * (17 - p) / 2 + q]);
                            }
                        }
                    }
                }
            }
            expect(ok, "unit shell in xx_xx, all two-body operators, deriv " + std::to_string(deriv));
        }

        // screening treats the pair with the unit shell as in the 3-centre integrals
        {
            bool ok = true;
            for (const auto method :
                 {libaoint::ScreeningMethod::Original, libaoint::ScreeningMethod::Conservative,
                  libaoint::ScreeningMethod::Schwarz, libaoint::ScreeningMethod::SchwarzInf}) {
                Engine e4(Operator::coulomb, 2, 2, 0, 1e-10);
                Engine e3(Operator::coulomb, 2, 2, 0, 1e-10,
                          libaoint::default_params(Operator::coulomb), BraKet::xs_xx);
                e4.set(method);
                e3.set(method);
                auto far = y;
                far.O = {{30.0, 0.0, 0.0}};
                const auto ref = libaoint_test::copy_sets(e3.compute(x, y, z), n);
                ok = ok && close_sets(libaoint_test::copy_sets(e4.compute(unit, x, y, z), n)[0], ref[0]) &&
                     e3.compute(x, far, z)[0] == nullptr && e4.compute(x, unit, far, z)[0] == nullptr &&
                     e4.compute(unit, x, far, z)[0] == nullptr;
            }
            expect(ok, "unit shell in xx_xx: every screening method");
        }

        // one-body operators: (d|O|unit) = (unit|O|d), and so for the derivatives
        // with the two centres exchanged; those of the unit shell are zero, and
        // so are all integrals of the operators that differentiate it
        {
            const Engine::point_charges_type charges{{1.5, {{0.4, -0.2, 0.1}}},
                                                     {-0.5, {{-0.7, 0.3, 1.1}}}};
            const std::array<double, 3> origin{{0.1, 0.2, 0.3}};
            const std::vector<std::pair<Operator, libaoint::any>> one_body{
                {Operator::overlap, libaoint::default_params(Operator::overlap)},
                {Operator::kinetic, libaoint::default_params(Operator::kinetic)},
                {Operator::nuclear, charges},
                {Operator::erf_nuclear, std::make_tuple(0.4, charges)},
                {Operator::erfc_nuclear, std::make_tuple(0.4, charges)},
                {Operator::emultipole1, origin},
                {Operator::emultipole3, origin},
                {Operator::sphemultipole, origin},
                {Operator::opVop, charges},
            };
            const auto dc = shell(2, false, {0.1, 0.2, 0.3});  // its integral is not zero
            const std::size_t nd = dc.size();
            const std::vector<double> none(nd, 0.0);
            const auto exchange = [](std::size_t P) { return P < 3 ? P + 3 : P < 6 ? P - 3 : P; };
            for (int deriv = 0; deriv <= 2; ++deriv) {
                bool ok = true;
                for (const auto& [oper, params] : one_body) {
                    Engine e(oper, 2, 2, deriv, 1e-15, params);
                    const auto left = libaoint_test::copy_sets(e.compute(dc, unit), nd);
                    const auto right = libaoint_test::copy_sets(e.compute(unit, dc), nd);
                    const bool with_charges = e.num_parameter_sets() == 2;
                    const std::size_t ncoord = with_charges ? 12 : 6;
                    const std::size_t nderiv =
                        deriv == 0 ? 1 : deriv == 1 ? ncoord : ncoord * (ncoord + 1) / 2;
                    const std::size_t ncomp = left.size() / nderiv;
                    ok = ok && left.size() == ncomp * nderiv && right.size() == left.size();
                    const auto compare = [&](std::size_t dl, std::size_t dr, bool zero) {
                        for (std::size_t m = 0; ok && m < ncomp; ++m) {
                            const auto& l = left[dl * ncomp + m];
                            ok = close_sets(l, zero ? none : right[dr * ncomp + m]);
                        }
                    };
                    const bool vanishes = oper == Operator::kinetic || oper == Operator::opVop;
                    if (deriv == 0) {
                        compare(0, 0, vanishes);
                        ok = ok && close_sets(left[0], none) == vanishes;
                    } else if (deriv == 1) {
                        for (std::size_t P = 0; P < ncoord; ++P) {
                            compare(P, exchange(P), vanishes || (P >= 3 && P < 6));
                        }
                    } else {
                        const auto tri = [ncoord](std::size_t P, std::size_t Q) {
                            if (P > Q) std::swap(P, Q);
                            return P * (2 * ncoord - 1 - P) / 2 + Q;
                        };
                        for (std::size_t P = 0; P < ncoord; ++P) {
                            for (std::size_t Q = P; Q < ncoord; ++Q) {
                                const bool of_unit = (P >= 3 && P < 6) || (Q >= 3 && Q < 6);
                                compare(tri(P, Q), tri(exchange(P), exchange(Q)), vanishes || of_unit);
                            }
                        }
                    }
                }
                expect(ok, "unit shell with one-body operators, deriv " + std::to_string(deriv));
            }
        }

        // the integral over a pair of unit shells does not exist
        {
            Engine s1(Operator::overlap, 2, 2);
            Engine e4(Operator::coulomb, 2, 2);
            Engine e3(Operator::coulomb, 2, 2, 0, 1e-15, libaoint::default_params(Operator::coulomb),
                      BraKet::xs_xx);
            expect(throws<std::invalid_argument>([&] { (void)s1.compute(unit, unit); }) &&
                       throws<std::invalid_argument>([&] { (void)e4.compute(unit, unit, x, y); }) &&
                       throws<std::invalid_argument>([&] { (void)e4.compute(x, y, unit, unit); }) &&
                       throws<std::invalid_argument>([&] { (void)e3.compute(unit, x, y); }) &&
                       throws<std::invalid_argument>([&] { (void)e3.compute(x, unit, unit); }),
                   "two unit shells in one pair are rejected");
            // the engines work on after the exception
            expect(s1.compute(x, unit)[0] != nullptr && e4.compute(x, unit, y, z)[0] != nullptr,
                   "unit shell accepted after a rejected call");
        }
    }

    // --- thread safety: one Engine copy per thread --------------------------------
    {
        std::vector<libaoint::Shell> shells;
        const std::array<double, 3> O[4] = {{0, 0, 0}, {0.9, 0.1, -0.3}, {-0.5, 1.1, 0.4}, {0.2, -0.8, 1.0}};
        for (int l = 0; l <= 4; ++l) shells.push_back(shell(l, l >= 2, O[l % 4]));
        const std::size_t ns = shells.size();
        libaoint::Engine proto(libaoint::Operator::coulomb, 2, 4, 1);
        // serial reference: checksum per quartet
        std::vector<double> serial(ns * ns * ns * ns, 0.0), parallel(serial.size(), 0.0);
        auto work = [&](libaoint::Engine& e, std::size_t first, std::size_t stride, std::vector<double>& out) {
            for (std::size_t q = first; q < out.size(); q += stride) {
                const std::size_t a = q / (ns * ns * ns), b = q / (ns * ns) % ns, c = q / ns % ns, d = q % ns;
                const auto& r = e.compute(shells[a], shells[b], shells[c], shells[d]);
                const std::size_t n = shells[a].size() * shells[b].size() * shells[c].size() * shells[d].size();
                double s = 0;
                for (const double* p : r)
                    for (std::size_t i = 0; i < n; ++i) s += p[i] * static_cast<double>(i + 1);
                out[q] = s;
            }
        };
        {
            libaoint::Engine e = proto;
            work(e, 0, 1, serial);
        }
        std::vector<std::thread> threads;
        const std::size_t nthreads = 4;
        for (std::size_t t = 0; t < nthreads; ++t) {
            threads.emplace_back([&, t] {
                libaoint::Engine e = proto;
                work(e, t, nthreads, parallel);
            });
        }
        for (auto& th : threads) th.join();
        expect(serial == parallel, "4 threads with Engine copies reproduce the serial results");
    }

    // --- primitive-pair cache: in-place changes must never reuse stale data ------
    {
        // contracted shells (>= 4 primitive pairs per shell pair are cached)
        auto make = [](int l, std::array<double, 3> O, double c2) {
            return libaoint::Shell{{4.0, 1.2, 0.35}, {{l, l >= 2, {0.3, 0.6, c2}}}, O};
        };
        libaoint::Shell a = make(1, {0, 0, 0}, 0.4), b = make(2, {0.7, 0.2, -0.4}, 0.5),
                      c = make(0, {-0.3, 0.9, 0.6}, 0.2), d = make(1, {0.1, -0.6, 1.1}, 0.3);
        const std::size_t n = a.size() * b.size() * c.size() * d.size();
        auto run = [&](int deriv) {
            libaoint::Engine e(libaoint::Operator::coulomb, 3, 2, deriv);
            const auto& r = e.compute(a, b, c, d);
            std::vector<double> v;
            for (const double* p : r) v.insert(v.end(), p, p + n);
            return v;
        };
        auto cold = [&](int deriv) {  // fresh thread = empty thread-local cache
            std::vector<double> v;
            std::thread th([&] { v = run(deriv); });
            th.join();
            return v;
        };
        bool ok = true;
        for (int deriv = 0; deriv <= 2; ++deriv) {
            const auto first = run(deriv);   // fills the cache
            const auto warm = run(deriv);    // served from the cache
            ok = ok && first == warm && warm == cold(deriv);
        }
        expect(ok, "pair cache: warm results bit-identical to a cold cache");
        // change shells in place (same objects): moved centre, new coefficients
        const auto before = run(1);
        b.O[1] += 0.25;
        c.contr[0].coeff[1] *= 1.5;
        const auto after_warm = run(1);
        const auto after_cold = cold(1);
        expect(after_warm == after_cold && after_warm != before,
               "pair cache: modified shells are recomputed, not reused");
    }

    // --- BasisSet from a g94 file -------------------------------------------------
    {
        TempDir tmp("libaoint_test_api");
        const auto& dir = tmp.path;
        EnvGuard guard_libaoint("LIBAOINT_DATA_PATH");
        {
            std::ofstream os(dir / "mini-basis.g94");
            os << "! test basis\n****\nH     0\nS   2   1.00\n      3.0  0.4\n      0.6  0.7\n"
                  "P   1   1.00\n      0.8D+00  1.0D+00\n****\nO     0\nSP   2   1.00\n"
                  "      5.0  0.3  0.2\n      1.0  0.8  0.9\nD   1   1.00\n      1.2  1.0\n****\n";
        }
        const auto file = (dir / "mini-basis.g94").string();
        const auto lib = libaoint::BasisSet::read_g94_basis_library(file);
        expect(lib.size() > 8 && lib[1].size() == 2 && lib[8].size() == 3,
               "read_g94_basis_library (SP split, D/F exponents)");
        expect(lib[8][2].contr[0].l == 2 && lib[8][2].contr[0].pure, "d shells are pure by default");

        std::istringstream xyz("3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n");
        const auto atoms = libaoint::read_dotxyz(xyz);
        expect(atoms.size() == 3 && atoms[0].atomic_number == 8, "read_dotxyz");
        libaoint::BasisSet bs(atoms, lib, "mini-basis");
        expect(bs.size() == 7 && bs.nbf() == 1 + 3 + 5 + 2 * (1 + 3) && bs.max_l() == 2 &&
                   bs.max_nprim() == 2,
               "BasisSet from element bases");
        expect(bs.shell2atom()[0] == 0 && bs.shell2atom()[6] == 2 && bs.atom2shell()[1].size() == 2,
               "shell2atom / atom2shell");
        expect(bs.shell2bf()[3] == 9, "shell2bf");
        bs.set_pure(false);
        expect(bs.nbf() == 1 + 3 + 6 + 2 * (1 + 3), "set_pure(false)");
        set_env("LIBAOINT_DATA_PATH", dir.string());
        libaoint::BasisSet named("MINI-BASIS", atoms);
        expect(named.size() == 7, "BasisSet(name, atoms) via LIBAOINT_DATA_PATH");
    }

    // --- operator parameters: where libaoint is more lenient than libint2 ---------------
    {
        using libaoint::Engine;
        using libaoint::Operator;
        const libaoint::Shell s{{1.3}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
        const Engine::point_charges_type q{{8.0, {{0.0, 0.0, 0.0}}}};
        const double pi = std::acos(-1.0);
        const double v_ref = -16.0 * std::sqrt(2.6 / pi);

        // caught as code written for libint2 catches it
        bool is_bad_params = false, has_hint = false;
        try {
            Engine e(Operator::nuclear, 1, 0, 0, 1e-15, 0.5);
        } catch (const std::bad_any_cast& e) {
            is_bad_params = dynamic_cast<const Engine::bad_params*>(&e) != nullptr;
            has_hint = std::string(e.what()).find("set_params") != std::string::npos;
        }
        expect(is_bad_params && has_hint,
               "wrong parameters: a std::bad_any_cast that is an Engine::bad_params naming set_params");

        Engine v(Operator::nuclear, 1, 0, 0, 1e-15, q);
        v.set(Operator::overlap);
        const bool overlap = std::abs(v.compute(s, s)[0][0] - 1.0) < 1e-14;
        v.set(Operator::nuclear);
        expect(overlap && v.point_charges().size() == 1 &&
                   std::abs(v.compute(s, s)[0][0] - v_ref) < 1e-12,
               "set(Operator) keeps the point charges");

        // a number of any arithmetic type is omega
        Engine e(Operator::erf_coulomb, 1, 0, 0, 1e-15, 1);
        const bool from_int = e.omega() == 1.0;
        e.set_params(0.25f);
        const bool from_float = e.omega() == 0.25;
        e.set_params(std::any(0.5));
        expect(from_int && from_float && e.omega() == 0.5 && e.point_charges().empty(),
               "omega from int, float and any(double)");
        e.set_params(q);  // replaces the number: one parameter slot
        expect(e.omega() == 0.0 && e.point_charges().size() == 1 &&
                   throws<Engine::bad_params>([&] { (void)e.compute(s, s, s, s); }),
               "set_params replaces what the slot held");

        // delcgtg2 without parameters: the default, a geminal without terms
        // (libint2 2.13.1 throws std::bad_any_cast from the constructor)
        Engine g(Operator::delcgtg2, 1, 0, 0, 1e-15);
        const double* g0 = g.compute(s, s, s, s)[0];
        const bool empty_is_zero = g0 == nullptr || g0[0] == 0.0;
        g.set_params(libaoint::ContractedGaussianGeminal{{0.6, 1.0}});
        const double* g1 = g.compute(s, s, s, s)[0];
        expect(empty_is_zero && g1 != nullptr && g1[0] > 0.0,
               "delcgtg2 constructed without parameters: no geminal, integrals 0");

        // a refused set() leaves the engine as it was
        Engine c(Operator::coulomb, 1, 0, 0, 1e-15, libaoint::default_params(Operator::coulomb),
                 libaoint::BraKet::xs_xs);
        const bool refused =
            throws<std::invalid_argument>([&] { c.set(static_cast<Operator>(1000)); }) &&
            throws<std::invalid_argument>([&] { c.set(libaoint::BraKet::x_x); });
        expect(refused && c.oper() == Operator::coulomb && c.braket() == libaoint::BraKet::xs_xs &&
                   c.compute(s, s)[0] != nullptr,
               "a refused set(Operator) / set(BraKet) changes nothing");
    }

    // --- basis set files: libaoint's rules ----------------------------------------------
    {
        namespace fs = std::filesystem;
        TempDir tmp("libaoint_test_api_data");
        const auto& root = tmp.path;
        EnvGuard guard_libaoint("LIBAOINT_DATA_PATH");
        EnvGuard guard_libint("LIBINT_DATA_PATH");
        fs::create_directories(root / "one" / "basis");
        fs::create_directories(root / "two");
        auto write = [](const fs::path& file, const std::string& text) {
            std::ofstream os(file);
            os << text;
        };
        const std::string one_shell = "****\nH 0\nS 1 1.00\n 1.0 1.0\n****\n";
        const std::string two_shells = "****\nH 0\nS 1 1.00\n 1.0 1.0\nS 1 1.00\n 0.3 1.0\n****\n";
        write(root / "one" / "basis" / "probe.g94", one_shell);
        write(root / "one" / "probe.g94", two_shells);  // shadowed by basis/
        write(root / "two" / "probe.g94", two_shells);
        write(root / "two" / "probe-s.g94", one_shell);
        // "L": SP shell if the primitives have two coefficients (old files),
        // l = 9 otherwise; exponents with D, a leading +, a scale factor
        write(root / "two" / "labels.g94",
              "! comment\n****\nC 0\nL 2 1.00\n 5.0 0.3 0.2\n 1.0 0.8 0.9\n"
              "L 1 1.00\n +0.5D+00 1.0d0\nS 1 2.00\n 1.0 1.0\n****\n");
        write(root / "two" / "broken.g94", "****\nH 0\nS 2 1.00\n 1.0 1.0\n****\n");
        write(root / "two" / "unknown.g94", "****\nQq 0\nS 1 1.00\n 1.0 1.0\n****\n");
        write(root / "two" / "neg_nprim.g94", "****\nH 0\nS -3 1.00\n 1.0 1.0\n****\n");
        const std::vector<libaoint::Atom> h{{1, 0.0, 0.0, 0.0}};

        set_env("LIBAOINT_DATA_PATH", (root / "one").string());
        set_env("LIBINT_DATA_PATH", (root / "two").string());
        const bool libaoint_first = libaoint::BasisSet("probe", h).size() == 1 &&
                                  libaoint::BasisSet::data_path() == (root / "one" / "basis").string();
        set_env("LIBAOINT_DATA_PATH", "");
        expect(libaoint_first && libaoint::BasisSet("probe", h).size() == 2 &&
                   libaoint::BasisSet::data_path() == (root / "two").string(),
               "data_path(): LIBAOINT_DATA_PATH before LIBINT_DATA_PATH, basis/ sub-directory");
        expect(libaoint::BasisSet("PROBE-*", h).size() == 1,
               "'*' in a basis set name may be spelled 's' in the file name");

        const auto lib = libaoint::BasisSet::read_g94_basis_library((root / "two" / "labels.g94").string());
        const auto& c = lib[6];
        expect(c.size() == 4 && c[0].contr[0].l == 0 && c[1].contr[0].l == 1 && c[0].nprim() == 2 &&
                   c[2].contr[0].l == 9 && c[2].contr[0].pure && c[2].alpha[0] == 0.5 &&
                   c[3].alpha[0] == 4.0,
               "g94: L with two coefficient columns is SP, else l = 9; D exponents; scale factor");
        expect(throws<std::logic_error>([&] {
                   (void)libaoint::BasisSet::read_g94_basis_library((root / "two" / "broken.g94").string());
               }) &&
                   throws<std::logic_error>([&] {
                       (void)libaoint::BasisSet::read_g94_basis_library(
                           (root / "two" / "unknown.g94").string());
                   }) &&
                   throws<std::logic_error>([&] {
                       (void)libaoint::BasisSet::read_g94_basis_library(
                           (root / "two" / "neg_nprim.g94").string());
                   }),
               "g94: truncated shell, unknown element, or negative nprim throws std::logic_error");

        set_env("LIBINT_DATA_PATH", (root / "nowhere").string());
        expect(throws<std::system_error>([&] { (void)libaoint::BasisSet("probe", h); }) &&
                   throws<std::system_error>([] { (void)libaoint::BasisSet::data_path(); }),
               "a data path that is not a directory throws std::system_error");
    }

    // --- public utilities: beyond what libint2 offers or guarantees ---------------------
    {
        using Coefs = libaoint::solidharmonics::SolidHarmonicsCoefficients<double>;
        // d0 = zz - (xx + yy) / 2, with every Cartesian function normalized like x^l
        expect(Coefs::coeff(2, 0, 0, 0, 2) == 1.0 && Coefs::coeff(2, 0, 2, 0, 0) == -0.5 &&
                   Coefs::coeff(2, 0, 1, 1, 0) == 0.0 && Coefs::coeff(2, 0, 1, 1, 1) == 0.0 &&
                   Coefs::instance(8).nnz(8) > 0,
               "SolidHarmonicsCoefficients::coeff");
        expect(throws<std::out_of_range>([] { (void)Coefs::instance(9); }) &&
                   throws<std::out_of_range>([] { Coefs c(static_cast<unsigned char>(9)); }),
               "solid harmonics beyond l = 8 throw std::out_of_range");

        expect(libaoint::supports("eri_iiii_d0") && libaoint::supports("eri_hhhh_d1") &&
                   libaoint::supports("eri_gggg_d2") && libaoint::supports("onebody_ii_d0") &&
                   libaoint::supports("eri_iiI_d0") && libaoint::supports("eri_II_d0") &&
                   !libaoint::supports("eri_iiii_d1") && !libaoint::supports("eri_kkkk_d0") &&
                   !libaoint::supports("eri_gggg_d3") && !libaoint::supports("eri"),
               "supports(): libaoint's limits (i, h, g for derivative orders 0, 1, 2)");
    }

    // --- the two-body operators of the general path ------------------------------------
    {
        using libaoint::BraKet;
        using libaoint::Engine;
        using libaoint::Operator;
        using Geminal = libaoint::ContractedGaussianGeminal;
        const auto a = shell(2, true, {0.0, 0.1, -0.2});
        const auto b = shell(1, false, {0.7, -0.3, 0.4});
        const auto c = shell(3, true, {-0.5, 0.6, 0.2});
        const auto d = shell(0, false, {0.3, 0.9, -0.8});
        const std::size_t n = a.size() * b.size() * c.size() * d.size();
        // largest difference of the shell sets of two engines, relative to the largest value
        const auto difference = [&](Engine& x, Engine& y) {
            const auto vx = libaoint_test::copy_sets(x.compute(a, b, c, d), n);
            const auto vy = libaoint_test::copy_sets(y.compute(a, b, c, d), n);
            if (vx.size() != vy.size()) return 1.0;
            double diff = 0.0, scale = 1e-300;
            for (std::size_t t = 0; t < vx.size(); ++t) {
                for (std::size_t i = 0; i < n; ++i) {
                    diff = std::max(diff, std::abs(vx[t][i] - vy[t][i]));
                    scale = std::max(scale, std::abs(vx[t][i]));
                }
            }
            return diff / scale;
        };
        // limits in which a kernel of the general path is 1/r12: the general
        // path against the optimized kernels, for every derivative order
        bool coulomb_limits = true;
        for (int deriv = 0; deriv <= 2; ++deriv) {
            Engine coulomb(Operator::coulomb, 2, 3, deriv, 1e-30);
            Engine geminal(Operator::cgtg_x_coulomb, 2, 3, deriv, 1e-30, Geminal{{0.0, 1.0}});
            Engine yukawa(Operator::yukawa, 2, 3, deriv, 1e-30, 0.0);
            coulomb_limits = coulomb_limits && difference(coulomb, geminal) < 1e-11 &&
                             difference(coulomb, yukawa) < 1e-11;
        }
        expect(coulomb_limits,
               "cgtg_x_coulomb with exponent 0 and yukawa with zeta = 0 are coulomb (deriv 0-2)");
        {
            // kernel 1: the product of two overlap integrals
            Engine one(Operator::cgtg, 2, 3, 0, 1e-30, Geminal{{0.0, 1.0}});
            Engine stg(Operator::stg, 2, 3, 0, 1e-30, 0.0);
            Engine overlap(Operator::overlap, 2, 3);
            const auto v = libaoint_test::copy_sets(one.compute(a, b, c, d), n);
            const auto sab = libaoint_test::copy_sets(overlap.compute(a, b), a.size() * b.size());
            const auto scd = libaoint_test::copy_sets(overlap.compute(c, d), c.size() * d.size());
            double diff = 0.0;
            for (std::size_t i = 0; i < a.size() * b.size(); ++i) {
                for (std::size_t j = 0; j < c.size() * d.size(); ++j) {
                    diff = std::max(diff,
                                    std::abs(v[0][i * c.size() * d.size() + j] - sab[0][i] * scd[0][j]));
                }
            }
            expect(diff < 1e-13 && difference(one, stg) < 1e-12,
                   "cgtg with exponent 0 and stg with zeta = 0: (ab|cd) = S_ab S_cd");
        }
        {
            // a geminal is linear in its coefficients, and a short-range one
            // tends to (pi / g)^(3/2) delta(r12)
            const Geminal two{{0.4, 1.5}, {2.0, -0.5}};
            Engine sum(Operator::cgtg, 2, 3, 0, 1e-30, two);
            Engine first(Operator::cgtg, 2, 3, 0, 1e-30, Geminal{{0.4, 1.0}});
            Engine second(Operator::cgtg, 2, 3, 0, 1e-30, Geminal{{2.0, 1.0}});
            const auto vs = libaoint_test::copy_sets(sum.compute(a, b, c, d), n);
            const auto v1 = libaoint_test::copy_sets(first.compute(a, b, c, d), n);
            const auto v2 = libaoint_test::copy_sets(second.compute(a, b, c, d), n);
            double diff = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                diff = std::max(diff, std::abs(vs[0][i] - 1.5 * v1[0][i] + 0.5 * v2[0][i]));
            }
            const double g = 1e9;
            Engine narrow(Operator::cgtg, 2, 3, 0, 1e-30,
                          Geminal{{g, std::pow(g / std::acos(-1.0), 1.5)}});
            Engine delta(Operator::delta, 2, 3, 0, 1e-30);
            expect(diff < 1e-14 && difference(delta, narrow) < 1e-6,
                   "cgtg is linear in the coefficients; a narrow geminal tends to delta");
        }
        {
            // permutational symmetry of a kernel of the general path
            Engine stg(Operator::stg, 2, 3, 1, 1e-30, 1.1);
            const auto v = libaoint_test::copy_sets(stg.compute(a, b, c, d), n);
            const auto u = libaoint_test::copy_sets(stg.compute(c, d, a, b), n);
            double diff = 0.0;
            const std::size_t nab = a.size() * b.size(), ncd = c.size() * d.size();
            for (int t = 0; t < 12; ++t) {
                const int swapped = (t + 6) % 12;  // centres (a, b, c, d) <-> (c, d, a, b)
                for (std::size_t i = 0; i < nab; ++i) {
                    for (std::size_t j = 0; j < ncd; ++j) {
                        diff = std::max(diff, std::abs(v[static_cast<std::size_t>(t)][i * ncd + j] -
                                                       u[static_cast<std::size_t>(swapped)][j * nab + i]));
                    }
                }
            }
            expect(diff < 1e-12, "stg first derivatives: (ab|cd) = (cd|ab)");
        }
        expect(throws<Engine::bad_params>([&] {
                   Engine e(Operator::cgtg, 2, 3);
                   e.set_params(1.0);
                   e.compute(a, b, c, d);
               }),
               "cgtg with a number instead of a geminal: Engine::bad_params");
    }

    // --- fitting shells, screening ---------------------------------------------------------
    {
        using libaoint::BraKet;
        using libaoint::Engine;
        using libaoint::Operator;
        const auto params = libaoint::default_params(Operator::coulomb);
        expect(libaoint::max_am_fitting(0) == 7 && libaoint::max_am_fitting(1) == 6 &&
                   libaoint::max_am_fitting(2) == 5 && libaoint::supports("eri_KK_d0") &&
                   libaoint::supports("eri_iiK_d0") && libaoint::supports("eri_II_d1") &&
                   !libaoint::supports("eri_KK_d1") && !libaoint::supports("eri_LL_d0"),
               "max_am_fitting(), supports(): fitting shells up to k, i, h");
        bool accepted = true;
        for (const auto braket : {BraKet::xs_xx, BraKet::xx_xs, BraKet::xs_xs}) {
            for (int deriv = 0; deriv <= 2; ++deriv) {
                const int lmax = libaoint::max_am_fitting(deriv);
                try {
                    Engine e(Operator::coulomb, 1, lmax, deriv, 1e-12, params, braket);
                    accepted = accepted && static_cast<int>(e.max_l()) == lmax;
                } catch (...) {
                    accepted = false;
                }
                accepted = accepted && throws<Engine::lmax_exceeded>([&] {
                    Engine e(Operator::coulomb, 1, lmax + 1, deriv, 1e-12, params, braket);
                });
            }
        }
        expect(accepted && throws<Engine::lmax_exceeded>(
                               [&] { Engine e(Operator::coulomb, 1, 7, 0, 1e-12, params, BraKet::xx_xx); }),
               "3- and 2-centre engines accept max_l up to max_am_fitting(), 4-centre ones do not");
        const libaoint::Shell k{{1.1}, {{7, true, {1.0}}}, {{0.0, 0.0, 0.0}}};
        const libaoint::Shell s0{{0.8}, {{0, false, {1.0}}}, {{0.3, -0.5, 0.7}}};
        Engine e3(Operator::coulomb, 1, 7, 0, 1e-12, params, BraKet::xs_xx);
        expect(e3.compute(k, s0, s0)[0] != nullptr &&
                   throws<Engine::lmax_exceeded>([&] { e3.compute(s0, k, s0); }) &&
                   throws<Engine::lmax_exceeded>([&] { e3.set(BraKet::xx_xx); }),
               "only the fitting shell may exceed max_am(); set(BraKet) rechecks max_l");
        Engine erf3(Operator::erf_coulomb, 1, 7, 0, 1e-12, 0.5, BraKet::xs_xs);
        Engine yuk3(Operator::yukawa, 1, 7, 0, 1e-12, 0.5, BraKet::xs_xs);
        expect(erf3.compute(k, k)[0][0] > 0.0 && yuk3.compute(k, k)[0][0] > 0.0,
               "k fitting shells with erf_coulomb and yukawa");

        // screening: no primitive quartet above the precision -> null targets
        const libaoint::Shell t{{50.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
        const auto at = [](double z) {
            return libaoint::Shell{{50.0}, {{0, false, {1.0}}}, {{0.0, 0.0, z}}};
        };
        Engine e(Operator::coulomb, 1, 0, 1);
        const auto& far = e.compute(t, at(3.0), t, at(3.0));
        bool all_null = far.size() == 12;
        for (const double* p : far) all_null = all_null && p == nullptr;
        expect(all_null && e.compute(t, at(1.0), t, at(1.0))[0] == nullptr &&
                   e.compute(t, at(0.8), t, at(0.8))[0] != nullptr,
               "screened-out quartets: every target is null");
        e.set_precision(0.0);
        expect(e.compute(t, at(3.0), t, at(3.0))[0] != nullptr,
               "precision 0 switches the screening off");
        // ScreeningMethod::Original (the default, as in libint2) estimates a
        // primitive pair by exp(-mu |AB|^2) and its coefficients alone;
        // Conservative bounds the integrals.  Diffuse pairs far apart tell
        // them apart: two s functions of exponent 0.02 at 36.7 bohr.
        const libaoint::Shell diffuse{{0.02}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
        const libaoint::Shell diffuse_far{{0.02}, {{0, false, {1.0}}}, {{0.0, 0.0, 36.7}}};
        Engine original(Operator::coulomb, 1, 0);
        Engine conservative(Operator::coulomb, 1, 0);
        conservative.set(libaoint::ScreeningMethod::Conservative);
        const double* kept =
            conservative.compute(diffuse, diffuse_far, diffuse, diffuse_far)[0];
        expect(original.compute(diffuse, diffuse_far, diffuse, diffuse_far)[0] == nullptr &&
                   kept != nullptr && kept[0] > 1e-13 && kept[0] < 1e-12,
               "ScreeningMethod::Original drops, Conservative keeps a diffuse quartet of 3e-13");
        // precomputed shell pairs decide in the same way
        const libaoint::ShellPair far_pair(t, at(3.0), std::log(2.2e-16));
        Engine ep(Operator::coulomb, 1, 0);
        expect(far_pair.primpairs.empty() &&
                   ep.compute2<Operator::coulomb, BraKet::xx_xx, 0>(t, at(3.0), t, at(3.0),
                                                                     &far_pair, &far_pair)[0] ==
                       nullptr,
               "an empty ShellPair gives null targets");
    }

    // --- utility headers: what libint2 does differently or cannot show ------------------
    {
        // Tensor: const access (libint2's operator() is non-const and its
        // const data(index...) ignores the index)
        libaoint::Tensor<double> t(3, 2, 2);
        *t.data(2, 1, 0) = 4.5;
        const libaoint::Tensor<double>& ct = t;
        expect(ct(2, 1, 0) == 4.5 && ct.data(2, 1, 0) == ct.data() + 10 && ct(0, 0, 0) == 0.0,
               "Tensor: const operator() and data(index...)");
    }

    // --- Phase 4 hardening checks ------------------------------------------------------
    {
        // finalize() resets global configuration flags even when !initialized()
        libaoint::finalize();
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Gaussian);
        libaoint::Shell::do_enforce_unit_normalization(false);
        libaoint::default_screening_method(libaoint::ScreeningMethod::Schwarz);
        libaoint::finalize();
        expect(!libaoint::initialized() &&
                   libaoint::solid_harmonics_ordering() == libaoint::SHGShellOrdering_Standard &&
                   libaoint::Shell::do_enforce_unit_normalization() &&
                   libaoint::default_screening_method() == libaoint::ScreeningMethod::Original,
               "finalize() resets global ordering, Shell unit-normalization, and screening method");
        std::ostringstream vlog;
        libaoint::initialize(vlog);
        expect(libaoint::initialized() && libaoint::verbose() && &libaoint::verbose_stream() == &vlog,
               "initialize(os) publishes verbose_stream cleanly");
        libaoint::finalize();
        libaoint::initialize();

        // Shell::renorm() validates exponents and handles zero contractions without NaN
        expect(throws<std::invalid_argument>([] {
                   libaoint::Shell bad{{-0.5}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
                   (void)bad;
               }) &&
                   throws<std::invalid_argument>([] {
                       libaoint::Shell bad{{0.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
                       (void)bad;
                   }),
               "Shell rejects non-positive exponents during renorm()");
        const libaoint::Shell zero_c{{1.0, 0.5}, {{1, false, {0.0, 0.0}}}, {{0.0, 0.0, 0.0}}};
        expect(zero_c.contr[0].coeff[0] == 0.0 && zero_c.contr[0].coeff[1] == 0.0 &&
                   !std::isnan(zero_c.contr[0].coeff[0]),
               "Shell handles zero contraction coefficients without NaN");

        // ShellPair guards zero-gamma and NaN screening estimates
        const libaoint::ShellPair uu(libaoint::Shell::unit(), libaoint::Shell::unit(), -100.0);
        const libaoint::Shell s_ok{{1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
        const libaoint::ShellPair nan_sp(
            s_ok, s_ok, -100.0, libaoint::ScreeningMethod::Schwarz,
            [](const libaoint::Shell&, std::size_t, const libaoint::Shell&, std::size_t) {
                return std::numeric_limits<double>::quiet_NaN();
            });
        expect(uu.primpairs.empty() && nan_sp.primpairs.empty(),
               "ShellPair skips zero-gamma and NaN-screened pairs");

        // read_dotxyz rejects negative atom count
        std::istringstream neg_xyz("-5\nbad\n");
        expect(throws<std::logic_error>([&] { (void)libaoint::read_dotxyz(neg_xyz); }),
               "read_dotxyz rejects negative atom counts");

        // BasisSet with coincident atoms preserves exact atom attribution
        std::vector<std::vector<libaoint::Shell>> elem_bases(10);
        elem_bases[1].push_back(libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}});
        elem_bases[8].push_back(libaoint::Shell{{2.0}, {{0, false, {1.0}}}, {{0, 0, 0}}});
        elem_bases[8].push_back(libaoint::Shell{{0.8}, {{1, false, {1.0}}}, {{0, 0, 0}}});
        const std::vector<libaoint::Atom> coincident{{1, 0.5, 0.5, 0.5}, {8, 0.5, 0.5, 0.5}};
        const libaoint::BasisSet coin_bs(coincident, elem_bases);
        expect(coin_bs.shell2atom() == std::vector<long>({0, 1, 1}) &&
                   coin_bs.atom2shell()[0] == std::vector<long>({0}) &&
                   coin_bs.atom2shell()[1] == std::vector<long>({1, 2}),
               "BasisSet preserves exact shell2atom/atom2shell for coincident atoms");

        // SolidHarmonicsCoefficients: dynamic ordering switch, make_instance range, cart-cart tform
        using Coefs = libaoint::solidharmonics::SolidHarmonicsCoefficients<double>;
        const auto& std_d = Coefs::instance(2);
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Gaussian);
        const auto& gauss_d = Coefs::instance(2);
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Standard);
        expect(std_d.nnz(0) == 1 && gauss_d.nnz(0) == 3 &&
                   throws<std::out_of_range>([] { (void)Coefs::make_instance(256); }),
               "SolidHarmonicsCoefficients::instance() follows ordering dynamically; make_instance validates l");
        const libaoint::Shell::Contraction c_row{2, false, {1.0}};
        const libaoint::Shell::Contraction c_col{1, false, {1.0}};
        std::vector<double> cart_in(18), cart_out(18, -1.0);
        for (std::size_t i = 0; i < cart_in.size(); ++i) cart_in[i] = static_cast<double>(i + 1);
        libaoint::solidharmonics::tform(c_row, c_col, cart_in.data(), cart_out.data());
        expect(cart_out == cart_in,
               "solidharmonics::tform copies unchanged when both shells are Cartesian");

        // Tensor: non-const operator(), non-const copy constructor, 0-arg access
        {
            libaoint::Tensor<int> t(2, 3);
            t(1, 2) = 42;
            libaoint::Tensor<int> copy(t);
            expect(copy(1, 2) == 42 && t() == t(0, 0) && t.data() == &t(0, 0),
                   "Tensor: non-const operator(), copy from non-const, 0-arg access");
        }

        // DerivMapGenerator returns const references
        static_assert(std::is_const_v<std::remove_reference_t<decltype(
                          libaoint::DerivMapGenerator::instance(1, libaoint::BraKet::xx_xx))>>,
                      "DerivMapGenerator::instance must return const ref");
        expect(true, "DerivMapGenerator const refs");
    }

    // --- Audit refactoring checks: Span<T>, is_operator_param_v, set_params_checked,
    //     zero-copy shared_ptr<const ShellBlockNorms> screeners, and pair-cache epoch rollover ---
    {
        using namespace libaoint;

        // 1. `libaoint::Span<T>` & `make_span`, `BasisContext` Span constructors, `GridPotentialEngine` Span overloads
        std::array<int, 4> nums{{10, 20, 30, 40}};
        Span<int> sp = make_span(nums);
        Span<const int> csp = sp;
        expect(!sp.empty() && sp.size() == 4 && sp.size_bytes() == 4 * sizeof(int) &&
                   sp.front() == 10 && sp.back() == 40 &&
                   sp.first(2).size() == 2 && sp.first(2)[1] == 20 &&
                   sp.last(2).size() == 2 && sp.last(2)[0] == 30 &&
                   csp.subspan(1, 2).size() == 2 && csp.subspan(1, 2)[0] == 20 &&
                   throws<std::out_of_range>([&] { (void)csp.subspan(5); }) &&
                   throws<std::out_of_range>([&] { (void)csp.first(5); }) &&
                   throws<std::out_of_range>([&] { (void)csp.last(5); }),
               "Span<T> views, subspan/first/last bounds checks, and const conversion");

        const std::array<Shell, 2> sh_arr{{
            Shell({1.5, 0.4}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
            Shell({0.9}, {{1, false, {1.0}}}, {{0.6, -0.2, 0.3}}),
        }};
        const std::array<int, 2> at_arr{{0, 1}};
        const BasisContext ctx_span(make_span(sh_arr), make_span(at_arr));
        const BasisContext ctx_fact = BasisContext::from_shells(make_span(sh_arr), make_span(at_arr));
        expect(ctx_span.nshells() == 2 && ctx_span.nbf() == 4 && ctx_span.natoms() == 2 &&
                   ctx_fact.nshells() == 2 && ctx_fact.shell_atom(1) == 1,
               "BasisContext Span<const Shell> constructor and BasisContext::from_shells");

        const std::array<std::array<double, 3>, 2> grids_arr{{
            {{0.25, -0.3, 0.5}},
            {{-0.4, 0.7, 0.1}},
        }};
        GridPotentialEngine ge(1, 0);
        Workspace ws;
        std::array<double, 6> g_from_span{}, g_from_ptr{};
        ge.compute(ctx_span, 0, 1, make_span(grids_arr), g_from_span.data(), ws);
        ge.compute(sh_arr[0], sh_arr[1], grids_arr.data(), grids_arr.size(), g_from_ptr.data(), ws);
        expect(g_from_span == g_from_ptr,
               "GridPotentialEngine::compute Span<const std::array<double, 3>> matches raw pointer overload");

        // 2. `is_operator_param_v<T>` & `set_params_checked`
        static_assert(is_operator_param_v<default_parameters>, "default_parameters is valid param");
        static_assert(is_operator_param_v<double>, "double is valid param");
        static_assert(is_operator_param_v<std::array<double, 3>>, "origin is valid param");
        static_assert(is_operator_param_v<PointCharges>, "PointCharges is valid param");
        static_assert(is_operator_param_v<GaussianCharges>, "GaussianCharges is valid param");
        static_assert(is_operator_param_v<ContractedGaussianGeminal>, "geminal is valid param");
        static_assert(is_operator_param_v<std::tuple<double, PointCharges>>, "attenuated tuple is valid");
        static_assert(is_operator_param_v<std::tuple<std::array<double, 3>, GaussianCharges>>,
                      "erfx_nuclear tuple is valid");
        static_assert(is_operator_param_v<int>, "arithmetic int scalar is valid param");
        static_assert(!is_operator_param_v<bool>, "bool is NOT an operator param");
        static_assert(!is_operator_param_v<const char*>, "const char* is NOT an operator param");
        static_assert(!is_operator_param_v<Shell>, "Shell is NOT an operator param");

        Engine eng_coul(Operator::coulomb, 2, 1, 0);
        Engine eng_yuk(Operator::yukawa, 2, 1, 0);
        Evaluator ev_coul(ctx_span, Operator::coulomb, 0, 0.0);
        Evaluator ev_yuk(ctx_span, Operator::yukawa, 0, 0.0, 0.5);
        expect(throws<libaoint::bad_params>([&] { eng_coul.set_params_checked(0.5); }) &&
                   throws<libaoint::bad_params>([&] { ev_coul.set_params_checked(0.5); }) &&
                   throws<std::invalid_argument>(
                       [&] { eng_yuk.set_params_checked(std::numeric_limits<double>::quiet_NaN()); }) &&
                   throws<std::invalid_argument>(
                       [&] { ev_yuk.set_params_checked(std::numeric_limits<double>::quiet_NaN()); }),
               "set_params_checked strictly rejects unexpected params and NaN values");
        eng_coul.set_params_checked(default_parameters{});
        ev_coul.set_params_checked(default_parameters{});
        eng_yuk.set_params_checked(0.75);
        ev_yuk.set_params_checked(0.75);
        double v_eng = eng_yuk.compute(sh_arr[0], sh_arr[0], sh_arr[0], sh_arr[0])[0][0];
        double v_ev = 0.0;
        ev_yuk.compute2(0, 0, 0, 0, &v_ev, ws);
        expect(std::abs(v_eng - v_ev) < 1e-15,
               "Engine::set_params_checked and Evaluator::set_params_checked update omega consistently");

        // 3. Zero-copy `std::shared_ptr<const ShellBlockNorms>` `Deriv1Screener` & `Deriv2Screener`
        std::array<double, 16> D_small{};
        for (std::size_t i = 0; i < 4; ++i) D_small[i * 4 + i] = 0.35;
        auto shared_norms = std::make_shared<const ShellBlockNorms>(
            compute_shell_block_norms(ctx_span, D_small.data()));
        SchwarzBounds sb2(ctx_span, Operator::coulomb, 2);
        Deriv1Screener d1_val(sb2, 1e-10, *shared_norms);
        Deriv1Screener d1_ptr(sb2, 1e-10, shared_norms);
        Deriv2Screener d2_val(sb2, 1e-10, *shared_norms);
        Deriv2Screener d2_ptr(sb2, 1e-10, shared_norms);
        std::size_t n1_val = 0, n1_ptr = 0, n2_val = 0, n2_ptr = 0;
        d1_val.for_each_candidate([&](const Deriv1QuartetCandidate&) { ++n1_val; });
        d1_ptr.for_each_candidate([&](const Deriv1QuartetCandidate&) { ++n1_ptr; });
        d2_val.for_each_candidate([&](const Deriv2QuartetCandidate&) { ++n2_val; });
        d2_ptr.for_each_candidate([&](const Deriv2QuartetCandidate&) { ++n2_ptr; });
        expect(n1_val > 0 && n1_val == n1_ptr && n2_val > 0 && n2_val == n2_ptr &&
                   throws<std::invalid_argument>([&] {
                       Deriv1Screener bad(sb2, 1e-10, std::shared_ptr<const ShellBlockNorms>{});
                       (void)bad;
                   }) &&
                   throws<std::invalid_argument>([&] {
                       Deriv2Screener bad(sb2, 1e-10, std::shared_ptr<const ShellBlockNorms>{});
                       (void)bad;
                   }),
               "zero-copy shared_ptr<const ShellBlockNorms> screeners match by-value screeners and reject null");

        // 4. `Workspace` pair-cache epoch invalidation across UID registry reset (`finalize/initialize` & rollover)
        {
            Workspace persistent_ws;
            ThreeCenterOverlapEngine o3(0, 0);
            const Shell s_first({1.2}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
            double v_first = 0.0;
            o3.compute(s_first, s_first, s_first, &v_first, persistent_ws);

            // Reset thread-local UID registry via finalize()+initialize() while keeping persistent_ws alive:
            // the next fresh Shell receives UID 1 in `thread_local_reg`, which MUST NOT collide with s_first!
            libaoint::finalize();
            libaoint::initialize();
            const Shell s_second({4.8}, {{0, false, {1.0}}}, {{0.4, -0.3, 0.2}});
            double v_second_persistent = 0.0, v_second_fresh = 0.0;
            Workspace fresh_ws;
            o3.compute(s_second, s_second, s_second, &v_second_persistent, persistent_ws);
            o3.compute(s_second, s_second, s_second, &v_second_fresh, fresh_ws);
            expect(std::abs(v_first - v_second_fresh) > 0.1 &&
                       std::abs(v_second_persistent - v_second_fresh) < 1e-15,
                   "persistent Workspace invalidates thread_local_reg pair cache across finalize/initialize");

            // Also force UID rollover past kMaxShells (4096) while keeping persistent_ws alive
            for (int k = 0; k < 4110; ++k) {
                const Shell s_k({0.5 + 0.001 * static_cast<double>(k)},
                                {{0, false, {1.0}}},
                                {{0.001 * static_cast<double>(k), 0.0, 0.0}});
                double tmp = 0.0;
                o3.compute(s_k, s_k, s_k, &tmp, persistent_ws);
            }
            const Shell s_after({3.7}, {{0, false, {1.0}}}, {{-0.2, 0.5, -0.1}});
            double v_after_persistent = 0.0, v_after_fresh = 0.0;
            Workspace fresh_ws2;
            o3.compute(s_after, s_after, s_after, &v_after_persistent, persistent_ws);
            o3.compute(s_after, s_after, s_after, &v_after_fresh, fresh_ws2);
            expect(std::abs(v_after_persistent - v_after_fresh) < 1e-15,
                   "persistent Workspace invalidates thread_local_reg pair cache across 4096-shell UID rollover");
        }
    }

    libaoint::finalize();
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
