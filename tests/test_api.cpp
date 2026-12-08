// SPDX-License-Identifier: Apache-2.0
//
// Behaviour of the libint2-style API surface, through libaoint's own headers.
// What libint2 itself does is pinned down by test_libint2_api.cpp, which is
// also built against the real libint2; this file adds libaoint's extensions and
// the places where libaoint is deliberately more lenient.

#include "test_common.hpp"

#include <libaoint.hpp>
#include <libaoint/boys.h>
#include <libaoint/deriv_map.h>
#include <libaoint/tensor.h>
#include <libaoint/timer.h>
#if __has_include(<Eigen/Dense>)
#define LIBAOINT_TEST_HAVE_EIGEN 1
#include <Eigen/Dense>
#include <libaoint/dfbs_generator.h>
#include <libaoint/diis.h>
#include <libaoint/lcao/molden.h>
#include <libaoint/pivoted_cholesky.h>
#include <libaoint/soad_fock.h>
#else
#define LIBAOINT_TEST_HAVE_EIGEN 0
#endif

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

#if LIBAOINT_TEST_HAVE_EIGEN
namespace adl_diis_test {

struct Vec2 {
    double a = 0.0;
    double b = 0.0;
};

inline double dot_product(const Vec2& x, const Vec2& y) { return x.a * y.a + x.b * y.b; }
inline void zero(Vec2& x)
{
    x.a = 0.0;
    x.b = 0.0;
}
inline void axpy(Vec2& y, double alpha, const Vec2& x)
{
    y.a += alpha * x.a;
    y.b += alpha * x.b;
}

}  // namespace adl_diis_test

namespace libaoint {
namespace diis {
template <>
struct traits<adl_diis_test::Vec2> {
    using element_type = double;
};
}  // namespace diis
}  // namespace libaoint
#endif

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

        libaoint::Engine hrr(libaoint::Operator::coulomb, 2, 3, 0);
        hrr.set_rys_mode(libaoint::RysMode::hrr);
        const auto& vh = hrr.compute(a, b, c, d);
        double hd = 0;
        for (std::size_t i = 0; i < n; ++i) hd = std::max(hd, std::abs(vh[0][i] - ref[i]));
        expect(hd < 1e-12, "RysMode::hrr agrees with the default dispatch");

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
        expect(s0.braket() == libaoint::BraKet::x_x && s0.nshellsets() == 1 && s0.nparams() == 1,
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
        expect(v0.nparams() == 1 && v0.point_charges().size() == 1, "set_params(point charges)");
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
            expect(throws<std::invalid_argument>([&] { (void)e.compute(d, libaoint::Shell::unit()); }),
                   "unit shell rejected for a one-body operator");
            expect(throws<libaoint::Engine::lmax_exceeded>(
                       [&] { (void)e.compute(d, shell(4, true, {0, 0, 0})); }),
                   "one-body shell above the engine's max_l throws lmax_exceeded");
        }

        // nuclear: shell sets, parameters in the constructor, copies, prescale
        {
            libaoint::Engine v1(Operator::nuclear, 2, 3, 1, 1e-15, charges);
            libaoint::Engine v2(Operator::nuclear, 2, 3, 2, 1e-15, charges);
            expect(v1.nparams() == 2 && v1.nshellsets() == 12 && v2.nshellsets() == 78,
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
            bool same = copy.nparams() == 2;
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
        const double pi = std::acos(-1.0);
        // large T: F_m(T) = (2m-1)!! / 2^(m+1) sqrt(pi / T^(2m+1)); no overflow anywhere
        bool ok = true;
        for (const double T : {800.0, 1.0e4, 1.0e8}) {
            double ref = 0.5 * std::sqrt(pi / T);
            for (std::size_t m = 0; m <= 6; ++m) {
                const double f = libaoint::FmEval_Reference<double>::eval(T, m);
                ok = ok && std::abs(f - ref) <= 4e-16 * ref;
                ref *= (2.0 * static_cast<double>(m) + 1.0) / (2.0 * T);
            }
        }
        expect(ok, "FmEval_Reference: asymptotic values for T up to 1e8");
        double F[129];
        libaoint::FmEval_Chebyshev7<double> boys(128);
        boys.eval(F, 0.0, 128);
        bool zero_T = boys.max_m() == 128;
        for (int m = 0; m <= 128; ++m) zero_T = zero_T && F[m] == 1.0 / (2 * m + 1);
        // downward recursion F_(m-1) = (2T F_m + exp(-T)) / (2m - 1) as a consistency check
        boys.eval(F, 37.5, 128);
        double dev = 0;
        for (int m = 128; m > 0; --m) {
            const double lower = (2 * 37.5 * F[m] + std::exp(-37.5)) / (2 * m - 1);
            dev = std::max(dev, std::abs(lower - F[m - 1]) / F[m - 1]);
        }
        expect(zero_T && dev < 1e-14, "Boys function for m up to 128");
        expect(throws<std::invalid_argument>([] { libaoint::FmEval_Chebyshev7<double> b(129); }) &&
                   throws<std::invalid_argument>([] { libaoint::FmEval_Taylor<double> b(129); }) &&
                   throws<std::invalid_argument>(
                       [] { (void)libaoint::FmEval_Reference<double>::eval(-1.0, 0); }),
               "Boys function: m > 128 or T < 0 throws std::invalid_argument");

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

        // Yukawa core integrals beyond libint2's m <= 36: the recurrence
        //   2T G_(m+1) = (2m + 1) G_m + 2U G_(m-1) - exp(-T)
        const int mmax = 80;
        const double rho = 1.3, T = 30.0, zeta = 3.1, U = zeta * zeta / (4.0 * rho);
        const auto tenno = libaoint::TennoGmEval<double>::instance(mmax);
        std::vector<double> G(mmax + 1);
        tenno->eval_yukawa(G.data(), 1.0 / rho, T, mmax, zeta);
        double worst = 0.0;
        for (int m = 1; m < mmax; ++m) {
            const double rhs = (2 * m + 1) * G[m] + 2.0 * U * G[m - 1] - std::exp(-T);
            const double scale = std::max({2.0 * T * G[m + 1], (2 * m + 1) * G[m], 2.0 * U * G[m - 1]});
            worst = std::max(worst, std::abs(2.0 * T * G[m + 1] - rhs) / scale);
        }
        expect(tenno->max_m() >= 80u && worst < 1e-11 && G[mmax] > 0.0,
               "TennoGmEval: G_m(T, U) for m up to 80");
    }
#if LIBAOINT_TEST_HAVE_EIGEN
    {
        // DIIS with two retained pairs of scalars is the secant step:
        //   c_1 = e_2 / (e_2 - e_1), c_2 = -e_1 / (e_2 - e_1).
        // Mixing (documented by libint2 as sum_k c_k ((1 - f) x_k + f x'_k),
        // x'_k the result of call k) cannot be compared with libint2 2.13.1,
        // whose implementation reads past the end of a container then.
        using M1 = Eigen::MatrixXd;
        const double xs[3] = {0.3, 0.9, 1.4}, es[3] = {0.8, -0.5, 0.2};
        const double f = 0.35;
        libaoint::DIIS<M1> plain(1, 2), mixed(1, 2, 0.0, 1, 1, f), errors(1, 2);
        double out_plain[3], out_mixed[3], out_error[3];
        for (int k = 0; k < 3; ++k) {
            M1 x(1, 1), e(1, 1);
            x(0, 0) = xs[k];
            e(0, 0) = es[k];
            M1 y = x, g = e, z = x, h = e;
            plain.extrapolate(x, e);
            mixed.extrapolate(y, g);
            errors.extrapolate(z, h, true);
            out_plain[k] = x(0, 0);
            out_mixed[k] = y(0, 0);
            out_error[k] = h(0, 0);
        }
        const auto secant = [](double x1, double e1, double x2, double e2) {
            return (e2 * x1 - e1 * x2) / (e2 - e1);
        };
        const auto near = [](double a, double b) { return std::abs(a - b) <= 1e-13; };
        const double s12 = secant(xs[0], es[0], xs[1], es[1]);
        const double s23 = secant(xs[1], es[1], xs[2], es[2]);
        const double c2 = es[2] / (es[2] - es[1]), c3 = -es[1] / (es[2] - es[1]);
        const double m23 = c2 * ((1.0 - f) * xs[1] + f * s12) + c3 * xs[2];
        expect(out_plain[0] == xs[0] && near(out_plain[1], s12) && near(out_plain[2], s23),
               "DIIS: the secant step for two scalar pairs");
        expect(out_mixed[0] == xs[0] && near(out_mixed[1], s12) && near(out_mixed[2], m23) &&
                   std::abs(m23 - s23) > 0.01,
               "DIIS: mixing replaces the older guesses by (1 - f) x_k + f x'_k");
        // the extrapolated error sum_k c_k e_k vanishes for the secant step
        // (libint2 2.13.1 returns the latest error plus this sum)
        expect(out_error[0] == es[0] && std::abs(out_error[1]) < 1e-15 &&
                   std::abs(out_error[2]) < 1e-15,
               "DIIS: extrapolate_error returns sum_k c_k e_k");
    }
    {
        // Molden: the rows of the coefficients are read in the solid-harmonic
        // ordering in force (libint2 2.13.1 assumes the standard one), and a
        // shell on none of the atoms is an error (libint2 drops it silently)
        const std::vector<libaoint::Atom> atoms{{8, 0.0, 0.0, 0.0}};
        const std::vector<libaoint::Shell> shells{
            libaoint::Shell{{1.1}, {{1, true, {1.0}}}, {{0.0, 0.0, 0.0}}},
            libaoint::Shell{{0.9}, {{2, true, {1.0}}}, {{0.0, 0.0, 0.0}}}};
        Eigen::MatrixXd C(8, 1);
        for (int i = 0; i < 8; ++i) C(i, 0) = i + 1;
        Eigen::VectorXd occupancies(1);
        occupancies << 2.0;
        const auto written_order = [&]() {
            const libaoint::molden::Export xport(atoms, shells, C, occupancies);
            std::ostringstream os;
            xport.write_lcao(os);
            std::istringstream is(os.str());
            std::string line;
            std::vector<int> order;
            while (std::getline(is, line)) {
                int index = 0;
                double value = 0.0;
                if (std::sscanf(line.c_str(), "%d %lf", &index, &value) == 2) {
                    order.push_back(static_cast<int>(value));
                }
            }
            return order;
        };
        // p: x, y, z; d: m = 0, +1, -1, +2, -2.  Standard rows m = -l..l
        const std::vector<int> standard = written_order();
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Gaussian);
        // Gaussian rows m = 0, +1, -1, ...
        const std::vector<int> gaussian = written_order();
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Standard);
        expect(standard == std::vector<int>({3, 1, 2, 6, 7, 5, 8, 4}) &&
                   gaussian == std::vector<int>({2, 3, 1, 4, 5, 6, 7, 8}),
               "molden::Export: solid harmonics read in the ordering in force");
        std::vector<libaoint::Shell> stray = shells;
        stray.push_back(libaoint::Shell{{0.5}, {{0, false, {1.0}}}, {{0.0, 3.0, 0.0}}});
        Eigen::MatrixXd C9 = Eigen::MatrixXd::Zero(9, 1);
        expect(throws<std::logic_error>([&] {
                   const libaoint::molden::Export xport(atoms, stray, C9, occupancies);
               }) &&
                   throws<std::logic_error>([&] {
                       const libaoint::molden::Export xport(atoms, shells, C9, occupancies);
                   }),
               "molden::Export: std::logic_error for a shell off the atoms or a wrong row count");
    }
#endif

    // --- Phase 4 hardening checks ------------------------------------------------------
    {
        // finalize() resets ordering even when !initialized()
        libaoint::finalize();
        libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Gaussian);
        libaoint::finalize();
        expect(!libaoint::initialized() &&
                   libaoint::solid_harmonics_ordering() == libaoint::SHGShellOrdering_Standard,
               "finalize() resets solid_harmonics_ordering even when not initialized");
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

        // boys.h: float os_core_ints evaluators and GaussianGmEval (>32 terms heap fallback)
        {
            using namespace libaoint::os_core_ints;
            float fd[4], fr[4], fe[4], fx[4];
            double dd[4], dr[4], de[4], dx[4];
            delta_gm_eval<float>(3, 1e-6f)(fd, 1.5f, 0.8f, 3);
            delta_gm_eval<double>(3, 1e-14)(dd, 1.5, 0.8, 3);
            r12_xx_K_gm_eval<float, 1>(3, 1e-6f)(fr, 1.5f, 0.8f, 3);
            r12_xx_K_gm_eval<double, 1>(3, 1e-14)(dr, 1.5, 0.8, 3);
            erf_coulomb_gm_eval<float>(3, 1e-6f)(fe, 1.5f, 0.8f, 3, 0.5f);
            erf_coulomb_gm_eval<double>(3, 1e-14)(de, 1.5, 0.8, 3, 0.5);
            erfx_coulomb_gm_eval<float>(3, 1e-6f)(fx, 1.5f, 0.8f, 3, 0.5f, 0.3f, 0.7f);
            erfx_coulomb_gm_eval<double>(3, 1e-14)(dx, 1.5, 0.8, 3, 0.5, 0.3, 0.7);
            bool float_ok = true;
            for (int m = 0; m <= 3; ++m) {
                float_ok = float_ok &&
                           std::abs(fd[m] - dd[m]) <= 1e-5 * std::max(1.0, std::abs(dd[m])) &&
                           std::abs(fr[m] - dr[m]) <= 1e-5 * std::max(1.0, std::abs(dr[m])) &&
                           std::abs(fe[m] - de[m]) <= 1e-5 * std::max(1.0, std::abs(de[m])) &&
                           std::abs(fx[m] - dx[m]) <= 1e-5 * std::max(1.0, std::abs(dx[m]));
            }
            expect(float_ok &&
                       throws<std::invalid_argument>(
                           [] { (void)libaoint::FmEval_Reference<double>::eval(1.0, 129); }),
                   "boys.h: os_core_ints<float> evaluators work and m > 128 throws");

            std::vector<std::pair<double, double>> many;
            for (int i = 0; i < 40; ++i) many.emplace_back(0.2 + 0.1 * i, 0.05);
            libaoint::GaussianGmEval<double, 0> g0(4, 1e-14);
            double G_many[5], G_sum[5] = {};
            g0.eval(G_many, 1.2, 0.7, 4, many);
            for (const auto& term : many) {
                double G_one[5];
                g0.eval(G_one, 1.2, 0.7, 4, std::vector<std::pair<double, double>>{term});
                for (int m = 0; m <= 4; ++m) G_sum[m] += G_one[m];
            }
            double gdiff = 0.0;
            for (int m = 0; m <= 4; ++m) gdiff = std::max(gdiff, std::abs(G_many[m] - G_sum[m]));
            expect(gdiff < 1e-13, "GaussianGmEval: >32-term fallback matches sum of terms");
        }

        // Tensor: non-const operator(), non-const copy constructor, 0-arg access
        {
            libaoint::Tensor<int> t(2, 3);
            t(1, 2) = 42;
            libaoint::Tensor<int> copy(t);
            expect(copy(1, 2) == 42 && t() == t(0, 0) && t.data() == &t(0, 0),
                   "Tensor: non-const operator(), copy from non-const, 0-arg access");
        }

        // DerivMapGenerator returns const references; Timers uses steady_clock
        static_assert(std::is_const_v<std::remove_reference_t<decltype(
                          libaoint::DerivMapGenerator::instance(1, libaoint::BraKet::xx_xx))>>,
                      "DerivMapGenerator::instance must return const ref");
        static_assert(libaoint::Timers<2>::clock_t::is_steady,
                      "Timers::clock_t must be monotonic steady_clock");
        expect(true, "DerivMapGenerator const refs and Timers monotonic steady_clock");
    }
#if LIBAOINT_TEST_HAVE_EIGEN
    {
        // DIIS with custom user type using ADL for dot_product, zero, axpy
        libaoint::DIIS<adl_diis_test::Vec2> diis(1, 4);
        adl_diis_test::Vec2 x{0.0, 0.0};
        for (int it = 0; it < 6; ++it) {
            adl_diis_test::Vec2 next{0.2 * x.a - 0.1 * x.b + 1.0, 0.1 * x.a + 0.3 * x.b - 0.5};
            adl_diis_test::Vec2 err{next.a - x.a, next.b - x.b};
            diis.extrapolate(next, err);
            x = next;
        }
        // exact fixed point of 0.8 a + 0.1 b = 1.0, -0.1 a + 0.7 b = -0.5
        const double a_ref = 0.75 / 0.57;
        const double b_ref = -0.3 / 0.57;
        expect(std::abs(x.a - a_ref) < 1e-10 && std::abs(x.b - b_ref) < 1e-10,
               "DIIS: ADL dot_product/zero/axpy for user-defined type");

        // molden::Export: safe with temporary vectors, preserves ostream format, checks file errors
        Eigen::MatrixXd C1(1, 1);
        C1(0, 0) = 1.0;
        Eigen::VectorXd occ1(1);
        occ1 << 2.0;
        const libaoint::molden::Export from_temps(
            std::vector<libaoint::Atom>{{1, 0.0, 0.0, 0.0}},
            std::vector<libaoint::Shell>{libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}}}, C1,
            occ1);
        std::ostringstream fmt_os;
        fmt_os.fill('*');
        fmt_os << std::hex << std::setprecision(3);
        const auto saved_flags = fmt_os.flags();
        const auto saved_prec = fmt_os.precision();
        const auto saved_fill = fmt_os.fill();
        from_temps.write(fmt_os);
        expect(fmt_os.flags() == saved_flags && fmt_os.precision() == saved_prec &&
                   fmt_os.fill() == saved_fill && fmt_os.str().find("[Molden Format]") == 0,
               "molden::Export: safe with temporaries and restores ostream state");
        expect(throws<std::ios_base::failure>(
                   [&] { from_temps.write("/nonexistent_libaoint_dir_xyz/out.molden"); }),
               "molden::Export::write(filename) throws std::ios_base::failure on open error");

        // PBCExport: clamped acos (no NaN) and zero-axis guard
        const std::array<Eigen::Vector3d, 3> collinear{Eigen::Vector3d{5.0, 0.0, 0.0},
                                                       Eigen::Vector3d{5.0, 0.0, 0.0},
                                                       Eigen::Vector3d{0.0, 0.0, 5.0}};
        const libaoint::molden::PBCExport pbc_ok(
            std::vector<libaoint::Atom>{{1, 0.0, 0.0, 0.0}}, collinear,
            std::vector<libaoint::Shell>{libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}}}, C1,
            occ1, 1);
        std::ostringstream pbc_os;
        pbc_ok.write_cell_axes(pbc_os);
        expect(pbc_os.str().find("nan") == std::string::npos &&
                   pbc_os.str().find("NaN") == std::string::npos,
               "molden::PBCExport: clamps acos argument without NaN");
        const std::array<Eigen::Vector3d, 3> zero_cell{Eigen::Vector3d{0.0, 0.0, 0.0},
                                                       Eigen::Vector3d{0.0, 5.0, 0.0},
                                                       Eigen::Vector3d{0.0, 0.0, 5.0}};
        const libaoint::molden::PBCExport pbc_bad(
            std::vector<libaoint::Atom>{{1, 0.0, 0.0, 0.0}}, zero_cell,
            std::vector<libaoint::Shell>{libaoint::Shell{{1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}}}, C1,
            occ1, 1);
        expect(throws<std::logic_error>([&] {
                   std::ostringstream tmp_os;
                   pbc_bad.write_cell_axes(tmp_os);
               }),
               "molden::PBCExport: rejects zero-length cell axis");

        // compute_soad_fock with default-constructed empty BasisSet
        const libaoint::BasisSet empty_bs;
        const Eigen::MatrixXd F_empty = libaoint::compute_soad_fock(empty_bs, empty_bs, {});
        expect(F_empty.rows() == 0 && F_empty.cols() == 0 &&
                   throws<std::logic_error>([&] {
                       (void)libaoint::compute_soad_fock(empty_bs, empty_bs, {{1, 0, 0, 0}});
                   }),
               "compute_soad_fock handles default-constructed empty BasisSet safely");

        // pivoted_cholesky: non-square check and negative tolerance guard
        Eigen::MatrixXd rect = Eigen::MatrixXd::Zero(2, 3);
        Eigen::MatrixXd rank1(2, 2);
        rank1 << 1.0, 1.0, 1.0, 1.0;
        const auto p1 = libaoint::pivoted_cholesky(rank1, -1.0, {0, 1});
        expect(throws<std::invalid_argument>([&] { (void)libaoint::pivoted_cholesky(rect, 1e-6, {}); }) &&
                   p1.size() == 1 && p1[0] == 0,
               "pivoted_cholesky validates square matrix and guards non-positive residual");

        // DFBasisSetGenerator deduplicates identical shells while preserving order
        const libaoint::Shell dup_s{{1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}};
        const libaoint::Shell dup_p{{0.5}, {{1, false, {1.0}}}, {{0, 0, 0}}};
        const auto uncontr = libaoint::detail::uncontract({dup_s, dup_s, dup_p, dup_s});
        expect(uncontr.size() == 2 && uncontr[0] == dup_s && uncontr[1] == dup_p,
               "DFBasisSetGenerator::uncontract deduplicates in insertion order");
    }
#endif

    libaoint::finalize();
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
