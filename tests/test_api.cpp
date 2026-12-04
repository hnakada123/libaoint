// SPDX-License-Identifier: Apache-2.0
//
// Behaviour of the libint2-style API surface, through gtoint's own headers.
// What libint2 itself does is pinned down by test_libint2_api.cpp, which is
// also built against the real libint2; this file adds gtoint's extensions and
// the places where gtoint is deliberately more lenient.

#include <gtoint.hpp>

#include <any>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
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

gtoint::Shell shell(int l, bool pure, std::array<double, 3> O)
{
    return gtoint::Shell{{3.0, 0.6}, {{l, pure, {0.4, 0.7}}}, O};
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

}  // namespace

int main()
{
    gtoint::initialize();
    expect(gtoint::initialized(), "initialize()");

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
        const auto& u = gtoint::Shell::unit();
        expect(u.alpha.size() == 1 && u.alpha[0] == 0.0 && u.contr[0].coeff[0] == 1.0,
               "Shell::unit()");
        expect(gtoint::Shell::am_symbol(4) == 'g' && gtoint::Shell::am_symbol_to_l('H') == 5,
               "am_symbol / am_symbol_to_l");
    }

    // --- Engine construction --------------------------------------------------
    {
        gtoint::Engine e(gtoint::Operator::coulomb, 2, 4, 1);
        expect(e.nshellsets() == 12, "deriv1 xx_xx -> 12 shell sets");
        gtoint::Engine e2(gtoint::Operator::coulomb, 2, 4, 2);
        expect(e2.nshellsets() == 78, "deriv2 xx_xx -> 78 shell sets");
        gtoint::Engine e3(gtoint::Operator::coulomb, 2, 4, 2, 1e-12,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xs_xx);
        expect(e3.nshellsets() == 45, "deriv2 xs_xx -> 45 shell sets");
        gtoint::Engine e4(gtoint::Operator::coulomb, 2, 4, 1, 1e-12,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xs_xs);
        expect(e4.nshellsets() == 6, "deriv1 xs_xs -> 6 shell sets");
        expect(throws<gtoint::Engine::lmax_exceeded>([] {
                   gtoint::Engine x(gtoint::Operator::coulomb, 2, 5, 2);
               }),
               "max_l above the deriv-2 limit throws lmax_exceeded");
        expect(throws<std::invalid_argument>([] {
                   gtoint::Engine x(gtoint::Operator::emultipole1, 2, 2, 0);
               }),
               "unimplemented operator (emultipole1) rejected");
        expect(throws<gtoint::Engine::using_default_initialized>([] {
                   gtoint::Engine x;
                   const auto s = shell(0, false, {0, 0, 0});
                   (void)x.compute(s, s, s, s);
               }),
               "default-constructed Engine throws on compute");
        expect(throws<gtoint::Engine::lmax_exceeded>([] {
                   gtoint::Engine x(gtoint::Operator::coulomb, 2, 1, 0);
                   const auto s = shell(2, false, {0, 0, 0});
                   (void)x.compute(s, s, s, s);
               }),
               "shell above the engine's max_l throws lmax_exceeded");
        expect(throws<std::logic_error>([] {
                   gtoint::Engine x(gtoint::Operator::coulomb, 2, 1, 0);
                   const auto s = shell(0, false, {0, 0, 0});
                   (void)x.compute2<gtoint::Operator::coulomb, gtoint::BraKet::xx_xx, 1>(s, s, s, s);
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
        gtoint::Engine e(gtoint::Operator::coulomb, 2, 3, 0);
        std::vector<double> ref(e.compute(a, b, c, d)[0], e.compute(a, b, c, d)[0] + n);
        gtoint::Engine copy = e;
        const auto& rc = copy.compute(a, b, c, d);
        bool same = true;
        for (std::size_t i = 0; i < n; ++i) same = same && rc[0][i] == ref[i];
        expect(same, "copied Engine gives identical results");
        e.prescale_by(2.5);
        const auto& rs = e.compute(a, b, c, d);
        bool scaled = true;
        for (std::size_t i = 0; i < n; ++i) scaled = scaled && std::abs(rs[0][i] - 2.5 * ref[i]) < 1e-15;
        expect(scaled, "prescale_by scales the results");

        gtoint::Engine erf0(gtoint::Operator::erf_coulomb, 2, 3, 0, 1e-15, 0.0);
        const auto& z = erf0.compute(a, b, c, d);
        bool zero = true;
        for (std::size_t i = 0; i < n; ++i) zero = zero && z[0][i] == 0.0;
        expect(zero, "erf_coulomb with omega = 0 is zero");
        gtoint::Engine erfc0(gtoint::Operator::erfc_coulomb, 2, 3, 0, 1e-15, 0.0);
        const auto& w = erfc0.compute(a, b, c, d);
        bool coul = true;
        for (std::size_t i = 0; i < n; ++i) coul = coul && std::abs(w[0][i] - ref[i]) < 1e-15;
        expect(coul, "erfc_coulomb with omega = 0 equals coulomb");

        gtoint::Engine erf(gtoint::Operator::erf_coulomb, 2, 3, 0, 1e-15, 0.3);
        gtoint::Engine erfc(gtoint::Operator::erfc_coulomb, 2, 3, 0, 1e-15, 0.3);
        std::vector<double> ve(erf.compute(a, b, c, d)[0], erf.compute(a, b, c, d)[0] + n);
        const auto& vc = erfc.compute(a, b, c, d);
        double maxdiff = 0;
        for (std::size_t i = 0; i < n; ++i) maxdiff = std::max(maxdiff, std::abs(ve[i] + vc[0][i] - ref[i]));
        expect(maxdiff < 1e-14, "erf + erfc = coulomb");

        gtoint::Engine hrr(gtoint::Operator::coulomb, 2, 3, 0);
        hrr.set_rys_mode(gtoint::RysMode::hrr);
        const auto& vh = hrr.compute(a, b, c, d);
        double hd = 0;
        for (std::size_t i = 0; i < n; ++i) hd = std::max(hd, std::abs(vh[0][i] - ref[i]));
        expect(hd < 1e-12, "RysMode::hrr agrees with the default dispatch");

        gtoint::ShellPair empty;  // no primitive pairs: fully screened
        const auto& rnull =
            e.compute2<gtoint::Operator::coulomb, gtoint::BraKet::xx_xx, 0>(a, b, c, d, &empty, nullptr);
        expect(rnull.size() == 1 && rnull[0] == nullptr,
               "screened shell pair gives results()[0] == nullptr");
        gtoint::ShellPair sp(a, b, std::log(1e-12));
        expect(!sp.primpairs.empty(), "ShellPair keeps significant primitive pairs");
    }

    // --- 2- and 3-centre call forms ---------------------------------------------
    {
        const auto x = shell(2, true, {0.1, 0.2, 0.3});
        const auto a = shell(1, false, {0.5, -0.3, 0.8});
        const auto b = shell(0, false, {-0.4, 0.1, 0.6});
        gtoint::Engine e3(gtoint::Operator::coulomb, 2, 2, 0, 1e-15,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xs_xx);
        const std::size_t n3 = x.size() * a.size() * b.size();
        std::vector<double> v3(e3.compute(x, a, b)[0], e3.compute(x, a, b)[0] + n3);
        const auto& v4 = e3.compute(x, gtoint::Shell::unit(), a, b);
        bool same = true;
        for (std::size_t i = 0; i < n3; ++i) same = same && v3[i] == v4[0][i];
        expect(same, "3-shell and 4-shell (with unit) forms agree");
        gtoint::Engine e2(gtoint::Operator::coulomb, 2, 2, 0, 1e-15,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xs_xs);
        const auto& v2 = e2.compute(x, a);
        expect(v2.size() == 1 && v2[0] != nullptr, "2-shell form for xs_xs");
        expect(throws<std::invalid_argument>([&] {
                   gtoint::Engine e(gtoint::Operator::coulomb, 2, 2, 0);
                   (void)e.compute(x, a, b);
               }),
               "3 shells rejected for xx_xx");
    }

    // --- one-body operators ---------------------------------------------------------
    {
        using gtoint::Operator;
        const double pi = std::acos(-1.0);
        gtoint::Engine s0(Operator::overlap, 2, 2, 0);
        expect(s0.braket() == gtoint::BraKet::x_x && s0.nshellsets() == 1 && s0.nparams() == 1,
               "overlap: braket x_x, 1 shell set");
        expect(gtoint::Engine(Operator::kinetic, 2, 2, 1).nshellsets() == 6 &&
                   gtoint::Engine(Operator::kinetic, 2, 2, 2).nshellsets() == 21,
               "kinetic deriv1 / deriv2 -> 6 / 21 shell sets");
        expect(throws<std::invalid_argument>([] {
                   gtoint::Engine x(Operator::overlap, 2, 2, 0, 1e-12, 0.0, gtoint::BraKet::xx_xx);
               }),
               "two-body braket rejected for a one-body operator");
        expect(throws<gtoint::Engine::lmax_exceeded>([] {
                   gtoint::Engine x(Operator::overlap, 2, 6, 1);
               }),
               "one-body max_l above the deriv-1 limit throws lmax_exceeded");

        // one normalized primitive s function with exponent a, charge Z on it:
        // S = 1, T = 3a/2, V = -2 Z sqrt(2a/pi)
        const double a = 0.9;
        const gtoint::Shell s{{a}, {{0, false, {1.0}}}, {{0.3, -0.1, 0.2}}};
        const std::vector<gtoint::Atom> atoms{{8, 0.3, -0.1, 0.2}, {1, 1.0, 2.0, -0.5}};
        const auto charges = gtoint::make_point_charges(atoms);
        expect(charges.size() == 2 && charges[0].first == 8.0 &&
                   charges[0].second == std::array<double, 3>{0.3, -0.1, 0.2} &&
                   charges[1].first == 1.0 &&
                   charges[1].second == std::array<double, 3>{1.0, 2.0, -0.5},
               "make_point_charges");
        gtoint::Engine t0(Operator::kinetic, 1, 0, 0);
        gtoint::Engine v0(Operator::nuclear, 1, 0, 0);
        expect(throws<std::logic_error>([&] { (void)v0.compute(s, s); }),
               "nuclear without point charges throws on compute");
        v0.set_params(gtoint::Engine::point_charges_type{charges[0]});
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
            gtoint::Engine e(Operator::kinetic, 2, 3, 0);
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
                       (void)e.compute2<Operator::kinetic, gtoint::BraKet::x_x, 0>(d, f, d, f);
                   }),
                   "compute2 rejected for a one-body operator");
            expect(throws<std::invalid_argument>([&] { (void)e.compute(d, gtoint::Shell::unit()); }),
                   "unit shell rejected for a one-body operator");
            expect(throws<gtoint::Engine::lmax_exceeded>(
                       [&] { (void)e.compute(d, shell(4, true, {0, 0, 0})); }),
                   "one-body shell above the engine's max_l throws lmax_exceeded");
        }

        // nuclear: shell sets, parameters in the constructor, copies, prescale
        {
            gtoint::Engine v1(Operator::nuclear, 2, 3, 1, 1e-15, charges);
            gtoint::Engine v2(Operator::nuclear, 2, 3, 2, 1e-15, charges);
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

            gtoint::Engine v(Operator::nuclear, 2, 3, 0, 1e-15, charges);
            std::vector<double> ref(v.compute(d, f)[0], v.compute(d, f)[0] + n);
            gtoint::Engine copy = v;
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
            gtoint::Engine sw(Operator::overlap, 2, 3, 1);
            sw.set(Operator::coulomb);
            const bool two_body = sw.braket() == gtoint::BraKet::xx_xx && sw.nshellsets() == 12;
            sw.set_params(charges).set(Operator::nuclear);
            expect(two_body && sw.braket() == gtoint::BraKet::x_x && sw.nshellsets() == 12 &&
                       sw.compute(d, f).size() == 12,
                   "set(Operator) switches between one- and two-body operators");
        }
    }

    // --- thread safety: one Engine copy per thread --------------------------------
    {
        std::vector<gtoint::Shell> shells;
        const std::array<double, 3> O[4] = {{0, 0, 0}, {0.9, 0.1, -0.3}, {-0.5, 1.1, 0.4}, {0.2, -0.8, 1.0}};
        for (int l = 0; l <= 4; ++l) shells.push_back(shell(l, l >= 2, O[l % 4]));
        const std::size_t ns = shells.size();
        gtoint::Engine proto(gtoint::Operator::coulomb, 2, 4, 1);
        // serial reference: checksum per quartet
        std::vector<double> serial(ns * ns * ns * ns, 0.0), parallel(serial.size(), 0.0);
        auto work = [&](gtoint::Engine& e, std::size_t first, std::size_t stride, std::vector<double>& out) {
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
            gtoint::Engine e = proto;
            work(e, 0, 1, serial);
        }
        std::vector<std::thread> threads;
        const std::size_t nthreads = 4;
        for (std::size_t t = 0; t < nthreads; ++t) {
            threads.emplace_back([&, t] {
                gtoint::Engine e = proto;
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
            return gtoint::Shell{{4.0, 1.2, 0.35}, {{l, l >= 2, {0.3, 0.6, c2}}}, O};
        };
        gtoint::Shell a = make(1, {0, 0, 0}, 0.4), b = make(2, {0.7, 0.2, -0.4}, 0.5),
                      c = make(0, {-0.3, 0.9, 0.6}, 0.2), d = make(1, {0.1, -0.6, 1.1}, 0.3);
        const std::size_t n = a.size() * b.size() * c.size() * d.size();
        auto run = [&](int deriv) {
            gtoint::Engine e(gtoint::Operator::coulomb, 3, 2, deriv);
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
        const auto dir = std::filesystem::temp_directory_path() / "gtoint_test_api";
        std::filesystem::create_directories(dir);
        {
            std::ofstream os(dir / "mini-basis.g94");
            os << "! test basis\n****\nH     0\nS   2   1.00\n      3.0  0.4\n      0.6  0.7\n"
                  "P   1   1.00\n      0.8D+00  1.0D+00\n****\nO     0\nSP   2   1.00\n"
                  "      5.0  0.3  0.2\n      1.0  0.8  0.9\nD   1   1.00\n      1.2  1.0\n****\n";
        }
        const auto file = (dir / "mini-basis.g94").string();
        const auto lib = gtoint::BasisSet::read_g94_basis_library(file);
        expect(lib.size() > 8 && lib[1].size() == 2 && lib[8].size() == 3,
               "read_g94_basis_library (SP split, D/F exponents)");
        expect(lib[8][2].contr[0].l == 2 && lib[8][2].contr[0].pure, "d shells are pure by default");

        std::istringstream xyz("3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n");
        const auto atoms = gtoint::read_dotxyz(xyz);
        expect(atoms.size() == 3 && atoms[0].atomic_number == 8, "read_dotxyz");
        gtoint::BasisSet bs(atoms, lib, "mini-basis");
        expect(bs.size() == 7 && bs.nbf() == 1 + 3 + 5 + 2 * (1 + 3) && bs.max_l() == 2 &&
                   bs.max_nprim() == 2,
               "BasisSet from element bases");
        expect(bs.shell2atom()[0] == 0 && bs.shell2atom()[6] == 2 && bs.atom2shell()[1].size() == 2,
               "shell2atom / atom2shell");
        expect(bs.shell2bf()[3] == 9, "shell2bf");
        bs.set_pure(false);
        expect(bs.nbf() == 1 + 3 + 6 + 2 * (1 + 3), "set_pure(false)");
        set_env("GTOINT_DATA_PATH", dir.string());
        gtoint::BasisSet named("MINI-BASIS", atoms);
        expect(named.size() == 7, "BasisSet(name, atoms) via GTOINT_DATA_PATH");
        std::filesystem::remove_all(dir);
    }

    // --- operator parameters: where gtoint is more lenient than libint2 ---------------
    {
        using gtoint::Engine;
        using gtoint::Operator;
        const gtoint::Shell s{{1.3}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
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

        // a refused set() leaves the engine as it was
        Engine c(Operator::coulomb, 1, 0, 0, 1e-15, gtoint::default_params(Operator::coulomb),
                 gtoint::BraKet::xs_xs);
        const bool refused = throws<std::invalid_argument>([&] { c.set(Operator::emultipole1); }) &&
                             throws<std::invalid_argument>([&] { c.set(gtoint::BraKet::x_x); });
        expect(refused && c.oper() == Operator::coulomb && c.braket() == gtoint::BraKet::xs_xs &&
                   c.compute(s, s)[0] != nullptr,
               "a refused set(Operator) / set(BraKet) changes nothing");
    }

    // --- basis set files: gtoint's rules ----------------------------------------------
    {
        namespace fs = std::filesystem;
        const auto root = fs::temp_directory_path() / "gtoint_test_api_data";
        fs::remove_all(root);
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
        const std::vector<gtoint::Atom> h{{1, 0.0, 0.0, 0.0}};

        set_env("GTOINT_DATA_PATH", (root / "one").string());
        set_env("LIBINT_DATA_PATH", (root / "two").string());
        const bool gtoint_first = gtoint::BasisSet("probe", h).size() == 1 &&
                                  gtoint::BasisSet::data_path() == (root / "one" / "basis").string();
        set_env("GTOINT_DATA_PATH", "");
        expect(gtoint_first && gtoint::BasisSet("probe", h).size() == 2 &&
                   gtoint::BasisSet::data_path() == (root / "two").string(),
               "data_path(): GTOINT_DATA_PATH before LIBINT_DATA_PATH, basis/ sub-directory");
        expect(gtoint::BasisSet("PROBE-*", h).size() == 1,
               "'*' in a basis set name may be spelled 's' in the file name");

        const auto lib = gtoint::BasisSet::read_g94_basis_library((root / "two" / "labels.g94").string());
        const auto& c = lib[6];
        expect(c.size() == 4 && c[0].contr[0].l == 0 && c[1].contr[0].l == 1 && c[0].nprim() == 2 &&
                   c[2].contr[0].l == 9 && c[2].contr[0].pure && c[2].alpha[0] == 0.5 &&
                   c[3].alpha[0] == 4.0,
               "g94: L with two coefficient columns is SP, else l = 9; D exponents; scale factor");
        expect(throws<std::logic_error>([&] {
                   (void)gtoint::BasisSet::read_g94_basis_library((root / "two" / "broken.g94").string());
               }) &&
                   throws<std::logic_error>([&] {
                       (void)gtoint::BasisSet::read_g94_basis_library(
                           (root / "two" / "unknown.g94").string());
                   }),
               "g94: a truncated shell or an unknown element throws std::logic_error");

        set_env("LIBINT_DATA_PATH", (root / "nowhere").string());
        expect(throws<std::system_error>([&] { (void)gtoint::BasisSet("probe", h); }) &&
                   throws<std::system_error>([] { (void)gtoint::BasisSet::data_path(); }),
               "a data path that is not a directory throws std::system_error");
        set_env("LIBINT_DATA_PATH", "");
        fs::remove_all(root);
    }

    // --- public utilities: beyond what libint2 offers or guarantees ---------------------
    {
        const double pi = std::acos(-1.0);
        // large T: F_m(T) = (2m-1)!! / 2^(m+1) sqrt(pi / T^(2m+1)); no overflow anywhere
        bool ok = true;
        for (const double T : {800.0, 1.0e4, 1.0e8}) {
            double ref = 0.5 * std::sqrt(pi / T);
            for (std::size_t m = 0; m <= 6; ++m) {
                const double f = gtoint::FmEval_Reference<double>::eval(T, m);
                ok = ok && std::abs(f - ref) <= 4e-16 * ref;
                ref *= (2.0 * static_cast<double>(m) + 1.0) / (2.0 * T);
            }
        }
        expect(ok, "FmEval_Reference: asymptotic values for T up to 1e8");
        double F[129];
        gtoint::FmEval_Chebyshev7<double> boys(128);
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
        expect(throws<std::invalid_argument>([] { gtoint::FmEval_Chebyshev7<double> b(129); }) &&
                   throws<std::invalid_argument>([] { gtoint::FmEval_Taylor<double> b(129); }) &&
                   throws<std::invalid_argument>(
                       [] { (void)gtoint::FmEval_Reference<double>::eval(-1.0, 0); }),
               "Boys function: m > 128 or T < 0 throws std::invalid_argument");

        using Coefs = gtoint::solidharmonics::SolidHarmonicsCoefficients<double>;
        // d0 = zz - (xx + yy) / 2, with every Cartesian function normalized like x^l
        expect(Coefs::coeff(2, 0, 0, 0, 2) == 1.0 && Coefs::coeff(2, 0, 2, 0, 0) == -0.5 &&
                   Coefs::coeff(2, 0, 1, 1, 0) == 0.0 && Coefs::coeff(2, 0, 1, 1, 1) == 0.0 &&
                   Coefs::instance(8).nnz(8) > 0,
               "SolidHarmonicsCoefficients::coeff");
        expect(throws<std::out_of_range>([] { (void)Coefs::instance(9); }) &&
                   throws<std::out_of_range>([] { Coefs c(static_cast<unsigned char>(9)); }),
               "solid harmonics beyond l = 8 throw std::out_of_range");

        expect(gtoint::supports("eri_iiii_d0") && gtoint::supports("eri_hhhh_d1") &&
                   gtoint::supports("eri_gggg_d2") && gtoint::supports("onebody_ii_d0") &&
                   gtoint::supports("eri_iiI_d0") && gtoint::supports("eri_II_d0") &&
                   !gtoint::supports("eri_iiii_d1") && !gtoint::supports("eri_kkkk_d0") &&
                   !gtoint::supports("eri_gggg_d3") && !gtoint::supports("eri"),
               "supports(): gtoint's limits (i, h, g for derivative orders 0, 1, 2)");
    }

    gtoint::finalize();
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
