// SPDX-License-Identifier: Apache-2.0
//
// Cross-check of libaoint against the real libint2 (built only when libint2 is
// found).  Compares, shell set by shell set and element by element:
//   * 4-centre ERIs (deriv 0, 1, 2) for every (la lb|lc ld) up to libint2's
//     limits (i, h, g shells when libint2 has them), Cartesian and
//     solid-harmonic shells, generic and coincident centres; where the two
//     differ beyond the tolerance, the __float128 reference of
//     test_reference (if built with libquadmath) settles which one is off,
//     and only libaoint's errors fail (libint2 2.14 loses up to ~1e-8 in a
//     few quartets with h and i shells and in a few second derivatives);
//   * 3-centre (xs_xx, xx_xs) and 2-centre (xs_xs) ERIs, deriv 0 and 1,
//     including fitting shells up to libint2's limit for them (l = 7);
//   * erf_coulomb / erfc_coulomb;
//   * the other two-body operators: cgtg, cgtg_x_coulomb, delcgtg2, stg,
//     stg_x_coulomb, delta and r12 (deriv 0 and 1; r12 only for shell sets
//     whose primitives share one exponent per side, see run_r12());
//   * shell sets that libint2 screens out (results()[0] == nullptr) are
//     compared as zeros;
//   * the one-body operators overlap, kinetic and nuclear (and their
//     derivatives where the installed libint2 has them), shell pairs and the
//     matrices of a molecule;
//   * BasisSet construction from the libint2 basis library: every basis set
//     file of the library, for all elements.

#include "test_common.hpp"
#ifdef LIBAOINT_TEST_HAVE_QUADMATH
#include "reference_eri_elements.hpp"
#endif

#include <libint2.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using libaoint_test::ShellSpec;
using libaoint_test::Stats;

namespace {

// libaoint's Operator enumerators have the integer values of libint2 2.13;
// libint2 2.14 inserted operators and renumbered the others, so the two
// enumerations are matched by name, never by value.
libint2::Operator to_libint2(libaoint::Operator op)
{
    switch (op) {
#define LIBAOINT_TEST_SAME_OPERATOR(name) \
    case libaoint::Operator::name: return libint2::Operator::name;
        LIBAOINT_TEST_SAME_OPERATOR(overlap)
        LIBAOINT_TEST_SAME_OPERATOR(kinetic)
        LIBAOINT_TEST_SAME_OPERATOR(nuclear)
        LIBAOINT_TEST_SAME_OPERATOR(erf_nuclear)
        LIBAOINT_TEST_SAME_OPERATOR(erfc_nuclear)
        LIBAOINT_TEST_SAME_OPERATOR(erfx_nuclear)
        LIBAOINT_TEST_SAME_OPERATOR(emultipole1)
        LIBAOINT_TEST_SAME_OPERATOR(emultipole2)
        LIBAOINT_TEST_SAME_OPERATOR(emultipole3)
        LIBAOINT_TEST_SAME_OPERATOR(sphemultipole)
        LIBAOINT_TEST_SAME_OPERATOR(opVop)
        LIBAOINT_TEST_SAME_OPERATOR(delta)
        LIBAOINT_TEST_SAME_OPERATOR(coulomb)
        LIBAOINT_TEST_SAME_OPERATOR(cgtg)
        LIBAOINT_TEST_SAME_OPERATOR(cgtg_x_coulomb)
        LIBAOINT_TEST_SAME_OPERATOR(delcgtg2)
        LIBAOINT_TEST_SAME_OPERATOR(r12)
        LIBAOINT_TEST_SAME_OPERATOR(erf_coulomb)
        LIBAOINT_TEST_SAME_OPERATOR(erfc_coulomb)
        LIBAOINT_TEST_SAME_OPERATOR(erfx_coulomb)
        LIBAOINT_TEST_SAME_OPERATOR(stg)
        LIBAOINT_TEST_SAME_OPERATOR(stg_x_coulomb)
#undef LIBAOINT_TEST_SAME_OPERATOR
    case libaoint::Operator::invalid: break;
    }
    throw std::invalid_argument("to_libint2: no libint2 operator for libaoint operator " +
                                std::to_string(static_cast<int>(op)));
}

libint2::Shell make_libint2_shell(const ShellSpec& s)
{
    return libint2::Shell{libint2::svector<double>(s.alpha.begin(), s.alpha.end()),
                          {libint2::Shell::Contraction{
                              s.l, s.pure,
                              libint2::svector<double>(s.coeff.begin(), s.coeff.end())}},
                          {{s.O[0], s.O[1], s.O[2]}}};
}

std::size_t nfunc(const ShellSpec& s)
{
    return s.pure ? static_cast<std::size_t>(2 * s.l + 1)
                  : static_cast<std::size_t>((s.l + 1) * (s.l + 2) / 2);
}

// Compare all shell sets of one compute call.
void compare_sets(const std::vector<const double*>& a,
                  const std::vector<const double*>& b, std::size_t n,
                  double atol, double rtol, Stats& st, const std::string& tag)
{
    if (a.size() != b.size()) {
        std::printf("  MISMATCH %s: %zu vs %zu shell sets\n", tag.c_str(), a.size(), b.size());
        ++st.failed;
        return;
    }
    // A null first target says that the whole shell set was screened out; the
    // other targets are then not meaningful (libint2 leaves stale pointers).
    const bool a_zero = !a.empty() && a[0] == nullptr;
    const bool b_zero = !b.empty() && b[0] == nullptr;
    for (std::size_t t = 0; t < a.size(); ++t) {
        for (std::size_t i = 0; i < n; ++i) {
            const double va = (a[t] && !a_zero) ? a[t][i] : 0.0;
            const double vb = (b[t] && !b_zero) ? b[t][i] : 0.0;
            if (!st.check(va, vb, atol, rtol, tag + " set " + std::to_string(t) +
                                                  " idx " + std::to_string(i))) {
                return;  // one report per quartet is enough
            }
        }
    }
}

#ifdef LIBAOINT_TEST_HAVE_QUADMATH
// compare_sets() for 4-centre ERIs, with the elements beyond the tolerance
// settled by the __float128 reference: of these, the 4 with the largest
// differences and 4 spread over the rest are evaluated (the reference is
// slow for h and i shells).  A deviation of libaoint from the reference fails;
// one of libint2 is reported and counted in `lib`.  `libaoint_max`: largest
// |libaoint - reference| of the elements evaluated.
void compare_4center_sets(const std::array<ShellSpec, 4>& q, int deriv,
                          const std::vector<const double*>& a,
                          const std::vector<const double*>& b, std::size_t n, double atol,
                          double rtol, Stats& st, Stats& lib, double& libaoint_max,
                          const std::string& tag)
{
    if (a.size() != b.size()) {
        std::printf("  MISMATCH %s: %zu vs %zu shell sets\n", tag.c_str(), a.size(), b.size());
        ++st.failed;
        return;
    }
    const bool a_zero = !a.empty() && a[0] == nullptr;
    const bool b_zero = !b.empty() && b[0] == nullptr;
    auto value = [&](const std::vector<const double*>& v, bool zero, std::size_t t,
                     std::size_t i) { return (v[t] && !zero) ? v[t][i] : 0.0; };
    struct Off {
        double diff;
        std::size_t t, i;
    };
    std::vector<Off> off;
    for (std::size_t t = 0; t < a.size(); ++t) {
        for (std::size_t i = 0; i < n; ++i) {
            const double va = value(a, a_zero, t, i);
            const double vb = value(b, b_zero, t, i);
            const double diff = std::abs(va - vb);
            if (diff > atol + rtol * std::max(std::abs(va), std::abs(vb))) {
                off.push_back({diff, t, i});
            } else {
                st.check(va, vb, atol, rtol, tag);
            }
        }
    }
    if (off.empty()) return;
    std::sort(off.begin(), off.end(), [](const Off& x, const Off& y) { return x.diff > y.diff; });
    std::vector<Off> pick;
    const std::size_t m = off.size();
    if (m <= 8) {
        pick = off;
    } else {
        for (std::size_t k = 0; k < 4; ++k) pick.push_back(off[k]);
        for (std::size_t k = 0; k < 4; ++k) pick.push_back(off[4 + (m - 5) * k / 3]);
    }
    std::array<ref::Shell, 4> rs;
    for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(libaoint_test::make_libaoint_shell(q[p]));
    const std::array<bool, 4> unit{false, false, false, false};
    ref::Engine re(rs, unit, deriv);
    for (const Off& o : pick) {
        const double va = value(a, a_zero, o.t, o.i);
        const double vb = value(b, b_zero, o.t, o.i);
        const unsigned t = static_cast<unsigned>(o.t);
        const double r = ref::element(re, q, unit, o.i, ref::deriv_coords(deriv, t, {0, 1, 2, 3}));
        const std::string where = tag + " set " + std::to_string(o.t) + " idx " + std::to_string(o.i);
        st.check(vb, r, atol, rtol, where + " libaoint vs reference");
        libaoint_max = std::max(libaoint_max, std::abs(vb - r));
        const double err = std::abs(va - r);
        ++lib.checked;
        lib.max_abs = std::max(lib.max_abs, err);
        if (std::abs(r) > 1e-6) lib.max_rel = std::max(lib.max_rel, err / std::abs(r));
        if (err > atol + rtol * std::max(std::abs(va), std::abs(r))) {
            if (lib.failed < 20) {
                std::printf("  libint2 off %s: libint2 %.15e libaoint %.15e reference %.15e\n",
                            where.c_str(), va, vb, r);
            }
            ++lib.failed;
        }
    }
}
#endif

std::string quartet_tag(const std::array<ShellSpec, 4>& q, int deriv)
{
    std::ostringstream os;
    const char* am = "spdfghik";
    os << "(" << am[q[0].l] << (q[0].pure ? "*" : "") << am[q[1].l]
       << (q[1].pure ? "*" : "") << "|" << am[q[2].l] << (q[2].pure ? "*" : "")
       << am[q[3].l] << (q[3].pure ? "*" : "") << ") d" << deriv;
    return os.str();
}

// geometry patterns: 0 generic, 1 A=B, 2 C=D, 3 A=B and C=D, 4 all equal,
// 5 A=C, 6 collinear centres
void apply_pattern(std::array<ShellSpec, 4>& q, int pattern)
{
    switch (pattern) {
    case 1: q[1].O = q[0].O; break;
    case 2: q[3].O = q[2].O; break;
    case 3: q[1].O = q[0].O; q[3].O = q[2].O; break;
    case 4: q[1].O = q[2].O = q[3].O = q[0].O; break;
    case 5: q[2].O = q[0].O; break;
    case 6:
        for (int k = 1; k < 4; ++k) {
            for (int x = 0; x < 3; ++x) q[k].O[x] = q[0].O[x] + 0.4 * k * (x + 1);
        }
        break;
    default: break;
    }
}

// Every (la lb|lc ld) up to lmax whose largest angular momentum is at least
// lfloor, in the first npattern geometries of apply_pattern().
void run_4center(std::mt19937& rng, int lmax, int deriv, int npattern, Stats& st,
                 double atol = 1e-10, int lfloor = 0)
{
#ifdef LIBAOINT_TEST_HAVE_QUADMATH
    Stats lib;  // libint2 vs the reference, where libint2 and libaoint differ
    double libaoint_max = 0;
#endif
    libint2::Engine le(libint2::Operator::coulomb, 3, lmax, deriv, 1e-30);
    libaoint::Engine me(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30);
    std::bernoulli_distribution coin(0.5);
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        if (std::max({la, lb, lc, ld}) < lfloor) continue;
        for (int pattern = 0; pattern < npattern; ++pattern) {
            std::array<ShellSpec, 4> q{
                libaoint_test::random_shell(rng, la, la >= 2 && coin(rng)),
                libaoint_test::random_shell(rng, lb, lb >= 1 && coin(rng)),
                libaoint_test::random_shell(rng, lc, lc >= 2 && coin(rng)),
                libaoint_test::random_shell(rng, ld, ld >= 1 && coin(rng))};
            apply_pattern(q, pattern);
            const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                       make_libint2_shell(q[2]), make_libint2_shell(q[3]));
            const auto& b = me.compute(libaoint_test::make_libaoint_shell(q[0]),
                                       libaoint_test::make_libaoint_shell(q[1]),
                                       libaoint_test::make_libaoint_shell(q[2]),
                                       libaoint_test::make_libaoint_shell(q[3]));
            const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
            const std::string tag = quartet_tag(q, deriv) + " pattern " + std::to_string(pattern);
#ifdef LIBAOINT_TEST_HAVE_QUADMATH
            compare_4center_sets(q, deriv, std::vector<const double*>(a.begin(), a.end()),
                                 std::vector<const double*>(b.begin(), b.end()), n, atol, 1e-9,
                                 st, lib, libaoint_max, tag);
#else
            compare_sets(std::vector<const double*>(a.begin(), a.end()),
                         std::vector<const double*>(b.begin(), b.end()), n, atol, 1e-9, st, tag);
#endif
        }
    }
#ifdef LIBAOINT_TEST_HAVE_QUADMATH
    if (lib.checked > 0) {
        std::printf("  %lld elements where libint2 and libaoint differ checked against the "
                    "__float128 reference:\n  libaoint off by up to %.2e; libint2 off in %lld, "
                    "by up to %.2e (not a failure)\n",
                    lib.checked, libaoint_max, lib.failed, lib.max_abs);
    }
#endif
}

void run_3center(std::mt19937& rng, int lmax_obs, int lmax_aux, int deriv,
                 libint2::BraKet lbk, libaoint::BraKet mbk, Stats& st)
{
    const int lmax = std::max(lmax_obs, lmax_aux);
    libint2::Engine le(libint2::Operator::coulomb, 3, lmax, deriv, 1e-30,
                       libint2::default_params(libint2::Operator::coulomb), lbk);
    libaoint::Engine me(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                      libaoint::default_params(libaoint::Operator::coulomb), mbk);
    std::bernoulli_distribution coin(0.5);
    for (int lx = 0; lx <= lmax_aux; ++lx)
    for (int l1 = 0; l1 <= lmax_obs; ++l1)
    for (int l2 = 0; l2 <= lmax_obs; ++l2) {
        const auto X = libaoint_test::random_shell(rng, lx, lx >= 2 && coin(rng));
        const auto A = libaoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = libaoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        std::vector<const double*> a, b;
        if (mbk == libaoint::BraKet::xs_xx) {
            const auto& ra = le.compute(make_libint2_shell(X), make_libint2_shell(A),
                                        make_libint2_shell(B));
            const auto& rb = me.compute(libaoint_test::make_libaoint_shell(X),
                                        libaoint_test::make_libaoint_shell(A),
                                        libaoint_test::make_libaoint_shell(B));
            a.assign(ra.begin(), ra.end());
            b.assign(rb.begin(), rb.end());
        } else {
            const auto& ra = le.compute(make_libint2_shell(A), make_libint2_shell(B),
                                        make_libint2_shell(X));
            const auto& rb = me.compute(libaoint_test::make_libaoint_shell(A),
                                        libaoint_test::make_libaoint_shell(B),
                                        libaoint_test::make_libaoint_shell(X));
            a.assign(ra.begin(), ra.end());
            b.assign(rb.begin(), rb.end());
        }
        const std::size_t n = nfunc(X) * nfunc(A) * nfunc(B);
        compare_sets(a, b, n, 1e-10, 1e-9, st,
                     std::string("3c l=") + std::to_string(lx) + std::to_string(l1) +
                         std::to_string(l2) + " d" + std::to_string(deriv));
    }
}

void run_2center(std::mt19937& rng, int lmax, int deriv, Stats& st)
{
    libint2::Engine le(libint2::Operator::coulomb, 3, lmax, deriv, 1e-30,
                       libint2::default_params(libint2::Operator::coulomb),
                       libint2::BraKet::xs_xs);
    libaoint::Engine me(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                      libaoint::default_params(libaoint::Operator::coulomb),
                      libaoint::BraKet::xs_xs);
    std::bernoulli_distribution coin(0.5);
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const auto A = libaoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = libaoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        const auto& ra = le.compute(make_libint2_shell(A), make_libint2_shell(B));
        const auto& rb = me.compute(libaoint_test::make_libaoint_shell(A),
                                    libaoint_test::make_libaoint_shell(B));
        compare_sets(std::vector<const double*>(ra.begin(), ra.end()),
                     std::vector<const double*>(rb.begin(), rb.end()),
                     nfunc(A) * nfunc(B), 1e-10, 1e-9, st,
                     "2c l=" + std::to_string(l1) + std::to_string(l2) + " d" +
                         std::to_string(deriv));
    }
}

void run_range_separated(std::mt19937& rng, int lmax, int deriv,
                         libint2::Operator lop, libaoint::Operator mop, double omega,
                         Stats& st)
{
    libint2::Engine le(lop, 3, lmax, deriv, 1e-30, omega);
    libaoint::Engine me(mop, 3, lmax, deriv, 1e-30, omega);
    std::bernoulli_distribution coin(0.5);
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        std::array<ShellSpec, 4> q{
            libaoint_test::random_shell(rng, la, la >= 2 && coin(rng)),
            libaoint_test::random_shell(rng, lb, lb >= 2 && coin(rng)),
            libaoint_test::random_shell(rng, lc, lc >= 2 && coin(rng)),
            libaoint_test::random_shell(rng, ld, ld >= 2 && coin(rng))};
        const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                   make_libint2_shell(q[2]), make_libint2_shell(q[3]));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(q[0]),
                                   libaoint_test::make_libaoint_shell(q[1]),
                                   libaoint_test::make_libaoint_shell(q[2]),
                                   libaoint_test::make_libaoint_shell(q[3]));
        const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
        compare_sets(std::vector<const double*>(a.begin(), a.end()),
                     std::vector<const double*>(b.begin(), b.end()), n, 1e-10, 1e-9,
                     st, quartet_tag(q, deriv) + " omega " + std::to_string(omega));
    }
}

// The two-body operators other than 1/r12: every (la lb|lc ld) up to lmax in
// two geometries, then the 3-centre (xs_xx) and 2-centre (xs_xs) shell sets of
// the same engines.
void compare_two_body_engines(std::mt19937& rng, libint2::Engine& le, libaoint::Engine& me,
                              const std::string& name, int lmax, int deriv, Stats& st,
                              double atol = 1e-10, double rtol = 1e-9)
{
    std::bernoulli_distribution coin(0.5);
    int count = 0;
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        for (int rep = 0; rep < 2; ++rep) {
            std::array<ShellSpec, 4> q{
                libaoint_test::random_shell(rng, la, la >= 2 && coin(rng)),
                libaoint_test::random_shell(rng, lb, lb >= 1 && coin(rng)),
                libaoint_test::random_shell(rng, lc, lc >= 2 && coin(rng)),
                libaoint_test::random_shell(rng, ld, ld >= 1 && coin(rng))};
            const int pattern = rep == 0 ? 0 : 1 + (count++ % 6);
            apply_pattern(q, pattern);
            const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                       make_libint2_shell(q[2]), make_libint2_shell(q[3]));
            const auto& b = me.compute(libaoint_test::make_libaoint_shell(q[0]),
                                       libaoint_test::make_libaoint_shell(q[1]),
                                       libaoint_test::make_libaoint_shell(q[2]),
                                       libaoint_test::make_libaoint_shell(q[3]));
            const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
            compare_sets(std::vector<const double*>(a.begin(), a.end()),
                         std::vector<const double*>(b.begin(), b.end()), n, atol, rtol, st,
                         name + " " + quartet_tag(q, deriv) + " pattern " +
                             std::to_string(pattern));
        }
    }
    le.set(libint2::BraKet::xs_xx);
    me.set(libaoint::BraKet::xs_xx);
    for (int lx = 0; lx <= lmax; ++lx)
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const auto X = libaoint_test::random_shell(rng, lx, lx >= 2 && coin(rng));
        const auto A = libaoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = libaoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        const auto& a = le.compute(make_libint2_shell(X), make_libint2_shell(A),
                                   make_libint2_shell(B));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(X),
                                   libaoint_test::make_libaoint_shell(A),
                                   libaoint_test::make_libaoint_shell(B));
        compare_sets(std::vector<const double*>(a.begin(), a.end()),
                     std::vector<const double*>(b.begin(), b.end()),
                     nfunc(X) * nfunc(A) * nfunc(B), atol, rtol, st,
                     name + " 3c l=" + std::to_string(lx) + std::to_string(l1) +
                         std::to_string(l2) + " d" + std::to_string(deriv));
    }
    le.set(libint2::BraKet::xs_xs);
    me.set(libaoint::BraKet::xs_xs);
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const auto A = libaoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = libaoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        const auto& a = le.compute(make_libint2_shell(A), make_libint2_shell(B));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(A),
                                   libaoint_test::make_libaoint_shell(B));
        compare_sets(std::vector<const double*>(a.begin(), a.end()),
                     std::vector<const double*>(b.begin(), b.end()), nfunc(A) * nfunc(B),
                     atol, rtol, st,
                     name + " 2c l=" + std::to_string(l1) + std::to_string(l2) + " d" +
                         std::to_string(deriv));
    }
}

// Operator::r12.  libint2 2.13.1 evaluates it without the factor 1 / rho of
// each primitive quartet (rho = p q / (p + q) for exponent sums p, q): what
// it returns is rho times the integral, as (ss|r12|ss) shows against its
// closed form, and for contracted shells not the integral of any operator.
// libaoint returns the integral, so the two are compared on shells that share
// one exponent, where rho is one number: alpha for 4, 2 alpha / 3 for 3 and
// alpha / 2 for 2 centres.  (The integrals of contracted shells are checked
// in test_derivatives, against a quadrature over Gaussian geminals.)
void run_r12(std::mt19937& rng, int lmax, int deriv, Stats& st)
{
    libint2::Engine le(libint2::Operator::r12, 1, lmax, deriv, 1e-30);
    libaoint::Engine me(libaoint::Operator::r12, 1, lmax, deriv, 1e-30);
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> uexp(-0.7, 0.7);
    std::vector<std::vector<double>> scaled;
    const auto scaled_sets = [&scaled](const auto& sets, std::size_t n, double factor) {
        scaled.assign(sets.size(), std::vector<double>(n, 0.0));
        std::vector<const double*> out;
        for (std::size_t t = 0; t < sets.size(); ++t) {
            if (sets[t] != nullptr) {
                for (std::size_t i = 0; i < n; ++i) scaled[t][i] = factor * sets[t][i];
            }
            out.push_back(scaled[t].data());
        }
        return out;
    };
    const auto shell = [&rng, &coin](int l, double alpha) {
        auto s = libaoint_test::random_shell(rng, l, l >= 2 && coin(rng), 1);
        s.alpha[0] = alpha;
        return s;
    };
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        const double alpha = std::pow(10.0, uexp(rng));
        std::array<ShellSpec, 4> q{shell(la, alpha), shell(lb, alpha), shell(lc, alpha),
                                   shell(ld, alpha)};
        apply_pattern(q, (la + lb + lc + ld) % 7);
        const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                   make_libint2_shell(q[2]), make_libint2_shell(q[3]));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(q[0]),
                                   libaoint_test::make_libaoint_shell(q[1]),
                                   libaoint_test::make_libaoint_shell(q[2]),
                                   libaoint_test::make_libaoint_shell(q[3]));
        const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
        compare_sets(scaled_sets(a, n, 1.0 / alpha),
                     std::vector<const double*>(b.begin(), b.end()), n, 1e-10, 1e-9, st,
                     "r12 " + quartet_tag(q, deriv));
    }
    le.set(libint2::BraKet::xs_xx);
    me.set(libaoint::BraKet::xs_xx);
    for (int lx = 0; lx <= lmax; ++lx)
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const double alpha = std::pow(10.0, uexp(rng));
        const auto X = shell(lx, alpha), A = shell(l1, alpha), B = shell(l2, alpha);
        const auto& a = le.compute(make_libint2_shell(X), make_libint2_shell(A),
                                   make_libint2_shell(B));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(X),
                                   libaoint_test::make_libaoint_shell(A),
                                   libaoint_test::make_libaoint_shell(B));
        const std::size_t n = nfunc(X) * nfunc(A) * nfunc(B);
        compare_sets(scaled_sets(a, n, 1.5 / alpha),
                     std::vector<const double*>(b.begin(), b.end()), n, 1e-10, 1e-9, st,
                     "r12 3c l=" + std::to_string(lx) + std::to_string(l1) +
                         std::to_string(l2) + " d" + std::to_string(deriv));
    }
    le.set(libint2::BraKet::xs_xs);
    me.set(libaoint::BraKet::xs_xs);
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const double alpha = std::pow(10.0, uexp(rng));
        const auto A = shell(l1, alpha), B = shell(l2, alpha);
        const auto& a = le.compute(make_libint2_shell(A), make_libint2_shell(B));
        const auto& b = me.compute(libaoint_test::make_libaoint_shell(A),
                                   libaoint_test::make_libaoint_shell(B));
        const std::size_t n = nfunc(A) * nfunc(B);
        compare_sets(scaled_sets(a, n, 2.0 / alpha),
                     std::vector<const double*>(b.begin(), b.end()), n, 1e-10, 1e-9, st,
                     "r12 2c l=" + std::to_string(l1) + std::to_string(l2) + " d" +
                         std::to_string(deriv));
    }
}

template <typename Params>
void run_two_body_operator(std::mt19937& rng, const std::string& name, libaoint::Operator oper,
                           int lmax, int deriv, const Params& params, Stats& st,
                           double atol = 1e-10, double rtol = 1e-9)
{
    libint2::Engine le(to_libint2(oper), 3, lmax, deriv, 1e-30, params);
    libaoint::Engine me(oper, 3, lmax, deriv, 1e-30, params);
    compare_two_body_engines(rng, le, me, name, lmax, deriv, st, atol, rtol);
}

void run_two_body_operator(std::mt19937& rng, const std::string& name, libaoint::Operator oper,
                           int lmax, int deriv, Stats& st, double atol = 1e-10,
                           double rtol = 1e-9)
{
    libint2::Engine le(to_libint2(oper), 3, lmax, deriv, 1e-30);
    libaoint::Engine me(oper, 3, lmax, deriv, 1e-30);
    compare_two_body_engines(rng, le, me, name, lmax, deriv, st, atol, rtol);
}

// One-body operators: every (la|lb) up to lmax in four geometries -- generic,
// both shells on one centre (and a charge on it), nearly coincident centres,
// and (nuclear) one distant charge.
void run_one_body(std::mt19937& rng, libint2::Operator lop, libaoint::Operator mop, int lmax,
                  int deriv, Stats& st)
{
    libint2::Engine le(lop, 3, lmax, deriv);
    libaoint::Engine me(mop, 3, lmax, deriv);
    const bool nuclear = mop == libaoint::Operator::nuclear;
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-3.0, 3.0), ucharge(-2.0, 9.0);
    const char* am = "spdfghik";
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            const auto A = libaoint_test::random_shell(rng, la, la >= 1 && coin(rng));
            auto B = libaoint_test::random_shell(rng, lb, lb >= 1 && coin(rng));
            if (pattern == 1) B.O = A.O;
            if (pattern == 2) B.O = {A.O[0] + 0.01, A.O[1], A.O[2] - 0.02};
            if (nuclear) {
                std::vector<std::pair<double, std::array<double, 3>>> q;
                const int nq = 1 + (la + lb + pattern) % 6;
                for (int c = 0; c < nq; ++c) {
                    q.push_back({ucharge(rng), {upos(rng), upos(rng), upos(rng)}});
                }
                if (pattern == 1) q[0].second = A.O;
                if (pattern == 3) q.back().second = {20.0, -15.0, 12.0};
                le.set_params(q);
                me.set_params(q);
            }
            const auto& a = le.compute(make_libint2_shell(A), make_libint2_shell(B));
            const auto& b = me.compute(libaoint_test::make_libaoint_shell(A),
                                       libaoint_test::make_libaoint_shell(B));
            std::ostringstream tag;
            tag << "1e op " << static_cast<int>(mop) << " (" << am[la] << (A.pure ? "*" : "")
                << "|" << am[lb] << (B.pure ? "*" : "") << ") d" << deriv << " pattern "
                << pattern;
            compare_sets(std::vector<const double*>(a.begin(), a.end()),
                         std::vector<const double*>(b.begin(), b.end()), nfunc(A) * nfunc(B),
                         1e-10, 1e-9, st, tag.str());
        }
    }
}

// The one-body operators with parameters of their own: the attenuated
// point-charge potentials, the Cartesian and spherical multipole moments and
// p.Vp / p x Vp.  Every (la|lb) up to lmax in the geometries of run_one_body;
// the parameters go through the constructor or through set_params.
template <typename MakeParams>
void run_one_body_with_params(std::mt19937& rng, libaoint::Operator oper, int lmax,
                              MakeParams make_params, Stats& st)
{
    const auto lop = to_libint2(oper);
    const auto mop = oper;
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-3.0, 3.0), ucharge(-2.0, 9.0);
    const char* am = "spdfghik";
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            const auto A = libaoint_test::random_shell(rng, la, la >= 1 && coin(rng));
            auto B = libaoint_test::random_shell(rng, lb, lb >= 1 && coin(rng));
            if (pattern == 1) B.O = A.O;
            if (pattern == 2) B.O = {A.O[0] + 0.01, A.O[1], A.O[2] - 0.02};
            std::vector<std::pair<double, std::array<double, 3>>> q;
            const int nq = 1 + (la + lb + pattern) % 6;
            for (int c = 0; c < nq; ++c) {
                q.push_back({ucharge(rng), {upos(rng), upos(rng), upos(rng)}});
            }
            if (pattern == 1) q[0].second = A.O;
            if (pattern == 3) q.back().second = {20.0, -15.0, 12.0};
            const std::array<double, 3> origin{upos(rng), upos(rng), upos(rng)};
            const auto params = make_params(q, origin, pattern);

            libint2::Engine le(lop, 3, lmax, 0);
            libaoint::Engine me(mop, 3, lmax, 0);
            if (pattern % 2 == 0) {
                le = libint2::Engine(lop, 3, lmax, 0, 1e-15, params);
                me = libaoint::Engine(mop, 3, lmax, 0, 1e-15, params);
            } else {
                le.set_params(params);
                me.set_params(params);
            }
            const auto& a = le.compute(make_libint2_shell(A), make_libint2_shell(B));
            const auto& b = me.compute(libaoint_test::make_libaoint_shell(A),
                                       libaoint_test::make_libaoint_shell(B));
            std::ostringstream tag;
            tag << "1e op " << static_cast<int>(oper) << " (" << am[la] << (A.pure ? "*" : "")
                << "|" << am[lb] << (B.pure ? "*" : "") << ") pattern " << pattern;
            if (le.nshellsets() != me.nshellsets()) {
                std::printf("  MISMATCH %s: nshellsets\n", tag.str().c_str());
                ++st.failed;
                continue;
            }
            compare_sets(std::vector<const double*>(a.begin(), a.end()),
                         std::vector<const double*>(b.begin(), b.end()), nfunc(A) * nfunc(B),
                         1e-10, 1e-9, st, tag.str());
        }
    }
}

// water
const std::vector<std::array<double, 4>> kWater = {
    {8, 0.0, -0.143225816552, 0.0},
    {1, 1.638036840407, 1.136548822547, 0.0},
    {1, -1.638036840407, 1.136548822547, 0.0}};

// S, T and V of water in a basis set of the library, shell pair by shell
// pair, with the nuclei as point charges (make_point_charges).
bool compare_one_body_matrices(const std::string& name, Stats& st)
{
    std::vector<libint2::Atom> la;
    std::vector<libaoint::Atom> ma;
    for (const auto& a : kWater) {
        la.push_back(libint2::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
        ma.push_back(libaoint::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
    }
    const auto lq = libint2::make_point_charges(la);
    const auto mq = libaoint::make_point_charges(ma);
    bool ok = lq.size() == mq.size();
    for (std::size_t c = 0; ok && c < lq.size(); ++c) {
        ok = lq[c].first == mq[c].first && lq[c].second == mq[c].second;
    }
    if (!ok) {
        std::printf("  MISMATCH make_point_charges\n");
        ++st.failed;
        return false;
    }
    libint2::BasisSet lb(name, la);
    libaoint::BasisSet mb(name, ma);
    const libint2::Operator lops[3] = {libint2::Operator::overlap, libint2::Operator::kinetic,
                                       libint2::Operator::nuclear};
    const libaoint::Operator mops[3] = {libaoint::Operator::overlap, libaoint::Operator::kinetic,
                                      libaoint::Operator::nuclear};
    for (int o = 0; o < 3; ++o) {
        libint2::Engine le(lops[o], lb.max_nprim(), static_cast<int>(lb.max_l()), 0);
        libaoint::Engine me(mops[o], mb.max_nprim(), static_cast<int>(mb.max_l()), 0);
        if (o == 2) {
            le.set_params(lq);
            me.set_params(mq);
        }
        for (std::size_t s1 = 0; s1 < lb.size(); ++s1) {
            for (std::size_t s2 = 0; s2 < lb.size(); ++s2) {
                const auto& a = le.compute(lb[s1], lb[s2]);
                const auto& b = me.compute(mb[s1], mb[s2]);
                compare_sets(std::vector<const double*>(a.begin(), a.end()),
                             std::vector<const double*>(b.begin(), b.end()),
                             mb[s1].size() * mb[s2].size(), 1e-10, 1e-9, st,
                             name + " 1e op " + std::to_string(static_cast<int>(mops[o])) +
                                 " shells " + std::to_string(s1) + "," + std::to_string(s2));
            }
        }
    }
    return true;
}

// Same shells in the same order from both libraries.  Returns false, without
// counting a failure, if libint2 has no such basis set.
bool compare_basis(const std::string& name, const std::vector<libint2::Atom>& la,
                   const std::vector<libaoint::Atom>& ma, Stats& st)
{
    libint2::BasisSet lb(name, la);
    if (lb.empty()) return false;
    libaoint::BasisSet mb(name, ma);
    bool ok = lb.size() == mb.size() && lb.nbf() == mb.nbf() &&
              lb.max_l() == mb.max_l() && lb.max_nprim() == mb.max_nprim() &&
              lb.shell2atom(la) == mb.shell2atom(ma);
    for (std::size_t s = 0; ok && s < lb.size(); ++s) {
        const auto& x = lb[s];
        const auto& y = mb[s];
        ok = x.contr[0].l == y.contr[0].l && x.contr[0].pure == y.contr[0].pure &&
             x.alpha.size() == y.alpha.size();
        for (std::size_t p = 0; ok && p < x.alpha.size(); ++p) {
            ok = st.check(x.alpha[p], y.alpha[p], 0.0, 1e-14, name + " alpha") &&
                 st.check(x.contr[0].coeff[p], y.contr[0].coeff[p], 1e-14, 1e-12,
                          name + " coeff");
        }
    }
    ok = ok && lb.shell2bf() == mb.shell2bf();
    if (!ok) {
        std::printf("  MISMATCH basis set %s\n", name.c_str());
        ++st.failed;
    }
    ++st.checked;
    return true;
}

// Every basis set file of the library libaoint reads (by default libint2's
// own), and the aug-cc-pVXZ sets libint2 assembles from two files, for one
// atom of every element.  Returns the number of basis sets compared.
int compare_basis_library(Stats& st)
{
    namespace fs = std::filesystem;
    std::vector<libint2::Atom> la;
    std::vector<libaoint::Atom> ma;
    for (int Z = 1; Z <= 118; ++Z) {
        la.push_back(libint2::Atom{Z, 1.5 * Z, 0.0, 0.0});
        ma.push_back(libaoint::Atom{Z, 1.5 * Z, 0.0, 0.0});
    }
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator(libaoint::BasisSet::data_path())) {
        if (entry.path().extension() != ".g94") continue;
        const std::string stem = entry.path().stem().string();
        names.push_back(stem);
        const std::string augmentation = "augmentation-";
        if (stem.rfind(augmentation, 0) == 0) {
            names.push_back("aug-" + stem.substr(augmentation.size()));
        }
    }
    std::sort(names.begin(), names.end());
    int compared = 0;
    for (const auto& name : names) {
        try {
            if (compare_basis(name, la, ma, st)) ++compared;
        } catch (const std::exception& ex) {
            std::printf("  MISMATCH basis set %s: %s\n", name.c_str(), ex.what());
            ++st.failed;
        }
    }
    return compared;
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    libint2::initialize();
    libaoint::initialize();
    std::mt19937 rng(20261201);

    const int lmax0 = std::min(LIBINT2_MAX_AM_eri, 5);
    const int lmax1 = std::min(LIBINT2_MAX_AM_eri1, 4);

    Stats basis, e0, e0hi, e1, e0i, e1h, e2, e2g, c3x0, c3x1, c2x0, c2x1, erf0, erfc0, erf1,
        khi;
    {
        std::vector<libint2::Atom> la;
        std::vector<libaoint::Atom> ma;
        for (const auto& a : kWater) {
            la.push_back(libint2::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
            ma.push_back(libaoint::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
        }
        for (const char* name : {"sto-3g", "6-31g*", "6-311g**", "cc-pvdz", "cc-pvtz",
                                 "aug-cc-pvdz", "def2-svp", "CC-pVDZ", "6-31G**"}) {
            try {
                if (!compare_basis(name, la, ma, basis)) {
                    std::printf("  basis %s skipped: not in libint2's library\n", name);
                }
            } catch (const std::exception& ex) {
                std::printf("  basis %s skipped: %s\n", name, ex.what());
            }
        }
        basis.report("BasisSet vs libint2 (water)");
        Stats library;
        int compared = 0;
        try {
            compared = compare_basis_library(library);
        } catch (const std::exception& ex) {
            std::printf("  basis set library skipped: %s\n", ex.what());
        }
        const std::string title =
            "BasisSet vs libint2 (" + std::to_string(compared) + " sets, Z = 1..118)";
        library.report(title.c_str());
        basis.failed += library.failed;
    }

    run_4center(rng, std::min(lmax0, 4), 0, 7, e0);
    e0.report("ERI deriv0 (l<=4, 7 geometries)");
    if (lmax0 >= 5) {
        // quartets with h shells: both libraries are good to ~1e-10 here
        run_4center(rng, 5, 0, 1, e0hi, 1e-9);
        e0hi.report("ERI deriv0 (l<=5)");
    }
    // first derivatives of g shells involve h shells
    run_4center(rng, lmax1, 1, 3, e1, 1e-9);
    e1.report("ERI deriv1 (l<=4, 3 geometries)");

    // The rest of libaoint's range, where this libint2 build has it: i shells,
    // first derivatives of h shells, second derivatives (libint2's default
    // configuration stops at 5, 4 and no second derivatives).  These draw
    // from a random sequence of their own, so that the samples of the other
    // comparisons do not depend on the libint2 build.
    {
        std::mt19937 rng_hi(20261206);
        const int lmax0_hi = std::min(LIBINT2_MAX_AM_eri, libaoint::max_am(0));
        if (lmax0_hi >= 6) {
            run_4center(rng_hi, 6, 0, 1, e0i, 1e-9, 6);
            e0i.report("ERI deriv0, quartets with i shells");
        } else {
            std::printf("ERI deriv0 with i shells: not in this libint2 build, not compared\n");
        }
        const int lmax1_hi = std::min(LIBINT2_MAX_AM_eri1, libaoint::max_am(1));
        if (lmax1_hi >= 5) {
            run_4center(rng_hi, 5, 1, 1, e1h, 1e-9, 5);
            e1h.report("ERI deriv1, quartets with h shells");
        } else {
            std::printf("ERI deriv1 with h shells: not in this libint2 build, not compared\n");
        }
#if LIBINT2_DERIV_ERI_ORDER >= 2
        const int lmax2 = std::min(LIBINT2_MAX_AM_eri2, libaoint::max_am(2));
        run_4center(rng_hi, std::min(lmax2, 3), 2, 7, e2, 1e-9);
        e2.report("ERI deriv2 (l<=3, 7 geometries)");
        if (lmax2 >= 4) {
            run_4center(rng_hi, 4, 2, 3, e2g, 1e-9, 4);
            e2g.report("ERI deriv2, quartets with g shells (3 geometries)");
        }
#else
        std::printf("ERI deriv2: not in this libint2 build, not compared\n");
#endif
    }

    run_3center(rng, std::min(LIBINT2_MAX_AM_3eri, 4), std::min(LIBINT2_MAX_AM_3eri, 5), 0,
                libint2::BraKet::xs_xx, libaoint::BraKet::xs_xx, c3x0);
    c3x0.report("3-centre xs_xx deriv0");
    run_3center(rng, std::min(LIBINT2_MAX_AM_3eri1, 4), std::min(LIBINT2_MAX_AM_3eri1, 4), 1,
                libint2::BraKet::xs_xx, libaoint::BraKet::xs_xx, c3x1);
    c3x1.report("3-centre xs_xx deriv1");
    // (libint2 does not implement BraKet::xx_xs; libaoint's xx_xs is checked
    // against xs_xx in test_api.)
    const int lmax_2c0 = std::min(LIBINT2_MAX_AM_2eri, 6);
    run_2center(rng, lmax_2c0, 0, c2x0);
    c2x0.report(("2-centre xs_xs deriv0 (l<=" + std::to_string(lmax_2c0) + ")").c_str());
    const int lmax_2c1 = std::min(LIBINT2_MAX_AM_2eri1, 5);
    run_2center(rng, lmax_2c1, 1, c2x1);
    c2x1.report(("2-centre xs_xs deriv1 (l<=" + std::to_string(lmax_2c1) + ")").c_str());

    // fitting shells one unit beyond the limit of the other shells
    run_3center(rng, std::min(LIBINT2_MAX_AM_3eri, 3), std::min(LIBINT2_MAX_AM_3eri, 7), 0,
                libint2::BraKet::xs_xx, libaoint::BraKet::xs_xx, khi);
    run_3center(rng, std::min(LIBINT2_MAX_AM_3eri1, 2), std::min(LIBINT2_MAX_AM_3eri1, 6), 1,
                libint2::BraKet::xs_xx, libaoint::BraKet::xs_xx, khi);
    run_2center(rng, std::min(LIBINT2_MAX_AM_2eri, 7), 0, khi);
    run_2center(rng, std::min(LIBINT2_MAX_AM_2eri1, 6), 1, khi);
    khi.report("3- and 2-centre, fitting l<=7 (deriv1: 6)");

    run_range_separated(rng, 3, 0, libint2::Operator::erf_coulomb,
                        libaoint::Operator::erf_coulomb, 0.4, erf0);
    erf0.report("erf_coulomb deriv0 (l<=3)");
    run_range_separated(rng, 3, 0, libint2::Operator::erfc_coulomb,
                        libaoint::Operator::erfc_coulomb, 0.4, erfc0);
    erfc0.report("erfc_coulomb deriv0 (l<=3)");
    run_range_separated(rng, 2, 1, libint2::Operator::erf_coulomb,
                        libaoint::Operator::erf_coulomb, 0.7, erf1);
    erf1.report("erf_coulomb deriv1 (l<=2)");

    // the other two-body operators
    Stats gem, slat, misc, r12s;
    {
        using Geminal = std::vector<std::pair<double, double>>;
        const Geminal one{{0.6, 1.0}};
        const Geminal three{{0.25, -0.31}, {1.1, 0.54}, {7.5, -0.12}};
        for (const auto oper : {libaoint::Operator::cgtg, libaoint::Operator::cgtg_x_coulomb,
                                libaoint::Operator::delcgtg2}) {
            const std::string name = "oper " + std::to_string(static_cast<int>(oper));
            run_two_body_operator(rng, name, oper, 3, 0, three, gem);
            run_two_body_operator(rng, name, oper, 2, 0, one, gem);
            run_two_body_operator(rng, name, oper, 2, 1, three, gem);
        }
        gem.report("cgtg, cgtg_x_coulomb, delcgtg2 deriv0/1");
        for (const auto oper : {libaoint::Operator::stg, libaoint::Operator::stg_x_coulomb}) {
            const std::string name = "oper " + std::to_string(static_cast<int>(oper));
            for (const double zeta : {1.0, 0.3, 2.4}) {
                run_two_body_operator(rng, name, oper, zeta == 1.0 ? 3 : 2, 0, zeta, slat);
            }
            run_two_body_operator(rng, name, oper, 2, 1, 1.2, slat);
        }
        slat.report("stg, stg_x_coulomb (yukawa) deriv0/1");
        run_two_body_operator(rng, "delta", libaoint::Operator::delta, 3, 0, misc);
        run_two_body_operator(rng, "delta", libaoint::Operator::delta, 2, 1, misc);
        misc.report("delta deriv0/1");
        run_r12(rng, 3, 0, r12s);
        run_r12(rng, 2, 1, r12s);
        r12s.report("r12 deriv0/1 (one exponent per shell set)");
    }

    // one-body operators
    Stats s1e, t1e, v1e, d1e, m1e, erfn, mult, pvp;
    run_one_body(rng, libint2::Operator::overlap, libaoint::Operator::overlap,
                 std::min(LIBINT2_MAX_AM_overlap, libaoint::max_am(0)), 0, s1e);
    s1e.report("overlap deriv0");
    run_one_body(rng, libint2::Operator::kinetic, libaoint::Operator::kinetic,
                 std::min(LIBINT2_MAX_AM_kinetic, libaoint::max_am(0)), 0, t1e);
    t1e.report("kinetic deriv0");
    run_one_body(rng, libint2::Operator::nuclear, libaoint::Operator::nuclear,
                 std::min(LIBINT2_MAX_AM_elecpot, libaoint::max_am(0)), 0, v1e);
    v1e.report("nuclear deriv0");
    {
        using Charges = std::vector<std::pair<double, std::array<double, 3>>>;
        using Origin = std::array<double, 3>;
        const double omegas[4] = {0.35, 1.7, 12.0, 0.0};
        const int lmax_v = std::min(5, LIBINT2_MAX_AM_elecpot);
        for (const auto oper : {libaoint::Operator::erf_nuclear, libaoint::Operator::erfc_nuclear}) {
            run_one_body_with_params(
                rng, oper, lmax_v,
                [&](const Charges& q, const Origin&, int p) {
                    return std::make_tuple(omegas[p], q);
                },
                erfn);
        }
        run_one_body_with_params(
            rng, libaoint::Operator::erfx_nuclear, lmax_v,
            [&](const Charges& q, const Origin&, int p) {
                return std::make_tuple(std::array<double, 3>{{omegas[p], 0.3 + p, 1.1 - p}}, q);
            },
            erfn);
        erfn.report("erf / erfc / erfx_nuclear");

        const int lmax_m = std::min(5, LIBINT2_MAX_AM_sphemultipole);
        for (const auto oper : {libaoint::Operator::emultipole1, libaoint::Operator::emultipole2,
                                libaoint::Operator::emultipole3, libaoint::Operator::sphemultipole}) {
            run_one_body_with_params(rng, oper, lmax_m,
                                     [](const Charges&, const Origin& o, int) { return o; },
                                     mult);
        }
        mult.report("emultipole1-3, sphemultipole");

        run_one_body_with_params(rng, libaoint::Operator::opVop, std::min(5, LIBINT2_MAX_AM_opVop),
                                 [](const Charges& q, const Origin&, int) { return q; }, pvp);
        pvp.report("opVop");
    }
    // derivatives, if this libint2 was generated with them (the layout of the
    // shell sets, point charges included, is libint2's)
    const int one_body_deriv_max = std::min(LIBINT2_DERIV_ONEBODY_ORDER, 2);
    for (int deriv = 1; deriv <= one_body_deriv_max; ++deriv) {
        try {
            run_one_body(rng, libint2::Operator::overlap, libaoint::Operator::overlap, 3, deriv, d1e);
            run_one_body(rng, libint2::Operator::kinetic, libaoint::Operator::kinetic, 3, deriv, d1e);
            run_one_body(rng, libint2::Operator::nuclear, libaoint::Operator::nuclear, 3, deriv, d1e);
        } catch (const std::exception& ex) {
            std::printf("  one-body deriv%d skipped: %s\n", deriv, ex.what());
        }
    }
    if (one_body_deriv_max >= 1) {
        d1e.report("one-body derivatives (l<=3)");
    } else {
        std::printf("one-body derivatives: not in this libint2 build, not compared\n");
    }
    for (const char* name : {"sto-3g", "6-31g*", "cc-pvdz", "cc-pvtz", "aug-cc-pvdz"}) {
        try {
            compare_one_body_matrices(name, m1e);
        } catch (const std::exception& ex) {
            std::printf("  one-body matrices in %s skipped: %s\n", name, ex.what());
        }
    }
    m1e.report("S, T, V of water (5 basis sets)");

    libint2::finalize();
    libaoint::finalize();

    long long failed = 0;
    for (const Stats* s : {&basis, &e0, &e0hi, &e1, &e0i, &e1h, &e2, &e2g, &c3x0, &c3x1,
                           &c2x0, &c2x1, &erf0, &erfc0, &erf1, &s1e, &t1e, &v1e, &d1e, &m1e,
                           &erfn, &mult, &pvp, &gem, &slat, &misc, &r12s, &khi}) {
        failed += s->failed;
    }
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
