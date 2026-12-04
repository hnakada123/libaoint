// SPDX-License-Identifier: Apache-2.0
//
// Cross-check of gtoint against the real libint2 (built only when libint2 is
// found).  Compares, shell set by shell set and element by element:
//   * 4-centre ERIs (deriv 0, 1) for every (la lb|lc ld) up to libint2's
//     limits, Cartesian and solid-harmonic shells, generic and coincident
//     centres;
//   * 3-centre (xs_xx, xx_xs) and 2-centre (xs_xs) ERIs, deriv 0 and 1;
//   * erf_coulomb / erfc_coulomb;
//   * the one-body operators overlap, kinetic and nuclear (and their
//     derivatives where the installed libint2 has them), shell pairs and the
//     matrices of a molecule;
//   * BasisSet construction from the libint2 basis library: every basis set
//     file of the library, for all elements.

#include "test_common.hpp"

#include <libint2.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using gtoint_test::ShellSpec;
using gtoint_test::Stats;

namespace {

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
    for (std::size_t t = 0; t < a.size(); ++t) {
        for (std::size_t i = 0; i < n; ++i) {
            const double va = a[t] ? a[t][i] : 0.0;
            const double vb = b[t] ? b[t][i] : 0.0;
            if (!st.check(va, vb, atol, rtol, tag + " set " + std::to_string(t) +
                                                  " idx " + std::to_string(i))) {
                return;  // one report per quartet is enough
            }
        }
    }
}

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

void run_4center(std::mt19937& rng, int lmax, int deriv, int npattern, Stats& st,
                 double atol = 1e-10)
{
    libint2::Engine le(libint2::Operator::coulomb, 3, lmax, deriv, 1e-30);
    gtoint::Engine me(gtoint::Operator::coulomb, 3, lmax, deriv, 1e-30);
    std::bernoulli_distribution coin(0.5);
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        for (int pattern = 0; pattern < npattern; ++pattern) {
            std::array<ShellSpec, 4> q{
                gtoint_test::random_shell(rng, la, la >= 2 && coin(rng)),
                gtoint_test::random_shell(rng, lb, lb >= 1 && coin(rng)),
                gtoint_test::random_shell(rng, lc, lc >= 2 && coin(rng)),
                gtoint_test::random_shell(rng, ld, ld >= 1 && coin(rng))};
            apply_pattern(q, pattern);
            const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                       make_libint2_shell(q[2]), make_libint2_shell(q[3]));
            const auto& b = me.compute(gtoint_test::make_gtoint_shell(q[0]),
                                       gtoint_test::make_gtoint_shell(q[1]),
                                       gtoint_test::make_gtoint_shell(q[2]),
                                       gtoint_test::make_gtoint_shell(q[3]));
            const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
            compare_sets(std::vector<const double*>(a.begin(), a.end()),
                         std::vector<const double*>(b.begin(), b.end()), n,
                         atol, 1e-9, st, quartet_tag(q, deriv) + " pattern " +
                                              std::to_string(pattern));
        }
    }
}

void run_3center(std::mt19937& rng, int lmax_obs, int lmax_aux, int deriv,
                 libint2::BraKet lbk, gtoint::BraKet mbk, Stats& st)
{
    const int lmax = std::max(lmax_obs, lmax_aux);
    libint2::Engine le(libint2::Operator::coulomb, 3, lmax, deriv, 1e-30,
                       libint2::default_params(libint2::Operator::coulomb), lbk);
    gtoint::Engine me(gtoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                      gtoint::default_params(gtoint::Operator::coulomb), mbk);
    std::bernoulli_distribution coin(0.5);
    for (int lx = 0; lx <= lmax_aux; ++lx)
    for (int l1 = 0; l1 <= lmax_obs; ++l1)
    for (int l2 = 0; l2 <= lmax_obs; ++l2) {
        const auto X = gtoint_test::random_shell(rng, lx, lx >= 2 && coin(rng));
        const auto A = gtoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = gtoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        std::vector<const double*> a, b;
        if (mbk == gtoint::BraKet::xs_xx) {
            const auto& ra = le.compute(make_libint2_shell(X), make_libint2_shell(A),
                                        make_libint2_shell(B));
            const auto& rb = me.compute(gtoint_test::make_gtoint_shell(X),
                                        gtoint_test::make_gtoint_shell(A),
                                        gtoint_test::make_gtoint_shell(B));
            a.assign(ra.begin(), ra.end());
            b.assign(rb.begin(), rb.end());
        } else {
            const auto& ra = le.compute(make_libint2_shell(A), make_libint2_shell(B),
                                        make_libint2_shell(X));
            const auto& rb = me.compute(gtoint_test::make_gtoint_shell(A),
                                        gtoint_test::make_gtoint_shell(B),
                                        gtoint_test::make_gtoint_shell(X));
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
    gtoint::Engine me(gtoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                      gtoint::default_params(gtoint::Operator::coulomb),
                      gtoint::BraKet::xs_xs);
    std::bernoulli_distribution coin(0.5);
    for (int l1 = 0; l1 <= lmax; ++l1)
    for (int l2 = 0; l2 <= lmax; ++l2) {
        const auto A = gtoint_test::random_shell(rng, l1, l1 >= 2 && coin(rng));
        const auto B = gtoint_test::random_shell(rng, l2, l2 >= 2 && coin(rng));
        const auto& ra = le.compute(make_libint2_shell(A), make_libint2_shell(B));
        const auto& rb = me.compute(gtoint_test::make_gtoint_shell(A),
                                    gtoint_test::make_gtoint_shell(B));
        compare_sets(std::vector<const double*>(ra.begin(), ra.end()),
                     std::vector<const double*>(rb.begin(), rb.end()),
                     nfunc(A) * nfunc(B), 1e-10, 1e-9, st,
                     "2c l=" + std::to_string(l1) + std::to_string(l2) + " d" +
                         std::to_string(deriv));
    }
}

void run_range_separated(std::mt19937& rng, int lmax, int deriv,
                         libint2::Operator lop, gtoint::Operator mop, double omega,
                         Stats& st)
{
    libint2::Engine le(lop, 3, lmax, deriv, 1e-30, omega);
    gtoint::Engine me(mop, 3, lmax, deriv, 1e-30, omega);
    std::bernoulli_distribution coin(0.5);
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb)
    for (int lc = 0; lc <= lmax; ++lc)
    for (int ld = 0; ld <= lmax; ++ld) {
        std::array<ShellSpec, 4> q{
            gtoint_test::random_shell(rng, la, la >= 2 && coin(rng)),
            gtoint_test::random_shell(rng, lb, lb >= 2 && coin(rng)),
            gtoint_test::random_shell(rng, lc, lc >= 2 && coin(rng)),
            gtoint_test::random_shell(rng, ld, ld >= 2 && coin(rng))};
        const auto& a = le.compute(make_libint2_shell(q[0]), make_libint2_shell(q[1]),
                                   make_libint2_shell(q[2]), make_libint2_shell(q[3]));
        const auto& b = me.compute(gtoint_test::make_gtoint_shell(q[0]),
                                   gtoint_test::make_gtoint_shell(q[1]),
                                   gtoint_test::make_gtoint_shell(q[2]),
                                   gtoint_test::make_gtoint_shell(q[3]));
        const std::size_t n = nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
        compare_sets(std::vector<const double*>(a.begin(), a.end()),
                     std::vector<const double*>(b.begin(), b.end()), n, 1e-10, 1e-9,
                     st, quartet_tag(q, deriv) + " omega " + std::to_string(omega));
    }
}

// One-body operators: every (la|lb) up to lmax in four geometries -- generic,
// both shells on one centre (and a charge on it), nearly coincident centres,
// and (nuclear) one distant charge.
void run_one_body(std::mt19937& rng, libint2::Operator lop, gtoint::Operator mop, int lmax,
                  int deriv, Stats& st)
{
    libint2::Engine le(lop, 3, lmax, deriv);
    gtoint::Engine me(mop, 3, lmax, deriv);
    const bool nuclear = mop == gtoint::Operator::nuclear;
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-3.0, 3.0), ucharge(-2.0, 9.0);
    const char* am = "spdfghik";
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            const auto A = gtoint_test::random_shell(rng, la, la >= 1 && coin(rng));
            auto B = gtoint_test::random_shell(rng, lb, lb >= 1 && coin(rng));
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
            const auto& b = me.compute(gtoint_test::make_gtoint_shell(A),
                                       gtoint_test::make_gtoint_shell(B));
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
    std::vector<gtoint::Atom> ma;
    for (const auto& a : kWater) {
        la.push_back(libint2::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
        ma.push_back(gtoint::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
    }
    const auto lq = libint2::make_point_charges(la);
    const auto mq = gtoint::make_point_charges(ma);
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
    gtoint::BasisSet mb(name, ma);
    const libint2::Operator lops[3] = {libint2::Operator::overlap, libint2::Operator::kinetic,
                                       libint2::Operator::nuclear};
    const gtoint::Operator mops[3] = {gtoint::Operator::overlap, gtoint::Operator::kinetic,
                                      gtoint::Operator::nuclear};
    for (int o = 0; o < 3; ++o) {
        libint2::Engine le(lops[o], lb.max_nprim(), static_cast<int>(lb.max_l()), 0);
        gtoint::Engine me(mops[o], mb.max_nprim(), static_cast<int>(mb.max_l()), 0);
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
                   const std::vector<gtoint::Atom>& ma, Stats& st)
{
    libint2::BasisSet lb(name, la);
    if (lb.empty()) return false;
    gtoint::BasisSet mb(name, ma);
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

// Every basis set file of the library gtoint reads (by default libint2's
// own), and the aug-cc-pVXZ sets libint2 assembles from two files, for one
// atom of every element.  Returns the number of basis sets compared.
int compare_basis_library(Stats& st)
{
    namespace fs = std::filesystem;
    std::vector<libint2::Atom> la;
    std::vector<gtoint::Atom> ma;
    for (int Z = 1; Z <= 118; ++Z) {
        la.push_back(libint2::Atom{Z, 1.5 * Z, 0.0, 0.0});
        ma.push_back(gtoint::Atom{Z, 1.5 * Z, 0.0, 0.0});
    }
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator(gtoint::BasisSet::data_path())) {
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
    gtoint::initialize();
    std::mt19937 rng(20261201);

    const int lmax0 = std::min(LIBINT2_MAX_AM_eri, 5);
    const int lmax1 = std::min(LIBINT2_MAX_AM_eri1, 4);

    Stats basis, e0, e0hi, e1, c3x0, c3x1, c2x0, c2x1, erf0, erfc0, erf1;
    {
        std::vector<libint2::Atom> la;
        std::vector<gtoint::Atom> ma;
        for (const auto& a : kWater) {
            la.push_back(libint2::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
            ma.push_back(gtoint::Atom{static_cast<int>(a[0]), a[1], a[2], a[3]});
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

    run_3center(rng, 4, 5, 0, libint2::BraKet::xs_xx, gtoint::BraKet::xs_xx, c3x0);
    c3x0.report("3-centre xs_xx deriv0");
    run_3center(rng, 4, 4, 1, libint2::BraKet::xs_xx, gtoint::BraKet::xs_xx, c3x1);
    c3x1.report("3-centre xs_xx deriv1");
    // (libint2 does not implement BraKet::xx_xs; gtoint's xx_xs is checked
    // against xs_xx in test_api.)
    run_2center(rng, 6, 0, c2x0);
    c2x0.report("2-centre xs_xs deriv0 (l<=6)");
    run_2center(rng, 5, 1, c2x1);
    c2x1.report("2-centre xs_xs deriv1 (l<=5)");

    run_range_separated(rng, 3, 0, libint2::Operator::erf_coulomb,
                        gtoint::Operator::erf_coulomb, 0.4, erf0);
    erf0.report("erf_coulomb deriv0 (l<=3)");
    run_range_separated(rng, 3, 0, libint2::Operator::erfc_coulomb,
                        gtoint::Operator::erfc_coulomb, 0.4, erfc0);
    erfc0.report("erfc_coulomb deriv0 (l<=3)");
    run_range_separated(rng, 2, 1, libint2::Operator::erf_coulomb,
                        gtoint::Operator::erf_coulomb, 0.7, erf1);
    erf1.report("erf_coulomb deriv1 (l<=2)");

    // one-body operators
    Stats s1e, t1e, v1e, d1e, m1e;
    run_one_body(rng, libint2::Operator::overlap, gtoint::Operator::overlap,
                 std::min(LIBINT2_MAX_AM_overlap, gtoint::max_am(0)), 0, s1e);
    s1e.report("overlap deriv0");
    run_one_body(rng, libint2::Operator::kinetic, gtoint::Operator::kinetic,
                 std::min(LIBINT2_MAX_AM_kinetic, gtoint::max_am(0)), 0, t1e);
    t1e.report("kinetic deriv0");
    run_one_body(rng, libint2::Operator::nuclear, gtoint::Operator::nuclear,
                 std::min(LIBINT2_MAX_AM_elecpot, gtoint::max_am(0)), 0, v1e);
    v1e.report("nuclear deriv0");
    // derivatives, if this libint2 was generated with them (the layout of the
    // shell sets, point charges included, is libint2's)
    const int one_body_deriv_max = std::min(LIBINT2_DERIV_ONEBODY_ORDER, 2);
    for (int deriv = 1; deriv <= one_body_deriv_max; ++deriv) {
        try {
            run_one_body(rng, libint2::Operator::overlap, gtoint::Operator::overlap, 3, deriv, d1e);
            run_one_body(rng, libint2::Operator::kinetic, gtoint::Operator::kinetic, 3, deriv, d1e);
            run_one_body(rng, libint2::Operator::nuclear, gtoint::Operator::nuclear, 3, deriv, d1e);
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
    gtoint::finalize();

    long long failed = 0;
    for (const Stats* s : {&basis, &e0, &e0hi, &e1, &c3x0, &c3x1, &c2x0, &c2x1, &erf0,
                           &erfc0, &erf1, &s1e, &t1e, &v1e, &d1e, &m1e}) {
        failed += s->failed;
    }
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
