// SPDX-License-Identifier: Apache-2.0
//
// Self-consistency checks of libaoint that need no other library:
//   * first derivatives vs central finite differences of the integrals,
//   * second derivatives vs central finite differences of first derivatives,
//   * translational invariance of first and second derivatives (libaoint
//     itself obtains one centre's derivatives from invariance, so this
//     mainly checks the assembly of the shell sets; the values of every
//     centre are checked independently against finite differences here and
//     against the quad-precision reference / libint2 in the other tests),
//   * permutational symmetry (ab|cd) = (ba|cd) = (cd|ab), including the
//     relabelling of derivative shell sets, up to libaoint's limits, and
//     (ab|cd) = (ba|dc) for quartets where the Rys path once lost digits,
//   * 3-centre xs_xx vs xx_xs,
//   * the two-body operators other than 1/r12 (Gaussian geminals, Slater,
//     Yukawa, delta, r12): derivatives vs finite differences, and the
//     integrals of r12 and their derivatives against a quadrature over
//     Gaussian geminals,
//   * fitting shells beyond the common limit (up to k shells) in 3- and
//     2-centre integrals: derivatives vs finite differences of integrals
//     that the optimized kernels evaluate, and xs_xx vs xx_xs,
//   * the same for the one-body operators (overlap, kinetic, nuclear):
//     finite differences with respect to the shell centres and the positions
//     of the point charges, translational invariance, the symmetry
//     (a|O|b) = (b|O|a), and the nuclear operator as the sum of its charges.
// Tolerances follow libaoint's measured accuracy (~1e-12 up to g shells,
// ~1e-10 when h/i shells are involved) and the O(h^2) finite-difference
// truncation error.

#include "test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using libaoint_test::Stats;

namespace {

std::size_t nfunc(const libaoint::Shell& s) { return s.size(); }

std::size_t set_size(const std::array<libaoint::Shell, 4>& q)
{
    return nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
}

// copy of all shell sets of one compute call
std::vector<std::vector<double>> run(libaoint::Engine& e, const std::array<libaoint::Shell, 4>& q)
{
    return libaoint_test::copy_sets(e.compute(q[0], q[1], q[2], q[3]), set_size(q));
}

// upper-triangle index of (P, Q), P <= Q, over n coordinates
std::size_t tri(int P, int Q, int n)
{
    if (P > Q) std::swap(P, Q);
    return static_cast<std::size_t>(P * (2 * n - P + 1) / 2 + (Q - P));
}

double block_max(const std::vector<double>& v)
{
    double m = 0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

std::array<libaoint::Shell, 4> random_quartet(std::mt19937& rng, std::array<int, 4> l)
{
    std::bernoulli_distribution coin(0.5);
    std::array<libaoint::Shell, 4> q;
    for (std::size_t p = 0; p < 4; ++p) {
        q[p] = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, l[p], l[p] >= 2 && coin(rng), 2));
    }
    return q;
}

void finite_difference_tests(std::mt19937& rng, int lmax1, int lmax2, Stats& fd1, Stats& fd2)
{
    const double h = 1e-4;
    libaoint::Engine e0(libaoint::Operator::coulomb, 3, lmax1, 0);
    libaoint::Engine e1(libaoint::Operator::coulomb, 3, lmax1, 1);
    libaoint::Engine e2(libaoint::Operator::coulomb, 3, lmax2, 2);
    std::uniform_int_distribution<int> ul1(0, lmax1), ul2(0, lmax2);
    for (int trial = 0; trial < 40; ++trial) {
        // first derivatives
        {
            auto q = random_quartet(rng, {ul1(rng), ul1(rng), ul1(rng), ul1(rng)});
            const auto d1 = run(e1, q);
            for (int c = 0; c < 4; ++c) {
                for (int x = 0; x < 3; ++x) {
                    auto qp = q, qm = q;
                    qp[static_cast<std::size_t>(c)].O[static_cast<std::size_t>(x)] += h;
                    qm[static_cast<std::size_t>(c)].O[static_cast<std::size_t>(x)] -= h;
                    const auto vp = run(e0, qp)[0];
                    const auto vm = run(e0, qm)[0];
                    const auto& an = d1[static_cast<std::size_t>(3 * c + x)];
                    const double scale = std::max(block_max(an), 1e-3);
                    for (std::size_t i = 0; i < an.size(); ++i) {
                        const double fd = (vp[i] - vm[i]) / (2 * h);
                        if (!fd1.check(an[i], fd, 1e-6 * scale, 0.0,
                                       "deriv1 vs FD centre " + std::to_string(c))) break;
                    }
                }
            }
        }
        // second derivatives
        {
            auto q = random_quartet(rng, {ul2(rng), ul2(rng), ul2(rng), ul2(rng)});
            const auto d2 = run(e2, q);
            libaoint::Engine e1b(libaoint::Operator::coulomb, 3, lmax2, 1);
            for (int P = 0; P < 12; ++P) {
                auto qp = q, qm = q;
                qp[static_cast<std::size_t>(P / 3)].O[static_cast<std::size_t>(P % 3)] += h;
                qm[static_cast<std::size_t>(P / 3)].O[static_cast<std::size_t>(P % 3)] -= h;
                const auto gp = run(e1b, qp);
                const auto gm = run(e1b, qm);
                for (int Q = 0; Q < 12; ++Q) {
                    const auto& an = d2[tri(P, Q, 12)];
                    const double scale = std::max(block_max(an), 1e-3);
                    for (std::size_t i = 0; i < an.size(); ++i) {
                        const double fd = (gp[static_cast<std::size_t>(Q)][i] -
                                           gm[static_cast<std::size_t>(Q)][i]) / (2 * h);
                        if (!fd2.check(an[i], fd, 1e-6 * scale, 0.0,
                                       "deriv2 vs FD (" + std::to_string(P) + "," +
                                           std::to_string(Q) + ")")) break;
                    }
                }
            }
        }
    }
}

void invariance_tests(std::mt19937& rng, Stats& t1, Stats& t2)
{
    libaoint::Engine e1(libaoint::Operator::coulomb, 3, 5, 1);
    libaoint::Engine e2(libaoint::Operator::coulomb, 3, 4, 2);
    std::uniform_int_distribution<int> ul1(0, 5), ul2(0, 4);
    for (int trial = 0; trial < 60; ++trial) {
        auto q = random_quartet(rng, {ul1(rng), ul1(rng), ul1(rng), ul1(rng)});
        const auto d1 = run(e1, q);
        for (int x = 0; x < 3; ++x) {
            double scale = 0;
            for (int c = 0; c < 4; ++c) scale = std::max(scale, block_max(d1[static_cast<std::size_t>(3 * c + x)]));
            for (std::size_t i = 0; i < d1[0].size(); ++i) {
                double s = 0;
                for (int c = 0; c < 4; ++c) s += d1[static_cast<std::size_t>(3 * c + x)][i];
                if (!t1.check(s, 0.0, 1e-9 * std::max(scale, 1.0), 0.0, "sum_c d/dc")) break;
            }
        }
        auto q2 = random_quartet(rng, {ul2(rng), ul2(rng), ul2(rng), ul2(rng)});
        const auto d2 = run(e2, q2);
        for (int Q = 0; Q < 12; ++Q) {
            for (int x = 0; x < 3; ++x) {
                double scale = 0;
                for (int c = 0; c < 4; ++c) scale = std::max(scale, block_max(d2[tri(3 * c + x, Q, 12)]));
                for (std::size_t i = 0; i < d2[0].size(); ++i) {
                    double s = 0;
                    for (int c = 0; c < 4; ++c) s += d2[tri(3 * c + x, Q, 12)][i];
                    if (!t2.check(s, 0.0, 1e-9 * std::max(scale, 1.0), 0.0, "sum_c d2/dc dQ")) break;
                }
            }
        }
    }
}

// Compares the shell sets of quartet q with those of the permuted quartet;
// perm[k] = original position now at position k.  Tolerance: tol * max(1,
// max|shell set|).
void check_permutation(libaoint::Engine& e, const std::array<libaoint::Shell, 4>& q,
                       const std::array<int, 4>& perm, int deriv, double tol, Stats& st)
{
    const auto ref = run(e, q);
    std::array<std::size_t, 4> n{nfunc(q[0]), nfunc(q[1]), nfunc(q[2]), nfunc(q[3])};
    std::array<libaoint::Shell, 4> qp;
    for (std::size_t k = 0; k < 4; ++k) qp[k] = q[static_cast<std::size_t>(perm[k])];
    const auto got = run(e, qp);
    std::array<std::size_t, 4> np{};
    for (std::size_t k = 0; k < 4; ++k) np[k] = n[static_cast<std::size_t>(perm[k])];
    // position of original centre c in the permuted quartet
    std::array<int, 4> where{};
    for (int k = 0; k < 4; ++k) where[static_cast<std::size_t>(perm[static_cast<std::size_t>(k)])] = k;
    const std::size_t nsets = ref.size();
    for (std::size_t t = 0; t < nsets; ++t) {
        // map original shell set t to the permuted one
        std::size_t tp = 0;
        if (deriv == 1) {
            tp = static_cast<std::size_t>(3 * where[t / 3] + static_cast<int>(t % 3));
        } else if (deriv == 2) {
            int P = 0;
            std::size_t rem = t;
            while (rem >= static_cast<std::size_t>(12 - P)) {
                rem -= static_cast<std::size_t>(12 - P);
                ++P;
            }
            const int Q = P + static_cast<int>(rem);
            tp = tri(3 * where[static_cast<std::size_t>(P / 3)] + P % 3,
                     3 * where[static_cast<std::size_t>(Q / 3)] + Q % 3, 12);
        }
        const double scale = std::max(block_max(ref[t]), 1.0);
        bool ok = true;
        for (std::size_t a = 0; a < n[0] && ok; ++a)
        for (std::size_t b = 0; b < n[1] && ok; ++b)
        for (std::size_t c = 0; c < n[2] && ok; ++c)
        for (std::size_t d = 0; d < n[3] && ok; ++d) {
            const std::array<std::size_t, 4> idx{a, b, c, d};
            std::array<std::size_t, 4> ip{};
            for (std::size_t k = 0; k < 4; ++k) ip[k] = idx[static_cast<std::size_t>(perm[k])];
            const double v = ref[t][((a * n[1] + b) * n[2] + c) * n[3] + d];
            const double w = got[tp][((ip[0] * np[1] + ip[1]) * np[2] + ip[2]) * np[3] + ip[3]];
            ok = st.check(v, w, tol * scale, 0.0, "permutation d" + std::to_string(deriv));
        }
    }
}

void permutation_tests(std::mt19937& rng, int deriv, int lmax, Stats& st)
{
    libaoint::Engine e(libaoint::Operator::coulomb, 3, lmax, deriv);
    std::uniform_int_distribution<int> ul(0, lmax);
    const std::array<std::array<int, 4>, 3> perms{{{1, 0, 2, 3}, {0, 1, 3, 2}, {2, 3, 0, 1}}};
    for (int trial = 0; trial < 30; ++trial) {
        auto q = random_quartet(rng, {ul(rng), ul(rng), ul(rng), ul(rng)});
        for (const auto& perm : perms) check_permutation(e, q, perm, deriv, 1e-10, st);
    }
}

// Regression: quartets (from the comparison with libint2) where the Rys path
// moved the larger angular momentum of a pair with the horizontal recurrence
// and lost up to six digits.  (ab|cd) and (ba|dc) went in the two
// directions, so they differed by 1e-8..1e-6 (1.1e-8, 1.2e-6 and 1.2e-8 for
// the three quartets); both now take the same direction and agree to
// ~6e-12 (pairs of equal angular momentum after the derivative shifts can
// still go either way).
void rys_pair_order_tests(Stats& st)
{
    using libaoint_test::ShellSpec;
    struct Case {
        int deriv;
        std::array<ShellSpec, 4> q;
    };
    const std::vector<Case> cases{
        // (ip|hi), deriv 0: 1.1e-8
        {0,
         {{{6, false, {6.9048869419073649, 0.099225315042787268},
            {0.34154767845670891, 0.83167597349577127},
            {1.1472597355672896, -1.4714218712549232, -1.2301849947489316}},
           {1, true, {0.17792537596945002, 1.5280787787813053},
            {0.3301630116869253, 0.53951880263748475},
            {1.1580390297421941, -0.47336551614335914, 1.3826194934755494}},
           {5, true, {0.1579482912461799, 17.069125866018659},
            {0.60486745668464836, 0.80203456000237727},
            {0.64594393664133365, 0.85395859436268307, -1.0606743961841005}},
           {6, true, {0.33324902477772705, 0.23629362327397374, 0.29699028144761641},
            {0.24293063146397623, 0.93733091825017911, 0.96181737714782067},
            {-0.18746934567943124, 1.2559213557515436, 1.2412567937031618}}}}},
        // (hp|hf), deriv 1: 1.2e-6
        {1,
         {{{5, false, {16.178625129677663}, {0.3624334534637349},
            {0.4855770054724714, 1.3394367789218418, -0.40009727594786404}},
           {1, true, {0.13456135330501909, 4.0003711687297496, 0.54377250561362112},
            {0.64260302871756747, 0.68206671695181198, 0.70242299361472937},
            {-1.2711912454326755, 0.72742212034799414, -1.4562975471862802}},
           {5, false, {0.070394009035478031, 16.162569677791375},
            {0.55071184808672635, 0.78414885622302144},
            {1.4462407717165391, -0.4320194229044525, 1.0262096261283462}},
           {3, true, {0.13703625731239616, 0.58377322656572217, 1.0903700865430492},
            {0.42997086993098477, 0.45281235306097045, 0.52734217655064564},
            {-1.4934059649714992, -0.52892703012916908, 0.20022227282607508}}}}},
        // (fg|gd), deriv 2: 1.2e-8
        {2,
         {{{3, false, {13.930376817894521}, {0.36128562210781101},
            {1.1033905236532475, -0.86531051885804011, -0.45408472085927415}},
           {4, true, {2.2726298000704266, 0.16854015530843219},
            {0.68380532431427588, 0.67875248942311128},
            {0.81031611170327889, 0.28921617244431519, -0.48745448614900522}},
           {4, false, {14.667619389975192}, {0.42369404865507498},
            {1.0264534604963094, -0.41312460994898997, 1.3604359299665774}},
           {2, false, {19.252621593093806, 8.6998492266018577, 0.87573491705487261},
            {0.99846694738181951, 0.7947724199716576, 0.49907501063978249},
            {1.434983168802094, 0.96508115942789285, 1.3917565388228401}}}}},
        // (g*g|d*d*) with C = D and tight/diffuse g pair, deriv 2:
        // dropping a d shell left both g shells at l_ext = 6 and lost ~1.4e-9.
        {2,
         {{{4, true, {15.219023985886205}, {0.54505032163159961},
            {-1.4148542752919802, 0.51587751978388763, 1.3344753490402073}},
           {4, false, {0.45144596310465424}, {0.60263465683180861},
            {1.0874642113798965, 0.67464601504139576, 0.20660434365957658}},
           {2, true, {0.38134656285709362, 7.8891701879007092},
            {0.83767969416068122, 0.50487663457015242},
            {-0.069267914164543587, -0.75316788981955485, -0.61802922433978602}},
           {2, true, {0.35135969608795065, 0.87373314098461963, 0.19205071740499891},
            {0.80050610349883877, 0.83967028939628841, 0.58389658101926556},
            {-0.069267914164543587, -0.75316788981955485, -0.61802922433978602}}}}},
        // (g*g|g*g*) on four distinct centres with tight/diffuse pairs, deriv 2:
        // exercises equal-l_ext=6 pair tie-breaking toward the tighter VRR origin.
        {2,
         {{{4, true, {15.219023985886205}, {0.54505032163159961},
            {-1.4148542752919802, 0.51587751978388763, 1.3344753490402073}},
           {4, false, {0.45144596310465424}, {0.60263465683180861},
            {1.0874642113798965, 0.67464601504139576, 0.20660434365957658}},
           {4, true, {12.5}, {0.7},
            {-0.25, -0.85, -0.62}},
           {4, true, {0.52}, {0.8},
            {1.15, -0.35, 0.78}}}}},
    };
    for (const auto& c : cases) {
        int lmax = 0;
        std::array<libaoint::Shell, 4> q;
        for (std::size_t p = 0; p < 4; ++p) {
            q[p] = libaoint_test::make_libaoint_shell(c.q[p]);
            lmax = std::max(lmax, c.q[p].l);
        }
        libaoint::Engine e(libaoint::Operator::coulomb, 3, lmax, c.deriv);
        check_permutation(e, q, {1, 0, 3, 2}, c.deriv, 1e-10, st);
    }
}

// With `fitting_limit` the fitting shell has the largest angular momentum a
// fitting shell may have (max_am_fitting), beyond that of the other shells.
void three_centre_tests(std::mt19937& rng, Stats& st, bool fitting_limit = false)
{
    for (int deriv = 0; deriv <= 2; ++deriv) {
        const int lmax = fitting_limit ? libaoint::max_am_fitting(deriv) : 4;
        libaoint::Engine ex(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xs_xx);
        libaoint::Engine ey(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                          libaoint::default_params(libaoint::Operator::coulomb),
                          libaoint::BraKet::xx_xs);
        std::uniform_int_distribution<int> ul(0, fitting_limit ? 2 : 4);
        for (int trial = 0; trial < (fitting_limit ? 4 : 20); ++trial) {
            auto q = random_quartet(rng, {fitting_limit ? lmax : ul(rng), ul(rng), ul(rng), 0});
            const auto& X = q[0];
            const auto& A = q[1];
            const auto& B = q[2];
            const std::size_t n = X.size() * A.size() * B.size();
            // (X|AB): centres X, A, B;  (AB|X): centres A, B, X
            const auto vx = libaoint_test::copy_sets(ex.compute(X, A, B), n);
            const auto ry = libaoint_test::copy_sets(ey.compute(A, B, X), n);
            // coordinate maps: xs_xx centre order (X, A, B); xx_xs (A, B, X)
            const std::array<int, 3> pos_in_y{2, 0, 1};
            for (std::size_t t = 0; t < vx.size(); ++t) {
                std::size_t ty = 0;
                if (deriv == 1) {
                    ty = static_cast<std::size_t>(3 * pos_in_y[t / 3] + static_cast<int>(t % 3));
                } else if (deriv == 2) {
                    int P = 0;
                    std::size_t rem = t;
                    while (rem >= static_cast<std::size_t>(9 - P)) {
                        rem -= static_cast<std::size_t>(9 - P);
                        ++P;
                    }
                    const int Q = P + static_cast<int>(rem);
                    ty = tri(3 * pos_in_y[static_cast<std::size_t>(P / 3)] + P % 3,
                             3 * pos_in_y[static_cast<std::size_t>(Q / 3)] + Q % 3, 9);
                }
                const double scale = std::max(block_max(vx[t]), 1.0);
                bool ok = true;
                for (std::size_t x = 0; x < X.size() && ok; ++x)
                for (std::size_t a = 0; a < A.size() && ok; ++a)
                for (std::size_t b = 0; b < B.size() && ok; ++b) {
                    ok = st.check(vx[t][(x * A.size() + a) * B.size() + b],
                                  ry[ty][(a * B.size() + b) * X.size() + x], 1e-11 * scale, 0.0,
                                  "xs_xx vs xx_xs d" + std::to_string(deriv));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Derivatives of any two-body engine against five-point central differences:
// the first derivatives against differences of the integrals, the second
// against differences of the first.  `centres` are the positions (0..3) of
// the shells that are not unit shells, in the order of the derivative sets.
// ---------------------------------------------------------------------------

using EngineFactory = std::function<libaoint::Engine(int deriv)>;

std::vector<std::vector<double>> central_difference(libaoint::Engine& e,
                                                    const std::array<libaoint::Shell, 4>& q,
                                                    int position, int axis, double h)
{
    std::vector<std::vector<double>> sum;
    const double weight[4] = {1.0, -8.0, 8.0, -1.0};
    const int step[4] = {-2, -1, 1, 2};
    for (int k = 0; k < 4; ++k) {
        auto displaced = q;
        displaced[static_cast<std::size_t>(position)].O[static_cast<std::size_t>(axis)] +=
            step[k] * h;
        const auto v = run(e, displaced);
        if (sum.empty()) sum.assign(v.size(), std::vector<double>(v[0].size(), 0.0));
        for (std::size_t t = 0; t < v.size(); ++t) {
            for (std::size_t i = 0; i < v[t].size(); ++i) sum[t][i] += weight[k] * v[t][i];
        }
    }
    for (auto& set : sum) {
        for (double& x : set) x /= 12.0 * h;
    }
    return sum;
}

void check_against_differences(const EngineFactory& make, const std::array<libaoint::Shell, 4>& q,
                               const std::vector<int>& centres, int deriv, double tol,
                               Stats& st, const std::string& what)
{
    const double h = 2e-3;
    const int ncoord = 3 * static_cast<int>(centres.size());
    libaoint::Engine lower = make(deriv - 1);
    libaoint::Engine upper = make(deriv);
    const auto analytic = run(upper, q);
    for (int P = 0; P < ncoord; ++P) {
        const auto fd = central_difference(lower, q, centres[static_cast<std::size_t>(P / 3)],
                                           P % 3, h);
        // deriv 1: set P against the one set of integrals; deriv 2: set (P, Q)
        // against set Q of the first derivatives
        for (int Q = 0; Q < (deriv == 1 ? 1 : ncoord); ++Q) {
            const auto& an = deriv == 1 ? analytic[static_cast<std::size_t>(P)]
                                        : analytic[tri(P, Q, ncoord)];
            const auto& num = fd[static_cast<std::size_t>(Q)];
            const double scale = std::max(block_max(an), 1e-3);
            for (std::size_t i = 0; i < an.size(); ++i) {
                if (!st.check(an[i], num[i], tol * scale, 0.0,
                              what + " deriv" + std::to_string(deriv) + " vs FD (" +
                                  std::to_string(P) + "," + std::to_string(Q) + ")")) {
                    break;
                }
            }
        }
    }
}

// The operators of the general path: first (l <= 2) and second (l <= 1)
// derivatives of 4-centre integrals, and one 3- and one 2-centre case each.
void general_operator_tests(std::mt19937& rng, Stats& fd1, Stats& fd2)
{
    using Geminal = libaoint::ContractedGaussianGeminal;
    struct Case {
        const char* name;
        libaoint::Operator oper;
        libaoint::any params;
    };
    const Geminal geminal{{0.3, 0.7}, {1.4, -0.2}};
    const std::vector<Case> cases{
        {"cgtg", libaoint::Operator::cgtg, geminal},
        {"cgtg_x_coulomb", libaoint::Operator::cgtg_x_coulomb, geminal},
        {"delcgtg2", libaoint::Operator::delcgtg2, geminal},
        {"delta", libaoint::Operator::delta, libaoint::default_params(libaoint::Operator::delta)},
        {"r12", libaoint::Operator::r12, libaoint::default_params(libaoint::Operator::r12)},
        {"stg", libaoint::Operator::stg, 0.9},
        {"stg_x_coulomb", libaoint::Operator::stg_x_coulomb, 0.9},
    };
    std::uniform_int_distribution<int> ul1(0, 2), ul2(0, 1);
    for (const Case& c : cases) {
        const auto factory = [&c](libaoint::BraKet braket) {
            return [&c, braket](int deriv) {
                return libaoint::Engine(c.oper, 2, 3, deriv, 1e-30, c.params, braket);
            };
        };
        for (int trial = 0; trial < 3; ++trial) {
            auto q1 = random_quartet(rng, {ul1(rng), ul1(rng), ul1(rng), ul1(rng)});
            check_against_differences(factory(libaoint::BraKet::xx_xx), q1, {0, 1, 2, 3}, 1, 1e-8,
                                      fd1, c.name);
            auto q2 = random_quartet(rng, {ul2(rng), ul2(rng), ul2(rng), ul2(rng)});
            check_against_differences(factory(libaoint::BraKet::xx_xx), q2, {0, 1, 2, 3}, 2, 1e-8,
                                      fd2, c.name);
        }
        auto q3 = random_quartet(rng, {3, 0, ul1(rng), ul1(rng)});
        q3[1] = libaoint::Shell::unit();
        check_against_differences(factory(libaoint::BraKet::xs_xx), q3, {0, 2, 3}, 1, 1e-8, fd1,
                                  std::string(c.name) + " xs_xx");
        check_against_differences(factory(libaoint::BraKet::xs_xx), q3, {0, 2, 3}, 2, 1e-8, fd2,
                                  std::string(c.name) + " xs_xx");
        auto q4 = random_quartet(rng, {2, 0, 3, 0});
        q4[1] = q4[3] = libaoint::Shell::unit();
        check_against_differences(factory(libaoint::BraKet::xs_xs), q4, {0, 2}, 2, 1e-8, fd2,
                                  std::string(c.name) + " xs_xs");
    }
}

// r12 = (1 / sqrt(pi)) int_0^inf (1 - exp(-x^2 r12^2)) / x^2 dx: the integrals
// of r12 over contracted shells, and their derivatives, as a quadrature over
// the integrals of the Gaussian geminals exp(-x^2 r12^2).  With x = y / (1 - y)
// the integrand is (1 - exp(-x^2 r12^2)) / y^2 on (0, 1), smooth at both ends.
void r12_quadrature_tests(std::mt19937& rng, Stats& st)
{
    using Geminal = libaoint::ContractedGaussianGeminal;
    // Gauss-Legendre rule on (0, 1)
    const int n = 64;
    std::vector<double> y(n), w(n);
    const double pi = std::acos(-1.0);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(pi * (i + 0.75) / (n + 0.5));
        double dp = 0.0;
        for (int it = 0; it < 50; ++it) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= n; ++k) {
                const double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (z * p1 - p0) / (z * z - 1.0);
            z -= p1 / dp;
        }
        y[static_cast<std::size_t>(i)] = 0.5 * (1.0 + z);
        w[static_cast<std::size_t>(i)] = 1.0 / ((1.0 - z * z) * dp * dp);
    }
    for (int deriv = 0; deriv <= 2; ++deriv) {
        const int lmax = deriv == 2 ? 1 : 2;
        libaoint::Engine r12(libaoint::Operator::r12, 2, lmax, deriv, 1e-30);
        libaoint::Engine geminal(libaoint::Operator::cgtg, 2, lmax, deriv, 1e-30, Geminal{{0.0, 1.0}});
        std::uniform_int_distribution<int> ul(0, lmax);
        for (int trial = 0; trial < (deriv == 2 ? 3 : 8); ++trial) {
            const auto q = random_quartet(rng, {ul(rng), ul(rng), ul(rng), ul(rng)});
            const auto exact = run(r12, q);
            geminal.set_params(Geminal{{0.0, 1.0}});
            const auto one = run(geminal, q);  // the integrals of the kernel 1
            auto sum = one;
            for (auto& set : sum) std::fill(set.begin(), set.end(), 0.0);
            for (int i = 0; i < n; ++i) {
                const double yi = y[static_cast<std::size_t>(i)];
                const double x = yi / (1.0 - yi);
                geminal.set_params(Geminal{{x * x, 1.0}});
                const auto g = run(geminal, q);
                const double weight = w[static_cast<std::size_t>(i)] / (yi * yi * std::sqrt(pi));
                for (std::size_t t = 0; t < g.size(); ++t) {
                    for (std::size_t k = 0; k < g[t].size(); ++k) {
                        sum[t][k] += weight * (one[t][k] - g[t][k]);
                    }
                }
            }
            for (std::size_t t = 0; t < exact.size(); ++t) {
                const double scale = std::max(block_max(exact[t]), 1e-3);
                for (std::size_t k = 0; k < exact[t].size(); ++k) {
                    if (!st.check(exact[t][k], sum[t][k], 1e-9 * scale, 0.0,
                                  "r12 vs geminal quadrature d" + std::to_string(deriv))) {
                        break;
                    }
                }
            }
        }
    }
}

// Fitting shells at their limit.  The derivative integrals need the shell
// raised by one or two, here to l = 7, which only the general path
// evaluates; the integrals they are differenced from (l = 6 and 5) come from
// the optimized kernels.
void fitting_shell_tests(std::mt19937& rng, Stats& st)
{
    for (int deriv = 1; deriv <= 2; ++deriv) {
        const int lfit = libaoint::max_am_fitting(deriv);
        const auto factory = [lfit](libaoint::BraKet braket) {
            return [lfit, braket](int d) {
                return libaoint::Engine(libaoint::Operator::coulomb, 2, lfit, d, 1e-30,
                                      libaoint::default_params(libaoint::Operator::coulomb), braket);
            };
        };
        auto q2 = random_quartet(rng, {lfit, 0, lfit, 0});
        q2[1] = q2[3] = libaoint::Shell::unit();
        check_against_differences(factory(libaoint::BraKet::xs_xs), q2, {0, 2}, deriv, 1e-7, st,
                                  "xs_xs fitting l=" + std::to_string(lfit));
        auto q3 = random_quartet(rng, {lfit, 0, 1, 2});
        q3[1] = libaoint::Shell::unit();
        check_against_differences(factory(libaoint::BraKet::xs_xx), q3, {0, 2, 3}, deriv, 1e-7, st,
                                  "xs_xx fitting l=" + std::to_string(lfit));
    }
}

// ---------------------------------------------------------------------------
// One-body operators
// ---------------------------------------------------------------------------

// A shell pair with the point charges of the point-charge operators and the
// origin of the multipole operators.  The derivative centres are (bra, ket,
// charge 0, charge 1, ...).
struct Pair {
    std::array<libaoint::Shell, 2> shells;
    libaoint::Engine::point_charges_type charges;
    std::array<double, 3> origin{{0.3, -0.4, 0.5}};
};

bool has_charges(libaoint::Operator op)
{
    return op == libaoint::Operator::nuclear || op == libaoint::Operator::erf_nuclear ||
           op == libaoint::Operator::erfc_nuclear || op == libaoint::Operator::erfx_nuclear;
}

bool is_multipole(libaoint::Operator op)
{
    return op == libaoint::Operator::emultipole1 || op == libaoint::Operator::emultipole2 ||
           op == libaoint::Operator::emultipole3 || op == libaoint::Operator::sphemultipole;
}

const char* operator_name(libaoint::Operator op)
{
    switch (op) {
    case libaoint::Operator::overlap: return "overlap";
    case libaoint::Operator::kinetic: return "kinetic";
    case libaoint::Operator::erf_nuclear: return "erf_nuclear";
    case libaoint::Operator::erfc_nuclear: return "erfc_nuclear";
    case libaoint::Operator::erfx_nuclear: return "erfx_nuclear";
    case libaoint::Operator::emultipole1: return "emultipole1";
    case libaoint::Operator::emultipole2: return "emultipole2";
    case libaoint::Operator::emultipole3: return "emultipole3";
    case libaoint::Operator::sphemultipole: return "sphemultipole";
    default: return "nuclear";
    }
}

Pair random_pair(std::mt19937& rng, int la, int lb, int ncharges)
{
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-2.0, 2.0), ucharge(-2.0, 8.0);
    Pair p;
    p.shells[0] = libaoint_test::make_libaoint_shell(
        libaoint_test::random_shell(rng, la, la >= 2 && coin(rng), 2));
    p.shells[1] = libaoint_test::make_libaoint_shell(
        libaoint_test::random_shell(rng, lb, lb >= 2 && coin(rng), 2));
    for (int c = 0; c < ncharges; ++c) {
        p.charges.push_back({ucharge(rng), {upos(rng), upos(rng), upos(rng)}});
    }
    return p;
}

int ncoord(const Pair& p) { return 3 * (2 + static_cast<int>(p.charges.size())); }

// coordinate P = 3 * centre + axis
double& coordinate(Pair& p, int P)
{
    const auto c = static_cast<std::size_t>(P / 3);
    const auto x = static_cast<std::size_t>(P % 3);
    return c < 2 ? p.shells[c].O[x] : p.charges[c - 2].second[x];
}

// copy of all shell sets of one compute call: set d * nopers + k is component
// k of the operator, derivative d
std::vector<std::vector<double>> run(libaoint::Engine& e, const Pair& p)
{
    switch (e.oper()) {
    case libaoint::Operator::nuclear:
        e.set_params(p.charges);
        break;
    case libaoint::Operator::erf_nuclear:
    case libaoint::Operator::erfc_nuclear:
        e.set_params(std::make_tuple(0.8, p.charges));
        break;
    case libaoint::Operator::erfx_nuclear:
        e.set_params(std::make_tuple(std::array<double, 3>{{0.8, 0.25, 1.5}}, p.charges));
        break;
    default:
        if (is_multipole(e.oper())) e.set_params(p.origin);
        break;
    }
    const auto& r = e.compute(p.shells[0], p.shells[1]);
    const std::size_t n = nfunc(p.shells[0]) * nfunc(p.shells[1]);
    std::vector<std::vector<double>> out;
    for (const double* q : r) out.emplace_back(q, q + n);
    return out;
}

void one_body_finite_difference_tests(std::mt19937& rng, libaoint::Operator op, int lmax1,
                                      int lmax2, Stats& fd1, Stats& fd2)
{
    // Five-point central differences: the error is O(h^4), so that sets which
    // are small by cancellation (high multipole moments) are still resolved.
    const double h = 2e-3;
    auto displaced = [h](const Pair& p, int P, int steps) {
        Pair moved = p;
        coordinate(moved, P) += steps * h;
        return moved;
    };
    const bool nuclear = has_charges(op);
    const std::string name = operator_name(op);
    libaoint::Engine e0(op, 3, lmax1, 0);
    libaoint::Engine e1(op, 3, lmax1, 1);
    libaoint::Engine e1b(op, 3, lmax2, 1);
    libaoint::Engine e2(op, 3, lmax2, 2);
    const std::size_t nopers = e0.nopers();
    std::uniform_int_distribution<int> ul1(0, lmax1), ul2(0, lmax2);
    for (int trial = 0; trial < 40; ++trial) {
        const int ncharges = nuclear ? 1 + trial % 3 : 0;
        // first derivatives
        {
            const Pair p = random_pair(rng, ul1(rng), ul1(rng), ncharges);
            const auto d1 = run(e1, p);
            for (int P = 0; P < ncoord(p); ++P) {
                const auto vp = run(e0, displaced(p, P, 1));
                const auto vm = run(e0, displaced(p, P, -1));
                const auto vpp = run(e0, displaced(p, P, 2));
                const auto vmm = run(e0, displaced(p, P, -2));
                for (std::size_t k = 0; k < nopers; ++k) {
                    const auto& an = d1[static_cast<std::size_t>(P) * nopers + k];
                    const double scale = std::max(block_max(an), 1e-3);
                    for (std::size_t i = 0; i < an.size(); ++i) {
                        const double fd = (8 * (vp[k][i] - vm[k][i]) - (vpp[k][i] - vmm[k][i])) /
                                          (12 * h);
                        if (!fd1.check(an[i], fd, 1e-6 * scale, 0.0,
                                       name + " deriv1 vs FD coordinate " + std::to_string(P) +
                                           " component " + std::to_string(k))) break;
                    }
                }
            }
        }
        // second derivatives
        {
            const Pair p = random_pair(rng, ul2(rng), ul2(rng), ncharges);
            const auto d2 = run(e2, p);
            const int n = ncoord(p);
            for (int P = 0; P < n; ++P) {
                const auto gp = run(e1b, displaced(p, P, 1));
                const auto gm = run(e1b, displaced(p, P, -1));
                const auto gpp = run(e1b, displaced(p, P, 2));
                const auto gmm = run(e1b, displaced(p, P, -2));
                for (int Q = 0; Q < n; ++Q) {
                    for (std::size_t k = 0; k < nopers; ++k) {
                        const std::size_t set = static_cast<std::size_t>(Q) * nopers + k;
                        const auto& an = d2[tri(P, Q, n) * nopers + k];
                        const double scale = std::max(block_max(an), 1e-3);
                        for (std::size_t i = 0; i < an.size(); ++i) {
                            const double fd = (8 * (gp[set][i] - gm[set][i]) -
                                               (gpp[set][i] - gmm[set][i])) / (12 * h);
                            if (!fd2.check(an[i], fd, 1e-6 * scale, 0.0,
                                           name + " deriv2 vs FD (" + std::to_string(P) + "," +
                                               std::to_string(Q) + ") component " +
                                               std::to_string(k))) break;
                        }
                    }
                }
            }
        }
    }
}

// Translational invariance (the sum over all centres, point charges
// included, of a derivative vanishes) and the symmetry (a|O|b) = (b|O|a).
void one_body_symmetry_tests(std::mt19937& rng, libaoint::Operator op, int deriv, int lmax,
                             Stats& invariance, Stats& symmetry)
{
    const bool nuclear = has_charges(op);
    const std::string name = operator_name(op);
    libaoint::Engine e(op, 3, lmax, deriv);
    const std::size_t nopers = e.nopers();
    std::uniform_int_distribution<int> ul(0, lmax);
    for (int trial = 0; trial < 60; ++trial) {
        const Pair p = random_pair(rng, ul(rng), ul(rng), nuclear ? 1 + trial % 6 : 0);
        const auto d = run(e, p);
        const int n = ncoord(p);
        const int ncentre = n / 3;
        const std::size_t na = nfunc(p.shells[0]);
        const std::size_t nb = nfunc(p.shells[1]);

        // (the multipole moments refer to an origin fixed in space: their
        // derivatives do not sum to zero)
        if (deriv >= 1 && !is_multipole(op)) {
            // deriv 1: sum_c d/dc_x; deriv 2: sum_c d2/dc_x dQ for every Q
            const int nother = deriv == 1 ? 1 : n;
            for (int Q = 0; Q < nother; ++Q) {
                for (int x = 0; x < 3; ++x) {
                    auto set = [&](int c) -> const std::vector<double>& {
                        return deriv == 1 ? d[static_cast<std::size_t>(3 * c + x)]
                                          : d[tri(3 * c + x, Q, n)];
                    };
                    double scale = 0;
                    for (int c = 0; c < ncentre; ++c) scale = std::max(scale, block_max(set(c)));
                    for (std::size_t i = 0; i < na * nb; ++i) {
                        double sum = 0;
                        for (int c = 0; c < ncentre; ++c) sum += set(c)[i];
                        if (!invariance.check(sum, 0.0, 1e-11 * std::max(scale, 1.0), 0.0,
                                              name + " sum over centres d" +
                                                  std::to_string(deriv))) break;
                    }
                }
            }
        }

        // swap bra and ket: centres 0 and 1 exchange, the charges stay
        Pair swapped = p;
        std::swap(swapped.shells[0], swapped.shells[1]);
        const auto got = run(e, swapped);
        auto swap_coord = [](int P) { return P < 3 ? P + 3 : (P < 6 ? P - 3 : P); };
        std::size_t t = 0;
        const int nP = deriv == 2 ? n : 1;
        for (int P = 0; P < nP; ++P) {
            const int nQ = deriv == 0 ? 1 : n;
            for (int Q = deriv == 2 ? P : 0; Q < nQ; ++Q, ++t) {
                std::size_t tp = 0;
                if (deriv == 1) tp = static_cast<std::size_t>(swap_coord(Q));
                if (deriv == 2) tp = tri(swap_coord(P), swap_coord(Q), n);
                for (std::size_t k = 0; k < nopers; ++k) {
                    const auto& mine = d[t * nopers + k];
                    const auto& theirs = got[tp * nopers + k];
                    const double scale = std::max(block_max(mine), 1.0);
                    bool ok = true;
                    for (std::size_t a = 0; a < na && ok; ++a) {
                        for (std::size_t b = 0; b < nb && ok; ++b) {
                            ok = symmetry.check(mine[a * nb + b], theirs[b * na + a],
                                                1e-11 * scale, 0.0,
                                                name + " bra/ket swap d" + std::to_string(deriv));
                        }
                    }
                }
            }
        }
    }
}

// Operator::nuclear is linear in the charges: the shell sets of the bra and
// ket centres are the sums of the one-charge results, and the sets of charge
// c are those of the engine holding only that charge.  (The integrals are
// summed over the charges before the contraction, the derivatives after it.)
void nuclear_additivity_tests(std::mt19937& rng, int deriv, int lmax, Stats& st)
{
    libaoint::Engine all(libaoint::Operator::nuclear, 3, lmax, deriv);
    libaoint::Engine one(libaoint::Operator::nuclear, 3, lmax, deriv);
    std::uniform_int_distribution<int> ul(0, lmax);
    for (int trial = 0; trial < 30; ++trial) {
        const int ncharges = 1 + trial % 9;
        const Pair p = random_pair(rng, ul(rng), ul(rng), ncharges);
        const auto total = run(all, p);
        const int n = ncoord(p);
        const std::size_t size = total[0].size();
        // number of shell sets that involve only the bra and ket centres
        const std::size_t nshell_sets = deriv == 0 ? 1 : (deriv == 1 ? 6 : 21);
        std::vector<std::vector<double>> sum(nshell_sets, std::vector<double>(size, 0.0));
        for (int c = 0; c < ncharges; ++c) {
            Pair single = p;
            single.charges = {p.charges[static_cast<std::size_t>(c)]};
            const auto part = run(one, single);
            // coordinate of the one-charge engine -> coordinate of the full one
            auto full = [c](int P) { return P < 6 ? P : P + 3 * c; };
            std::size_t t = 0;
            const int nP = deriv == 2 ? 9 : 1;
            for (int P = 0; P < nP; ++P) {
                const int nQ = deriv == 0 ? 1 : 9;
                for (int Q = deriv == 2 ? P : 0; Q < nQ; ++Q, ++t) {
                    const bool shells_only = deriv == 0 || (Q < 6 && (deriv == 1 || P < 6));
                    if (shells_only) {
                        const std::size_t ts =
                            deriv == 2 ? tri(P, Q, 6) : static_cast<std::size_t>(Q);
                        for (std::size_t i = 0; i < size; ++i) sum[ts][i] += part[t][i];
                        continue;
                    }
                    const std::size_t tf = deriv == 1 ? static_cast<std::size_t>(full(Q))
                                                      : tri(full(P), full(Q), n);
                    const double scale = std::max(block_max(part[t]), 1.0);
                    for (std::size_t i = 0; i < size; ++i) {
                        if (!st.check(total[tf][i], part[t][i], 1e-11 * scale, 0.0,
                                      "nuclear charge sets d" + std::to_string(deriv))) break;
                    }
                }
            }
        }
        // shell-centre sets: the first 6 coordinates of both layouts coincide
        std::size_t ts = 0;
        const int nP = deriv == 2 ? 6 : 1;
        for (int P = 0; P < nP; ++P) {
            const int nQ = deriv == 0 ? 1 : 6;
            for (int Q = deriv == 2 ? P : 0; Q < nQ; ++Q, ++ts) {
                const std::size_t tf = deriv == 2 ? tri(P, Q, n) : static_cast<std::size_t>(Q);
                const double scale = std::max(block_max(sum[ts]), 1.0);
                for (std::size_t i = 0; i < size; ++i) {
                    if (!st.check(total[tf][i], sum[ts][i], 1e-11 * scale, 0.0,
                                  "nuclear sum of charges d" + std::to_string(deriv))) break;
                }
            }
        }
        // second derivatives with respect to two different charges vanish
        if (deriv == 2) {
            for (int P = 6; P < n; ++P) {
                for (int Q = P; Q < n; ++Q) {
                    if (P / 3 == Q / 3) continue;
                    if (!st.check(block_max(total[tri(P, Q, n)]), 0.0, 0.0, 0.0,
                                  "nuclear d2 of two different charges")) break;
                }
            }
        }
    }
}

void concentric_extreme_exponent_deriv2_tests(Stats& st)
{
    using libaoint::Engine;
    using libaoint::Operator;
    using libaoint::Shell;

    // Concentric shells (A == B) with extreme exponent ratio (10^5 vs 0.1)
    // expose 6..11 digits of catastrophic cancellation in naive (PB - PA) or
    // 4*alpha^2*<x^2> - 2*alpha*<1> recurrences. The cancellation-free
    // reduced-exponent Hermite recurrence (`hermite_1d.hpp`) preserves full
    // IEEE-754 double precision (~1e-14 relative accuracy).
    const std::array<double, 3> center{{0.35, -0.55, 0.70}};
    const double alpha = 1.0e5;
    const double beta = 0.1;
    const Shell s_tight({alpha}, {{0, false, {1.0}}}, center);
    const Shell s_diff({beta}, {{0, false, {1.0}}}, center);
    const Shell p_tight({alpha}, {{1, false, {1.0}}}, center);
    const Shell d_diff({beta}, {{2, false, {1.0}}}, center);

    // 1. Exact analytical closed-form verification on concentric (s|s) overlap & kinetic d2:
    //    At A == B, S0 = <s_tight | s_diff> = (2*sqrt(alpha*beta)/(alpha+beta))^(3/2),
    //    mu = alpha * beta / (alpha + beta):
    //      d^2 S / dA_u dA_v = -2 * mu * S0 * delta_{uv}
    //      d^2 S / dA_u dB_v = +2 * mu * S0 * delta_{uv}
    //      d^2 T / dA_u dA_v = -10 * mu^2 * S0 * delta_{uv}
    //      d^2 T / dA_u dB_v = +10 * mu^2 * S0 * delta_{uv}
    {
        const long double a_ld = 1.0e5L;
        const long double b_ld = 0.1L;
        const long double mu_ld = (a_ld * b_ld) / (a_ld + b_ld);
        const long double ratio_ld = (2.0L * std::sqrt(a_ld * b_ld)) / (a_ld + b_ld);
        const long double s0_ld = ratio_ld * std::sqrt(ratio_ld);
        const double s_d2_diag = static_cast<double>(-2.0L * mu_ld * s0_ld);
        const double t_d2_diag = static_cast<double>(-10.0L * mu_ld * mu_ld * s0_ld);

        Engine eng_s2(Operator::overlap, 1, 0, 2);
        Engine eng_t2(Operator::kinetic, 1, 0, 2);
        const auto& s_res = eng_s2.compute(s_tight, s_diff);
        const auto& t_res = eng_t2.compute(s_tight, s_diff);

        for (int c1 = 0; c1 < 6; ++c1) {
            for (int c2 = c1; c2 < 6; ++c2) {
                const std::size_t idx = tri(c1, c2, 6);
                const bool same_ax = (c1 % 3) == (c2 % 3);
                const double sign = ((c1 / 3) == (c2 / 3)) ? 1.0 : -1.0;
                const double ref_s = same_ax ? sign * s_d2_diag : 0.0;
                const double ref_t = same_ax ? sign * t_d2_diag : 0.0;
                st.check(s_res[idx][0], ref_s, 1e-18, 1e-13,
                         "concentric extreme-alpha overlap (s|s) d2 exact");
                st.check(t_res[idx][0], ref_t, 1e-18, 1e-12,
                         "concentric extreme-alpha kinetic (s|s) d2 exact");
            }
        }
    }

    // 2. Translational invariance to ~1e-12 relative precision on concentric
    //    even-parity (s_tight | d_diff) and (p_tight | d_diff) across overlap,
    //    kinetic, and nuclear d2, plus concentric (s_tight | emultipole2 | s_diff)
    //    analytical d2 and 2-electron (s_tight s_diff | d_diff s_diff) Coulomb d2.
    {
        // Concentric (s_tight | (x - Ox)^2 | s_diff):
        //   M_{xx}(A, B) = ((P_x - Ox)^2 + 1/(2*gamma)) * S(A, B), P_x = (alpha*A_x + beta*B_x)/gamma.
        //   At A == B == center, let dX = center[0] - Ox, gamma = alpha + beta, mu = alpha*beta/gamma:
        //     d^2 M_{xx} / dA_x^2 = (2*(alpha/gamma)^2 - 2*mu*(dX^2 + 1/(2*gamma))) * S0.
        {
            const std::array<double, 3> orig{{-0.2, 0.4, 0.1}};
            const long double a_ld = 1.0e5L;
            const long double b_ld = 0.1L;
            const long double g_ld = a_ld + b_ld;
            const long double mu_ld = (a_ld * b_ld) / g_ld;
            const long double ratio_ld = (2.0L * std::sqrt(a_ld * b_ld)) / g_ld;
            const long double s0_ld = ratio_ld * std::sqrt(ratio_ld);
            const long double dx_ld = static_cast<long double>(center[0]) - static_cast<long double>(orig[0]);
            const long double ag_ld = a_ld / g_ld;
            const double mxx_dAx2_ref = static_cast<double>(
                (2.0L * ag_ld * ag_ld - 2.0L * mu_ld * (dx_ld * dx_ld + 0.5L / g_ld)) * s0_ld);

            Engine emp2(Operator::emultipole2, 1, 0, 2);
            emp2.set_params(orig);
            const auto& mres = emp2.compute(s_tight, s_diff);
            // emultipole2 components: [0]=1, [1..3]=x,y,z, [4]=xx, [5]=xy, [6]=xz, [7]=yy, [8]=yz, [9]=zz
            st.check(mres[tri(0, 0, 6)][4], mxx_dAx2_ref, 1e-18, 1e-12,
                     "concentric extreme-alpha emultipole2 M_xx d^2/dAx^2 exact");
        }

        for (Operator op : {Operator::overlap, Operator::kinetic, Operator::nuclear}) {
            Engine eng(op, 1, 2, 2);
            int ncenters = 2;
            if (op == Operator::nuclear) {
                const libaoint::PointCharges q{{2.5, {{0.8, -0.1, 0.3}}}};
                eng.set_params(q);
                ncenters = 3;
            }
            const int ncoords = 3 * ncenters;
            const auto& res = eng.compute(s_tight, d_diff);
            const std::size_t sz = s_tight.size() * d_diff.size();
            double max_mag = 0.0;
            for (int c1 = 0; c1 < ncoords; ++c1) {
                for (int c2 = c1; c2 < ncoords; ++c2) {
                    const double* blk = res[tri(c1, c2, ncoords)];
                    for (std::size_t m = 0; m < sz; ++m) {
                        max_mag = std::max(max_mag, std::abs(blk[m]));
                    }
                }
            }
            const double scale = std::max(max_mag, 1e-12);
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                for (int c2 = 0; c2 < ncoords; ++c2) {
                    for (std::size_t m = 0; m < sz; ++m) {
                        double sum = 0.0;
                        for (int a = 0; a < ncenters; ++a) {
                            const int c1 = 3 * a + ax1;
                            const int lo = std::min(c1, c2);
                            const int hi = std::max(c1, c2);
                            sum += res[tri(lo, hi, ncoords)][m];
                        }
                        st.check(sum, 0.0, 5e-12 * scale, 0.0,
                                 "concentric extreme-alpha 1e (s|d) d2 TI");
                    }
                }
            }
        }

        Engine eri2(Operator::coulomb, 1, 2, 2);
        const auto& eres = eri2.compute(s_tight, s_diff, d_diff, s_diff);
        const std::size_t esz = s_tight.size() * d_diff.size();
        double emax = 0.0;
        for (std::size_t s = 0; s < 78; ++s) {
            for (std::size_t m = 0; m < esz; ++m) {
                emax = std::max(emax, std::abs(eres[s][m]));
            }
        }
        const double escale = std::max(emax, 1e-12);
        for (int ax1 = 0; ax1 < 3; ++ax1) {
            for (int c2 = 0; c2 < 12; ++c2) {
                for (std::size_t m = 0; m < esz; ++m) {
                    double sum = 0.0;
                    for (int a = 0; a < 4; ++a) {
                        const int c1 = 3 * a + ax1;
                        const int lo = std::min(c1, c2);
                        const int hi = std::max(c1, c2);
                        sum += eres[tri(lo, hi, 12)][m];
                    }
                    st.check(sum, 0.0, 5e-12 * escale, 0.0,
                             "concentric extreme-alpha 2e (ss|ds) d2 TI");
                }
            }
        }
    }
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    libaoint::initialize();
    std::mt19937 rng(31337);
    Stats fd1, fd2, ti1, ti2, perm0, perm1, perm2, porder, c3;

    finite_difference_tests(rng, 4, 3, fd1, fd2);
    fd1.report("deriv1 vs finite differences (l<=4)");
    fd2.report("deriv2 vs finite differences (l<=3)");
    invariance_tests(rng, ti1, ti2);
    ti1.report("translational invariance deriv1 (l<=5)");
    ti2.report("translational invariance deriv2 (l<=4)");
    // up to libaoint's limits: (ab|cd) and (ba|cd) took different recurrences
    // for the Rys quartets, and moving the larger angular momentum of a pair
    // broke the symmetry by up to 1e-6 with h shells (fixed)
    permutation_tests(rng, 0, libaoint::max_am(0), perm0);
    perm0.report("permutational symmetry deriv0 (l<=6)");
    permutation_tests(rng, 1, libaoint::max_am(1), perm1);
    perm1.report("permutational symmetry deriv1 (l<=5)");
    permutation_tests(rng, 2, libaoint::max_am(2), perm2);
    perm2.report("permutational symmetry deriv2 (l<=4)");
    rys_pair_order_tests(porder);
    porder.report("(ab|cd) = (ba|dc), Rys regression quartets");
    three_centre_tests(rng, c3);
    c3.report("3-centre xs_xx vs xx_xs (deriv 0-2)");

    // the general path: other operators, fitting shells up to l = 7
    Stats gfd1, gfd2, r12q, fit, fitsym;
    general_operator_tests(rng, gfd1, gfd2);
    gfd1.report("geminal/stg/yukawa/delta/r12 deriv1 vs FD");
    gfd2.report("geminal/stg/yukawa/delta/r12 deriv2 vs FD");
    r12_quadrature_tests(rng, r12q);
    r12q.report("r12 vs geminal quadrature (deriv 0-2)");
    fitting_shell_tests(rng, fit);
    fit.report("fitting l=6 deriv1, l=5 deriv2 vs FD");
    three_centre_tests(rng, fitsym, true);
    fitsym.report("xs_xx vs xx_xs, fitting l=7/6/5 (deriv 0-2)");

    // one-body operators
    Stats ofd1, ofd2, oti, osym, oadd;
    for (const auto op : {libaoint::Operator::overlap, libaoint::Operator::kinetic,
                          libaoint::Operator::nuclear}) {
        one_body_finite_difference_tests(rng, op, 5, 4, ofd1, ofd2);
        one_body_symmetry_tests(rng, op, 0, 6, oti, osym);
        one_body_symmetry_tests(rng, op, 1, 5, oti, osym);
        one_body_symmetry_tests(rng, op, 2, 4, oti, osym);
    }
    // the attenuated point-charge potentials and the multipole moments
    for (const auto op : {libaoint::Operator::erf_nuclear, libaoint::Operator::erfc_nuclear,
                          libaoint::Operator::erfx_nuclear, libaoint::Operator::emultipole1,
                          libaoint::Operator::emultipole3, libaoint::Operator::sphemultipole}) {
        one_body_finite_difference_tests(rng, op, 4, 3, ofd1, ofd2);
        one_body_symmetry_tests(rng, op, 0, 6, oti, osym);
        one_body_symmetry_tests(rng, op, 1, 5, oti, osym);
        one_body_symmetry_tests(rng, op, 2, 4, oti, osym);
    }
    for (int deriv = 0; deriv <= 2; ++deriv) {
        nuclear_additivity_tests(rng, deriv, libaoint::max_am(deriv), oadd);
    }
    ofd1.report("1e deriv1 vs finite differences (l<=5)");
    ofd2.report("1e deriv2 vs finite differences (l<=4)");
    oti.report("1e translational invariance (deriv 1-2)");
    osym.report("1e bra/ket symmetry (deriv 0-2)");
    oadd.report("1e nuclear = sum over charges (deriv 0-2)");

    Stats cex;
    concentric_extreme_exponent_deriv2_tests(cex);
    cex.report("concentric extreme-exponent (1e5 vs 0.1) deriv2 precision");

    libaoint::finalize();
    long long failed = 0;
    for (const Stats* s : {&fd1, &fd2, &ti1, &ti2, &perm0, &perm1, &perm2, &porder, &c3, &ofd1, &ofd2,
                           &oti, &osym, &oadd, &gfd1, &gfd2, &r12q, &fit, &fitsym, &cex}) {
        failed += s->failed;
    }
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
