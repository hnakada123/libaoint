// SPDX-License-Identifier: Apache-2.0
//
// Self-consistency checks of gtoint that need no other library:
//   * first derivatives vs central finite differences of the integrals,
//   * second derivatives vs central finite differences of first derivatives,
//   * translational invariance of first and second derivatives (gtoint
//     itself obtains one centre's derivatives from invariance, so this
//     mainly checks the assembly of the shell sets; the values of every
//     centre are checked independently against finite differences here and
//     against the quad-precision reference / libint2 in the other tests),
//   * permutational symmetry (ab|cd) = (ba|cd) = (cd|ab), including the
//     relabelling of derivative shell sets,
//   * 3-centre xs_xx vs xx_xs.
// Tolerances follow gtoint's measured accuracy (~1e-12 up to g shells,
// ~1e-10 when h/i shells are involved) and the O(h^2) finite-difference
// truncation error.

#include "test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using gtoint_test::Stats;

namespace {

std::size_t nfunc(const gtoint::Shell& s) { return s.size(); }

std::size_t set_size(const std::array<gtoint::Shell, 4>& q)
{
    return nfunc(q[0]) * nfunc(q[1]) * nfunc(q[2]) * nfunc(q[3]);
}

// copy of all shell sets of one compute call
std::vector<std::vector<double>> run(gtoint::Engine& e, const std::array<gtoint::Shell, 4>& q)
{
    const auto& r = e.compute(q[0], q[1], q[2], q[3]);
    const std::size_t n = set_size(q);
    std::vector<std::vector<double>> out;
    for (const double* p : r) out.emplace_back(p, p + n);
    return out;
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

std::array<gtoint::Shell, 4> random_quartet(std::mt19937& rng, std::array<int, 4> l)
{
    std::bernoulli_distribution coin(0.5);
    std::array<gtoint::Shell, 4> q;
    for (std::size_t p = 0; p < 4; ++p) {
        q[p] = gtoint_test::make_gtoint_shell(
            gtoint_test::random_shell(rng, l[p], l[p] >= 2 && coin(rng), 2));
    }
    return q;
}

void finite_difference_tests(std::mt19937& rng, int lmax1, int lmax2, Stats& fd1, Stats& fd2)
{
    const double h = 1e-4;
    gtoint::Engine e0(gtoint::Operator::coulomb, 3, lmax1, 0);
    gtoint::Engine e1(gtoint::Operator::coulomb, 3, lmax1, 1);
    gtoint::Engine e2(gtoint::Operator::coulomb, 3, lmax2, 2);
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
            gtoint::Engine e1b(gtoint::Operator::coulomb, 3, lmax2, 1);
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
    gtoint::Engine e1(gtoint::Operator::coulomb, 3, 5, 1);
    gtoint::Engine e2(gtoint::Operator::coulomb, 3, 4, 2);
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

// (ab|cd) -> permuted quartet; perm[k] = original position now at position k
void permutation_tests(std::mt19937& rng, int deriv, int lmax, Stats& st)
{
    gtoint::Engine e(gtoint::Operator::coulomb, 3, lmax, deriv);
    std::uniform_int_distribution<int> ul(0, lmax);
    const std::array<std::array<int, 4>, 3> perms{{{1, 0, 2, 3}, {0, 1, 3, 2}, {2, 3, 0, 1}}};
    for (int trial = 0; trial < 30; ++trial) {
        auto q = random_quartet(rng, {ul(rng), ul(rng), ul(rng), ul(rng)});
        const auto ref = run(e, q);
        std::array<std::size_t, 4> n{nfunc(q[0]), nfunc(q[1]), nfunc(q[2]), nfunc(q[3])};
        for (const auto& perm : perms) {
            std::array<gtoint::Shell, 4> qp;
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
                    ok = st.check(v, w, 1e-10 * scale, 0.0, "permutation d" + std::to_string(deriv));
                }
            }
        }
    }
}

void three_centre_tests(std::mt19937& rng, Stats& st)
{
    for (int deriv = 0; deriv <= 2; ++deriv) {
        gtoint::Engine ex(gtoint::Operator::coulomb, 3, 4, deriv, 1e-30,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xs_xx);
        gtoint::Engine ey(gtoint::Operator::coulomb, 3, 4, deriv, 1e-30,
                          gtoint::default_params(gtoint::Operator::coulomb),
                          gtoint::BraKet::xx_xs);
        std::uniform_int_distribution<int> ul(0, 4);
        for (int trial = 0; trial < 20; ++trial) {
            auto q = random_quartet(rng, {ul(rng), ul(rng), ul(rng), 0});
            const auto& X = q[0];
            const auto& A = q[1];
            const auto& B = q[2];
            const auto& rx = ex.compute(X, A, B);   // (X|AB): centres X, A, B
            std::vector<std::vector<double>> vx;
            const std::size_t n = X.size() * A.size() * B.size();
            for (const double* p : rx) vx.emplace_back(p, p + n);
            const auto& ry = ey.compute(A, B, X);   // (AB|X): centres A, B, X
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

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    gtoint::initialize();
    std::mt19937 rng(31337);
    Stats fd1, fd2, ti1, ti2, perm0, perm1, perm2, c3;

    finite_difference_tests(rng, 4, 3, fd1, fd2);
    fd1.report("deriv1 vs finite differences (l<=4)");
    fd2.report("deriv2 vs finite differences (l<=3)");
    invariance_tests(rng, ti1, ti2);
    ti1.report("translational invariance deriv1 (l<=5)");
    ti2.report("translational invariance deriv2 (l<=4)");
    permutation_tests(rng, 0, 6, perm0);
    perm0.report("permutational symmetry deriv0 (l<=6)");
    permutation_tests(rng, 1, 4, perm1);
    perm1.report("permutational symmetry deriv1 (l<=4)");
    permutation_tests(rng, 2, 3, perm2);
    perm2.report("permutational symmetry deriv2 (l<=3)");
    three_centre_tests(rng, c3);
    c3.report("3-centre xs_xx vs xx_xs (deriv 0-2)");

    gtoint::finalize();
    long long failed = 0;
    for (const Stats* s : {&fd1, &fd2, &ti1, &ti2, &perm0, &perm1, &perm2, &c3}) failed += s->failed;
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
