// SPDX-License-Identifier: Apache-2.0
//
// gtoint vs an independent __float128 McMurchie-Davidson reference
// (tests/reference_eri.hpp, tests/reference_1e.hpp).  Covers everything
// gtoint supports, including what the installed libint2 may not: i shells,
// first derivatives up to h, second derivatives up to g, 3- and 2-centre
// second derivatives, and every derivative of the one-body operators
// (overlap, kinetic, nuclear; also with respect to the point charges).
//
// For every shell set, the largest element and a few random elements are
// compared.  Pass criterion: |err| <= atol + rtol * max|shell set|.
//
//   test_reference           full run
//   test_reference --quick   low/medium angular momentum only

#include "reference_1e.hpp"
#include "reference_eri.hpp"
#include "solid_harmonics.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

using gtoint_test::ShellSpec;

namespace {

struct Result {
    long long checked = 0;
    long long failed = 0;
    double max_abs = 0;
    double max_blockrel = 0;
    void report(const char* name) const
    {
        std::printf("%-36s checked %7lld failed %3lld  max|err| %.2e  max|err|/max|set| %.2e\n",
                    name, checked, failed, max_abs, max_blockrel);
    }
};

struct Tol {
    double atol;
    double rtol;
};

std::size_t nfunc(const ShellSpec& s)
{
    return s.pure ? static_cast<std::size_t>(2 * s.l + 1)
                  : static_cast<std::size_t>((s.l + 1) * (s.l + 2) / 2);
}

// derivative coordinates (position, axis) of libint2 shell set t
std::vector<std::pair<int, int>> deriv_coords(int deriv, unsigned t,
                                              const std::vector<int>& centre_pos)
{
    const int ncoord = 3 * static_cast<int>(centre_pos.size());
    auto coord = [&](int P) {
        return std::make_pair(centre_pos[static_cast<std::size_t>(P / 3)], P % 3);
    };
    if (deriv == 0) return {};
    if (deriv == 1) return {coord(static_cast<int>(t))};
    int P = 0;
    unsigned rem = t;
    while (rem >= static_cast<unsigned>(ncoord - P)) {
        rem -= static_cast<unsigned>(ncoord - P);
        ++P;
    }
    return {coord(P), coord(P + static_cast<int>(rem))};
}

// function `f` of a shell as a combination of its Cartesian components
// (solid harmonics expanded)
std::vector<std::pair<int, double>> cartesian_terms(const ShellSpec& s, int f)
{
    if (!s.pure) return {{f, 1.0}};
    std::vector<std::pair<int, double>> terms;
    const int nc = (s.l + 1) * (s.l + 2) / 2;
    const auto& C = gtoint::detail::cart2pure(s.l);
    for (int c = 0; c < nc; ++c) {
        const double w = C[static_cast<std::size_t>(f * nc + c)];
        if (w != 0.0) terms.push_back({c, w});
    }
    return terms;
}

// reference value of output element `idx` (solid harmonics expanded)
double ref_element(ref::Engine& re, const std::array<ShellSpec, 4>& q,
                   const std::array<bool, 4>& unit, std::size_t idx,
                   const std::vector<std::pair<int, int>>& derivs)
{
    std::array<std::size_t, 4> n{};
    for (std::size_t p = 0; p < 4; ++p) n[p] = unit[p] ? 1 : nfunc(q[p]);
    std::array<int, 4> f{};
    f[3] = static_cast<int>(idx % n[3]);
    f[2] = static_cast<int>(idx / n[3] % n[2]);
    f[1] = static_cast<int>(idx / (n[3] * n[2]) % n[1]);
    f[0] = static_cast<int>(idx / (n[3] * n[2] * n[1]));
    std::array<std::vector<std::pair<int, double>>, 4> terms;
    for (std::size_t p = 0; p < 4; ++p) {
        if (unit[p]) {
            terms[p] = {{f[p], 1.0}};
        } else {
            terms[p] = cartesian_terms(q[p], f[p]);
        }
    }
    ref::real sum = 0;
    for (const auto& a : terms[0])
        for (const auto& b : terms[1])
            for (const auto& c : terms[2])
                for (const auto& d : terms[3]) {
                    sum += ref::real(a.second * b.second * c.second * d.second) *
                           re.cart({a.first, b.first, c.first, d.first}, derivs);
                }
    return static_cast<double>(sum);
}

void run(std::mt19937& rng, gtoint::BraKet bk, int deriv, int lmax, int nsample,
         int nprim_max, gtoint::RysMode mode, Tol tol, Result& res,
         bool only_top_l = false)
{
    std::array<bool, 4> unit{false, false, false, false};
    if (bk == gtoint::BraKet::xs_xx) unit = {false, true, false, false};
    if (bk == gtoint::BraKet::xs_xs) unit = {false, true, false, true};
    std::vector<int> centre_pos;
    for (int p = 0; p < 4; ++p) {
        if (!unit[static_cast<std::size_t>(p)]) centre_pos.push_back(p);
    }
    gtoint::Engine eng(gtoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                       gtoint::default_params(gtoint::Operator::coulomb), bk);
    eng.set_rys_mode(mode);
    std::bernoulli_distribution coin(0.5);
    std::array<int, 4> l{};
    const std::array<int, 4> lim{lmax, unit[1] ? 0 : lmax, lmax, unit[3] ? 0 : lmax};
    for (l[0] = 0; l[0] <= lim[0]; ++l[0])
    for (l[1] = 0; l[1] <= lim[1]; ++l[1])
    for (l[2] = 0; l[2] <= lim[2]; ++l[2])
    for (l[3] = 0; l[3] <= lim[3]; ++l[3]) {
        if (only_top_l && std::max({l[0], l[1], l[2], l[3]}) < lmax) continue;
        std::array<ShellSpec, 4> q;
        std::array<gtoint::Shell, 4> ms;
        std::array<ref::Shell, 4> rs;
        for (std::size_t p = 0; p < 4; ++p) {
            q[p] = gtoint_test::random_shell(rng, l[p], l[p] >= 1 && coin(rng), nprim_max);
            ms[p] = unit[p] ? gtoint::Shell::unit() : gtoint_test::make_gtoint_shell(q[p]);
            rs[p] = ref::from_gtoint(ms[p]);
        }
        // gtoint accepts four shells (unit shells in the unit positions) for
        // every braket
        std::size_t n = 1;
        for (std::size_t p = 0; p < 4; ++p) {
            if (!unit[p]) n *= nfunc(q[p]);
        }
        const auto out = gtoint_test::copy_sets(eng.compute(ms[0], ms[1], ms[2], ms[3]), n);
        ref::Engine re(rs, unit, deriv);
        std::uniform_int_distribution<std::size_t> ui(0, n - 1);
        for (unsigned t = 0; t < out.size(); ++t) {
            double block_max = 0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (std::abs(out[t][i]) > block_max) {
                    block_max = std::abs(out[t][i]);
                    imax = i;
                }
            }
            const auto derivs = deriv_coords(deriv, t, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (int s = 0; s < nsample; ++s) idx.push_back(ui(rng));
            for (std::size_t i : idx) {
                const double r = ref_element(re, q, unit, i, derivs);
                const double err = std::abs(out[t][i] - r);
                ++res.checked;
                res.max_abs = std::max(res.max_abs, err);
                if (block_max > 1e-6) res.max_blockrel = std::max(res.max_blockrel, err / block_max);
                if (err > tol.atol + tol.rtol * block_max) {
                    if (res.failed < 10) {
                        std::printf("  MISMATCH l=(%d%d|%d%d) deriv %d set %u idx %zu: %.15e"
                                    " ref %.15e (max|set| %.2e)\n",
                                    l[0], l[1], l[2], l[3], deriv, t, i, out[t][i], r, block_max);
                    }
                    ++res.failed;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// One-body operators
// ---------------------------------------------------------------------------

ref::OneBody to_ref_operator(gtoint::Operator op)
{
    switch (op) {
    case gtoint::Operator::overlap: return ref::OneBody::overlap;
    case gtoint::Operator::kinetic: return ref::OneBody::kinetic;
    default: return ref::OneBody::nuclear;
    }
}

std::vector<ref::Charge> to_ref_charges(const gtoint::Engine::point_charges_type& charges)
{
    std::vector<ref::Charge> out;
    for (const auto& c : charges) {
        out.push_back(ref::Charge{c.first, {c.second[0], c.second[1], c.second[2]}});
    }
    return out;
}

// Compares every shell set of one compute call with the reference: the
// largest element and `nsample` random ones.  The derivative centres are
// (bra, ket, charge 0, charge 1, ...).
void check_pair(gtoint::Engine& eng, const std::array<ShellSpec, 2>& q,
                const gtoint::Engine::point_charges_type& charges, int deriv, int nsample,
                std::mt19937& rng, Tol tol, Result& res)
{
    const gtoint::Operator op = eng.oper();
    const bool nuclear = op == gtoint::Operator::nuclear;
    const std::array<gtoint::Shell, 2> ms{gtoint_test::make_gtoint_shell(q[0]),
                                          gtoint_test::make_gtoint_shell(q[1])};
    if (nuclear) eng.set_params(charges);
    const auto& out = eng.compute(ms[0], ms[1]);
    ref::OneBodyEngine re(to_ref_operator(op), ref::from_gtoint(ms[0]), ref::from_gtoint(ms[1]),
                          nuclear ? to_ref_charges(charges) : std::vector<ref::Charge>{}, deriv);

    std::vector<int> centre_pos{0, 1};
    if (nuclear) {
        for (std::size_t c = 0; c < charges.size(); ++c) {
            centre_pos.push_back(2 + static_cast<int>(c));
        }
    }
    const unsigned expected = static_cast<unsigned>(
        gtoint::num_geometrical_derivatives(centre_pos.size(), static_cast<std::size_t>(deriv)));
    if (out.size() != expected) {
        std::printf("  MISMATCH l=(%d|%d) deriv %d: %zu shell sets, expected %u\n", q[0].l,
                    q[1].l, deriv, out.size(), expected);
        ++res.failed;
        return;
    }

    const std::size_t nb = nfunc(q[1]);
    const std::size_t n = nfunc(q[0]) * nb;
    std::uniform_int_distribution<std::size_t> ui(0, n - 1);
    for (unsigned t = 0; t < out.size(); ++t) {
        double block_max = 0;
        std::size_t imax = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(out[t][i]) > block_max) {
                block_max = std::abs(out[t][i]);
                imax = i;
            }
        }
        const auto derivs = deriv_coords(deriv, t, centre_pos);
        std::vector<std::size_t> idx{imax};
        for (int s = 0; s < nsample; ++s) idx.push_back(ui(rng));
        for (std::size_t i : idx) {
            ref::real sum = 0;
            for (const auto& a : cartesian_terms(q[0], static_cast<int>(i / nb))) {
                for (const auto& b : cartesian_terms(q[1], static_cast<int>(i % nb))) {
                    sum += ref::real(a.second * b.second) * re.cart(a.first, b.first, derivs);
                }
            }
            const double r = static_cast<double>(sum);
            const double err = std::abs(out[t][i] - r);
            ++res.checked;
            res.max_abs = std::max(res.max_abs, err);
            if (block_max > 1e-6) res.max_blockrel = std::max(res.max_blockrel, err / block_max);
            if (err > tol.atol + tol.rtol * block_max) {
                if (res.failed < 10) {
                    std::printf("  MISMATCH l=(%d|%d) deriv %d set %u idx %zu: %.15e"
                                " ref %.15e (max|set| %.2e)\n",
                                q[0].l, q[1].l, deriv, t, i, out[t][i], r, block_max);
                }
                ++res.failed;
            }
        }
    }
}

// Every (la|lb) with la, lb <= lmax in two geometries: generic, and both
// shells on one centre (with one of the charges on it too).
void run_1e(std::mt19937& rng, gtoint::Operator op, int deriv, int lmax, int nsample,
            int nprim_max, int ncharge_max, Tol tol, Result& res, bool only_top_l = false)
{
    gtoint::Engine eng(op, 3, lmax, deriv);
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-2.5, 2.5);
    std::uniform_real_distribution<double> ucharge(-2.0, 8.0);
    std::uniform_int_distribution<int> ucount(1, std::max(ncharge_max, 1));
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb) {
        if (only_top_l && std::max(la, lb) < lmax) continue;
        for (int geometry = 0; geometry < 2; ++geometry) {
            std::array<ShellSpec, 2> q{
                gtoint_test::random_shell(rng, la, la >= 1 && coin(rng), nprim_max),
                gtoint_test::random_shell(rng, lb, lb >= 1 && coin(rng), nprim_max)};
            if (geometry == 1) q[1].O = q[0].O;
            gtoint::Engine::point_charges_type charges;
            if (op == gtoint::Operator::nuclear) {
                const int nc = ucount(rng);
                for (int c = 0; c < nc; ++c) {
                    charges.push_back({ucharge(rng), {upos(rng), upos(rng), upos(rng)}});
                }
                if (geometry == 1) charges.back().second = q[0].O;
            }
            check_pair(eng, q, charges, deriv, nsample, rng, tol, res);
        }
    }
}

// Point charge at the distance where the Boys function leaves its
// interpolation grid (T = 40) and where the one-electron kernel stops
// correcting the asymptotic series (T = 72): F_m of high order is sensitive
// to both switches.  (Not run for second derivatives, whose round-off is
// larger than the effect looked for.)
void run_1e_boys_switch(int l, int deriv, Tol tol, Result& res)
{
    std::mt19937 rng(7);
    gtoint::Engine eng(gtoint::Operator::nuclear, 1, l, deriv);
    for (const double zeta : {0.8, 25.0}) {
        for (const double T : {39.0, 39.99, 40.01, 41.0, 45.0, 55.0, 71.9, 72.1, 90.0}) {
            std::array<ShellSpec, 2> q;
            for (auto& s : q) {
                s.l = l;
                s.pure = false;
                s.coeff = {1.0};
                s.O = {0.1, -0.2, 0.3};
            }
            q[0].alpha = {0.4 * zeta};
            q[1].alpha = {0.6 * zeta};
            // |P - C|^2 = T / zeta along (2, -1, 2) / 3
            const double d = std::sqrt(T / zeta);
            const gtoint::Engine::point_charges_type charges{
                {1.0, {0.1 + d * 2 / 3, -0.2 - d / 3, 0.3 + d * 2 / 3}}};
            check_pair(eng, q, charges, deriv, 3, rng, tol, res);
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    std::mt19937 rng(424242);
    using gtoint::BraKet;
    using gtoint::RysMode;
    const int ns = quick ? 2 : 4;

    // The limits reflect the accuracy measured for gtoint (comparable to
    // libint2's): quartets whose (derivative-shifted) shells stay at l <= 4
    // are good to ~1e-12, quartets involving h/i shells to ~1e-10..1e-9
    // (double-precision Rys recursion at very high total angular momentum).
    const Tol tight{1e-10, 1e-8};
    const Tol high_l{1e-8, 1e-6};

    std::vector<std::pair<std::string, Result>> results;
    auto add = [&](const std::string& name, auto&& fn) {
        Result r;
        fn(r);
        r.report(name.c_str());
        results.emplace_back(name, r);
    };
    const auto A = RysMode::automatic;
    const auto H = RysMode::hrr;

    add("4c deriv0 l<=4", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 4, ns, 3, A, tight, r); });
    add("4c deriv0 l<=3 (RysMode::hrr)", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 3, ns, 3, H, tight, r); });
    add("4c deriv1 l<=3", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 3, ns, 2, A, tight, r); });
    add("4c deriv1 l<=2 (RysMode::hrr)", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 2, ns, 2, H, tight, r); });
    add("4c deriv2 l<=2", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 2, ns, 2, A, tight, r); });
    add("3c xs_xx deriv1 l<=4", [&](Result& r) { run(rng, BraKet::xs_xx, 1, 4, ns, 2, A, tight, r); });
    add("3c xs_xx deriv2 l<=3", [&](Result& r) { run(rng, BraKet::xs_xx, 2, 3, ns, 2, A, tight, r); });
    add("2c xs_xs deriv2 l<=4", [&](Result& r) { run(rng, BraKet::xs_xs, 2, 4, ns, 2, A, tight, r); });
    add("2c xs_xs deriv0 l<=6", [&](Result& r) { run(rng, BraKet::xs_xs, 0, 6, ns, 2, A, tight, r); });
    if (!quick) {
        add("4c deriv0 with l=5 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 5, 1, 2, A, high_l, r, true); });
        add("4c deriv0 with l=6 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 6, 1, 1, A, high_l, r, true); });
        add("4c deriv1 with l=4 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 4, 1, 2, A, high_l, r, true); });
        add("4c deriv1 with l=5 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 5, 1, 1, A, high_l, r, true); });
        add("4c deriv2 with l=3 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 3, 1, 1, A, tight, r, true); });
        add("4c deriv2 with l=4 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 4, 1, 1, A, high_l, r, true); });
    }

    // One-body operators.  Measured errors: overlap and kinetic ~1e-15 of
    // the largest element of a shell block, nuclear ~1e-13 (the
    // interpolation error of the Boys function).  A derivative shell set
    // that is small because its contributions cancel -- above all the second
    // derivatives with respect to a distant point charge, which are sums of
    // the much larger shell-centre derivatives -- keeps that absolute error,
    // i.e. up to ~1e-11 of its own largest element.
    using gtoint::Operator;
    const Tol one_body{1e-11, 1e-10};
    const Tol boys_switch{0.0, 2e-13};
    const int ns1 = quick ? 2 : 6;
    add("1e overlap deriv0 l<=6", [&](Result& r) { run_1e(rng, Operator::overlap, 0, 6, ns1, 3, 0, one_body, r); });
    add("1e overlap deriv1 l<=5", [&](Result& r) { run_1e(rng, Operator::overlap, 1, 5, ns1, 3, 0, one_body, r); });
    add("1e overlap deriv2 l<=4", [&](Result& r) { run_1e(rng, Operator::overlap, 2, 4, ns1, 3, 0, one_body, r); });
    add("1e kinetic deriv0 l<=6", [&](Result& r) { run_1e(rng, Operator::kinetic, 0, 6, ns1, 3, 0, one_body, r); });
    add("1e kinetic deriv1 l<=5", [&](Result& r) { run_1e(rng, Operator::kinetic, 1, 5, ns1, 3, 0, one_body, r); });
    add("1e kinetic deriv2 l<=4", [&](Result& r) { run_1e(rng, Operator::kinetic, 2, 4, ns1, 3, 0, one_body, r); });
    add("1e nuclear deriv0 l<=4", [&](Result& r) { run_1e(rng, Operator::nuclear, 0, 4, ns1, 3, 5, one_body, r); });
    add("1e nuclear deriv1 l<=3", [&](Result& r) { run_1e(rng, Operator::nuclear, 1, 3, ns1, 2, 3, one_body, r); });
    add("1e nuclear deriv2 l<=2", [&](Result& r) { run_1e(rng, Operator::nuclear, 2, 2, ns1, 2, 2, one_body, r); });
    add("1e nuclear Boys switch l=6", [&](Result& r) { run_1e_boys_switch(6, 0, boys_switch, r); });
    if (!quick) {
        add("1e nuclear deriv0 with l=5,6 shells", [&](Result& r) {
            run_1e(rng, Operator::nuclear, 0, 5, 3, 2, 3, one_body, r, true);
            run_1e(rng, Operator::nuclear, 0, 6, 3, 2, 3, one_body, r, true);
        });
        add("1e nuclear deriv1 with l=4,5 shells", [&](Result& r) {
            run_1e(rng, Operator::nuclear, 1, 4, 2, 2, 2, one_body, r, true);
            run_1e(rng, Operator::nuclear, 1, 5, 2, 2, 2, one_body, r, true);
        });
        add("1e nuclear deriv2 with l=3,4 shells", [&](Result& r) {
            run_1e(rng, Operator::nuclear, 2, 3, 1, 2, 2, one_body, r, true);
            run_1e(rng, Operator::nuclear, 2, 4, 1, 1, 2, one_body, r, true);
        });
        add("1e nuclear Boys switch l=5 deriv1", [&](Result& r) { run_1e_boys_switch(5, 1, boys_switch, r); });
    }

    long long failed = 0;
    for (const auto& [name, r] : results) failed += r.failed;
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
