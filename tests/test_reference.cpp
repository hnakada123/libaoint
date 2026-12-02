// SPDX-License-Identifier: Apache-2.0
//
// gtoint vs an independent __float128 McMurchie-Davidson reference
// (tests/reference_eri.hpp).  Covers everything gtoint supports, including
// what the installed libint2 may not: i shells, first derivatives up to h,
// second derivatives up to g, 3- and 2-centre second derivatives.
//
// For every shell set, the largest element and a few random elements are
// compared.  Pass criterion: |err| <= atol + rtol * max|shell set|.
//
//   test_reference           full run
//   test_reference --quick   low/medium angular momentum only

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
        if (unit[p] || !q[p].pure) {
            terms[p] = {{f[p], 1.0}};
            continue;
        }
        const int l = q[p].l;
        const int nc = (l + 1) * (l + 2) / 2;
        const auto& C = gtoint::detail::cart2pure(l);
        for (int c = 0; c < nc; ++c) {
            const double w = C[static_cast<std::size_t>(f[p] * nc + c)];
            if (w != 0.0) terms[p].push_back({c, w});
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
        const auto& out = eng.compute(ms[0], ms[1], ms[2], ms[3]);
        ref::Engine re(rs, unit, deriv);
        std::size_t n = 1;
        for (std::size_t p = 0; p < 4; ++p) {
            if (!unit[p]) n *= nfunc(q[p]);
        }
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

    long long failed = 0;
    for (const auto& [name, r] : results) failed += r.failed;
    std::printf("%s\n", failed == 0 ? "ALL PASSED" : "FAILURES");
    return failed == 0 ? 0 : 1;
}
