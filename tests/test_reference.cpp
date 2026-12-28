// SPDX-License-Identifier: Apache-2.0
//
// libaoint vs an independent __float128 McMurchie-Davidson reference
// (tests/reference_eri.hpp, tests/reference_1e.hpp).  Covers everything
// libaoint supports, including what the installed libint2 may not: i shells,
// first derivatives up to h, second derivatives up to g, 3- and 2-centre
// second derivatives, and every derivative of the one-body operators
// (overlap, kinetic, nuclear; also with respect to the point charges).
//
// For every shell set, the largest element and a few random elements are
// compared, and for two-electron shell sets also the element where libaoint's
// two Rys dispatches disagree most (see run()).  Pass criterion:
// |err| <= atol + rtol * max|shell set|.
//
//   test_reference           full run
//   test_reference --quick   low/medium angular momentum only

#include "reference_1e.hpp"
#include "reference_eri.hpp"
#include "reference_eri_elements.hpp"
#include "test_common.hpp"

#include <libaoint/solidharmonics.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

using libaoint_test::ShellSpec;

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

using ref::cartesian_terms;
using ref::deriv_coords;
using ref::nfunc;

// Two-electron shell sets: verify the largest element and nsample random
// elements of every shell set against the independent __float128 reference.
// `unit_argument` marks the places of ordinary shells that get Shell::unit():
// centres like the others for the numbering of the derivatives.
void run(std::mt19937& rng, libaoint::BraKet bk, int deriv, int lmax, int nsample,
         int nprim_max, Tol tol, Result& res, bool only_top_l = false,
         std::array<bool, 4> unit_argument = {false, false, false, false})
{
    std::array<bool, 4> unit{false, false, false, false};
    if (bk == libaoint::BraKet::xs_xx) unit = {false, true, false, false};
    if (bk == libaoint::BraKet::xs_xs) unit = {false, true, false, true};
    std::vector<int> centre_pos;
    for (int p = 0; p < 4; ++p) {
        const auto ps = static_cast<std::size_t>(p);
        if (!unit[ps]) centre_pos.push_back(p);
        unit[ps] = unit[ps] || unit_argument[ps];
    }
    libaoint::Engine eng(libaoint::Operator::coulomb, 3, lmax, deriv, 1e-30,
                       libaoint::default_params(libaoint::Operator::coulomb), bk);
    std::bernoulli_distribution coin(0.5);
    std::array<int, 4> l{};
    const std::array<int, 4> lim{unit[0] ? 0 : lmax, unit[1] ? 0 : lmax, unit[2] ? 0 : lmax,
                                 unit[3] ? 0 : lmax};
    for (l[0] = 0; l[0] <= lim[0]; ++l[0])
    for (l[1] = 0; l[1] <= lim[1]; ++l[1])
    for (l[2] = 0; l[2] <= lim[2]; ++l[2])
    for (l[3] = 0; l[3] <= lim[3]; ++l[3]) {
        if (only_top_l && std::max({l[0], l[1], l[2], l[3]}) < lmax) continue;
        std::array<ShellSpec, 4> q;
        std::array<libaoint::Shell, 4> ms;
        std::array<ref::Shell, 4> rs;
        for (std::size_t p = 0; p < 4; ++p) {
            q[p] = libaoint_test::random_shell(rng, l[p], l[p] >= 1 && coin(rng), nprim_max);
            ms[p] = unit[p] ? libaoint::Shell::unit() : libaoint_test::make_libaoint_shell(q[p]);
            rs[p] = ref::from_libaoint(ms[p]);
        }
        // libaoint accepts four shells (unit shells in the unit positions) for
        // every braket
        std::size_t n = 1;
        for (std::size_t p = 0; p < 4; ++p) {
            if (!unit[p]) n *= nfunc(q[p]);
        }
        const auto out = libaoint_test::copy_sets(eng.compute(ms[0], ms[1], ms[2], ms[3]), n);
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
            const double limit = tol.atol + tol.rtol * block_max;
            const auto derivs = deriv_coords(deriv, t, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (int s = 0; s < nsample; ++s) idx.push_back(ui(rng));
            for (std::size_t i : idx) {
                const double r = ref::element(re, q, unit, i, derivs);
                const double err = std::abs(out[t][i] - r);
                ++res.checked;
                res.max_abs = std::max(res.max_abs, err);
                if (block_max > 1e-6) res.max_blockrel = std::max(res.max_blockrel, err / block_max);
                if (err > limit) {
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

ref::OneBody to_ref_operator(libaoint::Operator op)
{
    switch (op) {
    case libaoint::Operator::overlap: return ref::OneBody::overlap;
    case libaoint::Operator::kinetic: return ref::OneBody::kinetic;
    default: return ref::OneBody::nuclear;
    }
}

std::vector<ref::Charge> to_ref_charges(const libaoint::Engine::point_charges_type& charges)
{
    std::vector<ref::Charge> out;
    for (const auto& c : charges) {
        out.push_back(ref::Charge{c.first, {c.second[0], c.second[1], c.second[2]}});
    }
    return out;
}

// Compares every shell set of one compute call with the reference: the
// largest element and `nsample` random ones.  The derivative centres are
// (bra, ket, charge 0, charge 1, ...).  The unit shell is the one with
// exponent 0.
void check_pair(libaoint::Engine& eng, const std::array<ShellSpec, 2>& q,
                const libaoint::Engine::point_charges_type& charges, int deriv, int nsample,
                std::mt19937& rng, Tol tol, Result& res)
{
    const libaoint::Operator op = eng.oper();
    const bool nuclear = op == libaoint::Operator::nuclear;
    const auto make = [](const ShellSpec& s) {
        return s.alpha[0] == 0.0 ? libaoint::Shell::unit() : libaoint_test::make_libaoint_shell(s);
    };
    const std::array<libaoint::Shell, 2> ms{make(q[0]), make(q[1])};
    if (nuclear) eng.set_params(charges);
    const auto& out = eng.compute(ms[0], ms[1]);
    ref::OneBodyEngine re(to_ref_operator(op), ref::from_libaoint(ms[0]), ref::from_libaoint(ms[1]),
                          nuclear ? to_ref_charges(charges) : std::vector<ref::Charge>{}, deriv);

    std::vector<int> centre_pos{0, 1};
    if (nuclear) {
        for (std::size_t c = 0; c < charges.size(); ++c) {
            centre_pos.push_back(2 + static_cast<int>(c));
        }
    }
    const unsigned expected = static_cast<unsigned>(
        libaoint::num_geometrical_derivatives(centre_pos.size(), static_cast<std::size_t>(deriv)));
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
void run_1e(std::mt19937& rng, libaoint::Operator op, int deriv, int lmax, int nsample,
            int nprim_max, int ncharge_max, Tol tol, Result& res, bool only_top_l = false)
{
    libaoint::Engine eng(op, 3, lmax, deriv);
    std::bernoulli_distribution coin(0.5);
    std::uniform_real_distribution<double> upos(-2.5, 2.5);
    std::uniform_real_distribution<double> ucharge(-2.0, 8.0);
    std::uniform_int_distribution<int> ucount(1, std::max(ncharge_max, 1));
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= lmax; ++lb) {
        if (only_top_l && std::max(la, lb) < lmax) continue;
        for (int geometry = 0; geometry < 2; ++geometry) {
            std::array<ShellSpec, 2> q{
                libaoint_test::random_shell(rng, la, la >= 1 && coin(rng), nprim_max),
                libaoint_test::random_shell(rng, lb, lb >= 1 && coin(rng), nprim_max)};
            if (geometry == 1) q[1].O = q[0].O;
            libaoint::Engine::point_charges_type charges;
            if (op == libaoint::Operator::nuclear) {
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

// Every shell with l <= lmax against Shell::unit(), on either side.
void run_1e_unit(std::mt19937& rng, libaoint::Operator op, int deriv, int lmax, int nsample,
                 int nprim_max, int ncharge, Tol tol, Result& res)
{
    libaoint::Engine eng(op, 3, lmax, deriv);
    std::uniform_real_distribution<double> upos(-2.5, 2.5);
    std::uniform_real_distribution<double> ucharge(-2.0, 8.0);
    const ShellSpec unit{0, false, {0.0}, {1.0}, {0.0, 0.0, 0.0}};
    for (int l = 0; l <= lmax; ++l)
    for (const bool pure : {false, true}) {
        const ShellSpec s = libaoint_test::random_shell(rng, l, pure && l >= 1, nprim_max);
        libaoint::Engine::point_charges_type charges;
        if (op == libaoint::Operator::nuclear) {
            for (int c = 0; c < ncharge; ++c) {
                charges.push_back({ucharge(rng), {upos(rng), upos(rng), upos(rng)}});
            }
            if (pure) charges.back().second = s.O;
        }
        check_pair(eng, {s, unit}, charges, deriv, nsample, rng, tol, res);
        check_pair(eng, {unit, s}, charges, deriv, nsample, rng, tol, res);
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
    libaoint::Engine eng(libaoint::Operator::nuclear, 1, l, deriv);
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
            const libaoint::Engine::point_charges_type charges{
                {1.0, {0.1 + d * 2 / 3, -0.2 - d / 3, 0.3 + d * 2 / 3}}};
            check_pair(eng, q, charges, deriv, 3, rng, tol, res);
        }
    }
}

// Regression: 2nd derivatives of high-AM tight/diffuse pairs ((g*g|d*d*) with
// C = D and (g*g|g*g*) on four distinct centres).  Dropping a d shell or using
// the diffuse shell as the VRR origin magnifies AB^6 HRR cancellation up to
// ~1.4e-9; keeping excess HRR depth minimal and placing the tighter shell at
// the VRR origin restores near-machine precision against the __float128 ref.
void run_high_am_deriv2_regression(Tol tol, Result& res)
{
    const std::vector<std::array<ShellSpec, 4>> quartets{
        {{{4, true, {15.219023985886205}, {0.54505032163159961},
           {-1.4148542752919802, 0.51587751978388763, 1.3344753490402073}},
          {4, false, {0.45144596310465424}, {0.60263465683180861},
           {1.0874642113798965, 0.67464601504139576, 0.20660434365957658}},
          {2, true, {0.38134656285709362, 7.8891701879007092},
           {0.83767969416068122, 0.50487663457015242},
           {-0.069267914164543587, -0.75316788981955485, -0.61802922433978602}},
          {2, true, {0.35135969608795065, 0.87373314098461963, 0.19205071740499891},
           {0.80050610349883877, 0.83967028939628841, 0.58389658101926556},
           {-0.069267914164543587, -0.75316788981955485, -0.61802922433978602}}}},
        {{{4, true, {15.219023985886205}, {0.54505032163159961},
           {-1.4148542752919802, 0.51587751978388763, 1.3344753490402073}},
          {4, false, {0.45144596310465424}, {0.60263465683180861},
           {1.0874642113798965, 0.67464601504139576, 0.20660434365957658}},
          {4, true, {12.5}, {0.7},
           {-0.25, -0.85, -0.62}},
          {4, true, {0.52}, {0.8},
           {1.15, -0.35, 0.78}}}},
    };
    const std::array<bool, 4> unit{false, false, false, false};
    const std::vector<int> centres{0, 1, 2, 3};
    libaoint::Engine eng(libaoint::Operator::coulomb, 3, 4, 2, 1e-30);
    const std::array<unsigned, 6> check_sets{0, 3, 6, 33, 39, 57};
    for (const auto& q : quartets) {
        std::array<libaoint::Shell, 4> ms;
        std::array<ref::Shell, 4> rs;
        std::size_t n = 1;
        for (std::size_t p = 0; p < 4; ++p) {
            ms[p] = libaoint_test::make_libaoint_shell(q[p]);
            rs[p] = ref::from_libaoint(ms[p]);
            n *= nfunc(q[p]);
        }
        const auto out = libaoint_test::copy_sets(eng.compute(ms[0], ms[1], ms[2], ms[3]), n);
        ref::Engine re(rs, unit, 2);
        for (unsigned t : check_sets) {
            double block_max = 0.0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (std::abs(out[t][i]) > block_max) {
                    block_max = std::abs(out[t][i]);
                    imax = i;
                }
            }
            const double limit = tol.atol + tol.rtol * block_max;
            const auto derivs = deriv_coords(2, t, centres);
            std::vector<std::size_t> idxs{imax};
            for (std::size_t extra : {std::size_t{2268}, std::size_t{3000}, std::size_t{3018}}) {
                if (extra < n && std::find(idxs.begin(), idxs.end(), extra) == idxs.end()) {
                    idxs.push_back(extra);
                }
            }
            for (std::size_t i : idxs) {
                const double r = ref::element(re, q, unit, i, derivs);
                const double err = std::abs(out[t][i] - r);
                ++res.checked;
                res.max_abs = std::max(res.max_abs, err);
                if (block_max > 1e-6) res.max_blockrel = std::max(res.max_blockrel, err / block_max);
                if (err > limit) {
                    if (res.failed < 10) {
                        std::printf("  MISMATCH deriv2 regression l=(%d%d|%d%d) set %u idx %zu:"
                                    " %.15e ref %.15e (err %.2e)\n",
                                    q[0].l, q[1].l, q[2].l, q[3].l, t, i, out[t][i], r, err);
                    }
                    ++res.failed;
                }
            }
        }
    }
}

// Regression: 3D non-coplanar quartets whose bra IJ and ket KL axes are nearly
// (anti)parallel (e.g. trans-alkane terminal/methylene C-H pairs with
// |z x k| ~ 1e-16..1e-4).  Without Gram-Schmidt re-orthogonalization of y
// against z in compute_ph_rotation(), dividing z x k by sin(phi) amplifies
// rounding into y.z ~ O(eps / sin(phi)), degrading (ss|ss) and higher-AM ERIs
// to ~4e-13; with re-orthogonalization they match __float128 to < 1e-14.
void run_near_collinear_ph_regression(Result& res)
{
    const Tol machine_tol{1e-14, 1e-14};
    const std::array<bool, 4> unit{false, false, false, false};
    const std::vector<int> centres{0, 1, 2, 3};
    const std::array<double, 3> A{-1.7179443507189138,  1.1500627530076235,  0.0};
    const std::array<double, 3> B{ 0.0,                -1.2180815551374036,  1.6704064003278278};
    const std::array<double, 3> C{ 8.9493271864802300,  0.4635989512499417,  0.0};
    const std::array<double, 3> ij{B[0] - A[0], B[1] - A[1], B[2] - A[2]};

    for (int deriv : {0, 1}) {
        libaoint::Engine eng_s(libaoint::Operator::coulomb, 3, 0, deriv, 1e-30);
        libaoint::Engine eng_p(libaoint::Operator::coulomb, 3, 2, deriv, 1e-30);
        for (double eps : {0.0, 1e-16, 1e-14, 1e-12, 3.9896e-7, 1e-4}) {
            for (double sgn : {-1.0, 1.0}) {
                const std::array<double, 3> D{
                    C[0] + sgn * ij[0] + eps * 0.7,
                    C[1] + sgn * ij[1] - eps * 1.1,
                    C[2] + sgn * ij[2] + eps * 0.3,
                };
                for (int case_id = 0; case_id < 2; ++case_id) {
                    std::array<ShellSpec, 4> q;
                    if (case_id == 0) {
                        q = {{
                            {0, false, {13.01, 1.962, 0.4446}, {0.019685, 0.137977, 0.478148}, A},
                            {0, false, {13.01, 0.122},         {0.019685, 1.0},                B},
                            {0, false, {13.01, 1.962, 0.4446}, {0.019685, 0.137977, 0.478148}, C},
                            {0, false, {13.01, 0.122},         {0.019685, 1.0},                D},
                        }};
                    } else {
                        q = {{
                            {1, true, {1.8, 0.45}, {0.6, 0.5}, A},
                            {2, true, {0.9},       {1.0},      B},
                            {2, true, {1.1},       {1.0},      C},
                            {1, true, {1.5, 0.35}, {0.5, 0.6}, D},
                        }};
                    }
                    std::array<libaoint::Shell, 4> ms;
                    std::array<ref::Shell, 4> rs;
                    std::size_t n = 1;
                    for (std::size_t p = 0; p < 4; ++p) {
                        ms[p] = libaoint_test::make_libaoint_shell(q[p]);
                        rs[p] = ref::from_libaoint(ms[p]);
                        n *= nfunc(q[p]);
                    }
                    auto& eng = (case_id == 0) ? eng_s : eng_p;
                    const auto out = libaoint_test::copy_sets(
                        eng.compute(ms[0], ms[1], ms[2], ms[3]), n);
                    ref::Engine re(rs, unit, deriv);
                    for (unsigned t = 0; t < out.size(); ++t) {
                        double block_max = 0.0;
                        std::size_t imax = 0;
                        for (std::size_t i = 0; i < n; ++i) {
                            if (std::abs(out[t][i]) > block_max) {
                                block_max = std::abs(out[t][i]);
                                imax = i;
                            }
                        }
                        const auto derivs = deriv_coords(deriv, t, centres);
                        const double r = ref::element(re, q, unit, imax, derivs);
                        const double err = std::abs(out[t][imax] - r);
                        const double limit = machine_tol.atol + machine_tol.rtol * block_max;
                        ++res.checked;
                        res.max_abs = std::max(res.max_abs, err);
                        if (block_max > 1e-6) {
                            res.max_blockrel = std::max(res.max_blockrel, err / block_max);
                        }
                        if (err > limit) {
                            if (res.failed < 10) {
                                std::printf("  MISMATCH near-collinear PH deriv=%d eps=%.1e"
                                            " l=(%d%d|%d%d) set %u idx %zu: %.16e ref %.16e"
                                            " (err %.2e)\n",
                                            deriv, eps, q[0].l, q[1].l, q[2].l, q[3].l,
                                            t, imax, out[t][imax], r, err);
                            }
                            ++res.failed;
                        }
                    }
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
    using libaoint::BraKet;
    const int ns = quick ? 2 : 4;

    // The limits reflect the accuracy measured for libaoint (comparable to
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

    add("4c deriv0 l<=4", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 4, ns, 3, tight, r); });
    add("4c deriv1 l<=3", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 3, ns, 2, tight, r); });
    add("4c deriv2 l<=2", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 2, ns, 2, tight, r); });
    add("3c xs_xx deriv1 l<=4", [&](Result& r) { run(rng, BraKet::xs_xx, 1, 4, ns, 2, tight, r); });
    add("3c xs_xx deriv2 l<=3", [&](Result& r) { run(rng, BraKet::xs_xx, 2, 3, ns, 2, tight, r); });
    add("2c xs_xs deriv2 l<=4", [&](Result& r) { run(rng, BraKet::xs_xs, 2, 4, ns, 2, tight, r); });
    add("2c xs_xs deriv0 l<=6", [&](Result& r) { run(rng, BraKet::xs_xs, 0, 6, ns, 2, tight, r); });
    // Shell::unit() in the place of one shell of a pair, or of both pairs
    std::mt19937 unit_rng(20261228);
    const std::array<std::array<bool, 4>, 4> one_unit{{{true, false, false, false},
                                                       {false, true, false, false},
                                                       {false, false, true, false},
                                                       {false, false, false, true}}};
    const std::array<std::array<bool, 4>, 4> two_units{{{true, false, true, false},
                                                        {true, false, false, true},
                                                        {false, true, true, false},
                                                        {false, true, false, true}}};
    for (int deriv = 0; deriv <= 2; ++deriv) {
        const int lmax = 4 - deriv;
        add("4c with a unit shell deriv" + std::to_string(deriv) + " l<=" + std::to_string(lmax),
            [&](Result& r) {
                for (const auto& u : one_unit) {
                    run(unit_rng, BraKet::xx_xx, deriv, lmax, ns, 2, tight, r, false, u);
                }
            });
        add("4c with two unit shells deriv" + std::to_string(deriv) + " l<=" + std::to_string(lmax),
            [&](Result& r) {
                for (const auto& u : two_units) {
                    run(unit_rng, BraKet::xx_xx, deriv, lmax, ns, 2, tight, r, false, u);
                }
            });
    }
    add("3c xs_xx with a unit shell deriv<=2 l<=3", [&](Result& r) {
        for (int deriv = 0; deriv <= 2; ++deriv) {
            run(unit_rng, BraKet::xs_xx, deriv, 3, ns, 2, tight, r, false, one_unit[2]);
            run(unit_rng, BraKet::xs_xx, deriv, 3, ns, 2, tight, r, false, one_unit[3]);
        }
    });
    add("4c deriv2 high-AM HRR regression", [&](Result& r) { run_high_am_deriv2_regression(tight, r); });
    add("4c near-collinear PH rotation regression", [&](Result& r) { run_near_collinear_ph_regression(r); });
    if (!quick) {
        add("4c deriv0 with l=5 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 5, 1, 2, high_l, r, true); });
        add("4c deriv0 with l=6 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 0, 6, 1, 1, high_l, r, true); });
        add("4c deriv1 with l=4 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 4, 1, 2, high_l, r, true); });
        add("4c deriv1 with l=5 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 1, 5, 1, 1, high_l, r, true); });
        add("4c deriv2 with l=3 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 3, 1, 1, tight, r, true); });
        add("4c deriv2 with l=4 shells", [&](Result& r) { run(rng, BraKet::xx_xx, 2, 4, 1, 1, high_l, r, true); });
    }

    // One-body operators.  Measured errors: overlap and kinetic ~1e-15 of
    // the largest element of a shell block, nuclear ~1e-13 (the
    // interpolation error of the Boys function).  A derivative shell set
    // that is small because its contributions cancel -- above all the second
    // derivatives with respect to a distant point charge, which are sums of
    // the much larger shell-centre derivatives -- keeps that absolute error,
    // i.e. up to ~1e-11 of its own largest element.
    using libaoint::Operator;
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
    for (int deriv = 0; deriv <= 2; ++deriv) {
        add("1e with the unit shell deriv" + std::to_string(deriv) + " l<=" +
                std::to_string(libaoint::max_am(deriv)),
            [&](Result& r) {
                const int l = libaoint::max_am(deriv);
                run_1e_unit(unit_rng, Operator::overlap, deriv, l, ns1, 3, 0, one_body, r);
                run_1e_unit(unit_rng, Operator::kinetic, deriv, l, ns1, 3, 0, one_body, r);
                run_1e_unit(unit_rng, Operator::nuclear, deriv, l, ns1, 3, 2, one_body, r);
            });
    }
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
