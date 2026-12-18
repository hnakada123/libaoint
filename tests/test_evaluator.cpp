// SPDX-License-Identifier: Apache-2.0
//
// Phase 1 tests for `BasisContext`, `Workspace`, `Evaluator`, whole-matrix
// batch evaluation, and masked / atom-grouped derivative evaluation.
// Compiled in strict C++17 mode to verify C++17 public-header conformance.

#include "test_common.hpp"

#include <libaoint.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg)
{
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Ex, class Fn>
void expect_throws(Fn&& fn, const char* msg)
{
    bool caught = false;
    try {
        fn();
    } catch (const Ex&) {
        caught = true;
    } catch (...) {
    }
    expect(caught, msg);
}

struct TestMolecule {
    std::vector<libaoint::Atom> atoms;
    std::vector<libaoint::Shell> shells;
    std::vector<int> shell2atom;
    std::vector<libaoint::Shell> aux_shells;
    std::vector<int> aux_shell2atom;
};

// Build a 4-atom non-coplanar system with multiple shells per atom (s, p, d, f, g)
// mixing Cartesian and solid-harmonic representations so every center configuration
// ((AA|AA), (AB|BB), (AA|BB), (AB|CC), (AB|BC), (AB|CD)) and both PH+MD and
// Direct Rys derivative paths are exercised.
TestMolecule make_test_molecule()
{
    using libaoint::Atom;
    using libaoint::Shell;
    using libaoint::svector;

    TestMolecule m;
    m.atoms = {
        Atom{8, 0.0, 0.0, 0.15},
        Atom{6, 1.4, -0.3, -0.2},
        Atom{7, -1.2, 0.9, -0.35},
        Atom{1, 0.5, 1.6, 0.85},
    };

    auto add_sh = [&](int atom, int l, bool pure,
                      std::initializer_list<double> a,
                      std::initializer_list<double> c) {
        const auto& at = m.atoms[static_cast<std::size_t>(atom)];
        m.shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            std::array<double, 3>{{at.x, at.y, at.z}});
        m.shell2atom.push_back(atom);
    };

    // Atom 0: s (3-prim), p (2-prim), d (pure), f (pure)
    add_sh(0, 0, false, {18.0, 3.2, 0.65}, {0.18, 0.52, 0.45});
    add_sh(0, 1, false, {2.4, 0.55}, {0.45, 0.68});
    add_sh(0, 2, true, {1.15}, {1.0});
    add_sh(0, 3, true, {0.85}, {1.0});

    // Atom 1: s (2-prim), p (pure), d (Cartesian)
    add_sh(1, 0, false, {9.5, 0.48}, {0.35, 0.75});
    add_sh(1, 1, true, {1.6, 0.42}, {0.5, 0.62});
    add_sh(1, 2, false, {0.78}, {1.0});

    // Atom 2: s, d (pure), g (pure, single prim -> tests high-L Direct Rys path)
    add_sh(2, 0, false, {6.0, 0.38}, {0.4, 0.7});
    add_sh(2, 2, true, {0.92, 0.31}, {0.55, 0.58});
    add_sh(2, 4, true, {0.72}, {1.0});

    // Atom 3: two s shells + p shell
    add_sh(3, 0, false, {3.4, 0.55}, {0.38, 0.72});
    add_sh(3, 0, false, {0.19}, {1.0});
    add_sh(3, 1, false, {0.88}, {1.0});

    // Auxiliary basis (s, p, d, f, g, h fitting shells)
    auto add_aux = [&](int atom, int l, bool pure, double alpha) {
        const auto& at = m.atoms[static_cast<std::size_t>(atom)];
        m.aux_shells.emplace_back(
            svector<double>{alpha},
            svector<Shell::Contraction>{{l, pure, svector<double>{1.0}}},
            std::array<double, 3>{{at.x, at.y, at.z}});
        m.aux_shell2atom.push_back(atom);
    };
    add_aux(0, 0, false, 1.8);
    add_aux(0, 2, true, 1.1);
    add_aux(1, 1, false, 1.3);
    add_aux(1, 3, true, 0.9);
    add_aux(2, 4, true, 0.75);
    add_aux(3, 5, true, 0.65);

    return m;
}

void test_basis_context_validation()
{
    const auto mol = make_test_molecule();
    libaoint::BasisContext empty_ctx;
    expect(empty_ctx.empty() && empty_ctx.nshells() == 0 && empty_ctx.nbf() == 0 &&
               empty_ctx.max_l() == -1 && empty_ctx.natoms() == 0,
           "empty BasisContext metadata");

    libaoint::BasisContext ctx(mol.shells, mol.shell2atom);
    expect(!ctx.empty() && ctx.nshells() == static_cast<int>(mol.shells.size()),
           "BasisContext nshells");
    expect(ctx.max_l() == 4 && ctx.max_nprim() == 3 && ctx.natoms() == 4,
           "BasisContext max_l / max_nprim / natoms");

    std::size_t expected_nbf = 0;
    for (int i = 0; i < ctx.nshells(); ++i) {
        expect(ctx.shell_bf_offset(i) == expected_nbf, "shell_bf_offset");
        expect(ctx.shell_atom(i) == mol.shell2atom[static_cast<std::size_t>(i)], "shell_atom");
        expected_nbf += mol.shells[static_cast<std::size_t>(i)].size();
    }
    expect(ctx.nbf() == expected_nbf, "BasisContext nbf");

    // Flat C-array constructor
    const int am[2] = {0, 2};
    const int pure[2] = {0, 1};
    const std::size_t np[2] = {2, 1};
    const double exps[3] = {2.5, 0.5, 0.9};
    const double coefs[3] = {0.4, 0.7, 1.0};
    const double orig[6] = {0.0, 0.0, 0.0, 1.0, -0.5, 0.25};
    const int s2a[2] = {0, -1};  // second shell is a floating centre
    const auto flat_ctx =
        libaoint::BasisContext::from_flat(2, am, pure, np, exps, coefs, orig, 1, s2a);
    expect(flat_ctx.nshells() == 2 && flat_ctx.nbf() == 6 && flat_ctx.natoms() == 1 &&
               flat_ctx.shell_atom(0) == 0 && flat_ctx.shell_atom(1) == -1,
           "BasisContext::from_flat with floating centre");

    // Validation rejections
    expect_throws<std::out_of_range>([&] { (void)ctx.shell_l(-1); }, "negative shell index");
    expect_throws<std::out_of_range>(
        [&] { (void)ctx.shell_l(ctx.nshells()); }, "past-end shell index");
    expect_throws<std::invalid_argument>(
        [&] {
            std::vector<int> bad_map = {0};
            libaoint::BasisContext bad(mol.shells, bad_map);
        },
        "mismatched shell2atom length");

    libaoint::Shell general_sh;
    general_sh.alpha = {1.0};
    general_sh.contr = {{0, false, {1.0}}, {1, false, {1.0}}};
    general_sh.O = {0.0, 0.0, 0.0};
    expect_throws<std::invalid_argument>(
        [&] { libaoint::BasisContext bad({general_sh}); },
        "reject general contraction in BasisContext");
}

void test_one_body_and_matrix()
{
    const auto mol = make_test_molecule();
    const libaoint::BasisContext ctx(mol.shells, mol.shell2atom);
    const auto charges = libaoint::make_point_charges(mol.atoms);

    libaoint_test::Stats stats;
    libaoint::Workspace ws;

    // 1. Overlap, kinetic, nuclear, multipole across deriv_order = 0, 1, 2
    const std::array<libaoint::Operator, 5> ops = {
        libaoint::Operator::overlap,
        libaoint::Operator::kinetic,
        libaoint::Operator::nuclear,
        libaoint::Operator::erf_nuclear,
        libaoint::Operator::emultipole2,
    };

    for (const auto op : ops) {
        for (int deriv = 0; deriv <= 2; ++deriv) {
            libaoint::Engine eng(op, ctx.max_nprim(), ctx.max_l(), deriv);
            libaoint::Evaluator ev(ctx, op, deriv);
            if (op == libaoint::Operator::nuclear) {
                eng.set_params(charges);
                ev.set_params(charges);
            } else if (op == libaoint::Operator::erf_nuclear) {
                eng.set_params(std::make_tuple(0.45, charges));
                ev.set_params(std::make_tuple(0.45, charges));
            } else if (op == libaoint::Operator::emultipole2) {
                const std::array<double, 3> orig{{0.2, -0.1, 0.3}};
                eng.set_params(orig);
                ev.set_params(orig);
            }

            expect(ev.nshellsets() == eng.nshellsets(), "1e nshellsets match Engine");
            std::vector<double> buf(ev.max_buffer_size());

            for (int i = 0; i < ctx.nshells(); i += 2) {
                for (int j = 0; j <= i; j += 3) {
                    const auto& ref = eng.compute(ctx.shell(i), ctx.shell(j));
                    ev.compute1(i, j, buf.data(), ws);
                    const std::size_t sz = ev.shellset_size(i, j);
                    for (std::size_t s = 0; s < ev.nshellsets(); ++s) {
                        for (std::size_t m = 0; m < sz; ++m) {
                            stats.check(buf[s * sz + m], ref[s][m], 1e-14, 1e-14,
                                        "1e compute1 vs Engine");
                        }
                    }
                }
            }
        }
    }

    // 2. Compact nuclear d2 layout (21 + 24 * ncharges vs quadratic full layout)
    {
        libaoint::Evaluator ev(ctx, libaoint::Operator::nuclear, 2, 0.0, charges);
        expect(ev.ncompact_shellsets() == 21 + 24 * charges.size(),
               "nuclear d2 compact set count");
        expect(ev.ncompact_shellsets() < ev.nshellsets(),
               "compact set count smaller than full quadratic set count");
        const std::size_t sz = ev.shellset_size(1, 2);
        std::vector<double> compact_buf(ev.ncompact_shellsets() * sz);
        std::vector<double> full_buf(ev.nshellsets() * sz);
        ev.compute1_compact(1, 2, compact_buf.data(), ws);
        ev.compute1(1, 2, full_buf.data(), ws);
        // First 21 sets are the 6x6 upper triangle over (A_x..B_z) in both layouts
        for (std::size_t m = 0; m < sz; ++m) {
            stats.check(compact_buf[m], full_buf[m], 1e-15, 1e-15,
                        "compact d2 A_x A_x block");
        }
    }

    // 3. Whole-matrix compute_matrix (symmetric 1e + multi-component + cross-basis + 2c DF)
    {
        libaoint::Evaluator ev_s(ctx, libaoint::Operator::overlap, 0);
        std::vector<double> S(ctx.nbf() * ctx.nbf(), -999.0);
        ev_s.compute_matrix(S.data(), ws);

        libaoint::Engine eng_s(libaoint::Operator::overlap, ctx.max_nprim(), ctx.max_l(), 0);
        for (int i = 0; i < ctx.nshells(); ++i) {
            for (int j = 0; j < ctx.nshells(); ++j) {
                const auto& ref = eng_s.compute(ctx.shell(i), ctx.shell(j));
                const std::size_t ni = ctx.shell_size(i), nj = ctx.shell_size(j);
                const std::size_t oi = ctx.shell_bf_offset(i), oj = ctx.shell_bf_offset(j);
                for (std::size_t a = 0; a < ni; ++a) {
                    for (std::size_t b = 0; b < nj; ++b) {
                        stats.check(S[(oi + a) * ctx.nbf() + (oj + b)], ref[0][a * nj + b],
                                    1e-14, 1e-14, "compute_matrix overlap");
                    }
                }
            }
        }

        // Cross-basis overlap matrix <obs | aux_subset>
        std::vector<libaoint::Shell> aux_sub(mol.aux_shells.begin(), mol.aux_shells.begin() + 4);
        const libaoint::BasisContext aux_ctx(aux_sub);
        libaoint::Evaluator ev_cross(ctx, aux_ctx, libaoint::Operator::overlap, 0);
        std::vector<double> S_cross(ctx.nbf() * aux_ctx.nbf(), 0.0);
        ev_cross.compute_matrix(S_cross.data(), ws);
        for (int i = 0; i < ctx.nshells(); ++i) {
            for (int p = 0; p < aux_ctx.nshells(); ++p) {
                const auto& ref = eng_s.compute(ctx.shell(i), aux_ctx.shell(p));
                const std::size_t ni = ctx.shell_size(i), np = aux_ctx.shell_size(p);
                const std::size_t oi = ctx.shell_bf_offset(i), opf = aux_ctx.shell_bf_offset(p);
                for (std::size_t a = 0; a < ni; ++a) {
                    for (std::size_t b = 0; b < np; ++b) {
                        stats.check(S_cross[(oi + a) * aux_ctx.nbf() + (opf + b)],
                                    ref[0][a * np + b], 1e-14, 1e-14, "cross-basis matrix");
                    }
                }
            }
        }
    }

    stats.report("Phase 1: 1-body & compute_matrix");
    expect(stats.failed == 0, "1-body & compute_matrix zero mismatches");
}

void test_two_body_and_df()
{
    const auto mol = make_test_molecule();
    const libaoint::BasisContext obs(mol.shells, mol.shell2atom);
    const libaoint::BasisContext aux(mol.aux_shells, mol.aux_shell2atom);

    libaoint_test::Stats stats;
    libaoint::Workspace ws;

    // 4-center d0, d1, d2 (including RSH erf/erfc and Yukawa)
    for (int deriv = 0; deriv <= 2; ++deriv) {
        libaoint::Engine eng(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(),
                             deriv, 0.0);
        libaoint::Evaluator ev(obs, libaoint::Operator::coulomb, deriv, 0.0);
        std::vector<double> buf(ev.max_buffer_size());

        const std::array<std::array<int, 4>, 4> samples = {{
            {{0, 1, 4, 5}},
            {{2, 3, 6, 8}},
            {{9, 1, 2, 10}},  // g-shell quartet (l=4) through d0/d1/d2!
            {{3, 3, 8, 12}},
        }};
        for (const auto& q : samples) {
            const auto& ref = eng.compute(
                obs.shell(q[0]), obs.shell(q[1]), obs.shell(q[2]), obs.shell(q[3]));
            const bool nz = ev.compute2(q[0], q[1], q[2], q[3], buf.data(), ws);
            expect(nz, "unscreened 4c compute2 returns true");
            const std::size_t sz = ev.shellset_size(q[0], q[1], q[2], q[3]);
            for (std::size_t s = 0; s < ev.nshellsets(); ++s) {
                for (std::size_t m = 0; m < sz; ++m) {
                    stats.check(buf[s * sz + m], ref[s][m], 1e-13, 1e-13,
                                "4c compute2 vs Engine");
                }
            }
        }
    }

    // Dual-basis 3-center DF (xs_xx and xx_xs, d0 & d1, including l=5 fitting shell!)
    for (int deriv = 0; deriv <= 1; ++deriv) {
        const int max_l_all = std::max(obs.max_l(), aux.max_l());
        libaoint::Engine eng_xs(libaoint::Operator::coulomb, obs.max_nprim(), max_l_all,
                                deriv, 0.0, libaoint::Engine::default_parameters{},
                                libaoint::BraKet::xs_xx);
        libaoint::Evaluator ev_xs(aux, obs, libaoint::Operator::coulomb, deriv, 0.0,
                                  libaoint::Engine::default_parameters{}, libaoint::BraKet::xs_xx);
        std::vector<double> buf(ev_xs.max_buffer_size());

        for (int p : {0, 3, 5}) {
            for (int i : {0, 2, 9}) {
                for (int j : {1, 5}) {
                    const auto& ref =
                        eng_xs.compute(aux.shell(p), obs.shell(i), obs.shell(j));
                    const bool nz = ev_xs.compute3c(p, i, j, buf.data(), ws);
                    expect(nz, "3c compute3c returns true");
                    const std::size_t sz = ev_xs.shellset_size(p, i, j);
                    for (std::size_t s = 0; s < ev_xs.nshellsets(); ++s) {
                        for (std::size_t m = 0; m < sz; ++m) {
                            stats.check(buf[s * sz + m], ref[s][m], 1e-13, 1e-13,
                                        "3c xs_xx vs Engine");
                        }
                    }
                }
            }
        }

        // 2-center DF (xs_xs)
        libaoint::Engine eng_2c(libaoint::Operator::coulomb, aux.max_nprim(), aux.max_l(),
                                deriv, 0.0, libaoint::Engine::default_parameters{},
                                libaoint::BraKet::xs_xs);
        libaoint::Evaluator ev_2c(aux, libaoint::Operator::coulomb, deriv, 0.0,
                                  libaoint::Engine::default_parameters{}, libaoint::BraKet::xs_xs);
        std::vector<double> buf2(ev_2c.max_buffer_size());
        for (int p = 0; p < aux.nshells(); ++p) {
            for (int q = 0; q <= p; ++q) {
                const auto& ref = eng_2c.compute(aux.shell(p), aux.shell(q));
                const bool nz = ev_2c.compute2c(p, q, buf2.data(), ws);
                expect(nz, "2c compute2c returns true");
                const std::size_t sz = ev_2c.shellset_size(p, q);
                for (std::size_t s = 0; s < ev_2c.nshellsets(); ++s) {
                    for (std::size_t m = 0; m < sz; ++m) {
                        stats.check(buf2[s * sz + m], ref[s][m], 1e-13, 1e-13,
                                    "2c xs_xs vs Engine");
                    }
                }
            }
        }
    }

    stats.report("Phase 1: 2-body 4c / 3c DF / 2c DF");
    expect(stats.failed == 0, "2-body 4c/3c/2c zero mismatches");
}

void test_masked_and_atom_grouped_derivatives()
{
    const auto mol = make_test_molecule();
    const libaoint::BasisContext obs(mol.shells, mol.shell2atom);

    libaoint::Engine eng1(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 1, 0.0);
    libaoint::Evaluator ev1(obs, libaoint::Operator::coulomb, 1, 0.0);
    libaoint::Workspace ws;
    libaoint_test::Stats stats;

    // 1. (AA|AA): all 4 shells on Atom 0 -> skipped completely
    {
        const auto plan = ev1.plan_deriv1_atoms(0, 1, 2, 3);
        expect(plan.group_count == 1 && plan.active_axes == 0,
               "(AA|AA) plan has group_count == 1 and active_axes == 0");
        std::array<double*, 3> dummy{nullptr, nullptr, nullptr};
        expect(!ev1.compute_deriv1_atoms(0, 1, 2, 3, plan, dummy.data(), ws),
               "(AA|AA) compute_deriv1_atoms skips evaluation");
    }

    // 2. Test representative multi-atom configurations + partial axis_masks!
    //   - (AB|BB): shells (4 [atom 1], 0 [atom 0], 1 [atom 0], 2 [atom 0]) -> 1 vs 3 slots!
    //   - (BA|BB): shells (0 [atom 0], 5 [atom 1], 2 [atom 0], 3 [atom 0])
    //   - (AA|BB): shells (0 [atom 0], 2 [atom 0], 4 [atom 1], 6 [atom 1]) -> 2 vs 2 slots!
    //   - (AB|AB): shells (1 [atom 0], 5 [atom 1], 2 [atom 0], 6 [atom 1])
    //   - (AB|CC): shells (1 [atom 0], 5 [atom 1], 7 [atom 2], 9 [atom 2]) -> includes g-shell!
    //   - (AB|BC): shells (2 [atom 0], 5 [atom 1], 6 [atom 1], 8 [atom 2])
    //   - (AB|CD): shells (3 [atom 0], 5 [atom 1], 9 [atom 2], 12 [atom 3]) -> f, p, g, p
    const std::array<std::array<int, 4>, 7> configs = {{
        {{4, 0, 1, 2}},
        {{0, 5, 2, 3}},
        {{0, 2, 4, 6}},
        {{1, 5, 2, 6}},
        {{1, 5, 7, 9}},
        {{2, 5, 6, 8}},
        {{3, 5, 9, 12}},
    }};

    const std::array<std::uint8_t, 4> axis_masks = {0x07u, 0x01u, 0x02u, 0x05u};

    for (const auto& q : configs) {
        const auto& ref = eng1.compute(
            obs.shell(q[0]), obs.shell(q[1]), obs.shell(q[2]), obs.shell(q[3]));
        const std::size_t sz = ev1.shellset_size(q[0], q[1], q[2], q[3]);

        // Reference per-atom nuclear derivative shell sets summed from all 4 slots
        std::array<std::array<std::vector<double>, 3>, 4> ref_atom;
        for (int a = 0; a < 4; ++a) {
            for (int ax = 0; ax < 3; ++ax) {
                ref_atom[static_cast<std::size_t>(a)][static_cast<std::size_t>(ax)].assign(sz, 0.0);
            }
        }
        for (int pos = 0; pos < 4; ++pos) {
            const int atom = obs.shell_atom(q[static_cast<std::size_t>(pos)]);
            for (int ax = 0; ax < 3; ++ax) {
                auto& dst = ref_atom[static_cast<std::size_t>(atom)][static_cast<std::size_t>(ax)];
                const double* src = ref[static_cast<std::size_t>(3 * pos + ax)];
                for (std::size_t m = 0; m < sz; ++m) dst[m] += src[m];
            }
        }

        for (const std::uint8_t amask : axis_masks) {
            const auto plan = ev1.plan_deriv1_atoms(q[0], q[1], q[2], q[3], amask);
            expect(plan.group_count >= 2 && plan.skipped_group >= 0 &&
                       plan.skipped_group < plan.group_count,
                   "valid multi-atom QuartetAtomPlan");

            std::vector<double> storage(
                static_cast<std::size_t>(3 * plan.group_count) * sz, -777.0);
            std::array<double*, 12> group_ptrs{};
            for (int g = 0; g < plan.group_count; ++g) {
                if (g == plan.skipped_group) continue;
                for (int ax = 0; ax < 3; ++ax) {
                    if (amask & (1u << ax)) {
                        group_ptrs[static_cast<std::size_t>(3 * g + ax)] =
                            storage.data() + static_cast<std::size_t>(3 * g + ax) * sz;
                    }
                }
            }

            const bool ok = ev1.compute_deriv1_atoms(
                q[0], q[1], q[2], q[3], plan, group_ptrs.data(), ws);
            expect(ok, "compute_deriv1_atoms returned true");

            // Reconstruct all 4 atoms (recovering skipped_group by -sum) and check!
            std::array<std::array<std::vector<double>, 3>, 4> got_atom;
            for (int a = 0; a < 4; ++a) {
                for (int ax = 0; ax < 3; ++ax) {
                    got_atom[static_cast<std::size_t>(a)][static_cast<std::size_t>(ax)].assign(
                        sz, 0.0);
                }
            }
            const int skipped_atom =
                plan.atom_of_group[static_cast<std::size_t>(plan.skipped_group)];
            for (int g = 0; g < plan.group_count; ++g) {
                if (g == plan.skipped_group) continue;
                const int atom = plan.atom_of_group[static_cast<std::size_t>(g)];
                for (int ax = 0; ax < 3; ++ax) {
                    if ((amask & (1u << ax)) == 0) continue;
                    const double* gbuf = group_ptrs[static_cast<std::size_t>(3 * g + ax)];
                    for (std::size_t m = 0; m < sz; ++m) {
                        got_atom[static_cast<std::size_t>(atom)][static_cast<std::size_t>(ax)][m] +=
                            gbuf[m];
                        got_atom[static_cast<std::size_t>(skipped_atom)]
                                [static_cast<std::size_t>(ax)][m] -= gbuf[m];
                    }
                }
            }

            for (int a = 0; a < 4; ++a) {
                for (int ax = 0; ax < 3; ++ax) {
                    if ((amask & (1u << ax)) == 0) continue;
                    for (std::size_t m = 0; m < sz; ++m) {
                        stats.check(
                            got_atom[static_cast<std::size_t>(a)][static_cast<std::size_t>(ax)][m],
                            ref_atom[static_cast<std::size_t>(a)][static_cast<std::size_t>(ax)][m],
                            1e-12, 1e-12, "compute_deriv1_atoms vs Engine sum");
                    }
                }
            }
        }

        // Also test slot-level compute_deriv1_masked (all 4 centres on z-axis only,
        // and single-centre mask 0b0101 on x+z)
        {
            std::vector<double> z_buf(4 * sz, -123.0);
            std::array<double*, 12> slot_ptrs{};
            for (int c = 0; c < 4; ++c) {
                slot_ptrs[static_cast<std::size_t>(3 * c + 2)] =
                    z_buf.data() + static_cast<std::size_t>(c) * sz;
            }
            expect(ev1.compute_deriv1_masked(q[0], q[1], q[2], q[3], 0xFu, slot_ptrs, ws),
                   "compute_deriv1_masked 4-centre z-only");
            for (int c = 0; c < 4; ++c) {
                for (std::size_t m = 0; m < sz; ++m) {
                    stats.check(z_buf[static_cast<std::size_t>(c) * sz + m],
                                ref[static_cast<std::size_t>(3 * c + 2)][m],
                                1e-12, 1e-12, "compute_deriv1_masked z-only");
                }
            }
        }
    }

    // 3. Slot-pair masked 2nd derivatives (`compute_deriv2_masked`)
    {
        libaoint::Engine eng2(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 2, 0.0);
        libaoint::Evaluator ev2(obs, libaoint::Operator::coulomb, 2, 0.0);
        const auto& ref2 = eng2.compute(obs.shell(2), obs.shell(5), obs.shell(9), obs.shell(1));
        const std::size_t sz = ev2.shellset_size(2, 5, 9, 1);

        // Request only centres 0 and 2 (`eval_center_mask = 0b0101`), diagonal & cross x/z
        std::vector<double> blk00(sz, -1.0), blk02(sz, -1.0);
        std::array<double*, 144> ptrs2{};
        ptrs2[0 * 12 + 0] = blk00.data();  // d^2 / dA_x^2 (tri_index(12, 0, 0) = 0)
        ptrs2[0 * 12 + 8] = blk02.data();  // d^2 / dA_x dC_z (tri_index(12, 0, 8) = 8)
        expect(ev2.compute_deriv2_masked(2, 5, 9, 1, 0b0101u, ptrs2, ws),
               "compute_deriv2_masked subset");
        for (std::size_t m = 0; m < sz; ++m) {
            stats.check(blk00[m], ref2[0][m], 1e-11, 1e-11, "deriv2_masked (Ax, Ax)");
            stats.check(blk02[m], ref2[8][m], 1e-11, 1e-11, "deriv2_masked (Ax, Cz)");
        }

        // 4. Atom-grouped 2nd derivatives (`plan_deriv2_atoms` / `compute_deriv2_atoms`)
        // across 1-atom, 2-atom, 3-atom, and 4-atom quartets, both unscreened and
        // with per-block SchwarzBounds screening (verifying zero false omissions).
        const libaoint::SchwarzBounds sb2(obs, libaoint::Operator::coulomb, 2);
        const std::array<std::array<int, 4>, 5> d2_quartets{{
            {0, 1, 0, 1},  // 1-atom (AA|AA) -> vanishes
            {0, 1, 3, 4},  // 2-atom (AA|BB)
            {0, 1, 0, 4},  // 2-atom (AA|AB) -> 3 slots on A, 1 on B
            {0, 2, 4, 7},  // 3-atom (AA|BC)
            {2, 5, 8, 10}, // 4-atom (AB|CD)
        }};
        auto tri12 = [](int p, int q) {
            if (p > q) std::swap(p, q);
            return p * 12 - p * (p - 1) / 2 + (q - p);
        };
        for (const auto& q : d2_quartets) {
            const std::size_t qsz = ev2.shellset_size(q[0], q[1], q[2], q[3]);
            const auto& full_ref =
                eng2.compute(obs.shell(q[0]), obs.shell(q[1]), obs.shell(q[2]), obs.shell(q[3]));

            const int nat = obs.natoms();
            const int ndof = 3 * nat;
            std::vector<std::vector<double>> ref_hess(
                static_cast<std::size_t>(ndof * ndof), std::vector<double>(qsz, 0.0));
            const std::array<int, 4> q_at{
                obs.shell_atom(q[0]), obs.shell_atom(q[1]),
                obs.shell_atom(q[2]), obs.shell_atom(q[3]),
            };
            for (int c1 = 0; c1 < 4; ++c1) {
                for (int a1 = 0; a1 < 3; ++a1) {
                    const int A1 = 3 * q_at[static_cast<std::size_t>(c1)] + a1;
                    for (int c2 = 0; c2 < 4; ++c2) {
                        for (int a2 = 0; a2 < 3; ++a2) {
                            const int A2 = 3 * q_at[static_cast<std::size_t>(c2)] + a2;
                            const int tidx = tri12(3 * c1 + a1, 3 * c2 + a2);
                            for (std::size_t m = 0; m < qsz; ++m) {
                                ref_hess[static_cast<std::size_t>(A1 * ndof + A2)][m] +=
                                    full_ref[static_cast<std::size_t>(tidx)][m];
                            }
                        }
                    }
                }
            }

            const auto plan = ev2.plan_deriv2_atoms(q[0], q[1], q[2], q[3]);
            if (q_at[0] == q_at[1] && q_at[1] == q_at[2] && q_at[2] == q_at[3]) {
                expect(plan.group_count == 1 && !plan.any_active,
                       "1-centre quartet deriv2 plan inactive");
                std::array<double*, 144> empty_ptrs{};
                expect(!ev2.compute_deriv2_atoms(q[0], q[1], q[2], q[3], plan, empty_ptrs, ws),
                       "1-centre quartet compute_deriv2_atoms returns false");
                continue;
            }

            std::vector<double> gbuf(144 * qsz, 0.0);
            std::array<double*, 144> gptrs{};
            const int ncoord = 3 * plan.group_count;
            for (int p = 0; p < ncoord; ++p) {
                for (int r = p; r < ncoord; ++r) {
                    if (plan.is_block_active(p, r)) {
                        gptrs[static_cast<std::size_t>(p * 12 + r)] =
                            gbuf.data() + static_cast<std::size_t>(p * 12 + r) * qsz;
                    }
                }
            }
            expect(ev2.compute_deriv2_atoms(q[0], q[1], q[2], q[3], plan, gptrs, ws),
                   "compute_deriv2_atoms active quartet");

            // Reconstruct full group Hessian including `skipped_group` via translational invariance.
            std::vector<std::vector<double>> grp_hess(
                static_cast<std::size_t>(ncoord * ncoord), std::vector<double>(qsz, 0.0));
            for (int p = 0; p < ncoord; ++p) {
                if ((p / 3) == plan.skipped_group) continue;
                for (int r = p; r < ncoord; ++r) {
                    if ((r / 3) == plan.skipped_group) continue;
                    const double* src = gptrs[static_cast<std::size_t>(p * 12 + r)];
                    if (src == nullptr) continue;
                    for (std::size_t m = 0; m < qsz; ++m) {
                        grp_hess[static_cast<std::size_t>(p * ncoord + r)][m] = src[m];
                        grp_hess[static_cast<std::size_t>(r * ncoord + p)][m] = src[m];
                    }
                }
            }
            const int S = plan.skipped_group;
            for (int g = 0; g < plan.group_count; ++g) {
                if (g == S) continue;
                for (int a1 = 0; a1 < 3; ++a1) {
                    const int p = 3 * g + a1;
                    for (int a2 = 0; a2 < 3; ++a2) {
                        const int sp = 3 * S + a2;
                        for (int h = 0; h < plan.group_count; ++h) {
                            if (h == S) continue;
                            const int hp = 3 * h + a2;
                            for (std::size_t m = 0; m < qsz; ++m) {
                                grp_hess[static_cast<std::size_t>(p * ncoord + sp)][m] -=
                                    grp_hess[static_cast<std::size_t>(p * ncoord + hp)][m];
                            }
                        }
                        grp_hess[static_cast<std::size_t>(sp * ncoord + p)] =
                            grp_hess[static_cast<std::size_t>(p * ncoord + sp)];
                    }
                }
            }
            for (int a1 = 0; a1 < 3; ++a1) {
                for (int a2 = 0; a2 < 3; ++a2) {
                    const int s1 = 3 * S + a1;
                    const int s2 = 3 * S + a2;
                    for (int g = 0; g < plan.group_count; ++g) {
                        if (g == S) continue;
                        const int gp = 3 * g + a1;
                        for (std::size_t m = 0; m < qsz; ++m) {
                            grp_hess[static_cast<std::size_t>(s1 * ncoord + s2)][m] -=
                                grp_hess[static_cast<std::size_t>(gp * ncoord + s2)][m];
                        }
                    }
                }
            }

            std::vector<std::vector<double>> got_hess(
                static_cast<std::size_t>(ndof * ndof), std::vector<double>(qsz, 0.0));
            for (int g1 = 0; g1 < plan.group_count; ++g1) {
                const int at1 = plan.atom_of_group[static_cast<std::size_t>(g1)];
                for (int g2 = 0; g2 < plan.group_count; ++g2) {
                    const int at2 = plan.atom_of_group[static_cast<std::size_t>(g2)];
                    for (int a1 = 0; a1 < 3; ++a1) {
                        for (int a2 = 0; a2 < 3; ++a2) {
                            const int A1 = 3 * at1 + a1;
                            const int A2 = 3 * at2 + a2;
                            const int P1 = 3 * g1 + a1;
                            const int P2 = 3 * g2 + a2;
                            for (std::size_t m = 0; m < qsz; ++m) {
                                got_hess[static_cast<std::size_t>(A1 * ndof + A2)][m] +=
                                    grp_hess[static_cast<std::size_t>(P1 * ncoord + P2)][m];
                            }
                        }
                    }
                }
            }

            for (int d1 = 0; d1 < ndof; ++d1) {
                for (int d2 = 0; d2 < ndof; ++d2) {
                    for (std::size_t m = 0; m < qsz; ++m) {
                        stats.check(got_hess[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                    ref_hess[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                    1e-11, 1e-11, "compute_deriv2_atoms exact Hessian match");
                    }
                }
            }

            // Test screened plan with threshold = 1e-3: verify error < threshold everywhere.
            constexpr double tau = 1.0e-3;
            const auto splan = ev2.plan_deriv2_atoms(q[0], q[1], q[2], q[3], &sb2, tau, 1.0);
            std::fill(gbuf.begin(), gbuf.end(), 0.0);
            gptrs.fill(nullptr);
            for (int p = 0; p < ncoord; ++p) {
                for (int r = p; r < ncoord; ++r) {
                    if (splan.is_block_active(p, r)) {
                        gptrs[static_cast<std::size_t>(p * 12 + r)] =
                            gbuf.data() + static_cast<std::size_t>(p * 12 + r) * qsz;
                    }
                }
            }
            if (splan.any_active) {
                ev2.compute_deriv2_atoms(q[0], q[1], q[2], q[3], splan, gptrs, ws);
            }
            std::vector<std::vector<double>> sgrp_hess(
                static_cast<std::size_t>(ncoord * ncoord), std::vector<double>(qsz, 0.0));
            for (int p = 0; p < ncoord; ++p) {
                if ((p / 3) == splan.skipped_group) continue;
                for (int r = p; r < ncoord; ++r) {
                    if ((r / 3) == splan.skipped_group) continue;
                    const double* src = gptrs[static_cast<std::size_t>(p * 12 + r)];
                    if (src == nullptr) continue;
                    for (std::size_t m = 0; m < qsz; ++m) {
                        sgrp_hess[static_cast<std::size_t>(p * ncoord + r)][m] = src[m];
                        sgrp_hess[static_cast<std::size_t>(r * ncoord + p)][m] = src[m];
                    }
                }
            }
            const int sS = splan.skipped_group;
            for (int g = 0; g < splan.group_count; ++g) {
                if (g == sS) continue;
                for (int a1 = 0; a1 < 3; ++a1) {
                    const int p = 3 * g + a1;
                    for (int a2 = 0; a2 < 3; ++a2) {
                        const int sp = 3 * sS + a2;
                        for (int h = 0; h < splan.group_count; ++h) {
                            if (h == sS) continue;
                            const int hp = 3 * h + a2;
                            for (std::size_t m = 0; m < qsz; ++m) {
                                sgrp_hess[static_cast<std::size_t>(p * ncoord + sp)][m] -=
                                    sgrp_hess[static_cast<std::size_t>(p * ncoord + hp)][m];
                            }
                        }
                        sgrp_hess[static_cast<std::size_t>(sp * ncoord + p)] =
                            sgrp_hess[static_cast<std::size_t>(p * ncoord + sp)];
                    }
                }
            }
            for (int a1 = 0; a1 < 3; ++a1) {
                for (int a2 = 0; a2 < 3; ++a2) {
                    const int s1 = 3 * sS + a1;
                    const int s2 = 3 * sS + a2;
                    for (int g = 0; g < splan.group_count; ++g) {
                        if (g == sS) continue;
                        const int gp = 3 * g + a1;
                        for (std::size_t m = 0; m < qsz; ++m) {
                            sgrp_hess[static_cast<std::size_t>(s1 * ncoord + s2)][m] -=
                                sgrp_hess[static_cast<std::size_t>(gp * ncoord + s2)][m];
                        }
                    }
                }
            }
            std::vector<std::vector<double>> sgot_hess(
                static_cast<std::size_t>(ndof * ndof), std::vector<double>(qsz, 0.0));
            for (int g1 = 0; g1 < splan.group_count; ++g1) {
                const int at1 = splan.atom_of_group[static_cast<std::size_t>(g1)];
                for (int g2 = 0; g2 < splan.group_count; ++g2) {
                    const int at2 = splan.atom_of_group[static_cast<std::size_t>(g2)];
                    for (int a1 = 0; a1 < 3; ++a1) {
                        for (int a2 = 0; a2 < 3; ++a2) {
                            const int A1 = 3 * at1 + a1;
                            const int A2 = 3 * at2 + a2;
                            const int P1 = 3 * g1 + a1;
                            const int P2 = 3 * g2 + a2;
                            for (std::size_t m = 0; m < qsz; ++m) {
                                sgot_hess[static_cast<std::size_t>(A1 * ndof + A2)][m] +=
                                    sgrp_hess[static_cast<std::size_t>(P1 * ncoord + P2)][m];
                            }
                        }
                    }
                }
            }
            for (int d1 = 0; d1 < ndof; ++d1) {
                for (int d2 = 0; d2 < ndof; ++d2) {
                    for (std::size_t m = 0; m < qsz; ++m) {
                        const double err = std::abs(
                            sgot_hess[static_cast<std::size_t>(d1 * ndof + d2)][m] -
                            ref_hess[static_cast<std::size_t>(d1 * ndof + d2)][m]);
                        expect(err < tau + 1e-12,
                               "screened compute_deriv2_atoms zero false omissions");
                    }
                }
            }
        }
    }

    stats.report("Phase 1: masked & atom-grouped d1/d2");
    expect(stats.failed == 0, "masked & atom-grouped d1/d2 zero mismatches");
}

void test_multithreaded_shared_evaluator()
{
    const auto mol = make_test_molecule();
    const libaoint::BasisContext obs(mol.shells, mol.shell2atom);
    const libaoint::Evaluator ev(obs, libaoint::Operator::coulomb, 1, 0.0);

    // Serial reference of contracted pseudo-energy sum per shell i
    std::vector<double> ref_sums(static_cast<std::size_t>(obs.nshells()), 0.0);
    {
        libaoint::Workspace ws;
        std::vector<double> buf(ev.max_buffer_size());
        for (int i = 0; i < obs.nshells(); ++i) {
            double acc = 0.0;
            for (int j = 0; j <= i; ++j) {
                const auto plan = ev.plan_deriv1_atoms(i, j, (i + 3) % obs.nshells(), j);
                if (plan.group_count <= 1) continue;
                std::array<double*, 12> ptrs{};
                for (int g = 0; g < plan.group_count; ++g) {
                    if (g == plan.skipped_group) continue;
                    for (int ax = 0; ax < 3; ++ax) {
                        ptrs[static_cast<std::size_t>(3 * g + ax)] =
                            buf.data() +
                            static_cast<std::size_t>(3 * g + ax) * ev.max_shellset_size();
                    }
                }
                const int k = (i + 3) % obs.nshells();
                const std::size_t sz = ev.shellset_size(i, j, k, j);
                if (ev.compute_deriv1_atoms(i, j, k, j, plan, ptrs.data(), ws)) {
                    for (int g = 0; g < plan.group_count; ++g) {
                        if (g == plan.skipped_group) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            const double* p = ptrs[static_cast<std::size_t>(3 * g + ax)];
                            for (std::size_t m = 0; m < sz; ++m) {
                                acc += (ax + 1) * (g + 1) * p[m];
                            }
                        }
                    }
                }
            }
            ref_sums[static_cast<std::size_t>(i)] = acc;
        }
    }

    // 4 threads sharing `const Evaluator& ev`, also interleaving `libaoint::Engine`
    // calls on the same thread to verify disjoint UID spaces in PrimitivePairCache.
    std::vector<double> mt_sums(static_cast<std::size_t>(obs.nshells()), 0.0);
    constexpr int kThreads = 4;
    std::vector<std::thread> threads;
    for (int tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid] {
            libaoint::Workspace ws;
            libaoint::Engine local_eng(libaoint::Operator::coulomb, obs.max_nprim(), obs.max_l(), 0);
            std::vector<double> buf(ev.max_buffer_size());
            for (int i = tid; i < obs.nshells(); i += kThreads) {
                // Interleave an Engine::compute call with a freshly moved Shell
                libaoint::Shell other_sh = obs.shell(0);
                other_sh.move({0.1 * (tid + 1), -0.2, 0.3});
                (void)local_eng.compute(other_sh, obs.shell(1), other_sh, obs.shell(1));

                double acc = 0.0;
                for (int j = 0; j <= i; ++j) {
                    const int k = (i + 3) % obs.nshells();
                    const auto plan = ev.plan_deriv1_atoms(i, j, k, j);
                    if (plan.group_count <= 1) continue;
                    std::array<double*, 12> ptrs{};
                    for (int g = 0; g < plan.group_count; ++g) {
                        if (g == plan.skipped_group) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            ptrs[static_cast<std::size_t>(3 * g + ax)] =
                                buf.data() +
                                static_cast<std::size_t>(3 * g + ax) * ev.max_shellset_size();
                        }
                    }
                    const std::size_t sz = ev.shellset_size(i, j, k, j);
                    if (ev.compute_deriv1_atoms(i, j, k, j, plan, ptrs.data(), ws)) {
                        for (int g = 0; g < plan.group_count; ++g) {
                            if (g == plan.skipped_group) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                const double* p = ptrs[static_cast<std::size_t>(3 * g + ax)];
                                for (std::size_t m = 0; m < sz; ++m) {
                                    acc += (ax + 1) * (g + 1) * p[m];
                                }
                            }
                        }
                    }
                }
                mt_sums[static_cast<std::size_t>(i)] = acc;
            }
        });
    }
    for (auto& t : threads) t.join();

    libaoint_test::Stats stats;
    for (std::size_t i = 0; i < ref_sums.size(); ++i) {
        stats.check(mt_sums[i], ref_sums[i], 0.0, 0.0, "MT bitwise match");
    }
    stats.report("Phase 1: 4-thread shared const Evaluator");
    expect(stats.failed == 0, "4-thread shared const Evaluator bitwise match");
}

void test_block_slices_screening_cache_and_64bit_uids()
{
    using namespace libaoint;

    const auto mol = make_test_molecule();
    const BasisContext obs(mol.shells, mol.shell2atom);
    const BasisContext aux(mol.aux_shells, mol.aux_shell2atom);
    Workspace ws;
    libaoint_test::Stats stats;

    // 1. BasisContext::shell_range_nbf validation and sums
    expect(obs.shell_range_nbf(0, 0) == 0, "empty shell_range_nbf(0, 0)");
    expect(obs.shell_range_nbf(obs.nshells(), obs.nshells()) == 0,
           "empty shell_range_nbf(nsh, nsh)");
    expect(obs.shell_range_nbf(0, obs.nshells()) == obs.nbf(),
           "full shell_range_nbf == nbf()");
    expect_throws<std::out_of_range>(
        [&] { (void)obs.shell_range_nbf(-1, 2); }, "shell_range_nbf negative begin");
    expect_throws<std::out_of_range>(
        [&] { (void)obs.shell_range_nbf(4, 3); }, "shell_range_nbf begin > end");
    expect_throws<std::out_of_range>(
        [&] { (void)obs.shell_range_nbf(0, obs.nshells() + 1); },
        "shell_range_nbf end > nshells");

    // 2. compute_matrix_block: symmetric multi-component (emultipole2, 10 comps),
    //    asymmetric (opVop, 4 comps), cross-basis, and screened 2-centre DF
    {
        const auto charges = make_point_charges(mol.atoms);
        for (Operator op : {Operator::emultipole2, Operator::opVop}) {
            Evaluator ev = (op == Operator::opVop)
                               ? Evaluator(obs, op, 0, 0.0, charges)
                               : Evaluator(obs, op, 0, 0.0, std::array<double, 3>{{0.2, -0.1, 0.3}});
            const std::size_t nbf = obs.nbf();
            const std::size_t ncomp = ev.nshellsets();
            std::vector<double> full(ncomp * nbf * nbf, -99.0);
            ev.compute_matrix(full.data(), ws);

            // Test partially overlapping, diagonal, and disjoint shell ranges
            const std::array<std::pair<int, int>, 4> ranges{{
                {0, 4}, {2, 7}, {5, 10}, {9, obs.nshells()},
            }};
            for (const auto& rb : ranges) {
                const std::size_t nb_sub = obs.shell_range_nbf(rb.first, rb.second);
                const std::size_t off_b = obs.shell_bf_offset(rb.first);
                for (const auto& rk : ranges) {
                    const std::size_t nk_sub = obs.shell_range_nbf(rk.first, rk.second);
                    const std::size_t off_k = obs.shell_bf_offset(rk.first);
                    std::vector<double> sub(ncomp * nb_sub * nk_sub, -77.0);
                    ev.compute_matrix_block(
                        rb.first, rb.second, rk.first, rk.second, sub.data(), ws);

                    for (std::size_t m = 0; m < ncomp; ++m) {
                        for (std::size_t r = 0; r < nb_sub; ++r) {
                            for (std::size_t c = 0; c < nk_sub; ++c) {
                                stats.check(
                                    sub[(m * nb_sub + r) * nk_sub + c],
                                    full[(m * nbf + (off_b + r)) * nbf + (off_k + c)],
                                    1e-15, 1e-15, "compute_matrix_block vs compute_matrix");
                            }
                        }
                    }
                }
            }
        }

        // Screened 2-centre DF compute_matrix_block zeroes screened-out blocks
        SchwarzBounds sb_df(obs, aux, Operator::coulomb, 0);
        Evaluator ev_2c(aux, aux, Operator::coulomb, 0, 0.0, Engine::default_parameters{}, BraKet::xs_xs);
        ev_2c.set_schwarz_bounds(&sb_df);
        const std::size_t nb_a = aux.shell_range_nbf(1, 5);
        std::vector<double> blk_2c(nb_a * nb_a, 123.0);
        ev_2c.compute_matrix_block(1, 5, 1, 5, blk_2c.data(), ws, 1.0e30);
        for (double v : blk_2c) {
            stats.check(v, 0.0, 0.0, 0.0, "screened 2c compute_matrix_block zero-filled");
        }
    }

    // 3. compute3c_block across deriv_order = 0, 1, 2 and both xs_xx and xx_xs
    {
        for (int deriv : {0, 1, 2}) {
            // Note: aux shell 5 has l = 5 (valid up to d2 fitting limit = 5);
            // obs shell 9 has l = 4 (valid up to d2 orbital limit = 4).
            Evaluator ev_xs(aux, obs, Operator::coulomb, deriv, 0.0,
                            Engine::default_parameters{}, BraKet::xs_xx);
            Evaluator ev_xx(obs, aux, Operator::coulomb, deriv, 0.0,
                            Engine::default_parameters{}, BraKet::xx_xs);
            const std::size_t nsets = ev_xs.nshellsets();

            // Partially overlapping orbital slices [1, 7) x [3, 10) + aux slice [1, 5)
            const int p0 = 1, p1 = 5;
            const int i0 = 1, i1 = 7;
            const int j0 = 3, j1 = 10;
            const std::size_t np = aux.shell_range_nbf(p0, p1);
            const std::size_t ni = obs.shell_range_nbf(i0, i1);
            const std::size_t nj = obs.shell_range_nbf(j0, j1);

            std::vector<double> blk_xs(nsets * np * ni * nj, -55.0);
            std::vector<double> blk_xx(nsets * ni * nj * np, -55.0);
            ev_xs.compute3c_block(p0, p1, i0, i1, j0, j1, blk_xs.data(), ws);
            ev_xx.compute3c_block(i0, i1, j0, j1, p0, p1, blk_xx.data(), ws);

            std::vector<double> tile(ev_xs.max_buffer_size());
            const std::size_t bfp0 = aux.shell_bf_offset(p0);
            const std::size_t bfi0 = obs.shell_bf_offset(i0);
            const std::size_t bfj0 = obs.shell_bf_offset(j0);

            for (int p = p0; p < p1; ++p) {
                const std::size_t sp = aux.shell_size(p);
                const std::size_t rp = aux.shell_bf_offset(p) - bfp0;
                for (int i = i0; i < i1; ++i) {
                    const std::size_t si = obs.shell_size(i);
                    const std::size_t ri = obs.shell_bf_offset(i) - bfi0;
                    for (int j = j0; j < j1; ++j) {
                        const std::size_t sj = obs.shell_size(j);
                        const std::size_t rj = obs.shell_bf_offset(j) - bfj0;
                        const std::size_t tsz = sp * si * sj;

                        expect(ev_xs.compute3c(p, i, j, tile.data(), ws), "ref xs_xx");
                        for (std::size_t s = 0; s < nsets; ++s) {
                            for (std::size_t a = 0; a < sp; ++a) {
                                for (std::size_t b = 0; b < si; ++b) {
                                    for (std::size_t c = 0; c < sj; ++c) {
                                        const double got =
                                            blk_xs[((s * np + (rp + a)) * ni + (ri + b)) * nj +
                                                   (rj + c)];
                                        const double ref =
                                            tile[s * tsz + (a * si + b) * sj + c];
                                        stats.check(got, ref, 1e-14, 1e-14,
                                                    "compute3c_block xs_xx match");
                                    }
                                }
                            }
                        }

                        expect(ev_xx.compute3c(i, j, p, tile.data(), ws), "ref xx_xs");
                        for (std::size_t s = 0; s < nsets; ++s) {
                            for (std::size_t b = 0; b < si; ++b) {
                                for (std::size_t c = 0; c < sj; ++c) {
                                    for (std::size_t a = 0; a < sp; ++a) {
                                        const double got =
                                            blk_xx[((s * ni + (ri + b)) * nj + (rj + c)) * np +
                                                   (rp + a)];
                                        const double ref =
                                            tile[s * tsz + (b * sj + c) * sp + a];
                                        stats.check(got, ref, 1e-14, 1e-14,
                                                    "compute3c_block xx_xs match");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Cached Original & Conservative fallback screening in Evaluator matches Engine
    {
        std::vector<Shell> wide_shells = mol.shells;
        std::vector<int> wide_atoms = mol.shell2atom;
        Shell far_sh = mol.shells[0];
        far_sh.move({40.0, 0.0, 0.0});
        wide_shells.push_back(far_sh);
        wide_atoms.push_back(0);
        const BasisContext wide_ctx(wide_shells, wide_atoms);

        for (ScreeningMethod sm : {ScreeningMethod::Original, ScreeningMethod::Conservative}) {
            Engine eng(Operator::coulomb, wide_ctx.max_nprim(), wide_ctx.max_l(), 0,
                       1.0e-10, Engine::default_parameters{}, BraKet::xx_xx, sm);
            Evaluator ev(wide_ctx, Operator::coulomb, 0, 1.0e-10);
            ev.set(sm);
            std::vector<double> buf(ev.max_buffer_size());

            // Run two passes so second pass exercises warm UidPairScrCache
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < wide_ctx.nshells(); i += 3) {
                    for (int j = 0; j <= i; j += 2) {
                        for (int k = 0; k <= i; k += 3) {
                            const int l = j;
                            const auto& res = eng.compute(
                                wide_ctx.shell(i), wide_ctx.shell(j),
                                wide_ctx.shell(k), wide_ctx.shell(l));
                            const bool eng_kept = (res[0] != nullptr);
                            const bool ev_kept = ev.compute2(i, j, k, l, buf.data(), ws);
                            expect(eng_kept == ev_kept,
                                   "Evaluator cached ScreeningMethod keep/skip matches Engine");
                            if (eng_kept && ev_kept) {
                                stats.check(buf[0], res[0][0], 1e-15, 1e-15,
                                            "Evaluator cached screening value match");
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Repeated BasisContext creation across threads (64-bit UID stress test)
    {
        std::vector<std::thread> workers;
        std::vector<double> thread_vals(4, 0.0);
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid] {
                Workspace tws;
                double sum = 0.0;
                for (int iter = 0; iter < 64; ++iter) {
                    BasisContext local_ctx(mol.shells, mol.shell2atom);
                    Evaluator local_ev(local_ctx, Operator::coulomb, 1, 0.0);
                    std::vector<double> tbuf(local_ev.max_buffer_size());
                    if (local_ev.compute2(2, 1, 5, 0, tbuf.data(), tws)) {
                        sum += tbuf[0];
                    }
                }
                thread_vals[static_cast<std::size_t>(tid)] = sum;
            });
        }
        for (auto& th : workers) th.join();
        for (int tid = 1; tid < 4; ++tid) {
            stats.check(thread_vals[static_cast<std::size_t>(tid)], thread_vals[0],
                        0.0, 0.0, "64-bit BasisContext UID repeated MT consistency");
        }
    }

    stats.report("Phase 1+: block slices, cached pair screening & 64-bit UIDs");
    expect(stats.failed == 0, "block slices, cached pair screening & 64-bit UIDs");
}

void test_workspace_and_evaluator_value_lifecycle()
{
    const auto mol = make_test_molecule();
    const libaoint::BasisContext obs(mol.shells, mol.shell2atom);

    // Value copy/move semantics of Evaluator (including general geminal kernel & charges)
    const libaoint::ContractedGaussianGeminal gem{{0.5, 0.7}, {1.3, -0.2}};
    libaoint::Evaluator ev_orig(obs, libaoint::Operator::cgtg_x_coulomb, 1, 0.0, gem);
    std::vector<double> ref_buf(ev_orig.max_buffer_size(), 0.0);
    std::vector<double> got_buf(ev_orig.max_buffer_size(), 0.0);

    {
        libaoint::Workspace ws1(256);
        expect(ev_orig.compute2(1, 0, 2, 1, ref_buf.data(), ws1), "ev_orig compute2");

        // Copy & move Workspace after populating engine scratch slots
        libaoint::Workspace ws_copy(ws1);
        libaoint::Workspace ws_assigned;
        ws_assigned = ws_copy;
        libaoint::Workspace ws_moved(std::move(ws_copy));

        // Copy & assign Evaluator and destroy original kernel storage / move
        libaoint::Evaluator ev_copy(ev_orig);
        libaoint::Evaluator ev_assigned(obs, libaoint::Operator::coulomb, 0, 0.0);
        ev_assigned = ev_copy;

        expect(ev_assigned.compute2(1, 0, 2, 1, got_buf.data(), ws_moved),
               "copied Evaluator + moved Workspace compute2");
    }
    expect(got_buf == ref_buf, "copied Evaluator + moved Workspace bitwise match");

    // Verify finalize() releases thread-local engine scratch & screening cache and
    // lazily re-allocates on subsequent Engine / Evaluator calls.
    libaoint::finalize();
    libaoint::initialize();

    libaoint::Engine eng(libaoint::Operator::cgtg_x_coulomb, obs.max_nprim(), obs.max_l(), 1, 0.0, gem);
    const auto& eng_res = eng.compute(obs.shell(1), obs.shell(0), obs.shell(2), obs.shell(1));
    expect(eng_res[0] != nullptr, "Engine::compute after finalize()+initialize()");

    libaoint::Workspace ws_post;
    std::fill(got_buf.begin(), got_buf.end(), 0.0);
    expect(ev_orig.compute2(1, 0, 2, 1, got_buf.data(), ws_post),
           "Evaluator::compute2 after finalize()+initialize()");
    expect(got_buf == ref_buf, "post-finalize Evaluator::compute2 bitwise match");

    // Verify Evaluator::set_schwarz_bounds rejects mismatched operator / basis / 1-body
    const libaoint::BasisContext aux(mol.aux_shells, mol.aux_shell2atom);
    const libaoint::SchwarzBounds sb_coul(obs, libaoint::Operator::coulomb, 0);
    libaoint::Evaluator ev_1b(obs, libaoint::Operator::overlap, 0);
    expect_throws<std::logic_error>(
        [&] { ev_1b.set_schwarz_bounds(&sb_coul); },
        "set_schwarz_bounds rejects 1-body Evaluator");
    expect_throws<std::invalid_argument>(
        [&] { ev_orig.set_schwarz_bounds(&sb_coul); },
        "set_schwarz_bounds rejects operator mismatch");
    libaoint::Evaluator ev_df(aux, obs, libaoint::Operator::coulomb, 0, 0.0,
                              libaoint::Engine::default_parameters{}, libaoint::BraKet::xs_xx);
    expect_throws<std::invalid_argument>(
        [&] { ev_df.set_schwarz_bounds(&sb_coul); },
        "set_schwarz_bounds rejects missing auxiliary basis on DF Evaluator");
}

void test_compute3c_batch_and_direct_contractions()
{
    using namespace libaoint;
    libaoint_test::Stats stats;
    const auto mol = make_test_molecule();

    // Build an orbital basis (up to f so d2 is valid for all shells) + a realistic DF
    // auxiliary basis with runs of 5 same-(atom, l, mode) 1-primitive fitting shells
    // (exercising 4-lane + tail `compute_df_3center_aux_batch_d0`) mixed with contracted
    // and Cartesian fitting shells.
    std::vector<Shell> obs_shells;
    std::vector<int> obs_atoms;
    for (std::size_t idx = 0; idx < mol.shells.size(); ++idx) {
        if (mol.shells[idx].contr[0].l <= 3) {
            obs_shells.push_back(mol.shells[idx]);
            obs_atoms.push_back(mol.shell2atom[idx]);
        }
    }
    // Add a 3-primitive s and p shell so ket pairs have 3*3 = 9 >= 8 primitive pairs (Vec8d Rys!)
    {
        const auto& a1 = mol.atoms[1];
        obs_shells.emplace_back(
            svector<double>{12.0, 2.5, 0.55},
            svector<Shell::Contraction>{{1, true, svector<double>{0.2, 0.5, 0.45}}},
            std::array<double, 3>{{a1.x, a1.y, a1.z}});
        obs_atoms.push_back(1);
    }
    const BasisContext obs(obs_shells, obs_atoms);

    std::vector<Shell> df_shells;
    std::vector<int> df_atoms;
    auto push_df = [&](int atom, int l, bool pure, std::initializer_list<double> a,
                       std::initializer_list<double> c) {
        const auto& at = mol.atoms[static_cast<std::size_t>(atom)];
        df_shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            std::array<double, 3>{{at.x, at.y, at.z}});
        df_atoms.push_back(atom);
    };
    // Run of 5 pure-d single-prim fitting shells on atom 0 + run of 4 pure-g single-prim fitting shells
    for (double alpha : {3.6, 1.8, 0.9, 0.45, 0.22}) push_df(0, 2, true, {alpha}, {1.0});
    for (double alpha : {2.4, 1.2, 0.6, 0.3}) push_df(0, 4, true, {alpha}, {1.0});
    // Contracted s + Cartesian d + run of 3 pure-f single-prim fitting shells on atom 1
    push_df(1, 0, false, {5.0, 1.2}, {0.4, 0.7});
    push_df(1, 2, false, {1.1}, {1.0});
    for (double alpha : {2.2, 1.0, 0.48}) push_df(1, 3, true, {alpha}, {1.0});
    // Distant fitting shell on a far point for Schwarz screening verification
    df_shells.emplace_back(
        svector<double>{2.0},
        svector<Shell::Contraction>{{1, true, svector<double>{1.0}}},
        std::array<double, 3>{{45.0, 0.0, 0.0}});
    df_atoms.push_back(2);
    const BasisContext aux(df_shells, df_atoms);

    const SchwarzBounds sb_df(obs, aux, Operator::coulomb, 2);
    Workspace ws;

    // 1. `Evaluator::compute3c_batch`: d0, d1, d2, xs_xx & xx_xs, coulomb & erf_coulomb, screening
    for (int d : {0, 1, 2}) {
        for (bool is_erf : {false, true}) {
            if (is_erf && d == 2) continue;
            Evaluator ev_xs = is_erf
                ? Evaluator(aux, obs, Operator::erf_coulomb, d, 0.0, 0.45, BraKet::xs_xx)
                : Evaluator(aux, obs, Operator::coulomb, d, 0.0, Engine::default_parameters{}, BraKet::xs_xx);
            Evaluator ev_xx = is_erf
                ? Evaluator(obs, aux, Operator::erf_coulomb, d, 0.0, 0.45, BraKet::xx_xs)
                : Evaluator(obs, aux, Operator::coulomb, d, 0.0, Engine::default_parameters{}, BraKet::xx_xs);
            ev_xs.prescale_by(1.15);
            ev_xx.prescale_by(1.15);
            if (!is_erf) {
                ev_xs.set_schwarz_bounds(&sb_df);
                ev_xx.set_schwarz_bounds(&sb_df);
            }

            std::size_t tot_elems = 0;
            for (int p = 0; p < aux.nshells(); ++p) {
                tot_elems += ev_xs.nshellsets() * aux.shell_size(p) *
                             obs.max_shell_size() * obs.max_shell_size();
            }
            std::vector<double> batch_xs(tot_elems, 0.0), batch_xx(tot_elems, 0.0);
            std::vector<double> single_buf(ev_xs.max_buffer_size(), 0.0);
            std::vector<std::uint8_t> flags_xs(static_cast<std::size_t>(aux.nshells()), 0);
            std::vector<std::uint8_t> flags_xx(static_cast<std::size_t>(aux.nshells()), 0);

            for (double cut : {0.0, is_erf ? 0.0 : 1.0e-7}) {
                for (int i = 0; i < obs.nshells(); i += 3) {
                    for (int j = 0; j <= i; j += 2) {
                        std::fill(batch_xs.begin(), batch_xs.end(), -99.0);
                        std::fill(batch_xx.begin(), batch_xx.end(), -99.0);
                        const std::size_t n_xs = ev_xs.compute3c_batch(
                            0, aux.nshells(), i, j, batch_xs.data(), ws, cut, flags_xs.data());
                        const std::size_t n_xx = ev_xx.compute3c_batch(
                            0, aux.nshells(), i, j, batch_xx.data(), ws, cut, flags_xx.data());

                        std::size_t exp_nz_xs = 0, exp_nz_xx = 0;
                        std::size_t off = 0;
                        const std::size_t nsets = ev_xs.nshellsets();
                        for (int p = 0; p < aux.nshells(); ++p) {
                            const std::size_t tsz = ev_xs.shellset_size(p, i, j);
                            const std::size_t chunk = nsets * tsz;

                            const bool ok_xs = ev_xs.compute3c(p, i, j, single_buf.data(), ws, cut);
                            expect((flags_xs[static_cast<std::size_t>(p)] != 0) == ok_xs,
                                   "compute3c_batch xs_xx nonzero flag matches compute3c");
                            if (ok_xs) {
                                ++exp_nz_xs;
                                for (std::size_t m = 0; m < chunk; ++m) {
                                    stats.check(batch_xs[off + m], single_buf[m], 1e-13, 1e-13,
                                                "compute3c_batch xs_xx matches compute3c");
                                }
                            } else {
                                for (std::size_t m = 0; m < chunk; ++m) {
                                    expect(batch_xs[off + m] == 0.0,
                                           "compute3c_batch xs_xx zeroes screened shell");
                                }
                            }

                            const bool ok_xx = ev_xx.compute3c(i, j, p, single_buf.data(), ws, cut);
                            expect((flags_xx[static_cast<std::size_t>(p)] != 0) == ok_xx,
                                   "compute3c_batch xx_xs nonzero flag matches compute3c");
                            if (ok_xx) {
                                ++exp_nz_xx;
                                for (std::size_t m = 0; m < chunk; ++m) {
                                    stats.check(batch_xx[off + m], single_buf[m], 1e-13, 1e-13,
                                                "compute3c_batch xx_xs matches compute3c");
                                }
                            } else {
                                for (std::size_t m = 0; m < chunk; ++m) {
                                    expect(batch_xx[off + m] == 0.0,
                                           "compute3c_batch xx_xs zeroes screened shell");
                                }
                            }
                            off += chunk;
                        }
                        expect(n_xs == exp_nz_xs && n_xx == exp_nz_xx,
                               "compute3c_batch return count matches");
                    }
                }
            }
        }
    }

    // 2. Direct density-matrix contractions: `contract_fock`, `contract_2body_deriv1`, `contract_2body_deriv2`
    const std::size_t nbf = obs.nbf();
    const int natoms = obs.natoms();
    const std::size_t ncoord = 3u * static_cast<std::size_t>(natoms);

    std::vector<double> D_sym(nbf * nbf, 0.0);
    std::vector<double> D_gen(nbf * nbf, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            const double sym_val =
                0.18 * std::cos(0.41 * static_cast<double>(p + 1) + 0.29 * static_cast<double>(q + 1)) *
                std::cos(0.29 * static_cast<double>(p + 1) + 0.41 * static_cast<double>(q + 1));
            // Make D_sym strictly symmetric and D_gen distinctly non-symmetric
            const double s_pq =
                0.15 * std::cos(0.33 * static_cast<double>((p + 1) * (q + 1))) +
                ((p == q) ? 0.35 : 0.0);
            D_sym[p * nbf + q] = s_pq;
            D_gen[p * nbf + q] = sym_val + 0.07 * std::sin(0.53 * static_cast<double>(p) -
                                                           0.19 * static_cast<double>(q));
        }
    }
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = p + 1; q < nbf; ++q) {
            const double avg = 0.5 * (D_sym[p * nbf + q] + D_sym[q * nbf + p]);
            D_sym[p * nbf + q] = avg;
            D_sym[q * nbf + p] = avg;
        }
    }

    const SchwarzBounds sb_obs(obs, Operator::coulomb, 2);
    const ShellBlockNorms dn_sym = compute_shell_block_norms(obs, D_sym.data());
    const ShellBlockNorms dn_gen = compute_shell_block_norms(obs, D_gen.data());

    // Brute-force full 4-index reference for J, K, E_2e, dE_2e/dR, d^2E_2e/dR^2
    Evaluator ev0_ref(obs, Operator::coulomb, 0, 0.0);
    Evaluator ev1_ref(obs, Operator::coulomb, 1, 0.0);
    Evaluator ev2_ref(obs, Operator::coulomb, 2, 0.0);
    ev0_ref.prescale_by(0.85);
    ev1_ref.prescale_by(0.85);
    ev2_ref.prescale_by(0.85);

    for (bool use_sym : {true, false}) {
        const std::vector<double>& D = use_sym ? D_sym : D_gen;
        const ShellBlockNorms& dn = use_sym ? dn_sym : dn_gen;

        std::vector<double> J_ref(nbf * nbf, 0.0), K_ref(nbf * nbf, 0.0);
        std::vector<double> buf0(ev0_ref.max_buffer_size(), 0.0);
        for (int i = 0; i < obs.nshells(); ++i) {
            const std::size_t oi = obs.shell_bf_offset(i), ni = obs.shell_size(i);
            for (int j = 0; j < obs.nshells(); ++j) {
                const std::size_t oj = obs.shell_bf_offset(j), nj = obs.shell_size(j);
                for (int k = 0; k < obs.nshells(); ++k) {
                    const std::size_t ok = obs.shell_bf_offset(k), nk = obs.shell_size(k);
                    for (int l = 0; l < obs.nshells(); ++l) {
                        const std::size_t ol = obs.shell_bf_offset(l), nl = obs.shell_size(l);
                        expect(ev0_ref.compute2(i, j, k, l, buf0.data(), ws, 0.0), "ref d0");
                        std::size_t m = 0;
                        for (std::size_t a = 0; a < ni; ++a) {
                            const std::size_t mu = oi + a;
                            for (std::size_t b = 0; b < nj; ++b) {
                                const std::size_t nu = oj + b;
                                for (std::size_t c = 0; c < nk; ++c) {
                                    const std::size_t kap = ok + c;
                                    for (std::size_t d = 0; d < nl; ++d, ++m) {
                                        const std::size_t lam = ol + d;
                                        const double g = buf0[m];
                                        J_ref[mu * nbf + nu] += g * D[kap * nbf + lam];
                                        K_ref[mu * nbf + kap] += g * D[nu * nbf + lam];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Test unscreened, Schwarz-screened, J-only, K-only, and precomputed dnorms
        Evaluator ev0_scr(obs, Operator::coulomb, 0, 0.0);
        ev0_scr.prescale_by(0.85);
        ev0_scr.set_schwarz_bounds(&sb_obs);

        std::vector<double> J_got(nbf * nbf, -1.0), K_got(nbf * nbf, -1.0);
        libaoint::contract_fock(ev0_ref, D.data(), J_got.data(), K_got.data(), ws, 0.0);
        for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
            stats.check(J_got[idx], J_ref[idx], 1e-13, 1e-13, "contract_fock exact J");
            stats.check(K_got[idx], K_ref[idx], 1e-13, 1e-13, "contract_fock exact K");
        }

        std::vector<double> J_scr(nbf * nbf, -1.0), K_scr(nbf * nbf, -1.0);
        libaoint::contract_fock(ev0_scr, D.data(), J_scr.data(), K_scr.data(), ws, 1.0e-12, &dn);
        for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
            stats.check(J_scr[idx], J_ref[idx], 5e-11, 5e-11, "contract_fock DSchwarz J");
            stats.check(K_scr[idx], K_ref[idx], 5e-11, 5e-11, "contract_fock DSchwarz K");
        }

        std::vector<double> J_only(nbf * nbf, -1.0), K_only(nbf * nbf, -1.0);
        libaoint::contract_fock(ev0_scr, D.data(), J_only.data(), nullptr, ws, 1.0e-12, &dn);
        libaoint::contract_fock(ev0_scr, D.data(), nullptr, K_only.data(), ws, 1.0e-12, &dn);
        for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
            stats.check(J_only[idx], J_ref[idx], 5e-11, 5e-11, "contract_fock J-only");
            stats.check(K_only[idx], K_ref[idx], 5e-11, 5e-11, "contract_fock K-only");
        }

        // Brute-force 4-index gradient & Hessian for (j_scale = 1.0, k_scale = 0.4)
        constexpr double j_sc = 1.0;
        constexpr double k_sc = 0.4;
        std::vector<double> grad_ref(ncoord, 0.0);
        std::vector<double> hess_ref(ncoord * ncoord, 0.0);
        std::vector<double> buf1(ev1_ref.max_buffer_size(), 0.0);
        std::vector<double> buf2(ev2_ref.max_buffer_size(), 0.0);

        auto tri12 = [](int p, int q) -> std::size_t {
            if (p > q) std::swap(p, q);
            return static_cast<std::size_t>(p * (23 - p) / 2 + q);
        };

        for (int i = 0; i < obs.nshells(); ++i) {
            const std::size_t oi = obs.shell_bf_offset(i), ni = obs.shell_size(i);
            const int ai = obs.shell_atom(i);
            for (int j = 0; j < obs.nshells(); ++j) {
                const std::size_t oj = obs.shell_bf_offset(j), nj = obs.shell_size(j);
                const int aj = obs.shell_atom(j);
                for (int k = 0; k < obs.nshells(); ++k) {
                    const std::size_t ok = obs.shell_bf_offset(k), nk = obs.shell_size(k);
                    const int ak = obs.shell_atom(k);
                    for (int l = 0; l < obs.nshells(); ++l) {
                        const std::size_t ol = obs.shell_bf_offset(l), nl = obs.shell_size(l);
                        const int al = obs.shell_atom(l);
                        const int at4[4] = {ai, aj, ak, al};
                        const std::size_t nq = ni * nj * nk * nl;

                        expect(ev1_ref.compute2(i, j, k, l, buf1.data(), ws, 0.0), "ref d1");
                        expect(ev2_ref.compute2(i, j, k, l, buf2.data(), ws, 0.0), "ref d2");

                        std::vector<double> wq(nq, 0.0);
                        std::size_t m = 0;
                        for (std::size_t a = 0; a < ni; ++a) {
                            const std::size_t mu = oi + a;
                            for (std::size_t b = 0; b < nj; ++b) {
                                const std::size_t nu = oj + b;
                                for (std::size_t c = 0; c < nk; ++c) {
                                    const std::size_t kap = ok + c;
                                    for (std::size_t d = 0; d < nl; ++d, ++m) {
                                        const std::size_t lam = ol + d;
                                        wq[m] = 0.5 * (j_sc * D[mu * nbf + nu] * D[kap * nbf + lam] -
                                                       k_sc * D[mu * nbf + kap] * D[nu * nbf + lam]);
                                    }
                                }
                            }
                        }

                        for (int c1 = 0; c1 < 12; ++c1) {
                            const std::size_t g1 = static_cast<std::size_t>(3 * at4[c1 / 3] + (c1 % 3));
                            const double* b1 = buf1.data() + static_cast<std::size_t>(c1) * nq;
                            double s1 = 0.0;
                            for (std::size_t idx = 0; idx < nq; ++idx) s1 += wq[idx] * b1[idx];
                            grad_ref[g1] += s1;

                            for (int c2 = 0; c2 < 12; ++c2) {
                                const std::size_t g2 = static_cast<std::size_t>(3 * at4[c2 / 3] + (c2 % 3));
                                const double* b2 = buf2.data() + tri12(c1, c2) * nq;
                                double s2 = 0.0;
                                for (std::size_t idx = 0; idx < nq; ++idx) s2 += wq[idx] * b2[idx];
                                hess_ref[g1 * ncoord + g2] += s2;
                            }
                        }
                    }
                }
            }
        }

        Evaluator ev1_scr(obs, Operator::coulomb, 1, 0.0);
        Evaluator ev2_scr(obs, Operator::coulomb, 2, 0.0);
        ev1_scr.prescale_by(0.85);
        ev2_scr.prescale_by(0.85);
        ev1_scr.set_schwarz_bounds(&sb_obs);
        ev2_scr.set_schwarz_bounds(&sb_obs);

        std::vector<double> grad_got(ncoord, -1.0), grad_scr(ncoord, -1.0);
        libaoint::contract_2body_deriv1(
            ev1_ref, D.data(), grad_got.data(), ws, j_sc, k_sc, 0.0);
        libaoint::contract_2body_deriv1(
            ev1_scr, D.data(), grad_scr.data(), ws, j_sc, k_sc, 1.0e-11, &dn);

        for (std::size_t idx = 0; idx < ncoord; ++idx) {
            stats.check(grad_got[idx], grad_ref[idx], 1e-12, 1e-12, "contract_2body_deriv1 exact");
            stats.check(grad_scr[idx], grad_ref[idx], 5e-10, 5e-10, "contract_2body_deriv1 DSchwarz");
        }
        for (int ax = 0; ax < 3; ++ax) {
            double ti_sum = 0.0;
            for (int at = 0; at < natoms; ++at) ti_sum += grad_scr[static_cast<std::size_t>(3 * at + ax)];
            stats.check(ti_sum, 0.0, 1e-13, 1e-13, "contract_2body_deriv1 translational invariance");
        }

        std::vector<double> hess_got(ncoord * ncoord, -1.0), hess_scr(ncoord * ncoord, -1.0);
        libaoint::contract_2body_deriv2(
            ev2_ref, D.data(), hess_got.data(), ws, j_sc, k_sc, 0.0);
        libaoint::contract_2body_deriv2(
            ev2_scr, D.data(), hess_scr.data(), ws, j_sc, k_sc, 1.0e-10, &dn);

        for (std::size_t p = 0; p < ncoord; ++p) {
            for (std::size_t q = 0; q < ncoord; ++q) {
                stats.check(hess_got[p * ncoord + q], hess_ref[p * ncoord + q],
                            1e-11, 1e-11, "contract_2body_deriv2 exact");
                stats.check(hess_scr[p * ncoord + q], hess_ref[p * ncoord + q],
                            5e-9, 5e-9, "contract_2body_deriv2 DSchwarz");
                stats.check(hess_scr[p * ncoord + q], hess_scr[q * ncoord + p],
                            1e-13, 1e-13, "contract_2body_deriv2 symmetry");
            }
            for (int ax = 0; ax < 3; ++ax) {
                double row_ti = 0.0;
                for (int at = 0; at < natoms; ++at) {
                    row_ti += hess_scr[p * ncoord + static_cast<std::size_t>(3 * at + ax)];
                }
                stats.check(row_ti, 0.0, 1e-12, 1e-12, "contract_2body_deriv2 translational invariance");
            }
        }
    }

    // 3. Central finite-difference verification of E_2e(D) -> contract_2body_deriv1 -> contract_2body_deriv2
    {
        constexpr double h = 1.0e-3;
        constexpr double j_sc = 1.0;
        constexpr double k_sc = 0.5;

        auto make_shifted_ctx = [&](int coord, double delta) {
            const int target_atom = coord / 3;
            const int ax = coord % 3;
            std::vector<Shell> sh = obs_shells;
            for (std::size_t s = 0; s < sh.size(); ++s) {
                if (obs_atoms[s] == target_atom) {
                    auto pos = sh[s].O;
                    pos[static_cast<std::size_t>(ax)] += delta;
                    sh[s].move(pos);
                }
            }
            return BasisContext(sh, obs_atoms);
        };

        auto eval_e2e = [&](const BasisContext& c) {
            Evaluator ev(c, Operator::coulomb, 0, 0.0);
            ev.prescale_by(0.85);
            std::vector<double> Jm(nbf * nbf, 0.0), Km(nbf * nbf, 0.0);
            libaoint::contract_fock(ev, D_gen.data(), Jm.data(), Km.data(), ws, 0.0);
            double e = 0.0;
            for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                e += 0.5 * D_gen[idx] * (j_sc * Jm[idx] - k_sc * Km[idx]);
            }
            return e;
        };

        auto eval_g2e = [&](const BasisContext& c) {
            Evaluator ev(c, Operator::coulomb, 1, 0.0);
            ev.prescale_by(0.85);
            std::vector<double> g(ncoord, 0.0);
            libaoint::contract_2body_deriv1(ev, D_gen.data(), g.data(), ws, j_sc, k_sc, 0.0);
            return g;
        };

        const auto g0 = eval_g2e(obs);
        std::vector<double> h0(ncoord * ncoord, 0.0);
        libaoint::contract_2body_deriv2(ev2_ref, D_gen.data(), h0.data(), ws, j_sc, k_sc, 0.0);

        for (int c = 0; c < static_cast<int>(ncoord); ++c) {
            const double ep1 = eval_e2e(make_shifted_ctx(c, +h));
            const double em1 = eval_e2e(make_shifted_ctx(c, -h));
            const double ep2 = eval_e2e(make_shifted_ctx(c, +2.0 * h));
            const double em2 = eval_e2e(make_shifted_ctx(c, -2.0 * h));
            const double fd_g = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h);
            stats.check(g0[static_cast<std::size_t>(c)], fd_g, 1e-8, 1e-8,
                        "contract_2body_deriv1 matches 4th-order FD of E_2e(D)");

            const auto gp1 = eval_g2e(make_shifted_ctx(c, +h));
            const auto gm1 = eval_g2e(make_shifted_ctx(c, -h));
            const auto gp2 = eval_g2e(make_shifted_ctx(c, +2.0 * h));
            const auto gm2 = eval_g2e(make_shifted_ctx(c, -2.0 * h));
            for (std::size_t r = 0; r < ncoord; ++r) {
                const double fd_h =
                    (-gp2[r] + 8.0 * gp1[r] - 8.0 * gm1[r] + gm2[r]) / (12.0 * h);
                stats.check(h0[r * ncoord + static_cast<std::size_t>(c)], fd_h, 5e-8, 5e-8,
                            "contract_2body_deriv2 matches 4th-order FD of contract_2body_deriv1");
            }
        }
    }

    // 4. Argument validation checks
    {
        ShellBlockNorms bad_dn;
        bad_dn.nshells = 1;
        std::vector<double> dummy(nbf * nbf, 0.0);
        expect_throws<std::invalid_argument>(
            [&] {
                libaoint::contract_fock(
                    ev0_ref, D_sym.data(), dummy.data(), nullptr, ws, 0.0, &bad_dn);
            },
            "contract_fock rejects mismatched ShellBlockNorms");
        expect_throws<std::logic_error>(
            [&] { libaoint::contract_fock(ev1_ref, D_sym.data(), dummy.data(), nullptr, ws, 0.0); },
            "contract_fock rejects deriv_order != 0");
        expect_throws<std::out_of_range>(
            [&] {
                libaoint::contract_fock_range(
                    ev0_ref, 2u, 1u, D_sym.data(), dummy.data(), nullptr, ws, 0.0);
            },
            "contract_fock_range rejects begin > end");
        expect_throws<std::out_of_range>(
            [&] {
                libaoint::contract_fock_range(
                    ev0_ref, 0u, ev0_ref.num_bra_pairs() + 1u,
                    D_sym.data(), dummy.data(), nullptr, ws, 0.0);
            },
            "contract_fock_range rejects end > num_bra_pairs");
    }

    // 5. Range-partitioned contractions (`contract_*_range`) & 3c/2c `plan_deriv1_atoms`
    {
        const std::size_t np = ev0_ref.num_bra_pairs();
        const std::size_t c1 = np / 3u;
        const std::size_t c2 = (2u * np) / 3u;
        const std::array<std::pair<std::size_t, std::size_t>, 3> slices{{
            {0u, c1}, {c1, c2}, {c2, np},
        }};

        for (bool screened : {false, true}) {
            Evaluator ev0(obs, Operator::coulomb, 0, 0.0);
            Evaluator ev1(obs, Operator::coulomb, 1, 0.0);
            Evaluator ev2(obs, Operator::coulomb, 2, 0.0);
            ev0.prescale_by(0.85);
            ev1.prescale_by(0.85);
            ev2.prescale_by(0.85);
            if (screened) {
                ev0.set_schwarz_bounds(&sb_obs);
                ev1.set_schwarz_bounds(&sb_obs);
                ev2.set_schwarz_bounds(&sb_obs);
            }
            const double cut = screened ? 1.0e-10 : 0.0;

            std::vector<double> J_full(nbf * nbf, 0.0), K_full(nbf * nbf, 0.0);
            std::vector<double> g_full(ncoord, 0.0), h_full(ncoord * ncoord, 0.0);
            libaoint::contract_fock(
                ev0, D_gen.data(), J_full.data(), K_full.data(), ws, cut, &dn_gen);
            libaoint::contract_2body_deriv1(
                ev1, D_gen.data(), g_full.data(), ws, 1.0, 0.4, cut, &dn_gen);
            libaoint::contract_2body_deriv2(
                ev2, D_gen.data(), h_full.data(), ws, 1.0, 0.4, cut, &dn_gen);

            std::vector<double> J_sum(nbf * nbf, 0.0), K_sum(nbf * nbf, 0.0);
            std::vector<double> g_sum(ncoord, 0.0), h_sum(ncoord * ncoord, 0.0);
            std::vector<double> J_part(nbf * nbf, 0.0), K_part(nbf * nbf, 0.0);
            std::vector<double> g_part(ncoord, 0.0), h_part(ncoord * ncoord, 0.0);

            for (const auto& sl : slices) {
                Workspace slice_ws;
                libaoint::contract_fock_range(
                    ev0, sl.first, sl.second, D_gen.data(), J_part.data(), K_part.data(),
                    slice_ws, cut, &dn_gen);
                libaoint::contract_2body_deriv1_range(
                    ev1, sl.first, sl.second, D_gen.data(), g_part.data(),
                    slice_ws, 1.0, 0.4, cut, &dn_gen);
                libaoint::contract_2body_deriv2_range(
                    ev2, sl.first, sl.second, D_gen.data(), h_part.data(),
                    slice_ws, 1.0, 0.4, cut, &dn_gen);

                for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                    J_sum[idx] += J_part[idx];
                    K_sum[idx] += K_part[idx];
                }
                for (std::size_t idx = 0; idx < ncoord; ++idx) g_sum[idx] += g_part[idx];
                for (std::size_t idx = 0; idx < ncoord * ncoord; ++idx) h_sum[idx] += h_part[idx];
            }

            for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                stats.check(J_sum[idx], J_full[idx], 1e-13, 1e-13, "contract_fock_range J sum");
                stats.check(K_sum[idx], K_full[idx], 1e-13, 1e-13, "contract_fock_range K sum");
            }
            for (std::size_t idx = 0; idx < ncoord; ++idx) {
                stats.check(g_sum[idx], g_full[idx], 1e-13, 1e-13,
                            "contract_2body_deriv1_range sum");
            }
            for (std::size_t idx = 0; idx < ncoord * ncoord; ++idx) {
                stats.check(h_sum[idx], h_full[idx], 1e-13, 1e-13,
                            "contract_2body_deriv2_range sum");
            }
        }

        // 3-centre `plan_deriv1_atoms_3c` / `compute_deriv1_atoms_3c`
        Evaluator ev3c_xs(aux, obs, Operator::coulomb, 1, 0.0,
                          Engine::default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_xx(obs, aux, Operator::coulomb, 1, 0.0,
                          Engine::default_parameters{}, BraKet::xx_xs);
        ev3c_xs.set_schwarz_bounds(&sb_df);
        ev3c_xx.set_schwarz_bounds(&sb_df);

        std::vector<double> full3c(ev3c_xs.max_buffer_size(), 0.0);
        std::vector<double> grp3c(12u * ev3c_xs.max_shellset_size(), 0.0);
        for (int p = 0; p < aux.nshells(); p += 2) {
            for (int i = 0; i < obs.nshells(); i += 3) {
                for (int j = 0; j < obs.nshells(); j += 2) {
                    const std::size_t tsz = ev3c_xs.shellset_size(p, i, j);
                    expect(ev3c_xs.compute3c(p, i, j, full3c.data(), ws, 0.0), "full 3c xs_xx d1");
                    const auto pl_xs = ev3c_xs.plan_deriv1_atoms_3c(p, i, j, 0x07u, &sb_df, 0.0, 1.0);
                    if (pl_xs.group_count <= 1) {
                        std::array<double*, 12> dummy{};
                        expect(!ev3c_xs.compute_deriv1_atoms_3c(p, i, j, pl_xs, dummy.data(), ws, 0.0),
                               "1-centre 3c xs_xx deriv1 skipped by TI");
                    } else {
                        std::array<double*, 12> ptrs{};
                        for (int g = 0; g < pl_xs.group_count; ++g) {
                            if (g == pl_xs.skipped_group) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                ptrs[static_cast<std::size_t>(3 * g + ax)] =
                                    grp3c.data() + static_cast<std::size_t>(3 * g + ax) * tsz;
                            }
                        }
                        expect(ev3c_xs.compute_deriv1_atoms_3c(p, i, j, pl_xs, ptrs.data(), ws, 0.0),
                               "compute_deriv1_atoms_3c xs_xx");
                        const int slot_to_c[4] = {0, -1, 1, 2};
                        for (int g = 0; g < pl_xs.group_count; ++g) {
                            if (g == pl_xs.skipped_group) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                const double* got = ptrs[static_cast<std::size_t>(3 * g + ax)];
                                for (std::size_t m = 0; m < tsz; ++m) {
                                    double ref = 0.0;
                                    for (int pos = 0; pos < 4; ++pos) {
                                        if (pl_xs.center_mask_of_group[static_cast<std::size_t>(g)] &
                                            (1u << pos)) {
                                            ref += full3c[static_cast<std::size_t>(
                                                              3 * slot_to_c[pos] + ax) *
                                                              tsz +
                                                          m];
                                        }
                                    }
                                    stats.check(got[m], ref, 1e-12, 1e-12,
                                                "compute_deriv1_atoms_3c xs_xx matches sum");
                                }
                            }
                        }
                    }

                    expect(ev3c_xx.compute3c(i, j, p, full3c.data(), ws, 0.0), "full 3c xx_xs d1");
                    const auto pl_xx = ev3c_xx.plan_deriv1_atoms_3c(i, j, p, 0x07u, &sb_df, 0.0, 1.0);
                    if (pl_xx.group_count > 1) {
                        std::array<double*, 12> ptrs{};
                        for (int g = 0; g < pl_xx.group_count; ++g) {
                            if (g == pl_xx.skipped_group) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                ptrs[static_cast<std::size_t>(3 * g + ax)] =
                                    grp3c.data() + static_cast<std::size_t>(3 * g + ax) * tsz;
                            }
                        }
                        expect(ev3c_xx.compute_deriv1_atoms_3c(i, j, p, pl_xx, ptrs.data(), ws, 0.0),
                               "compute_deriv1_atoms_3c xx_xs");
                        for (int g = 0; g < pl_xx.group_count; ++g) {
                            if (g == pl_xx.skipped_group) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                const double* got = ptrs[static_cast<std::size_t>(3 * g + ax)];
                                for (std::size_t m = 0; m < tsz; ++m) {
                                    double ref = 0.0;
                                    for (int pos = 0; pos < 3; ++pos) {
                                        if (pl_xx.center_mask_of_group[static_cast<std::size_t>(g)] &
                                            (1u << pos)) {
                                            ref += full3c[static_cast<std::size_t>(3 * pos + ax) *
                                                              tsz +
                                                          m];
                                        }
                                    }
                                    stats.check(got[m], ref, 1e-12, 1e-12,
                                                "compute_deriv1_atoms_3c xx_xs matches sum");
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2-centre `plan_deriv1_atoms_2c` / `compute_deriv1_atoms_2c`
        Evaluator ev2c_d1(aux, aux, Operator::coulomb, 1, 0.0,
                          Engine::default_parameters{}, BraKet::xs_xs);
        ev2c_d1.prescale_by(0.75);
        ev2c_d1.set_schwarz_bounds(&sb_df);
        std::vector<double> full2c(ev2c_d1.max_buffer_size(), 0.0);
        std::vector<double> grp2c(6u * ev2c_d1.max_shellset_size(), 0.0);
        for (int p = 0; p < aux.nshells(); ++p) {
            for (int q = 0; q < aux.nshells(); ++q) {
                const std::size_t psz = ev2c_d1.shellset_size(p, q);
                expect(ev2c_d1.compute2c(p, q, full2c.data(), ws, 0.0), "full 2c d1");
                const auto pl2 = ev2c_d1.plan_deriv1_atoms_2c(p, q, 0x05u, &sb_df, 0.0, 1.0);
                if (pl2.group_count <= 1) {
                    std::array<double*, 6> dummy{};
                    expect(!ev2c_d1.compute_deriv1_atoms_2c(p, q, pl2, dummy.data(), ws, 0.0),
                           "1-centre 2c deriv1 skipped by TI");
                } else {
                    std::array<double*, 6> ptrs{};
                    for (int g = 0; g < pl2.group_count; ++g) {
                        if (g == pl2.skipped_group) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            if (pl2.axis_mask_of_group[static_cast<std::size_t>(g)] & (1u << ax)) {
                                ptrs[static_cast<std::size_t>(3 * g + ax)] =
                                    grp2c.data() + static_cast<std::size_t>(3 * g + ax) * psz;
                            }
                        }
                    }
                    expect(ev2c_d1.compute_deriv1_atoms_2c(p, q, pl2, ptrs.data(), ws, 0.0),
                           "compute_deriv1_atoms_2c");
                    for (int g = 0; g < pl2.group_count; ++g) {
                        if (g == pl2.skipped_group) continue;
                        const int c_idx =
                            (pl2.center_mask_of_group[static_cast<std::size_t>(g)] & 1u) ? 0 : 1;
                        for (int ax = 0; ax < 3; ++ax) {
                            const double* got = ptrs[static_cast<std::size_t>(3 * g + ax)];
                            if (got == nullptr) continue;
                            const double* ref =
                                full2c.data() + static_cast<std::size_t>(3 * c_idx + ax) * psz;
                            for (std::size_t m = 0; m < psz; ++m) {
                                stats.check(got[m], ref[m], 1e-13, 1e-13,
                                            "compute_deriv1_atoms_2c matches compute2c");
                            }
                        }
                    }
                }
            }
        }
    }

    stats.report("Round 2: compute3c_batch & direct Fock / gradient / Hessian contractions");
    expect(stats.failed == 0, "compute3c_batch & direct contractions");
}

void test_reusable_contractors_and_3c_2c_deriv2_atoms()
{
    using namespace libaoint;

    const auto mol = make_test_molecule();
    const BasisContext obs(mol.shells, mol.shell2atom);
    const BasisContext aux(mol.aux_shells, mol.aux_shell2atom);
    const std::size_t nbf = obs.nbf();
    const int natoms = std::max(obs.natoms(), aux.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t nhess = ncoords * ncoords;
    Workspace ws;
    libaoint_test::Stats stats;

    // 1. Reusable `FockContractor` and `TwoBodyDerivContractor` (d1 & d2, symmetric & non-symmetric)
    {
        std::vector<double> D_sym(nbf * nbf, 0.0);
        std::vector<double> D_asym(nbf * nbf, 0.0);
        for (std::size_t r = 0; r < nbf; ++r) {
            for (std::size_t c = 0; c < nbf; ++c) {
                const double s = 0.09 * std::cos(0.45 * static_cast<double>(r + c + 1));
                D_sym[r * nbf + c] = s;
                D_asym[r * nbf + c] = s + 0.04 * std::sin(0.7 * static_cast<double>(r + 1) -
                                                          0.3 * static_cast<double>(c + 2));
            }
        }

        SchwarzBounds sb2(obs, aux, Operator::coulomb, 2);
        Evaluator ev0(obs, Operator::coulomb, 0, 0.0);
        Evaluator ev1(obs, Operator::coulomb, 1, 0.0);
        Evaluator ev2(obs, Operator::coulomb, 2, 0.0);
        ev0.set_schwarz_bounds(&sb2);
        ev1.set_schwarz_bounds(&sb2);
        ev2.set_schwarz_bounds(&sb2);

        for (int asym = 0; asym < 2; ++asym) {
            const double* D = asym ? D_asym.data() : D_sym.data();
            const ShellBlockNorms dnorms = compute_shell_block_norms(obs, D);

            for (double cutoff : {0.0, 1.0e-10}) {
                std::vector<double> J_ref(nbf * nbf, 0.0), K_ref(nbf * nbf, 0.0);
                contract_fock(ev0, D, J_ref.data(), K_ref.data(), ws, cutoff, &dnorms);

                FockContractor fc(ev0, D, /*want_j=*/true, /*want_k=*/true, cutoff, &dnorms);
                expect(fc.nbf() == nbf && fc.num_bra_pairs() == ev0.num_bra_pairs() &&
                       fc.density_is_symmetric() == (asym == 0),
                       "FockContractor metadata queries");

                std::vector<double> J_fc(nbf * nbf, -1.0), K_fc(nbf * nbf, -1.0);
                fc.contract(J_fc.data(), K_fc.data(), ws);
                for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                    stats.check(J_fc[idx], J_ref[idx], 1e-13, 1e-13, "FockContractor::contract J");
                    stats.check(K_fc[idx], K_ref[idx], 1e-13, 1e-13, "FockContractor::contract K");
                }

                // Multi-chunk `contract_range` accumulation + contractor reuse
                const std::size_t np = fc.num_bra_pairs();
                const std::array<std::size_t, 5> cuts{{0u, np / 4u, np / 2u, (3u * np) / 4u, np}};
                std::vector<double> J_sum(nbf * nbf, 0.0), K_sum(nbf * nbf, 0.0);
                std::vector<double> J_part(nbf * nbf, 0.0), K_part(nbf * nbf, 0.0);
                for (std::size_t c = 0; c < 4; ++c) {
                    fc.contract_range(cuts[c], cuts[c + 1], J_part.data(), K_part.data(), ws);
                    for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                        J_sum[idx] += J_part[idx];
                        K_sum[idx] += K_part[idx];
                    }
                }
                for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                    stats.check(J_sum[idx], J_ref[idx], 1e-13, 1e-13,
                                "FockContractor::contract_range additivity J");
                    stats.check(K_sum[idx], K_ref[idx], 1e-13, 1e-13,
                                "FockContractor::contract_range additivity K");
                }

                // `TwoBodyDerivContractor` d1
                std::vector<double> g_ref(ncoords, 0.0), g_dc(ncoords, -1.0);
                contract_2body_deriv1(ev1, D, g_ref.data(), ws, 1.15, 0.45, cutoff, &dnorms);
                TwoBodyDerivContractor dc1(ev1, D, 1.15, 0.45, cutoff, &dnorms);
                expect(dc1.deriv_order() == 1 && dc1.output_size() == ncoords &&
                       dc1.num_bra_pairs() == ev1.num_bra_pairs(),
                       "TwoBodyDerivContractor d1 metadata");
                dc1.contract(g_dc.data(), ws);
                for (std::size_t idx = 0; idx < ncoords; ++idx) {
                    stats.check(g_dc[idx], g_ref[idx], 1e-12, 1e-12,
                                "TwoBodyDerivContractor d1 contract");
                }

                std::vector<double> g_sum(ncoords, 0.0), g_part(ncoords, 0.0);
                for (std::size_t c = 0; c < 4; ++c) {
                    dc1.contract_range(cuts[c], cuts[c + 1], g_part.data(), ws);
                    for (std::size_t idx = 0; idx < ncoords; ++idx) g_sum[idx] += g_part[idx];
                }
                for (std::size_t idx = 0; idx < ncoords; ++idx) {
                    stats.check(g_sum[idx], g_ref[idx], 1e-12, 1e-12,
                                "TwoBodyDerivContractor d1 contract_range additivity");
                }

                // `TwoBodyDerivContractor` d2
                std::vector<double> h_ref(nhess, 0.0), h_dc(nhess, -1.0);
                contract_2body_deriv2(ev2, D, h_ref.data(), ws, 1.15, 0.45, cutoff, &dnorms);
                TwoBodyDerivContractor dc2(ev2, D, 1.15, 0.45, cutoff, &dnorms);
                expect(dc2.deriv_order() == 2 && dc2.output_size() == nhess &&
                       dc2.num_bra_pairs() == ev2.num_bra_pairs(),
                       "TwoBodyDerivContractor d2 metadata");
                dc2.contract(h_dc.data(), ws);
                for (std::size_t idx = 0; idx < nhess; ++idx) {
                    stats.check(h_dc[idx], h_ref[idx], 1e-11, 1e-11,
                                "TwoBodyDerivContractor d2 contract");
                }

                std::vector<double> h_sum(nhess, 0.0), h_part(nhess, 0.0);
                for (std::size_t c = 0; c < 4; ++c) {
                    dc2.contract_range(cuts[c], cuts[c + 1], h_part.data(), ws);
                    for (std::size_t idx = 0; idx < nhess; ++idx) h_sum[idx] += h_part[idx];
                }
                for (std::size_t idx = 0; idx < nhess; ++idx) {
                    stats.check(h_sum[idx], h_ref[idx], 1e-11, 1e-11,
                                "TwoBodyDerivContractor d2 contract_range additivity");
                }
            }
        }
    }

    // 2. 3-centre (`xs_xx` & `xx_xs`) and 2-centre (`xs_xs`) atom-grouped Hessian
    //    `plan_deriv2_atoms_3c` / `compute_deriv2_atoms_3c` & `plan_deriv2_atoms_2c` / `compute_deriv2_atoms_2c`
    {
        SchwarzBounds sb_df(obs, aux, Operator::coulomb, 2);
        const int ndof = 3 * natoms;

        auto reconstruct_atom_hessian = [&](const QuartetAtomHessianPlan& pl,
                                            const std::array<double*, 144>& gptrs,
                                            std::size_t sz) {
            const int ncoord = 3 * pl.group_count;
            std::vector<std::vector<double>> grp_h(
                static_cast<std::size_t>(ncoord * ncoord), std::vector<double>(sz, 0.0));
            for (int p = 0; p < ncoord; ++p) {
                if ((p / 3) == pl.skipped_group) continue;
                for (int r = p; r < ncoord; ++r) {
                    if ((r / 3) == pl.skipped_group) continue;
                    const double* src = gptrs[static_cast<std::size_t>(p * 12 + r)];
                    if (src == nullptr) continue;
                    for (std::size_t m = 0; m < sz; ++m) {
                        grp_h[static_cast<std::size_t>(p * ncoord + r)][m] = src[m];
                        grp_h[static_cast<std::size_t>(r * ncoord + p)][m] = src[m];
                    }
                }
            }
            const int S = pl.skipped_group;
            if (S >= 0 && pl.group_count > 1) {
                for (int g = 0; g < pl.group_count; ++g) {
                    if (g == S) continue;
                    for (int a1 = 0; a1 < 3; ++a1) {
                        const int p = 3 * g + a1;
                        for (int a2 = 0; a2 < 3; ++a2) {
                            const int sp = 3 * S + a2;
                            for (int h = 0; h < pl.group_count; ++h) {
                                if (h == S) continue;
                                const int hp = 3 * h + a2;
                                for (std::size_t m = 0; m < sz; ++m) {
                                    grp_h[static_cast<std::size_t>(p * ncoord + sp)][m] -=
                                        grp_h[static_cast<std::size_t>(p * ncoord + hp)][m];
                                }
                            }
                            grp_h[static_cast<std::size_t>(sp * ncoord + p)] =
                                grp_h[static_cast<std::size_t>(p * ncoord + sp)];
                        }
                    }
                }
                for (int a1 = 0; a1 < 3; ++a1) {
                    for (int a2 = 0; a2 < 3; ++a2) {
                        const int s1 = 3 * S + a1;
                        const int s2 = 3 * S + a2;
                        for (int g = 0; g < pl.group_count; ++g) {
                            if (g == S) continue;
                            const int gp = 3 * g + a1;
                            for (std::size_t m = 0; m < sz; ++m) {
                                grp_h[static_cast<std::size_t>(s1 * ncoord + s2)][m] -=
                                    grp_h[static_cast<std::size_t>(gp * ncoord + s2)][m];
                            }
                        }
                    }
                }
            }
            std::vector<std::vector<double>> atom_h(
                static_cast<std::size_t>(ndof * ndof), std::vector<double>(sz, 0.0));
            for (int g1 = 0; g1 < pl.group_count; ++g1) {
                const int at1 = pl.atom_of_group[static_cast<std::size_t>(g1)];
                if (at1 < 0) continue;
                for (int g2 = 0; g2 < pl.group_count; ++g2) {
                    const int at2 = pl.atom_of_group[static_cast<std::size_t>(g2)];
                    if (at2 < 0) continue;
                    for (int a1 = 0; a1 < 3; ++a1) {
                        for (int a2 = 0; a2 < 3; ++a2) {
                            const int A1 = 3 * at1 + a1;
                            const int A2 = 3 * at2 + a2;
                            const int P1 = 3 * g1 + a1;
                            const int P2 = 3 * g2 + a2;
                            for (std::size_t m = 0; m < sz; ++m) {
                                atom_h[static_cast<std::size_t>(A1 * ndof + A2)][m] +=
                                    grp_h[static_cast<std::size_t>(P1 * ncoord + P2)][m];
                            }
                        }
                    }
                }
            }
            return atom_h;
        };

        // 3c `xs_xx` and `xx_xs`
        for (int bk_idx = 0; bk_idx < 2; ++bk_idx) {
            const bool is_xs = (bk_idx == 0);
            Evaluator ev3_d2(is_xs ? aux : obs,
                             is_xs ? obs : aux,
                             Operator::coulomb, 2, 0.0,
                             Engine::default_parameters{},
                             is_xs ? BraKet::xs_xx : BraKet::xx_xs);
            ev3_d2.prescale_by(0.85);
            ev3_d2.set_schwarz_bounds(&sb_df);

            std::vector<double> full3c(ev3_d2.max_buffer_size(), 0.0);
            std::vector<double> gbuf(144u * ev3_d2.max_shellset_size(), 0.0);

            for (int p = 0; p < aux.nshells(); p += 2) {
                for (int i = 0; i < obs.nshells(); i += 4) {
                    for (int j = 0; j < obs.nshells(); j += 3) {
                        const int s1 = is_xs ? p : i;
                        const int s2 = is_xs ? i : j;
                        const int s3 = is_xs ? j : p;
                        const std::size_t tsz = ev3_d2.shellset_size(s1, s2, s3);
                        expect(ev3_d2.compute3c(s1, s2, s3, full3c.data(), ws, 0.0),
                               "compute3c d2 full reference");

                        const int c_atoms[3] = {
                            aux.shell_atom(p), obs.shell_atom(i), obs.shell_atom(j)};
                        const int slot_atoms[3] = {
                            is_xs ? c_atoms[0] : c_atoms[1],
                            is_xs ? c_atoms[1] : c_atoms[2],
                            is_xs ? c_atoms[2] : c_atoms[0],
                        };
                        std::vector<std::vector<double>> ref_h(
                            static_cast<std::size_t>(ndof * ndof),
                            std::vector<double>(tsz, 0.0));
                        std::size_t s_idx = 0;
                        for (int c1 = 0; c1 < 9; ++c1) {
                            for (int c2 = c1; c2 < 9; ++c2, ++s_idx) {
                                const int A1 = 3 * slot_atoms[c1 / 3] + (c1 % 3);
                                const int A2 = 3 * slot_atoms[c2 / 3] + (c2 % 3);
                                for (std::size_t m = 0; m < tsz; ++m) {
                                    const double val = full3c[s_idx * tsz + m];
                                    ref_h[static_cast<std::size_t>(A1 * ndof + A2)][m] += val;
                                    if (c1 != c2) {
                                        ref_h[static_cast<std::size_t>(A2 * ndof + A1)][m] += val;
                                    }
                                }
                            }
                        }

                        const auto pl = ev3_d2.plan_deriv2_atoms_3c(s1, s2, s3);
                        std::array<double*, 144> gptrs{};
                        if (pl.group_count <= 1) {
                            expect(!pl.any_active &&
                                   !ev3_d2.compute_deriv2_atoms_3c(s1, s2, s3, pl, gptrs, ws, 0.0),
                                   "1-centre 3c d2 skipped by TI");
                        } else {
                            const int ncoord = 3 * pl.group_count;
                            std::fill(gbuf.begin(), gbuf.end(), 0.0);
                            for (int a = 0; a < ncoord; ++a) {
                                for (int b = a; b < ncoord; ++b) {
                                    if (pl.is_block_active(a, b)) {
                                        gptrs[static_cast<std::size_t>(a * 12 + b)] =
                                            gbuf.data() + static_cast<std::size_t>(a * 12 + b) * tsz;
                                    }
                                }
                            }
                            expect(ev3_d2.compute_deriv2_atoms_3c(s1, s2, s3, pl, gptrs, ws, 0.0),
                                   "compute_deriv2_atoms_3c executes");
                            const auto got_h = reconstruct_atom_hessian(pl, gptrs, tsz);
                            for (int d1 = 0; d1 < ndof; ++d1) {
                                for (int d2 = 0; d2 < ndof; ++d2) {
                                    for (std::size_t m = 0; m < tsz; ++m) {
                                        stats.check(
                                            got_h[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                            ref_h[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                            1e-11, 1e-11,
                                            "compute_deriv2_atoms_3c matches full compute3c");
                                    }
                                }
                            }

                            // Screened 3c Hessian plan
                            constexpr double tau = 1.0e-3;
                            const auto spl =
                                ev3_d2.plan_deriv2_atoms_3c(s1, s2, s3, &sb_df, tau, 1.0);
                            gptrs.fill(nullptr);
                            std::fill(gbuf.begin(), gbuf.end(), 0.0);
                            for (int a = 0; a < ncoord; ++a) {
                                for (int b = a; b < ncoord; ++b) {
                                    if (spl.is_block_active(a, b)) {
                                        gptrs[static_cast<std::size_t>(a * 12 + b)] =
                                            gbuf.data() + static_cast<std::size_t>(a * 12 + b) * tsz;
                                    }
                                }
                            }
                            if (spl.any_active) {
                                ev3_d2.compute_deriv2_atoms_3c(s1, s2, s3, spl, gptrs, ws, 0.0);
                            }
                            const auto sgot_h = reconstruct_atom_hessian(spl, gptrs, tsz);
                            for (int d1 = 0; d1 < ndof; ++d1) {
                                for (int d2 = 0; d2 < ndof; ++d2) {
                                    for (std::size_t m = 0; m < tsz; ++m) {
                                        const double err = std::abs(
                                            sgot_h[static_cast<std::size_t>(d1 * ndof + d2)][m] -
                                            ref_h[static_cast<std::size_t>(d1 * ndof + d2)][m]);
                                        expect(err < 4.0 * tau + 1e-11,
                                               "screened compute_deriv2_atoms_3c bounded error");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2c `xs_xs`
        Evaluator ev2c_d2(aux, aux, Operator::coulomb, 2, 0.0,
                          Engine::default_parameters{}, BraKet::xs_xs);
        ev2c_d2.prescale_by(0.85);
        ev2c_d2.set_schwarz_bounds(&sb_df);
        std::vector<double> full2c(ev2c_d2.max_buffer_size(), 0.0);
        std::vector<double> gbuf2c(144u * ev2c_d2.max_shellset_size(), 0.0);
        for (int p = 0; p < aux.nshells(); ++p) {
            for (int q = 0; q < aux.nshells(); ++q) {
                const std::size_t psz = ev2c_d2.shellset_size(p, q);
                expect(ev2c_d2.compute2c(p, q, full2c.data(), ws, 0.0),
                       "compute2c d2 full reference");
                const int slot_atoms[2] = {aux.shell_atom(p), aux.shell_atom(q)};
                std::vector<std::vector<double>> ref_h(
                    static_cast<std::size_t>(ndof * ndof), std::vector<double>(psz, 0.0));
                std::size_t s_idx = 0;
                for (int c1 = 0; c1 < 6; ++c1) {
                    for (int c2 = c1; c2 < 6; ++c2, ++s_idx) {
                        const int A1 = 3 * slot_atoms[c1 / 3] + (c1 % 3);
                        const int A2 = 3 * slot_atoms[c2 / 3] + (c2 % 3);
                        for (std::size_t m = 0; m < psz; ++m) {
                            const double val = full2c[s_idx * psz + m];
                            ref_h[static_cast<std::size_t>(A1 * ndof + A2)][m] += val;
                            if (c1 != c2) {
                                ref_h[static_cast<std::size_t>(A2 * ndof + A1)][m] += val;
                            }
                        }
                    }
                }

                const auto pl2 = ev2c_d2.plan_deriv2_atoms_2c(p, q);
                std::array<double*, 144> gptrs{};
                if (pl2.group_count <= 1) {
                    expect(!pl2.any_active &&
                           !ev2c_d2.compute_deriv2_atoms_2c(p, q, pl2, gptrs, ws, 0.0),
                           "1-centre 2c d2 skipped by TI");
                } else {
                    const int ncoord = 3 * pl2.group_count;
                    std::fill(gbuf2c.begin(), gbuf2c.end(), 0.0);
                    for (int a = 0; a < ncoord; ++a) {
                        for (int b = a; b < ncoord; ++b) {
                            if (pl2.is_block_active(a, b)) {
                                gptrs[static_cast<std::size_t>(a * 12 + b)] =
                                    gbuf2c.data() + static_cast<std::size_t>(a * 12 + b) * psz;
                            }
                        }
                    }
                    expect(ev2c_d2.compute_deriv2_atoms_2c(p, q, pl2, gptrs, ws, 0.0),
                           "compute_deriv2_atoms_2c executes");
                    const auto got_h = reconstruct_atom_hessian(pl2, gptrs, psz);
                    for (int d1 = 0; d1 < ndof; ++d1) {
                        for (int d2 = 0; d2 < ndof; ++d2) {
                            for (std::size_t m = 0; m < psz; ++m) {
                                stats.check(
                                    got_h[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                    ref_h[static_cast<std::size_t>(d1 * ndof + d2)][m],
                                    1e-11, 1e-11,
                                    "compute_deriv2_atoms_2c matches full compute2c");
                            }
                        }
                    }
                }
            }
        }
    }

    stats.report("Step 7: FockContractor, TwoBodyDerivContractor & 3c/2c deriv2_atoms");
    expect(stats.failed == 0, "FockContractor, TwoBodyDerivContractor & 3c/2c deriv2_atoms");
}

}  // namespace

int main()
{
    libaoint::initialize();
    test_basis_context_validation();
    test_one_body_and_matrix();
    test_two_body_and_df();
    test_masked_and_atom_grouped_derivatives();
    test_multithreaded_shared_evaluator();
    test_block_slices_screening_cache_and_64bit_uids();
    test_workspace_and_evaluator_value_lifecycle();
    test_compute3c_batch_and_direct_contractions();
    test_reusable_contractors_and_3c_2c_deriv2_atoms();
    libaoint::finalize();
    return g_failures == 0 ? 0 : 1;
}
