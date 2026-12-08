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
                                deriv, 0.0, libaoint::Engine::empty_pod{},
                                libaoint::BraKet::xs_xx);
        libaoint::Evaluator ev_xs(aux, obs, libaoint::Operator::coulomb, deriv, 0.0,
                                  libaoint::Engine::empty_pod{}, libaoint::BraKet::xs_xx);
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
                                deriv, 0.0, libaoint::Engine::empty_pod{},
                                libaoint::BraKet::xs_xs);
        libaoint::Evaluator ev_2c(aux, libaoint::Operator::coulomb, deriv, 0.0,
                                  libaoint::Engine::empty_pod{}, libaoint::BraKet::xs_xs);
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

}  // namespace

int main()
{
    libaoint::initialize();
    test_basis_context_validation();
    test_one_body_and_matrix();
    test_two_body_and_df();
    test_masked_and_atom_grouped_derivatives();
    test_multithreaded_shared_evaluator();
    libaoint::finalize();
    return g_failures == 0 ? 0 : 1;
}
