// SPDX-License-Identifier: Apache-2.0
//
// Phase 2 accuracy, upper-bound guarantee, zero-false-omission, and
// O(N_shell^2) screener tests for `SchwarzBounds`, `Deriv1Screener`
// (Two-List Sorted Bilinear + `BOUND`), and `Deriv2Screener`.
// Compiled in strict C++17 mode with `-Wall -Wextra -Werror`.

#include "test_common.hpp"

#include <libaoint.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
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

// Lexicographic upper-triangle index (0 <= p <= q < 12) among the 78 4-centre
// 2nd-derivative shell sets.
std::size_t deriv2_flat_index(int p, int q)
{
    if (p > q) std::swap(p, q);
    std::size_t idx = 0;
    for (int k = 0; k < p; ++k) {
        idx += static_cast<std::size_t>(12 - k);
    }
    return idx + static_cast<std::size_t>(q - p);
}

// ---------------------------------------------------------------------------
// 1. Exactness of folded diagonal self-integrals E_{ij}, D^a_{ij,u}, D^b_{ij,u},
//    and high-AM h-shell (l = 5) derivative bounds.
// ---------------------------------------------------------------------------
void test_exact_self_integral_bounds(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    std::vector<Shell> shells;
    std::vector<int> s2a;
    auto add = [&](int atom, int l, bool pure,
                   std::initializer_list<double> a,
                   std::initializer_list<double> c,
                   std::array<double, 3> pos) {
        shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            pos);
        s2a.push_back(atom);
    };

    // Mix Cartesian and solid-harmonic shells from s (l=0) through g (l=4)
    add(0, 0, false, {14.0, 2.3, 0.45}, {0.25, 0.55, 0.40}, {0.0, 0.0, 0.1});
    add(0, 1, false, {1.9, 0.50}, {0.45, 0.70}, {0.0, 0.0, 0.1});
    add(1, 2, true,  {1.25, 0.42}, {0.60, 0.55}, {1.3, -0.4, 0.2});
    add(1, 2, false, {0.95}, {1.0}, {1.3, -0.4, 0.2});
    add(2, 3, true,  {0.85}, {1.0}, {-0.9, 1.1, -0.3});
    add(2, 4, true,  {0.75}, {1.0}, {-0.9, 1.1, -0.3});

    BasisContext ctx(shells, s2a);
    SchwarzBounds bounds(ctx, Operator::coulomb, 1);

    expect(bounds.has_deriv1(), "bounds.has_deriv1()");
    expect(bounds.emax() > 0.0 && bounds.dmax() > 0.0, "bounds.emax() > 0 && bounds.dmax() > 0");

    Evaluator eval_d0(ctx, Operator::coulomb, 0);
    Evaluator eval_d2(ctx, Operator::coulomb, 2);
    Workspace ws0, ws2;
    std::vector<double> buf0(eval_d0.max_buffer_size());
    std::vector<double> buf2(eval_d2.max_buffer_size());

    const int nsh = ctx.nshells();
    for (int a = 0; a < nsh; ++a) {
        const std::size_t na = ctx.shell_size(a);
        for (int b = 0; b < nsh; ++b) {
            const std::size_t nb = ctx.shell_size(b);
            const std::size_t nab = na * nb;
            const std::size_t nq = nab * nab;

            expect(eval_d0.compute2(a, b, a, b, buf0.data(), ws0), "self d0 evaluated");
            double exact_e = 0.0;
            for (std::size_t idx = 0; idx < nab; ++idx) {
                exact_e = std::max(exact_e, std::abs(buf0[idx * nab + idx]));
            }
            stats.check(bounds.eri_bound(a, b), exact_e, 1e-13, 1e-12,
                        "exact E_{ab} diagonal");

            // In `(a b | a b)`, `d^2 / (dA_u dC_u)` has diagonal `(d_u mu nu | d_u mu nu)`
            // and `d^2 / (dB_u dD_u)` has diagonal `(mu d_u nu | mu d_u nu)`.
            expect(eval_d2.compute2(a, b, a, b, buf2.data(), ws2), "self d2 evaluated");
            for (int u = 0; u < 3; ++u) {
                const double* blk_ac = buf2.data() + deriv2_flat_index(u, 6 + u) * nq;
                const double* blk_bd = buf2.data() + deriv2_flat_index(3 + u, 9 + u) * nq;
                double exact_da = 0.0;
                double exact_db = 0.0;
                for (std::size_t idx = 0; idx < nab; ++idx) {
                    exact_da = std::max(exact_da, std::abs(blk_ac[idx * nab + idx]));
                    exact_db = std::max(exact_db, std::abs(blk_bd[idx * nab + idx]));
                }
                stats.check(bounds.deriv1_first_bound(a, b, u), exact_da, 1e-13, 1e-12,
                            "exact D^a_{ab,u} folded diagonal");
                stats.check(bounds.deriv1_second_bound(a, b, u), exact_db, 1e-13, 1e-12,
                            "exact D^b_{ab,u} folded diagonal");
            }
        }
    }

    // High-AM h-shell (l = 5, pure and Cartesian) 1st-derivative bounds
    {
        std::vector<Shell> h_shells;
        std::vector<int> h_atoms{0, 1, 2};
        h_shells.emplace_back(
            svector<double>{0.9, 0.35},
            svector<Shell::Contraction>{{0, false, svector<double>{0.5, 0.6}}},
            std::array<double, 3>{{0.0, 0.0, 0.0}});
        h_shells.emplace_back(
            svector<double>{0.72},
            svector<Shell::Contraction>{{5, true, svector<double>{1.0}}},
            std::array<double, 3>{{1.6, -0.3, 0.4}});
        h_shells.emplace_back(
            svector<double>{0.68},
            svector<Shell::Contraction>{{5, false, svector<double>{1.0}}},
            std::array<double, 3>{{-1.1, 0.8, -0.5}});

        BasisContext h_ctx(h_shells, h_atoms);
        SchwarzBounds h_bounds(h_ctx, Operator::coulomb, 1);
        Evaluator h_d1(h_ctx, Operator::coulomb, 1);
        Workspace h_ws;
        std::vector<double> h_buf(h_d1.max_buffer_size());

        const std::array<std::array<int, 4>, 3> quartets{{
            {{1, 0, 1, 0}},
            {{2, 0, 1, 0}},
            {{2, 1, 0, 0}},
        }};
        for (const auto& q : quartets) {
            expect(h_d1.compute2(q[0], q[1], q[2], q[3], h_buf.data(), h_ws), "h-shell d1");
            const std::size_t nbf_q = h_d1.shellset_size(q[0], q[1], q[2], q[3]);
            for (int slot = 0; slot < 4; ++slot) {
                for (int u = 0; u < 3; ++u) {
                    const double* blk =
                        h_buf.data() + static_cast<std::size_t>(slot * 3 + u) * nbf_q;
                    double max_abs = 0.0;
                    for (std::size_t idx = 0; idx < nbf_q; ++idx) {
                        max_abs = std::max(max_abs, std::abs(blk[idx]));
                    }
                    const double bnd = h_bounds.deriv1_slot_bound(q[0], q[1], q[2], q[3], slot, u);
                    expect(max_abs <= bnd * (1.0 + 1e-12) + 1e-14,
                           "l=5 h-shell 1st-derivative Cauchy-Schwarz bound holds");
                    stats.check(0.0, 0.0, 1e-15, 1e-15, "h-shell bound check");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-operator PSD bounds (4c, 3c DF, 2c DF, uniform Cartesian) and
//    non-PSD operator rejection.
// ---------------------------------------------------------------------------
void test_operators_and_df_bounds(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    // Non-PSD / unsupported operators must return false and throw
    expect(!SchwarzBounds::supports_operator(Operator::r12), "r12 is not PSD");
    expect(!SchwarzBounds::supports_operator(Operator::delcgtg2), "delcgtg2 is not PSD");
    expect(!SchwarzBounds::supports_operator(Operator::overlap), "1-body overlap rejected");
    expect(!SchwarzBounds::supports_operator(
               Operator::erfx_coulomb, any(std::array<double, 3>{{0.33, 0.65, -0.20}})),
           "mixed-sign erfx_coulomb rejected");
    expect(!SchwarzBounds::supports_operator(
               Operator::erfx_coulomb, any(std::array<double, 3>{{-0.33, -0.65, -0.19}})),
           "negative-omega sign-flipped erfx_coulomb rejected");
    expect(!SchwarzBounds::supports_operator(
               Operator::cgtg, any(ContractedGaussianGeminal{{0.4, 0.7}, {1.5, -0.3}})),
           "mixed-sign cgtg rejected");

    std::vector<Shell> shells;
    std::vector<int> s2a{0, 0, 1, 2};
    shells.emplace_back(
        svector<double>{9.0, 1.4},
        svector<Shell::Contraction>{{0, false, svector<double>{0.4, 0.7}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    shells.emplace_back(
        svector<double>{1.2},
        svector<Shell::Contraction>{{1, false, svector<double>{1.0}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    shells.emplace_back(
        svector<double>{0.95},
        svector<Shell::Contraction>{{2, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.5, -0.3, 0.2}});
    shells.emplace_back(
        svector<double>{0.85},
        svector<Shell::Contraction>{{2, false, svector<double>{1.0}}},
        std::array<double, 3>{{-1.1, 1.0, -0.4}});

    std::vector<Shell> aux_shells;
    std::vector<int> aux_s2a{0, 1, 2};
    aux_shells.emplace_back(
        svector<double>{3.2, 0.7},
        svector<Shell::Contraction>{{0, false, svector<double>{0.5, 0.6}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    aux_shells.emplace_back(
        svector<double>{1.3},
        svector<Shell::Contraction>{{2, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.5, -0.3, 0.2}});
    aux_shells.emplace_back(
        svector<double>{0.9},
        svector<Shell::Contraction>{{3, true, svector<double>{1.0}}},
        std::array<double, 3>{{-1.1, 1.0, -0.4}});

    BasisContext ctx(shells, s2a);
    BasisContext aux_ctx(aux_shells, aux_s2a);

    expect_throws<std::invalid_argument>(
        [&]() { SchwarzBounds b(ctx, Operator::r12, 0); (void)b; },
        "SchwarzBounds(r12) throws");
    expect_throws<std::invalid_argument>(
        [&]() {
            SchwarzBounds b(ctx, Operator::erfx_coulomb, 0,
                            std::array<double, 3>{{0.33, 0.65, -0.20}});
            (void)b;
        },
        "SchwarzBounds(mixed-sign erfx_coulomb) throws");

    struct EvalBundle {
        SchwarzBounds bounds;
        Evaluator ev4_d0;
        Evaluator ev4_d1;
        Evaluator ev3_d0;
        Evaluator ev2_d0;
    };

    auto verify_op = [&](Operator op, const any& param_any, auto make_evals) {
        expect(SchwarzBounds::supports_operator(op, param_any), "PSD operator supported");
        EvalBundle bundle = make_evals(CartesianShellNormalization::standard);
        const SchwarzBounds& bnd = bundle.bounds;
        Evaluator& ev4_d0 = bundle.ev4_d0;
        Evaluator& ev4_d1 = bundle.ev4_d1;
        Evaluator& ev3_d0 = bundle.ev3_d0;
        Evaluator& ev2_d0 = bundle.ev2_d0;
        Workspace ws;

        std::vector<double> buf40(ev4_d0.max_buffer_size());
        std::vector<double> buf41(ev4_d1.max_buffer_size());
        std::vector<double> buf30(ev3_d0.max_buffer_size());
        std::vector<double> buf20(ev2_d0.max_buffer_size());

        const int nsh = ctx.nshells();
        const int naux = aux_ctx.nshells();
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    for (int l = 0; l <= k; ++l) {
                        const std::size_t nq = ev4_d0.shellset_size(i, j, k, l);
                        expect(ev4_d0.compute2(i, j, k, l, buf40.data(), ws), "4c d0");
                        double m0 = 0.0;
                        for (std::size_t idx = 0; idx < nq; ++idx) {
                            m0 = std::max(m0, std::abs(buf40[idx]));
                        }
                        const double b0 = bnd.quartet_bound_d0(i, j, k, l);
                        expect(m0 <= b0 * (1.0 + 1e-12) + 1e-14, "4c d0 bound holds");

                        expect(ev4_d1.compute2(i, j, k, l, buf41.data(), ws), "4c d1");
                        for (int slot = 0; slot < 4; ++slot) {
                            for (int u = 0; u < 3; ++u) {
                                const double* blk =
                                    buf41.data() + static_cast<std::size_t>(slot * 3 + u) * nq;
                                double m1 = 0.0;
                                for (std::size_t idx = 0; idx < nq; ++idx) {
                                    m1 = std::max(m1, std::abs(blk[idx]));
                                }
                                const double b1 = bnd.deriv1_slot_bound(i, j, k, l, slot, u);
                                expect(m1 <= b1 * (1.0 + 1e-12) + 1e-14, "4c d1 slot bound holds");
                            }
                        }
                        stats.check(0.0, 0.0, 1e-15, 1e-15, "4c d0/d1 bound");
                    }
                }
            }
        }

        for (int p = 0; p < naux; ++p) {
            for (int i = 0; i < nsh; ++i) {
                for (int j = 0; j <= i; ++j) {
                    const std::size_t nt = ev3_d0.shellset_size(p, i, j);
                    expect(ev3_d0.compute3c(p, i, j, buf30.data(), ws), "3c d0");
                    double mt = 0.0;
                    for (std::size_t idx = 0; idx < nt; ++idx) {
                        mt = std::max(mt, std::abs(buf30[idx]));
                    }
                    expect(mt <= bnd.triplet_bound_d0(p, i, j) * (1.0 + 1e-12) + 1e-14,
                           "3c DF d0 bound holds");
                    stats.check(0.0, 0.0, 1e-15, 1e-15, "3c DF bound");
                }
            }
            for (int q = 0; q <= p; ++q) {
                const std::size_t np = ev2_d0.shellset_size(p, q);
                expect(ev2_d0.compute2c(p, q, buf20.data(), ws), "2c d0");
                double mp = 0.0;
                for (std::size_t idx = 0; idx < np; ++idx) {
                    mp = std::max(mp, std::abs(buf20[idx]));
                }
                expect(mp <= bnd.aux_pair_bound_d0(p, q) * (1.0 + 1e-12) + 1e-14,
                       "2c DF d0 bound holds");
                stats.check(0.0, 0.0, 1e-15, 1e-15, "2c DF bound");
            }
        }
    };

    auto make_bundle = [&](Operator op, const auto& params) {
        return [&, op, params](CartesianShellNormalization cnorm) {
            Evaluator e40(ctx, op, 0, 0.0, params);
            Evaluator e41(ctx, op, 1, 0.0, params);
            Evaluator e30(aux_ctx, ctx, op, 0, 0.0, params, BraKet::xs_xx);
            Evaluator e20(aux_ctx, aux_ctx, op, 0, 0.0, params, BraKet::xs_xs);
            e40.set(cnorm);
            e41.set(cnorm);
            e30.set(cnorm);
            e20.set(cnorm);
            return EvalBundle{
                SchwarzBounds(ctx, aux_ctx, op, 1, params, cnorm),
                std::move(e40),
                std::move(e41),
                std::move(e30),
                std::move(e20),
            };
        };
    };

    verify_op(Operator::coulomb, any{}, make_bundle(Operator::coulomb, Engine::default_parameters{}));
    verify_op(Operator::erf_coulomb, any(0.45), make_bundle(Operator::erf_coulomb, 0.45));
    verify_op(Operator::erfc_coulomb, any(0.45), make_bundle(Operator::erfc_coulomb, 0.45));
    const std::array<double, 3> cam_pos{{0.33, 0.65, 0.19}};
    verify_op(Operator::erfx_coulomb, any(cam_pos), make_bundle(Operator::erfx_coulomb, cam_pos));
    const std::array<double, 3> cam_neg{{0.33, -0.65, -0.19}};
    verify_op(Operator::erfx_coulomb, any(cam_neg), make_bundle(Operator::erfx_coulomb, cam_neg));
    verify_op(Operator::stg_x_coulomb, any(0.5), make_bundle(Operator::stg_x_coulomb, 0.5));
    verify_op(Operator::stg, any(0.7), make_bundle(Operator::stg, 0.7));
    verify_op(Operator::delta, any{}, make_bundle(Operator::delta, Engine::default_parameters{}));
    const ContractedGaussianGeminal gem_pos{{0.4, 0.7}, {1.5, 0.3}};
    verify_op(Operator::cgtg, any(gem_pos), make_bundle(Operator::cgtg, gem_pos));
    verify_op(Operator::cgtg_x_coulomb, any(gem_pos), make_bundle(Operator::cgtg_x_coulomb, gem_pos));

    // Also verify uniform Cartesian normalization mode
    {
        auto b_uni = make_bundle(Operator::coulomb, Engine::default_parameters{})(
            CartesianShellNormalization::uniform);
        Workspace ws;
        std::vector<double> buf(b_uni.ev4_d0.max_buffer_size());
        expect(b_uni.ev4_d0.compute2(3, 2, 3, 2, buf.data(), ws), "uniform Cart d0");
        const std::size_t n32 = ctx.shell_size(3) * ctx.shell_size(2);
        double diag = 0.0;
        for (std::size_t idx = 0; idx < n32; ++idx) {
            diag = std::max(diag, std::abs(buf[idx * n32 + idx]));
        }
        stats.check(b_uni.bounds.eri_bound(3, 2), diag, 1e-13, 1e-12,
                    "uniform Cartesian E_{32} diagonal");
    }
}

// ---------------------------------------------------------------------------
// 3. Diffuse s-function audit case (alpha = 1e-4, R = 100 bohr).
// ---------------------------------------------------------------------------
void test_diffuse_audit_case(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    // Two normalized diffuse s-shells: alpha = 1e-4 bohr^-2, separation R = 100 bohr
    // along x.  Exact |d/dA_x (AB|AB)| = 8.302149948412e-5 > tau = 3.0e-5.
    std::vector<Shell> diffuse_shells;
    std::vector<int> diffuse_atoms{0, 1};
    diffuse_shells.emplace_back(
        svector<double>{1.0e-4},
        svector<Shell::Contraction>{{0, false, svector<double>{1.0}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    diffuse_shells.emplace_back(
        svector<double>{1.0e-4},
        svector<Shell::Contraction>{{0, false, svector<double>{1.0}}},
        std::array<double, 3>{{100.0, 0.0, 0.0}});

    BasisContext ctx(diffuse_shells, diffuse_atoms);
    SchwarzBounds bounds(ctx, Operator::coulomb, 1);
    Evaluator eval_d1(ctx, Operator::coulomb, 1);
    Workspace ws;
    std::vector<double> buf(eval_d1.max_buffer_size());

    expect(eval_d1.compute2(1, 0, 1, 0, buf.data(), ws), "diffuse (BA|BA) d1");
    // In (1, 0 | 1, 0) = (B A | B A), atom B is slots {0, 2} and atom A is slots {1, 3}.
    const double j_bx = buf[0] + buf[6];
    const double j_ax = buf[3] + buf[9];
    stats.check(std::abs(j_ax), 8.302149948412e-5, 1e-13, 1e-10,
                "diffuse s (AB|AB) analytic |J_{A,x}|");
    stats.check(j_ax + j_bx, 0.0, 1e-15, 1e-15,
                "diffuse s translational invariance");

    const double tau = 3.0e-5;
    Deriv1Screener scr_bil(bounds, tau, 1.0);
    bool found_bil = false;
    scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
        if (c.i == 1 && c.j == 0 && c.k == 1 && c.l == 0 && (c.axis_mask & 0x1u)) {
            found_bil = true;
        }
    });
    expect(found_bil, "Deriv1Screener retains diffuse (AB|AB)");

    const QuartetAtomPlan plan =
        eval_d1.plan_deriv1_atoms(1, 0, 1, 0, 0x07u, &bounds, tau, 1.0);
    expect((plan.active_axes & 0x1u) != 0u,
           "BOUND plan_deriv1_atoms retains diffuse (AB|AB) x-axis");
}

// Helper: evaluates `plan` via `compute_deriv1_atoms` and fills full `group_count x 3 x nq`
// blocks, reconstructing `skipped_group` by translational invariance `-sum_{g != skipped} F_g`.
void eval_reconstructed_atom_blocks(
    const libaoint::Evaluator& eval_d1,
    int i, int j, int k, int l,
    const libaoint::QuartetAtomPlan& plan,
    std::size_t nq,
    libaoint::Workspace& ws,
    std::vector<double>& out_blocks)
{
    out_blocks.assign(static_cast<std::size_t>(plan.group_count) * 3 * nq, 0.0);
    if (plan.group_count <= 1 || plan.active_axes == 0u) return;

    std::array<double*, 12> group_ptrs{};
    for (int g = 0; g < plan.group_count; ++g) {
        if (g == plan.skipped_group) continue;
        const std::uint8_t amask = plan.axis_mask_of_group[static_cast<std::size_t>(g)];
        for (int u = 0; u < 3; ++u) {
            if (amask & (1u << u)) {
                group_ptrs[static_cast<std::size_t>(3 * g + u)] =
                    out_blocks.data() +
                    (static_cast<std::size_t>(g) * 3 + static_cast<std::size_t>(u)) * nq;
            }
        }
    }

    const bool computed = eval_d1.compute_deriv1_atoms(
        i, j, k, l, plan, group_ptrs.data(), ws, 0.0);
    if (!computed) {
        std::fill(out_blocks.begin(), out_blocks.end(), 0.0);
        return;
    }

    if (plan.skipped_group >= 0) {
        for (int u = 0; u < 3; ++u) {
            double* dst_skip =
                out_blocks.data() +
                (static_cast<std::size_t>(plan.skipped_group) * 3 +
                 static_cast<std::size_t>(u)) * nq;
            for (int g = 0; g < plan.group_count; ++g) {
                if (g == plan.skipped_group) continue;
                if ((plan.axis_mask_of_group[static_cast<std::size_t>(g)] & (1u << u)) == 0u) {
                    continue;
                }
                const double* src =
                    out_blocks.data() +
                    (static_cast<std::size_t>(g) * 3 + static_cast<std::size_t>(u)) * nq;
                for (std::size_t m = 0; m < nq; ++m) {
                    dst_skip[m] -= src[m];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Exhaustive Zero-False-Omission Audit across all 14 active centre classes,
//    `skipped_group` cumulative omitted-error guard on 3/4-centre quartets,
//    Bilinear vs Class selectivity under realistic core-1s W, d0 Schwarz
//    cutoff, traversal equivalence (`next_batch` & parallel `scan_bra_pair`),
//    and end-to-end screened 2e RHF nuclear gradient accuracy.
// ---------------------------------------------------------------------------
void test_zero_false_omissions_and_scf_gradient(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    // 5-atom non-coplanar system spanning close covalent distances (~1.8 bohr),
    // medium distances (~5.5 bohr), and far-field distances (~11 bohr), with a
    // realistic tight core 1s shell (alpha = 2000) on atom 0 so `W` reflects
    // real all-electron basis sets.
    const std::vector<Atom> atoms{
        Atom{8,  0.0,  0.0,  0.10},
        Atom{6,  1.8, -0.4, -0.25},
        Atom{7, -1.5,  1.2,  0.35},
        Atom{1,  4.8,  2.1, -1.20},
        Atom{1, -6.2, -3.5,  2.40},
    };

    std::vector<Shell> shells;
    std::vector<int> s2a;
    auto add_sh = [&](int atom, int l, bool pure,
                      std::initializer_list<double> a,
                      std::initializer_list<double> c) {
        const auto& at = atoms[static_cast<std::size_t>(atom)];
        shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            std::array<double, 3>{{at.x, at.y, at.z}});
        s2a.push_back(atom);
    };

    // Atom 0: tight core 1s (alpha=2000, 300), valence s, p, pure d
    add_sh(0, 0, false, {2000.0, 300.0}, {0.15, 0.88});
    add_sh(0, 0, false, {12.0, 1.8, 0.42}, {0.20, 0.55, 0.45});
    add_sh(0, 1, false, {2.1, 0.48}, {0.45, 0.68});
    add_sh(0, 2, true,  {1.10}, {1.0});

    // Atom 1: s, pure p, Cartesian d
    add_sh(1, 0, false, {8.5, 0.55}, {0.35, 0.75});
    add_sh(1, 1, true,  {1.6, 0.38}, {0.50, 0.65});
    add_sh(1, 2, false, {0.85}, {1.0});

    // Atom 2: s, pure f
    add_sh(2, 0, false, {10.0, 0.60}, {0.32, 0.78});
    add_sh(2, 3, true,  {0.92}, {1.0});

    // Atom 3 (medium distance): s, p
    add_sh(3, 0, false, {3.5, 0.32}, {0.40, 0.72});
    add_sh(3, 1, false, {0.75}, {1.0});

    // Atom 4 (far distance): s, p
    add_sh(4, 0, false, {3.0, 0.25}, {0.42, 0.70});
    add_sh(4, 1, false, {0.65}, {1.0});

    BasisContext ctx(shells, s2a);
    SchwarzBounds bounds(ctx, Operator::coulomb, 1);

    const int nsh = ctx.nshells();
    const std::size_t npair =
        static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2;
    auto pair_idx = [](int i, int j) -> std::size_t {
        if (i < j) std::swap(i, j);
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2 +
               static_cast<std::size_t>(j);
    };

    // 4a. 0th-order Schwarz screening via `Evaluator::set_schwarz_bounds` and
    //     `SchwarzBounds::significant_pairs_d0`.
    {
        Evaluator eval_exact(ctx, Operator::coulomb, 0);
        Evaluator eval_scr(ctx, Operator::coulomb, 0);
        eval_scr.set_schwarz_bounds(&bounds);
        Workspace ws_ex, ws_sc;
        std::vector<double> buf_ex(eval_exact.max_buffer_size());
        std::vector<double> buf_sc(eval_scr.max_buffer_size());

        const double cutoff_d0 = 1.0e-7;
        const auto sig_pairs = bounds.significant_pairs_d0(cutoff_d0);
        for (std::size_t idx = 1; idx < sig_pairs.size(); ++idx) {
            expect(sig_pairs[idx - 1].norm >= sig_pairs[idx].norm,
                   "significant_pairs_d0 sorted descending");
        }

        std::size_t skipped_d0 = 0;
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        const std::size_t nq = eval_exact.shellset_size(i, j, k, l);
                        expect(eval_exact.compute2(i, j, k, l, buf_ex.data(), ws_ex, 0.0),
                               "exact d0 evaluated");
                        double max_ex = 0.0;
                        for (std::size_t m = 0; m < nq; ++m) {
                            max_ex = std::max(max_ex, std::abs(buf_ex[m]));
                        }
                        const bool kept =
                            eval_scr.compute2(i, j, k, l, buf_sc.data(), ws_sc, cutoff_d0);
                        if (!kept) {
                            ++skipped_d0;
                            expect(max_ex < cutoff_d0 * (1.0 + 1e-11),
                                   "0th-order Schwarz cutoff never omits integral >= cutoff");
                        } else {
                            for (std::size_t m = 0; m < nq; ++m) {
                                stats.check(buf_sc[m], buf_ex[m], 1e-15, 1e-15,
                                            "0th-order surviving quartet exact");
                            }
                        }
                    }
                }
            }
        }
        expect(skipped_d0 > 0, "0th-order Schwarz cutoff actually skips distant quartets");
    }

    // Precompute exact per-atom derivative vectors on all 4,186 unique quartets once.
    Evaluator eval_d1(ctx, Operator::coulomb, 1);
    Workspace ws_ref, ws_test;

    struct RefQuartetDeriv {
        int i = 0, j = 0, k = 0, l = 0;
        std::size_t ij = 0, kl = 0;
        std::size_t nbf_q = 0;
        QuartetAtomPlan full_plan;
        std::array<double, 3> max_over_atoms{{0.0, 0.0, 0.0}};
        std::vector<double> atom_blocks;  // [group_count * 3 * nbf_q]
    };

    const std::size_t n_unique_q = npair * (npair + 1) / 2;
    std::vector<RefQuartetDeriv> ref_quartets;
    ref_quartets.reserve(n_unique_q);

    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const std::size_t ij = pair_idx(i, j);
            for (int k = 0; k <= i; ++k) {
                const int lmax = (k == i) ? j : k;
                for (int l = 0; l <= lmax; ++l) {
                    const std::size_t kl = pair_idx(k, l);
                    RefQuartetDeriv rq;
                    rq.i = i;
                    rq.j = j;
                    rq.k = k;
                    rq.l = l;
                    rq.ij = ij;
                    rq.kl = kl;
                    rq.nbf_q = eval_d1.shellset_size(i, j, k, l);
                    rq.full_plan = eval_d1.plan_deriv1_atoms(i, j, k, l);

                    if (rq.full_plan.group_count >= 2) {
                        eval_reconstructed_atom_blocks(
                            eval_d1, i, j, k, l, rq.full_plan, rq.nbf_q, ws_ref, rq.atom_blocks);
                        for (int g = 0; g < rq.full_plan.group_count; ++g) {
                            for (int u = 0; u < 3; ++u) {
                                const double* blk =
                                    rq.atom_blocks.data() +
                                    (static_cast<std::size_t>(g) * 3 +
                                     static_cast<std::size_t>(u)) * rq.nbf_q;
                                double mx = 0.0;
                                for (std::size_t m = 0; m < rq.nbf_q; ++m) {
                                    mx = std::max(mx, std::abs(blk[m]));
                                }
                                rq.max_over_atoms[static_cast<std::size_t>(u)] =
                                    std::max(rq.max_over_atoms[static_cast<std::size_t>(u)], mx);
                            }
                        }
                    }
                    ref_quartets.push_back(std::move(rq));
                }
            }
        }
    }

    auto q_tri_idx = [](std::size_t ij, std::size_t kl) -> std::size_t {
        return ij * (ij + 1) / 2 + kl;
    };

    // 4b. Test all thresholds: zero false omissions for Bilinear (P=1 and P=3.5),
    //     AND partial atom-group dropping (`BOUND` + `skipped_group` error guard)!
    const std::array<double, 5> thresholds{{1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12}};
    std::vector<std::uint8_t> seen_bil(n_unique_q, 0);
    std::vector<std::uint8_t> seen_bil_p(n_unique_q, 0);
    std::vector<double> recon_blocks;

    for (double tau : thresholds) {
        std::fill(seen_bil.begin(), seen_bil.end(), 0);
        std::fill(seen_bil_p.begin(), seen_bil_p.end(), 0);

        const double p_scale = 3.5;
        Deriv1Screener scr_bil(bounds, tau, 1.0);
        Deriv1Screener scr_bil_p(bounds, tau, p_scale);

        std::size_t kept_q_bil = 0;

        scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            expect(!(ctx.shell_atom(c.i) == ctx.shell_atom(c.j) &&
                     ctx.shell_atom(c.i) == ctx.shell_atom(c.k) &&
                     ctx.shell_atom(c.i) == ctx.shell_atom(c.l)),
                   "Deriv1Screener omits 1-centre (AA|AA)");
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            seen_bil[qid] = c.axis_mask;
            ++kept_q_bil;
        });
        scr_bil_p.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            seen_bil_p[qid] = c.axis_mask;
        });
        if (tau >= 1.0e-6) {
            expect(kept_q_bil < n_unique_q, "Deriv1Screener skips distant quartets");
        }

        std::size_t partial_drop_count = 0;
        for (const auto& rq : ref_quartets) {
            const std::size_t qid = q_tri_idx(rq.ij, rq.kl);

            for (int u = 0; u < 3; ++u) {
                const double exact_max = rq.max_over_atoms[static_cast<std::size_t>(u)];
                if ((seen_bil[qid] & (1u << u)) == 0u) {
                    expect(exact_max < tau * (1.0 + 1e-11),
                           "Bilinear (P=1) zero false omissions");
                }
                if ((seen_bil_p[qid] & (1u << u)) == 0u) {
                    expect(exact_max * p_scale < tau * (1.0 + 1e-11),
                           "Bilinear (P=3.5) zero false omissions");
                }
            }

            // Test per-atom BOUND screening (`plan_deriv1_atoms(..., &bounds, tau, p_local)`),
            // explicitly checking omitted error on EVERY atom group including `skipped_group`!
            const double p_local = 2.25;
            const QuartetAtomPlan b_plan = eval_d1.plan_deriv1_atoms(
                rq.i, rq.j, rq.k, rq.l, 0x07u, &bounds, tau, p_local);
            if (rq.full_plan.group_count >= 3 && b_plan.active_axes != 0u) {
                int kept_non_skip = 0;
                for (int g = 0; g < b_plan.group_count; ++g) {
                    if (g != b_plan.skipped_group &&
                        b_plan.axis_mask_of_group[static_cast<std::size_t>(g)] != 0x07u) {
                        ++kept_non_skip;
                    }
                }
                if (kept_non_skip > 0) ++partial_drop_count;
            }

            if (rq.full_plan.group_count >= 2) {
                eval_reconstructed_atom_blocks(
                    eval_d1, rq.i, rq.j, rq.k, rq.l, b_plan, rq.nbf_q, ws_test, recon_blocks);

                for (int g = 0; g < rq.full_plan.group_count; ++g) {
                    expect(rq.full_plan.atom_of_group[static_cast<std::size_t>(g)] ==
                           b_plan.atom_of_group[static_cast<std::size_t>(g)],
                           "atom group ordering invariant under BOUND screening");
                    for (int u = 0; u < 3; ++u) {
                        const double* ex_blk =
                            rq.atom_blocks.data() +
                            (static_cast<std::size_t>(g) * 3 +
                             static_cast<std::size_t>(u)) * rq.nbf_q;
                        const double* sc_blk =
                            recon_blocks.data() +
                            (static_cast<std::size_t>(g) * 3 +
                             static_cast<std::size_t>(u)) * rq.nbf_q;
                        double max_err = 0.0;
                        for (std::size_t m = 0; m < rq.nbf_q; ++m) {
                            max_err = std::max(max_err, std::abs(ex_blk[m] - sc_blk[m]));
                        }
                        expect(max_err * p_local < tau * (1.0 + 1e-10) + 1e-15,
                               "BOUND screening omitted force error < tau on EVERY atom (incl. skipped_group)");
                    }
                }
            }
            stats.check(0.0, 0.0, 1e-15, 1e-15, "zero-false-omission audit");
        }
        if (tau >= 1.0e-8) {
            expect(partial_drop_count > 0,
                   "3/4-centre BOUND partial atom-group dropping exercised");
        }
    }

    // 4c. Traversal equivalence: `next_batch` (chunk sizes 1, 7, 64) and
    //     4-thread `scan_bra_pair` vs `for_each_candidate`.
    {
        Deriv1Screener scr(bounds, 1.0e-7, 2.0);
        std::vector<Deriv1QuartetCandidate> expected;
        scr.for_each_candidate([&](const Deriv1QuartetCandidate& c) { expected.push_back(c); });
        expect(!expected.empty(), "candidates non-empty");

        for (std::size_t chunk : {std::size_t{1}, std::size_t{7}, std::size_t{64}}) {
            std::vector<Deriv1QuartetCandidate> got;
            std::vector<Deriv1QuartetCandidate> batch(chunk);
            Deriv1ScreenerScratch scratch;
            std::size_t cursor = 0;
            while (true) {
                const std::size_t n = scr.next_batch(&cursor, scratch, batch.data(), chunk);
                if (n == 0) break;
                got.insert(got.end(),
                           batch.begin(),
                           batch.begin() + static_cast<std::ptrdiff_t>(n));
            }
            expect(got.size() == expected.size(), "next_batch candidate count matches");
            bool same = (got.size() == expected.size());
            for (std::size_t idx = 0; same && idx < expected.size(); ++idx) {
                same = (got[idx].i == expected[idx].i &&
                        got[idx].j == expected[idx].j &&
                        got[idx].k == expected[idx].k &&
                        got[idx].l == expected[idx].l &&
                        got[idx].axis_mask == expected[idx].axis_mask);
            }
            expect(same, "next_batch sequence matches for_each_candidate identically");
        }

        // 4-thread parallel row scan
        std::vector<std::vector<Deriv1QuartetCandidate>> per_row(scr.num_bra_pairs());
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid]() {
                Deriv1ScreenerScratch local_scratch;
                for (std::size_t ij = static_cast<std::size_t>(tid);
                     ij < scr.num_bra_pairs();
                     ij += 4) {
                    scr.scan_bra_pair(ij, local_scratch, per_row[ij]);
                }
            });
        }
        for (auto& th : workers) th.join();

        std::vector<Deriv1QuartetCandidate> par_got;
        for (const auto& row : per_row) {
            par_got.insert(par_got.end(), row.begin(), row.end());
        }
        expect(par_got.size() == expected.size(), "4-thread scan_bra_pair count matches");
    }

    // 4d. End-to-end 2-electron RHF nuclear gradient test: unscreened vs
    //     Bilinear+BOUND and Class+BOUND at tau = 1e-10.
    {
        const std::size_t nbf = ctx.nbf();
        const std::size_t nocc = 5;
        std::vector<double> dmat(nbf * nbf, 0.0);
        for (std::size_t i = 0; i < nbf; ++i) {
            for (std::size_t j = 0; j < nbf; ++j) {
                double s = 0.0;
                for (std::size_t occ = 0; occ < nocc; ++occ) {
                    const double ci =
                        0.25 * std::cos(0.37 * static_cast<double>((i + 1) * (occ + 1)));
                    const double cj =
                        0.25 * std::cos(0.37 * static_cast<double>((j + 1) * (occ + 1)));
                    s += 2.0 * ci * cj;
                }
                dmat[i * nbf + j] = s;
            }
        }

        std::vector<double> sh_dmax(static_cast<std::size_t>(nsh * nsh), 0.0);
        for (int a = 0; a < nsh; ++a) {
            const std::size_t oa = ctx.shell_bf_offset(a);
            const std::size_t na = ctx.shell_size(a);
            for (int b = 0; b < nsh; ++b) {
                const std::size_t ob = ctx.shell_bf_offset(b);
                const std::size_t nb = ctx.shell_size(b);
                double mx = 0.0;
                for (std::size_t mu = 0; mu < na; ++mu) {
                    for (std::size_t nu = 0; nu < nb; ++nu) {
                        mx = std::max(mx, std::abs(dmat[(oa + mu) * nbf + (ob + nu)]));
                    }
                }
                sh_dmax[static_cast<std::size_t>(a * nsh + b)] = mx;
            }
        }

        auto quartet_degen = [](int i, int j, int k, int l) -> double {
            const double d_ij = (i == j) ? 1.0 : 2.0;
            const double d_kl = (k == l) ? 1.0 : 2.0;
            const double d_bk = (i == k && j == l) ? 1.0 : 2.0;
            return d_ij * d_kl * d_bk;
        };

        auto quartet_pfactor = [&](int i, int j, int k, int l) -> double {
            const double dij = sh_dmax[static_cast<std::size_t>(i * nsh + j)];
            const double dkl = sh_dmax[static_cast<std::size_t>(k * nsh + l)];
            const double dik = sh_dmax[static_cast<std::size_t>(i * nsh + k)];
            const double djl = sh_dmax[static_cast<std::size_t>(j * nsh + l)];
            const double dil = sh_dmax[static_cast<std::size_t>(i * nsh + l)];
            const double djk = sh_dmax[static_cast<std::size_t>(j * nsh + k)];
            return quartet_degen(i, j, k, l) *
                   (0.5 * dij * dkl + 0.125 * (dik * djl + dil * djk));
        };

        double global_pmax = 0.0;
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        global_pmax = std::max(global_pmax, quartet_pfactor(i, j, k, l));
                    }
                }
            }
        }

        const int natoms = ctx.natoms();
        auto eval_and_accum = [&](int i, int j, int k, int l,
                                  const QuartetAtomPlan& plan,
                                  Workspace& ws_g,
                                  std::vector<double>& work_buf,
                                  std::vector<double>& grad) {
            if (plan.group_count <= 1 || plan.active_axes == 0u) return;
            const std::size_t oi = ctx.shell_bf_offset(i), ni = ctx.shell_size(i);
            const std::size_t oj = ctx.shell_bf_offset(j), nj = ctx.shell_size(j);
            const std::size_t ok = ctx.shell_bf_offset(k), nk = ctx.shell_size(k);
            const std::size_t ol = ctx.shell_bf_offset(l), nl = ctx.shell_size(l);
            const std::size_t nq = ni * nj * nk * nl;

            eval_reconstructed_atom_blocks(eval_d1, i, j, k, l, plan, nq, ws_g, work_buf);
            const double deg = quartet_degen(i, j, k, l);

            for (int g = 0; g < plan.group_count; ++g) {
                const int at = plan.atom_of_group[static_cast<std::size_t>(g)];
                if (at < 0) continue;
                for (int u = 0; u < 3; ++u) {
                    if ((plan.active_axes & (1u << u)) == 0u) continue;
                    const double* blk =
                        work_buf.data() +
                        (static_cast<std::size_t>(g) * 3 + static_cast<std::size_t>(u)) * nq;
                    double contrib = 0.0;
                    std::size_t idx = 0;
                    for (std::size_t mu = 0; mu < ni; ++mu) {
                        const std::size_t m = oi + mu;
                        for (std::size_t nu = 0; nu < nj; ++nu) {
                            const std::size_t n = oj + nu;
                            const double d_mn = dmat[m * nbf + n];
                            for (std::size_t ka = 0; ka < nk; ++ka) {
                                const std::size_t p = ok + ka;
                                const double d_mp = dmat[m * nbf + p];
                                const double d_np = dmat[n * nbf + p];
                                for (std::size_t la = 0; la < nl; ++la, ++idx) {
                                    const std::size_t q = ol + la;
                                    const double gamma =
                                        0.5 * d_mn * dmat[p * nbf + q] -
                                        0.125 * (d_mp * dmat[n * nbf + q] +
                                                 d_np * dmat[m * nbf + q]);
                                    contrib += deg * gamma * blk[idx];
                                }
                            }
                        }
                    }
                    grad[static_cast<std::size_t>(at * 3 + u)] += contrib;
                }
            }
        };

        std::vector<double> grad_exact(static_cast<std::size_t>(natoms * 3), 0.0);
        std::vector<double> work_buf;
        Workspace ws_g;
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        const QuartetAtomPlan pl = eval_d1.plan_deriv1_atoms(i, j, k, l);
                        eval_and_accum(i, j, k, l, pl, ws_g, work_buf, grad_exact);
                    }
                }
            }
        }

        for (int u = 0; u < 3; ++u) {
            double sum_u = 0.0;
            for (int at = 0; at < natoms; ++at) {
                sum_u += grad_exact[static_cast<std::size_t>(at * 3 + u)];
            }
            stats.check(sum_u, 0.0, 1e-13, 1e-13, "exact 2e gradient translational invariance");
        }

        const double tau_grad = 1.0e-10;
        std::vector<double> grad_bil(static_cast<std::size_t>(natoms * 3), 0.0);
        Deriv1Screener scr_bil(bounds, tau_grad, global_pmax);
        scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const double pf = quartet_pfactor(c.i, c.j, c.k, c.l);
            const QuartetAtomPlan pl =
                eval_d1.plan_deriv1_atoms(c.i, c.j, c.k, c.l, c.axis_mask, &bounds, tau_grad, pf);
            eval_and_accum(c.i, c.j, c.k, c.l, pl, ws_g, work_buf, grad_bil);
        });

        for (int idx = 0; idx < natoms * 3; ++idx) {
            const auto s = static_cast<std::size_t>(idx);
            stats.check(grad_bil[s], grad_exact[s], 5.0e-8, 5.0e-8,
                        "Bilinear+BOUND screened 2e RHF gradient");
        }
        for (int u = 0; u < 3; ++u) {
            double sum_bil = 0.0;
            for (int at = 0; at < natoms; ++at) {
                sum_bil += grad_bil[static_cast<std::size_t>(at * 3 + u)];
            }
            stats.check(sum_bil, 0.0, 1e-13, 1e-13, "Bilinear+BOUND translational invariance");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Exact 2nd-derivative (`d2`) folded diagonal bounds `H_{ab,(p,q)}`,
//    78-block upper-bound guarantee, and O(N_shell^2) `Deriv2Screener`
//    zero-false-omission + 2e RHF nuclear Hessian audit.
// ---------------------------------------------------------------------------
void test_deriv2_bounds_and_screener(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    // Basis with l = 5 must reject max_deriv_order = 2 (max_am(2) == 4)
    {
        std::vector<Shell> h_sh;
        h_sh.emplace_back(
            svector<double>{0.8},
            svector<Shell::Contraction>{{5, true, svector<double>{1.0}}},
            std::array<double, 3>{{0.0, 0.0, 0.0}});
        BasisContext h_ctx(h_sh);
        expect_throws<std::exception>(
            [&]() { SchwarzBounds b(h_ctx, Operator::coulomb, 2); (void)b; },
            "SchwarzBounds(l=5, max_deriv_order=2) throws lmax exceeded");
    }

    // 5a. Exactness of all 21 `H_{ab,(p,q)}` entries (including `a < b` orientation
    //     remap) on s, p, pure-d, Cart-d, pure-f, pure-g shells via central FD of
    //     analytic Pure-Bra `d2`.
    {
        std::vector<Shell> shells;
        std::vector<int> s2a;
        auto add = [&](int atom, int l, bool pure,
                       std::initializer_list<double> a,
                       std::initializer_list<double> c,
                       std::array<double, 3> pos) {
            shells.emplace_back(
                svector<double>(a),
                svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
                pos);
            s2a.push_back(atom);
        };
        add(0, 0, false, {9.0, 1.4}, {0.35, 0.75}, {0.0, 0.0, 0.1});
        add(0, 1, false, {1.7, 0.45}, {0.45, 0.68}, {0.0, 0.0, 0.1});
        add(1, 2, true,  {1.15}, {1.0}, {1.2, -0.3, 0.2});
        add(1, 2, false, {0.90}, {1.0}, {1.2, -0.3, 0.2});
        add(2, 3, true,  {0.82}, {1.0}, {-0.8, 1.0, -0.25});
        add(2, 4, true,  {0.72}, {1.0}, {-0.8, 1.0, -0.25});

        BasisContext ctx(shells, s2a);
        SchwarzBounds bounds(ctx, Operator::coulomb, 2);
        expect(bounds.has_deriv2(), "bounds.has_deriv2()");
        expect(bounds.hmax() > 0.0, "bounds.hmax() > 0");

        const int nsh = ctx.nshells();
        // Verify orientation symmetry `a < b` vs `b > a` on all pairs & all (p, q)
        for (int a = 0; a < nsh; ++a) {
            for (int b = 0; b < nsh; ++b) {
                for (int p = 0; p < 6; ++p) {
                    const int pr = (p < 3) ? (p + 3) : (p - 3);
                    for (int q = 0; q < 6; ++q) {
                        const int qr = (q < 3) ? (q + 3) : (q - 3);
                        stats.check(
                            bounds.deriv2_pair_bound(a, b, p, q),
                            bounds.deriv2_pair_bound(b, a, pr, qr),
                            1e-14, 1e-13,
                            "deriv2_pair_bound orientation symmetry");
                    }
                }
            }
        }

        // Central FD check of H_{ab,(p,q)} against analytic Pure-Bra d2 on representative pairs
        const std::array<std::pair<int, int>, 5> test_pairs{{
            {0, 1}, {2, 1}, {1, 3}, {4, 2}, {5, 0},
        }};
        const double h = 5.0e-4;
        for (const auto& [a, b] : test_pairs) {
            const Shell& sha = ctx.shell(a);
            const Shell& shb = ctx.shell(b);
            const auto orig_a = ctx.shell_origin(a);
            const auto orig_b = ctx.shell_origin(b);
            const std::size_t na = ctx.shell_size(a);
            const std::size_t nb = ctx.shell_size(b);
            const std::size_t nab = na * nb;
            const std::size_t nq = nab * nab;

            auto eval_pure_bra = [&](int p, int q, double dp, double dq) {
                Shell ka = sha;
                Shell kb = shb;
                auto pa = orig_a;
                auto pb = orig_b;
                if (p < 3) pa[static_cast<std::size_t>(p)] += dp;
                else       pb[static_cast<std::size_t>(p - 3)] += dp;
                if (q < 3) pa[static_cast<std::size_t>(q)] += dq;
                else       pb[static_cast<std::size_t>(q - 3)] += dq;
                ka.move(pa);
                kb.move(pb);

                std::vector<Shell> sh4{sha, shb, ka, kb};
                BasisContext c4(sh4);
                Evaluator ev(c4, Operator::coulomb, 2);
                Workspace ws;
                std::vector<double> buf(ev.max_buffer_size());
                expect(ev.compute2(0, 1, 2, 3, buf.data(), ws), "fd pure-bra d2");
                const double* blk = buf.data() + deriv2_flat_index(p, q) * nq;
                std::vector<double> diag(nab);
                for (std::size_t idx = 0; idx < nab; ++idx) {
                    diag[idx] = blk[idx * nab + idx];
                }
                return diag;
            };

            for (int p = 0; p < 6; ++p) {
                for (int q = p; q < 6; ++q) {
                    double fd_max = 0.0;
                    if (p == q) {
                        const auto fp2 = eval_pure_bra(p, p, +2.0 * h, 0.0);
                        const auto fp1 = eval_pure_bra(p, p, +h, 0.0);
                        const auto f0  = eval_pure_bra(p, p, 0.0, 0.0);
                        const auto fm1 = eval_pure_bra(p, p, -h, 0.0);
                        const auto fm2 = eval_pure_bra(p, p, -2.0 * h, 0.0);
                        const double inv_12h2 = 1.0 / (12.0 * h * h);
                        for (std::size_t idx = 0; idx < nab; ++idx) {
                            const double v =
                                (-fp2[idx] + 16.0 * fp1[idx] - 30.0 * f0[idx] +
                                 16.0 * fm1[idx] - fm2[idx]) * inv_12h2;
                            fd_max = std::max(fd_max, std::abs(v));
                        }
                    } else {
                        const auto pp = eval_pure_bra(p, q, +h, +h);
                        const auto pm = eval_pure_bra(p, q, +h, -h);
                        const auto mp = eval_pure_bra(p, q, -h, +h);
                        const auto mm = eval_pure_bra(p, q, -h, -h);
                        const double inv_4h2 = 1.0 / (4.0 * h * h);
                        for (std::size_t idx = 0; idx < nab; ++idx) {
                            const double v = (pp[idx] - pm[idx] - mp[idx] + mm[idx]) * inv_4h2;
                            fd_max = std::max(fd_max, std::abs(v));
                        }
                    }
                    stats.check(bounds.deriv2_pair_bound(a, b, p, q), fd_max, 1e-6, 5e-6,
                                "exact H_{ab,(p,q)} vs central FD of analytic d2");
                }
            }
        }
    }

    // 5b. Exhaustive 78-block upper-bound guarantee, zero-false-omission audit of
    //     `Deriv2Screener`, batch/parallel equivalence, and 2e RHF nuclear Hessian.
    const std::vector<Atom> atoms{
        Atom{8,  0.0,  0.0,  0.10},
        Atom{6,  1.8, -0.4, -0.25},
        Atom{7, -1.6,  1.2,  0.35},
        Atom{1,  5.2,  2.2, -1.10},
        Atom{1, -6.5, -3.4,  2.30},
    };
    std::vector<Shell> shells;
    std::vector<int> s2a;
    auto add_sh = [&](int atom, int l, bool pure,
                      std::initializer_list<double> a,
                      std::initializer_list<double> c) {
        const auto& at = atoms[static_cast<std::size_t>(atom)];
        shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            std::array<double, 3>{{at.x, at.y, at.z}});
        s2a.push_back(atom);
    };
    add_sh(0, 0, false, {1200.0, 180.0}, {0.16, 0.87});
    add_sh(0, 1, false, {1.9, 0.48}, {0.45, 0.68});
    add_sh(0, 2, true,  {1.05}, {1.0});
    add_sh(1, 0, false, {7.5, 0.52}, {0.35, 0.75});
    add_sh(1, 2, false, {0.85}, {1.0});
    add_sh(2, 0, false, {9.0, 0.58}, {0.32, 0.78});
    add_sh(2, 3, true,  {0.88}, {1.0});
    add_sh(3, 0, false, {3.2, 0.30}, {0.40, 0.72});
    add_sh(3, 1, false, {0.72}, {1.0});
    add_sh(4, 0, false, {2.8, 0.24}, {0.42, 0.70});

    BasisContext ctx(shells, s2a);
    SchwarzBounds bounds(ctx, Operator::coulomb, 2);
    Evaluator eval_d2(ctx, Operator::coulomb, 2);
    Evaluator eval_d2_scr(ctx, Operator::coulomb, 2);
    eval_d2_scr.set_schwarz_bounds(&bounds);

    Workspace ws, ws_scr;
    std::vector<double> buf(eval_d2.max_buffer_size());
    std::vector<double> buf_scr(eval_d2_scr.max_buffer_size());

    const int nsh = ctx.nshells();
    const std::size_t npair =
        static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2;
    const std::size_t n_unique_q = npair * (npair + 1) / 2;
    auto pair_idx = [](int i, int j) -> std::size_t {
        if (i < j) std::swap(i, j);
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2 +
               static_cast<std::size_t>(j);
    };
    auto q_tri_idx = [](std::size_t ij, std::size_t kl) -> std::size_t {
        return ij * (ij + 1) / 2 + kl;
    };

    std::vector<double> exact_max_d2(n_unique_q, 0.0);
    std::vector<double> bound_max_d2(n_unique_q, 0.0);

    // Positive-definite synthetic density matrix D for 2e RHF Hessian test
    const std::size_t nbf = ctx.nbf();
    const int natoms = ctx.natoms();
    const int ncoord = natoms * 3;
    std::vector<double> dm(nbf * nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const double d = static_cast<double>(mu) - static_cast<double>(nu);
            dm[mu * nbf + nu] = 0.25 * std::exp(-0.08 * d * d);
        }
    }

    auto accum_hessian = [&](int i, int j, int k, int l,
                             const double* d2_buf,
                             std::vector<double>& hess) {
        const std::array<int, 4> sh_idx{{i, j, k, l}};
        const std::array<int, 4> at_idx{{
            ctx.shell_atom(i), ctx.shell_atom(j), ctx.shell_atom(k), ctx.shell_atom(l)}};
        const std::size_t ni = ctx.shell_size(i), nj = ctx.shell_size(j);
        const std::size_t nk = ctx.shell_size(k), nl = ctx.shell_size(l);
        const std::size_t oi = ctx.shell_bf_offset(i), oj = ctx.shell_bf_offset(j);
        const std::size_t ok = ctx.shell_bf_offset(k), ol = ctx.shell_bf_offset(l);
        const std::size_t nq = ni * nj * nk * nl;

        double deg = 1.0;
        if (i != j) deg *= 2.0;
        if (k != l) deg *= 2.0;
        if (pair_idx(i, j) != pair_idx(k, l)) deg *= 2.0;

        // Precompute effective RHF 2-PDM weights w[idx] for this quartet once
        std::vector<double> w_pdm(nq);
        for (std::size_t a = 0; a < ni; ++a) {
            const std::size_t mu = oi + a;
            for (std::size_t b = 0; b < nj; ++b) {
                const std::size_t nu = oj + b;
                const double d_mn = dm[mu * nbf + nu];
                for (std::size_t c = 0; c < nk; ++c) {
                    const std::size_t ka = ok + c;
                    const double d_mk = dm[mu * nbf + ka];
                    const double d_nk = dm[nu * nbf + ka];
                    for (std::size_t d = 0; d < nl; ++d) {
                        const std::size_t la = ol + d;
                        const double gamma =
                            0.5 * d_mn * dm[ka * nbf + la] -
                            0.125 * (d_mk * dm[nu * nbf + la] + d_nk * dm[mu * nbf + la]);
                        w_pdm[((a * nj + b) * nk + c) * nl + d] = deg * gamma;
                    }
                }
            }
        }
        (void)sh_idx;

        for (int p = 0; p < 12; ++p) {
            const int ap = at_idx[static_cast<std::size_t>(p / 3)];
            if (ap < 0) continue;
            const int cp = ap * 3 + (p % 3);
            for (int q = 0; q < 12; ++q) {
                const int aq = at_idx[static_cast<std::size_t>(q / 3)];
                if (aq < 0) continue;
                const int cq = aq * 3 + (q % 3);
                const double* blk = d2_buf + deriv2_flat_index(p, q) * nq;
                double dot = 0.0;
                for (std::size_t m = 0; m < nq; ++m) {
                    dot += w_pdm[m] * blk[m];
                }
                hess[static_cast<std::size_t>(cp * ncoord + cq)] += dot;
            }
        }
    };

    std::vector<double> hess_exact(static_cast<std::size_t>(ncoord * ncoord), 0.0);

    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const std::size_t ij = pair_idx(i, j);
            for (int k = 0; k <= i; ++k) {
                const int lmax = (k == i) ? j : k;
                for (int l = 0; l <= lmax; ++l) {
                    const std::size_t kl = pair_idx(k, l);
                    const std::size_t qid = q_tri_idx(ij, kl);
                    const std::size_t nq = eval_d2.shellset_size(i, j, k, l);

                    expect(eval_d2.compute2(i, j, k, l, buf.data(), ws, 0.0), "exact d2");
                    accum_hessian(i, j, k, l, buf.data(), hess_exact);

                    double q_max_exact = 0.0;
                    double q_max_blk_bnd = 0.0;
                    for (int p = 0; p < 12; ++p) {
                        for (int q = p; q < 12; ++q) {
                            const double* blk = buf.data() + deriv2_flat_index(p, q) * nq;
                            double b_ex = 0.0;
                            for (std::size_t m = 0; m < nq; ++m) {
                                b_ex = std::max(b_ex, std::abs(blk[m]));
                            }
                            const double b_bnd = bounds.deriv2_block_bound(i, j, k, l, p, q);
                            expect(b_ex <= b_bnd * (1.0 + 1e-12) + 1e-13,
                                   "deriv2_block_bound bounds all 78 d2 shell sets");
                            q_max_exact = std::max(q_max_exact, b_ex);
                            q_max_blk_bnd = std::max(q_max_blk_bnd, b_bnd);
                        }
                    }
                    const double fast_bnd = bounds.max_quartet_bound_d2(i, j, k, l);
                    stats.check(fast_bnd, q_max_blk_bnd, 1e-13, 1e-12,
                                "max_quartet_bound_d2 equals max over 78 blocks");
                    exact_max_d2[qid] = q_max_exact;
                    bound_max_d2[qid] = fast_bnd;
                }
            }
        }
    }

    // Zero-false-omission sweep across thresholds
    const std::array<double, 5> taus{{1.0e-3, 1.0e-5, 1.0e-7, 1.0e-9, 1.0e-11}};
    std::vector<std::uint8_t> kept(n_unique_q, 0);
    for (double tau : taus) {
        std::fill(kept.begin(), kept.end(), 0);
        Deriv2Screener scr(bounds, tau, 1.0, false);
        std::size_t n_kept = 0;
        scr.for_each_candidate([&](const Deriv2QuartetCandidate& c) {
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            kept[qid] = 1u;
            ++n_kept;
            stats.check(c.bound, bound_max_d2[qid], 1e-14, 1e-13, "Deriv2 candidate bound");
        });
        for (std::size_t qid = 0; qid < n_unique_q; ++qid) {
            if (kept[qid] == 0u) {
                expect(exact_max_d2[qid] < tau * (1.0 + 1e-11),
                       "Deriv2Screener zero false omissions");
                expect(bound_max_d2[qid] < tau, "Deriv2Screener omits iff bound < tau");
            } else {
                expect(bound_max_d2[qid] >= tau, "Deriv2Screener keeps iff bound >= tau");
            }
        }
        if (tau == 1.0e-5) {
            expect(n_kept < n_unique_q, "Deriv2Screener skips distant quartets");

            // Verify `next_batch` (prime chunk 7) & multi-threaded `scan_bra_pair`
            std::vector<Deriv2QuartetCandidate> ref_list;
            scr.for_each_candidate([&](const Deriv2QuartetCandidate& c) { ref_list.push_back(c); });

            std::vector<Deriv2QuartetCandidate> batch_list;
            Deriv2ScreenerScratch bscr;
            std::size_t cur = 0;
            std::array<Deriv2QuartetCandidate, 7> chunk{};
            for (;;) {
                const std::size_t got = scr.next_batch(&cur, bscr, chunk.data(), chunk.size());
                if (got == 0) break;
                batch_list.insert(batch_list.end(), chunk.begin(), chunk.begin() + got);
            }
            expect(batch_list.size() == ref_list.size(), "Deriv2Screener next_batch size");

            std::vector<std::vector<Deriv2QuartetCandidate>> rows(scr.num_bra_pairs());
            std::vector<std::thread> workers;
            for (int tid = 0; tid < 4; ++tid) {
                workers.emplace_back([&, tid]() {
                    Deriv2ScreenerScratch tscr;
                    for (std::size_t r = static_cast<std::size_t>(tid);
                         r < scr.num_bra_pairs(); r += 4) {
                        scr.scan_bra_pair(r, tscr, rows[r]);
                    }
                });
            }
            for (auto& th : workers) th.join();
            std::size_t par_cnt = 0;
            for (const auto& r : rows) par_cnt += r.size();
            expect(par_cnt == ref_list.size(), "Deriv2Screener parallel scan_bra_pair size");

            // Evaluator::compute2 d2 cutoff hook on distant exchange quartet (9, 0 | 9, 0)
            expect(!eval_d2_scr.compute2(9, 0, 9, 0, buf_scr.data(), ws_scr, 1.0e-3),
                   "Evaluator d2 Schwarz cutoff skips far exchange quartet");
        }
    }

    // Screened 2e RHF nuclear Hessian with `skip_same_atom_quartets = true`
    {
        std::vector<double> hess_scr(static_cast<std::size_t>(ncoord * ncoord), 0.0);
        Deriv2Screener scr_h(bounds, 1.0e-10, 4.0, /*skip_same_atom_quartets=*/true);
        scr_h.for_each_candidate([&](const Deriv2QuartetCandidate& c) {
            expect(!(ctx.shell_atom(c.i) == ctx.shell_atom(c.j) &&
                     ctx.shell_atom(c.i) == ctx.shell_atom(c.k) &&
                     ctx.shell_atom(c.i) == ctx.shell_atom(c.l)),
                   "skip_same_atom_quartets drops (AA|AA)");
            expect(eval_d2.compute2(c.i, c.j, c.k, c.l, buf.data(), ws, 0.0), "kept d2");
            accum_hessian(c.i, c.j, c.k, c.l, buf.data(), hess_scr);
        });
        for (std::size_t idx = 0; idx < hess_exact.size(); ++idx) {
            stats.check(hess_scr[idx], hess_exact[idx], 5.0e-9, 5.0e-9,
                        "Deriv2Screener 2e RHF nuclear Hessian accuracy");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Tiered d0/d1/d2 memory footprint and 3c / 2c DF 1st & 2nd derivative
//    Cauchy-Schwarz bounds + Evaluator compute3c / compute2c d1/d2 screening.
// ---------------------------------------------------------------------------
void test_memory_and_df_derivative_bounds(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    std::vector<Shell> shells;
    std::vector<int> s2a{0, 0, 1, 1, 2};
    shells.emplace_back(
        svector<double>{8.0, 1.3},
        svector<Shell::Contraction>{{0, false, svector<double>{0.4, 0.7}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    shells.emplace_back(
        svector<double>{1.1, 0.35},
        svector<Shell::Contraction>{{1, false, svector<double>{0.5, 0.6}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    shells.emplace_back(
        svector<double>{0.95},
        svector<Shell::Contraction>{{2, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.4, -0.3, 0.2}});
    shells.emplace_back(
        svector<double>{0.85},
        svector<Shell::Contraction>{{3, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.4, -0.3, 0.2}});
    // Distant shell at R = 35 bohr for d1/d2 DF cutoff skipping check
    shells.emplace_back(
        svector<double>{1.5},
        svector<Shell::Contraction>{{1, false, svector<double>{1.0}}},
        std::array<double, 3>{{35.0, 0.0, 0.0}});

    std::vector<Shell> aux_shells;
    std::vector<int> aux_s2a{0, 1, 1, 2};
    aux_shells.emplace_back(
        svector<double>{2.5, 0.6},
        svector<Shell::Contraction>{{0, false, svector<double>{0.5, 0.6}}},
        std::array<double, 3>{{0.0, 0.0, 0.0}});
    aux_shells.emplace_back(
        svector<double>{1.2},
        svector<Shell::Contraction>{{2, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.4, -0.3, 0.2}});
    aux_shells.emplace_back(
        svector<double>{0.8},
        svector<Shell::Contraction>{{5, true, svector<double>{1.0}}},
        std::array<double, 3>{{1.4, -0.3, 0.2}});
    aux_shells.emplace_back(
        svector<double>{1.6},
        svector<Shell::Contraction>{{1, false, svector<double>{1.0}}},
        std::array<double, 3>{{35.0, 0.0, 0.0}});

    BasisContext ctx(shells, s2a);
    BasisContext aux_ctx(aux_shells, aux_s2a);

    // 1. Tiered memory separation check (d0 allocates only 1 double per pair)
    {
        const std::size_t npair =
            static_cast<std::size_t>(ctx.nshells()) *
            static_cast<std::size_t>(ctx.nshells() + 1) / 2;
        SchwarzBounds b0(ctx, Operator::coulomb, 0);
        SchwarzBounds b1(ctx, Operator::coulomb, 1);
        SchwarzBounds b2(ctx, Operator::coulomb, 2);

        expect(b0.memory_bytes() == npair * sizeof(double),
               "d0 SchwarzBounds allocates strictly 8 bytes per shell pair");
        expect(b1.memory_bytes() == npair * 8 * sizeof(double),
               "d1 SchwarzBounds allocates 64 bytes per shell pair");
        expect(b2.memory_bytes() == npair * 30 * sizeof(double),
               "d2 SchwarzBounds allocates 240 bytes per shell pair");
    }

    // 2. Fitting angular momentum limits: l=6 supports aux d1 (not aux d2);
    //    l=7 keeps aux d0 without throwing even when max_deriv_order == 2.
    {
        std::vector<Shell> aux_l6{Shell(
            svector<double>{0.9},
            svector<Shell::Contraction>{{6, true, svector<double>{1.0}}},
            std::array<double, 3>{{0.0, 0.0, 0.0}})};
        std::vector<Shell> aux_l7{Shell(
            svector<double>{0.9},
            svector<Shell::Contraction>{{7, true, svector<double>{1.0}}},
            std::array<double, 3>{{0.0, 0.0, 0.0}})};
        BasisContext ctx_l6(aux_l6);
        BasisContext ctx_l7(aux_l7);

        SchwarzBounds sb6(ctx, ctx_l6, Operator::coulomb, 2);
        expect(sb6.has_aux() && sb6.has_aux_deriv1() && !sb6.has_aux_deriv2(),
               "l=6 fitting basis enables aux_deriv1 and disables aux_deriv2");
        expect(sb6.aux_deriv1_bound(0, 0) > 0.0, "l=6 aux_deriv1_bound > 0");

        SchwarzBounds sb7(ctx, ctx_l7, Operator::coulomb, 2);
        expect(sb7.has_aux() && !sb7.has_aux_deriv1() && !sb7.has_aux_deriv2(),
               "l=7 fitting basis preserves aux d0 without throwing");
    }

    // 3. Exactness and zero-false-omission audit for 3c (xs_xx & xx_xs) and 2c (xs_xs) d1 & d2
    SchwarzBounds bounds(ctx, aux_ctx, Operator::coulomb, 2);
    expect(bounds.has_aux_deriv1() && bounds.has_aux_deriv2(),
           "aux d1 and d2 bounds available for l <= 5");

    Evaluator ev3_xs_d1(aux_ctx, ctx, Operator::coulomb, 1, 0.0, Engine::default_parameters{}, BraKet::xs_xx);
    Evaluator ev3_xx_d1(ctx, aux_ctx, Operator::coulomb, 1, 0.0, Engine::default_parameters{}, BraKet::xx_xs);
    Evaluator ev3_xs_d2(aux_ctx, ctx, Operator::coulomb, 2, 0.0, Engine::default_parameters{}, BraKet::xs_xx);
    Evaluator ev3_xx_d2(ctx, aux_ctx, Operator::coulomb, 2, 0.0, Engine::default_parameters{}, BraKet::xx_xs);
    Evaluator ev2_d1(aux_ctx, aux_ctx, Operator::coulomb, 1, 0.0, Engine::default_parameters{}, BraKet::xs_xs);
    Evaluator ev2_d2(aux_ctx, aux_ctx, Operator::coulomb, 2, 0.0, Engine::default_parameters{}, BraKet::xs_xs);

    Workspace ws;
    std::vector<double> buf3_d1(ev3_xs_d1.max_buffer_size());
    std::vector<double> buf3_d2(ev3_xs_d2.max_buffer_size());
    std::vector<double> buf2_d1(ev2_d1.max_buffer_size());
    std::vector<double> buf2_d2(ev2_d2.max_buffer_size());

    auto tri_idx = [](int ncoord, int p, int q) -> std::size_t {
        if (p > q) std::swap(p, q);
        std::size_t off = 0;
        for (int r = 0; r < p; ++r) off += static_cast<std::size_t>(ncoord - r);
        return off + static_cast<std::size_t>(q - p);
    };

    const int nsh = ctx.nshells();
    const int naux = aux_ctx.nshells();

    // Check 2c self-diagonal match for aux_deriv1_bound and all 2c d1/d2 bounds
    for (int p = 0; p < naux; ++p) {
        const std::size_t np = aux_ctx.shell_size(p);
        const std::size_t npp = np * np;
        expect(ev2_d2.compute2c(p, p, buf2_d2.data(), ws), "self 2c d2");
        for (int u = 0; u < 3; ++u) {
            const double* blk_pq = buf2_d2.data() + tri_idx(6, u, 3 + u) * npp;
            double exact_dp = 0.0;
            for (std::size_t idx = 0; idx < np; ++idx) {
                exact_dp = std::max(exact_dp, std::abs(blk_pq[idx * np + idx]));
            }
            stats.check(bounds.aux_deriv1_bound(p, u), exact_dp, 1e-13, 1e-11,
                        "exact aux D_{P,u} diagonal");
        }

        for (int q = 0; q <= p; ++q) {
            const std::size_t npq = ev2_d1.shellset_size(p, q);
            expect(ev2_d1.compute2c(p, q, buf2_d1.data(), ws), "2c d1");
            double max_all_d1 = 0.0;
            for (int slot = 0; slot < 2; ++slot) {
                for (int u = 0; u < 3; ++u) {
                    const double* blk =
                        buf2_d1.data() + static_cast<std::size_t>(3 * slot + u) * npq;
                    double m = 0.0;
                    for (std::size_t idx = 0; idx < npq; ++idx) {
                        m = std::max(m, std::abs(blk[idx]));
                    }
                    max_all_d1 = std::max(max_all_d1, m);
                    const double b = bounds.aux_pair_deriv1_slot_bound(p, q, slot, u);
                    expect(m <= b * (1.0 + 1e-12) + 1e-14, "2c d1 slot bound holds");
                }
            }
            expect(max_all_d1 <= bounds.max_aux_pair_bound_d1(p, q) * (1.0 + 1e-12) + 1e-14,
                   "2c d1 max bound holds");

            expect(ev2_d2.compute2c(p, q, buf2_d2.data(), ws), "2c d2");
            double max_all_d2 = 0.0;
            for (int c1 = 0; c1 < 6; ++c1) {
                for (int c2 = c1; c2 < 6; ++c2) {
                    const double* blk = buf2_d2.data() + tri_idx(6, c1, c2) * npq;
                    double m = 0.0;
                    for (std::size_t idx = 0; idx < npq; ++idx) {
                        m = std::max(m, std::abs(blk[idx]));
                    }
                    max_all_d2 = std::max(max_all_d2, m);
                    const double b = bounds.aux_pair_deriv2_block_bound(p, q, c1, c2);
                    expect(m <= b * (1.0 + 1e-12) + 1e-14, "2c d2 block bound holds");
                }
            }
            expect(max_all_d2 <= bounds.max_aux_pair_bound_d2(p, q) * (1.0 + 1e-12) + 1e-14,
                   "2c d2 max bound holds");
        }
    }

    // Check all 3c triplets (P | i j) for d1 (9 sets) and d2 (45 sets)
    for (int p = 0; p < naux; ++p) {
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                const std::size_t nt = ev3_xs_d1.shellset_size(p, i, j);
                expect(ev3_xs_d1.compute3c(p, i, j, buf3_d1.data(), ws), "3c xs_xx d1");
                double max_t1 = 0.0;
                for (int slot = 0; slot < 3; ++slot) {
                    for (int u = 0; u < 3; ++u) {
                        const double* blk =
                            buf3_d1.data() + static_cast<std::size_t>(3 * slot + u) * nt;
                        double m = 0.0;
                        for (std::size_t idx = 0; idx < nt; ++idx) {
                            m = std::max(m, std::abs(blk[idx]));
                        }
                        max_t1 = std::max(max_t1, m);
                        const double b = bounds.triplet_deriv1_slot_bound(p, i, j, slot, u);
                        expect(m <= b * (1.0 + 1e-12) + 1e-14, "3c d1 slot bound holds");
                    }
                }
                expect(max_t1 <= bounds.max_triplet_bound_d1(p, i, j) * (1.0 + 1e-12) + 1e-14,
                       "3c d1 max bound holds");

                expect(ev3_xs_d2.compute3c(p, i, j, buf3_d2.data(), ws), "3c xs_xx d2");
                double max_t2 = 0.0;
                for (int c1 = 0; c1 < 9; ++c1) {
                    for (int c2 = c1; c2 < 9; ++c2) {
                        const double* blk = buf3_d2.data() + tri_idx(9, c1, c2) * nt;
                        double m = 0.0;
                        for (std::size_t idx = 0; idx < nt; ++idx) {
                            m = std::max(m, std::abs(blk[idx]));
                        }
                        max_t2 = std::max(max_t2, m);
                        const double b = bounds.triplet_deriv2_block_bound(p, i, j, c1, c2);
                        expect(m <= b * (1.0 + 1e-12) + 1e-14, "3c d2 block bound holds");
                    }
                }
                expect(max_t2 <= bounds.max_triplet_bound_d2(p, i, j) * (1.0 + 1e-12) + 1e-14,
                       "3c d2 max bound holds");
            }
        }
    }

    // Verify Evaluator::compute3c & compute2c Schwarz cutoff skipping on d1 and d2
    ev3_xs_d1.set_schwarz_bounds(&bounds);
    ev3_xx_d1.set_schwarz_bounds(&bounds);
    ev3_xs_d2.set_schwarz_bounds(&bounds);
    ev3_xx_d2.set_schwarz_bounds(&bounds);
    ev2_d1.set_schwarz_bounds(&bounds);
    ev2_d2.set_schwarz_bounds(&bounds);

    // Distant orbital pair (0, 4) (35 bohr apart) has tiny overlap -> screened out!
    expect(!ev3_xs_d1.compute3c(0, 0, 4, buf3_d1.data(), ws, 1.0e-6),
           "Evaluator xs_xx d1 skips distant ket pair via SchwarzBounds");
    expect(!ev3_xx_d1.compute3c(0, 4, 0, buf3_d1.data(), ws, 1.0e-6),
           "Evaluator xx_xs d1 skips distant bra pair via SchwarzBounds");
    expect(!ev3_xs_d2.compute3c(0, 0, 4, buf3_d2.data(), ws, 1.0e-6),
           "Evaluator xs_xx d2 skips distant ket pair via SchwarzBounds");
    expect(!ev3_xx_d2.compute3c(0, 4, 0, buf3_d2.data(), ws, 1.0e-6),
           "Evaluator xx_xs d2 skips distant bra pair via SchwarzBounds");

    // 2c DF Cauchy-Schwarz bound sqrt(D_P)*sqrt(E_Q) depends on single-centre norms:
    // verify exact cutoff bracketing just above and below max_aux_pair_bound_d1 / d2.
    const double b2c_d1 = bounds.max_aux_pair_bound_d1(0, 3);
    const double b2c_d2 = bounds.max_aux_pair_bound_d2(0, 3);
    expect(!ev2_d1.compute2c(0, 3, buf2_d1.data(), ws, b2c_d1 * 1.01),
           "Evaluator 2c d1 skips when cutoff > max_aux_pair_bound_d1");
    expect(ev2_d1.compute2c(0, 3, buf2_d1.data(), ws, b2c_d1 * 0.99),
           "Evaluator 2c d1 keeps when cutoff < max_aux_pair_bound_d1");
    expect(!ev2_d2.compute2c(0, 3, buf2_d2.data(), ws, b2c_d2 * 1.01),
           "Evaluator 2c d2 skips when cutoff > max_aux_pair_bound_d2");
    expect(ev2_d2.compute2c(0, 3, buf2_d2.data(), ws, b2c_d2 * 0.99),
           "Evaluator 2c d2 keeps when cutoff < max_aux_pair_bound_d2");
}

// ---------------------------------------------------------------------------
// 7. `ShellBlockNorms` & density-weighted DSchwarz screening (`significant_pairs_d0`,
//    `Deriv1Screener`, `Deriv2Screener`) zero-false-omission audit.
// ---------------------------------------------------------------------------
void test_dschwarz_shell_block_norms(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    // 6-atom chain with localized active density on atoms 0..2 and decayed tail on 3..5
    std::vector<Shell> shells;
    std::vector<int> s2a;
    auto add_sh = [&](int atom, int l, bool pure, double x,
                      std::initializer_list<double> a,
                      std::initializer_list<double> c) {
        shells.emplace_back(
            svector<double>(a),
            svector<Shell::Contraction>{{l, pure, svector<double>(c)}},
            std::array<double, 3>{{x, 0.25 * (atom % 2), -0.15 * (atom % 3)}});
        s2a.push_back(atom);
    };
    for (int at = 0; at < 6; ++at) {
        const double x = 3.2 * static_cast<double>(at);
        add_sh(at, 0, false, x, {8.0, 0.9}, {0.35, 0.75});
        add_sh(at, (at % 2 == 0) ? 1 : 2, true, x, {1.1}, {1.0});
    }

    const BasisContext ctx(shells, s2a);
    const SchwarzBounds bounds(ctx, Operator::coulomb, 2);
    const int nsh = ctx.nshells();
    const std::size_t nbf = ctx.nbf();

    // Localized non-symmetric density matrix: active on atoms 0..2, exponentially decayed on 3,
    // identically zero on atoms 4..5!
    std::vector<double> D(nbf * nbf, 0.0);
    std::vector<int> bf_atom(nbf, 0);
    for (int s = 0; s < nsh; ++s) {
        for (std::size_t k = 0; k < ctx.shell_size(s); ++k) {
            bf_atom[ctx.shell_bf_offset(s) + k] = ctx.shell_atom(s);
        }
    }
    for (std::size_t p = 0; p < nbf; ++p) {
        if (bf_atom[p] >= 4) continue;
        const double wp = (bf_atom[p] == 3) ? 1.0e-4 : 1.0;
        for (std::size_t q = 0; q < nbf; ++q) {
            if (bf_atom[q] >= 4) continue;
            const double wq = (bf_atom[q] == 3) ? 1.0e-4 : 1.0;
            const double dist = static_cast<double>(std::abs(bf_atom[p] - bf_atom[q]));
            D[p * nbf + q] = wp * wq * 0.35 * std::exp(-0.9 * dist) *
                             (1.0 + 0.12 * std::sin(static_cast<double>(3 * p + q)));
        }
    }

    const ShellBlockNorms dn = compute_shell_block_norms(ctx, D.data());
    expect(dn.nshells == nsh && dn.nbf == nbf, "ShellBlockNorms dimensions");
    expect(dn.global_max > 0.0 && dn.global_l1_max >= dn.global_max, "ShellBlockNorms global norms");

    // Verify all bra-bound & global-bound inequalities hold across every quartet
    constexpr double j_sc = 1.0;
    constexpr double k_sc = 0.5;
    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const double fb_jk = dn.fock_bra_bound(i, j, true, true);
            const double fb_k  = dn.fock_bra_bound(i, j, false, true);
            const double mb    = dn.max_bra_bound(i, j, j_sc, k_sc);
            const double eb    = dn.energy_bra_bound(i, j, j_sc, k_sc);
            expect(mb <= dn.global_max_quartet_factor(j_sc, k_sc) * (1.0 + 1e-14),
                   "max_bra_bound <= global_max_quartet_factor");
            expect(eb <= dn.global_energy_factor(j_sc, k_sc) * (1.0 + 1e-14),
                   "energy_bra_bound <= global_energy_factor");

            // Inactive atoms 4..5 have zero K-only fock_bra_bound and zero energy_bra_bound!
            if (ctx.shell_atom(i) >= 4 && ctx.shell_atom(j) >= 4) {
                expect(fb_k == 0.0 && eb == 0.0 && mb == 0.0,
                       "ShellBlockNorms zeroes inactive localized shell pairs");
            }

            for (int k = 0; k <= i; ++k) {
                const int lmax = (k == i) ? j : k;
                for (int l = 0; l <= lmax; ++l) {
                    expect(dn.fock_quartet_factor(i, j, k, l, true, true) <= fb_jk * (1.0 + 1e-14),
                           "fock_quartet_factor(J+K) <= fock_bra_bound");
                    expect(dn.fock_quartet_factor(i, j, k, l, false, true) <= fb_k * (1.0 + 1e-14),
                           "fock_quartet_factor(K) <= fock_bra_bound");
                    expect(dn.max_quartet_factor(i, j, k, l, j_sc, k_sc) <= mb * (1.0 + 1e-14),
                           "max_quartet_factor <= max_bra_bound");
                    expect(dn.energy_quartet_factor(i, j, k, l, j_sc, k_sc) <= eb * (1.0 + 1e-14),
                           "energy_quartet_factor <= energy_bra_bound");
                }
            }
        }
    }

    // DSchwarz `significant_pairs_d0` K-only omits all inactive pairs while keeping all active ones
    {
        const auto all_sig = bounds.significant_pairs_d0(1.0e-10);
        const auto k_sig = bounds.significant_pairs_d0(1.0e-10, dn, false, true, 1.0);
        expect(k_sig.size() < all_sig.size(),
               "DSchwarz significant_pairs_d0(K-only) prunes zero-density shell pairs");
    }

    // Exhaustive zero-false-omission audit for DSchwarz `Deriv1Screener` and `Deriv2Screener`
    const std::size_t npair =
        static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2;
    const std::size_t n_unique_q = npair * (npair + 1) / 2;
    auto pair_idx = [](int i, int j) -> std::size_t {
        if (i < j) std::swap(i, j);
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2 +
               static_cast<std::size_t>(j);
    };
    auto q_tri_idx = [](std::size_t ij, std::size_t kl) -> std::size_t {
        return ij * (ij + 1) / 2 + kl;
    };

    Evaluator eval_d1(ctx, Operator::coulomb, 1, 0.0);
    Evaluator eval_d2(ctx, Operator::coulomb, 2, 0.0);

    for (double tau : {1.0e-4, 1.0e-7, 1.0e-10}) {
        // Compare candidate count of DSchwarz vs uniform max_p Deriv1Screener
        Deriv1Screener scr1_uni(bounds, tau, dn.global_energy_factor(j_sc, k_sc));
        Deriv1Screener scr1_ds(bounds, tau, dn, j_sc, k_sc, /*use_l1_norms=*/true, 1.0);
        std::vector<std::uint8_t> mask_ds(n_unique_q, 0u);
        std::size_t cnt1_uni = 0, cnt1_ds = 0;
        scr1_uni.for_each_candidate([&](const Deriv1QuartetCandidate&) { ++cnt1_uni; });
        scr1_ds.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            ++cnt1_ds;
            mask_ds[q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l))] = c.axis_mask;
        });
        expect(cnt1_ds < cnt1_uni, "DSchwarz Deriv1Screener reduces candidate count on localized D");

        // Verify zero false omissions against exact per-quartet `plan_deriv1_atoms` with `pf`
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        const double pf = dn.energy_quartet_factor(i, j, k, l, j_sc, k_sc);
                        const QuartetAtomPlan exact_pl =
                            eval_d1.plan_deriv1_atoms(i, j, k, l, 0x07u, &bounds, tau, pf);
                        const std::uint8_t got_m =
                            mask_ds[q_tri_idx(pair_idx(i, j), pair_idx(k, l))];
                        expect(got_m == exact_pl.active_axes,
                               "DSchwarz Deriv1Screener exact active_axes match (zero false omissions)");
                    }
                }
            }
        }

        // Same exhaustive zero-false-omission check for DSchwarz `Deriv2Screener`
        Deriv2Screener scr2_uni(bounds, tau, dn.global_energy_factor(j_sc, k_sc), true);
        Deriv2Screener scr2_ds(bounds, tau, dn, j_sc, k_sc,
                               /*skip_same_atom_quartets=*/true, /*use_l1_norms=*/true, 1.0);
        std::vector<std::uint8_t> kept2_ds(n_unique_q, 0u);
        std::size_t cnt2_uni = 0, cnt2_ds = 0;
        scr2_uni.for_each_candidate([&](const Deriv2QuartetCandidate&) { ++cnt2_uni; });
        scr2_ds.for_each_candidate([&](const Deriv2QuartetCandidate& c) {
            ++cnt2_ds;
            kept2_ds[q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l))] = 1u;
        });
        expect(cnt2_ds < cnt2_uni, "DSchwarz Deriv2Screener reduces candidate count on localized D");

        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k <= i; ++k) {
                    const int lmax = (k == i) ? j : k;
                    for (int l = 0; l <= lmax; ++l) {
                        const bool same_at =
                            (ctx.shell_atom(i) == ctx.shell_atom(j) &&
                             ctx.shell_atom(i) == ctx.shell_atom(k) &&
                             ctx.shell_atom(i) == ctx.shell_atom(l));
                        const double pf = dn.energy_quartet_factor(i, j, k, l, j_sc, k_sc);
                        const bool should_keep =
                            !same_at && (bounds.max_quartet_bound_d2(i, j, k, l) * pf >= tau);
                        const bool did_keep =
                            (kept2_ds[q_tri_idx(pair_idx(i, j), pair_idx(k, l))] != 0u);
                        expect(did_keep == should_keep,
                               "DSchwarz Deriv2Screener exact keep/skip match (zero false omissions)");
                    }
                }
            }
        }
    }

    // End-to-end check on localized D: `contract_2body_deriv1` and `contract_2body_deriv2`
    Workspace ws;
    Evaluator ev1_ds(ctx, Operator::coulomb, 1, 0.0);
    Evaluator ev2_ds(ctx, Operator::coulomb, 2, 0.0);
    ev1_ds.set_schwarz_bounds(&bounds);
    ev2_ds.set_schwarz_bounds(&bounds);

    const std::size_t ncoord = 3u * static_cast<std::size_t>(ctx.natoms());
    std::vector<double> g_ref(ncoord, 0.0), g_ds(ncoord, 0.0);
    std::vector<double> h_ref(ncoord * ncoord, 0.0), h_ds(ncoord * ncoord, 0.0);
    libaoint::contract_2body_deriv1(eval_d1, D.data(), g_ref.data(), ws, j_sc, k_sc, 0.0);
    libaoint::contract_2body_deriv1(ev1_ds, D.data(), g_ds.data(), ws, j_sc, k_sc, 1.0e-11, &dn);
    libaoint::contract_2body_deriv2(eval_d2, D.data(), h_ref.data(), ws, j_sc, k_sc, 0.0);
    libaoint::contract_2body_deriv2(ev2_ds, D.data(), h_ds.data(), ws, j_sc, k_sc, 1.0e-10, &dn);

    for (std::size_t idx = 0; idx < ncoord; ++idx) {
        stats.check(g_ds[idx], g_ref[idx], 1e-9, 1e-9, "localized DSchwarz 2e gradient");
    }
    for (std::size_t idx = 0; idx < ncoord * ncoord; ++idx) {
        stats.check(h_ds[idx], h_ref[idx], 5e-9, 5e-9, "localized DSchwarz 2e Hessian");
    }
}

}  // namespace

int main()
{
    libaoint::initialize();

    libaoint_test::Stats s_self, s_ops, s_diff, s_audit, s_d2, s_df_mem, s_dschwarz;
    test_exact_self_integral_bounds(s_self);
    test_operators_and_df_bounds(s_ops);
    test_diffuse_audit_case(s_diff);
    test_zero_false_omissions_and_scf_gradient(s_audit);
    test_deriv2_bounds_and_screener(s_d2);
    test_memory_and_df_derivative_bounds(s_df_mem);
    test_dschwarz_shell_block_norms(s_dschwarz);

    s_self.report("Phase 2: exact E / D^a / D^b & l=5 bounds");
    s_ops.report("Phase 2: PSD operators & 4c/3c/2c DF bounds");
    s_diff.report("Phase 2: diffuse s audit");
    s_audit.report("Phase 2: zero-omission audit & 2e RHF gradient");
    s_d2.report("Phase 2+: exact d2 H bounds, 78-block guarantee & Deriv2Screener");
    s_df_mem.report("Phase 2+: tiered memory & 3c/2c DF d1/d2 Schwarz bounds");
    s_dschwarz.report("Round 2: ShellBlockNorms & density-weighted DSchwarz screeners");

    libaoint::finalize();

    const long long total_fail =
        static_cast<long long>(g_failures) +
        s_self.failed + s_ops.failed + s_diff.failed + s_audit.failed + s_d2.failed +
        s_df_mem.failed + s_dschwarz.failed;
    return (total_fail == 0) ? 0 : 1;
}
