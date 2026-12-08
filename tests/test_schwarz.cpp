// SPDX-License-Identifier: Apache-2.0
//
// Phase 2 accuracy, upper-bound guarantee, zero-false-omission, and
// O(N_shell^2) screener tests for `SchwarzBounds` and `Deriv1Screener`
// (`Deriv1ScreenMode::Bilinear` + `BOUND` and 14-class `Deriv1ScreenMode::Class`).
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
//    G_{i,u}, and high-AM h-shell (l = 5) derivative bounds.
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
    expect(bounds.dmax() <= bounds.w() * (1.0 + 1e-12), "D_max <= W = sqrt(E_max * G_max)");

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

    // Independent verification of `G_{a,u} = max_{mu in a} |(d_u mu d_u mu | d_u mu d_u mu)|`
    // via 4-point central finite differences over (B_u, D_u) of the analytic 2nd
    // derivative `d^2 / (dA_u dC_u) (a(A) a(B) | a(C) a(D))` evaluated at A=B=C=D.
    const double h = 1.0e-4;
    for (int a = 0; a < nsh; ++a) {
        const Shell& base_sh = ctx.shell(a);
        const std::size_t na = ctx.shell_size(a);
        const std::size_t na2 = na * na;
        const auto orig = ctx.shell_origin(a);

        for (int u = 0; u < 3; ++u) {
            auto make_shifted = [&](double delta) {
                Shell s = base_sh;
                auto p = orig;
                p[static_cast<std::size_t>(u)] += delta;
                s.move(p);
                return s;
            };
            std::vector<Shell> fd_shells{
                base_sh,
                make_shifted(+h),
                make_shifted(-h),
            };
            BasisContext fd_ctx(fd_shells);
            Evaluator fd_d2(fd_ctx, Operator::coulomb, 2);
            Workspace fd_ws;
            std::vector<double> fd_buf(fd_d2.max_buffer_size());

            const std::size_t ac_idx = deriv2_flat_index(u, 6 + u);
            const std::size_t block_sz = na2 * na2;
            auto eval_ac = [&](int ib, int id) {
                expect(fd_d2.compute2(0, ib, 0, id, fd_buf.data(), fd_ws), "fd d2 evaluated");
                const double* p = fd_buf.data() + ac_idx * block_sz;
                return std::vector<double>(p, p + block_sz);
            };
            const auto pp = eval_ac(1, 1);
            const auto pm = eval_ac(1, 2);
            const auto mp = eval_ac(2, 1);
            const auto mm = eval_ac(2, 2);

            double fd_g = 0.0;
            const double inv_4h2 = 1.0 / (4.0 * h * h);
            for (std::size_t mu = 0; mu < na; ++mu) {
                const std::size_t diag_pair = mu * na + mu;
                const std::size_t flat = diag_pair * na2 + diag_pair;
                const double val = (pp[flat] - pm[flat] - mp[flat] + mm[flat]) * inv_4h2;
                fd_g = std::max(fd_g, std::abs(val));
            }
            stats.check(bounds.deriv1_aa_bound(a, u), fd_g, 1e-7, 1e-6,
                        "exact G_{a,u} vs central-FD of analytic d2");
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

    verify_op(Operator::coulomb, any{}, make_bundle(Operator::coulomb, Engine::empty_pod{}));
    verify_op(Operator::erf_coulomb, any(0.45), make_bundle(Operator::erf_coulomb, 0.45));
    verify_op(Operator::erfc_coulomb, any(0.45), make_bundle(Operator::erfc_coulomb, 0.45));
    const std::array<double, 3> cam_pos{{0.33, 0.65, 0.19}};
    verify_op(Operator::erfx_coulomb, any(cam_pos), make_bundle(Operator::erfx_coulomb, cam_pos));
    const std::array<double, 3> cam_neg{{0.33, -0.65, -0.19}};
    verify_op(Operator::erfx_coulomb, any(cam_neg), make_bundle(Operator::erfx_coulomb, cam_neg));
    verify_op(Operator::stg_x_coulomb, any(0.5), make_bundle(Operator::stg_x_coulomb, 0.5));
    verify_op(Operator::stg, any(0.7), make_bundle(Operator::stg, 0.7));
    verify_op(Operator::delta, any{}, make_bundle(Operator::delta, Engine::empty_pod{}));
    const ContractedGaussianGeminal gem_pos{{0.4, 0.7}, {1.5, 0.3}};
    verify_op(Operator::cgtg, any(gem_pos), make_bundle(Operator::cgtg, gem_pos));
    verify_op(Operator::cgtg_x_coulomb, any(gem_pos), make_bundle(Operator::cgtg_x_coulomb, gem_pos));

    // Also verify uniform Cartesian normalization mode
    {
        auto b_uni = make_bundle(Operator::coulomb, Engine::empty_pod{})(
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
// 3. KAGAMI diffuse s-function audit case & all 15 centre-class labels.
// ---------------------------------------------------------------------------
void test_diffuse_audit_case_and_class_labels(libaoint_test::Stats& stats)
{
    using namespace libaoint;

    expect(classify_deriv1_quartet_atoms(0, 0, 0, 0) == Deriv1QuartetClass::AaAa, "AaAa");
    expect(classify_deriv1_quartet_atoms(0, 1, 1, 1) == Deriv1QuartetClass::AbBb, "AbBb");
    expect(classify_deriv1_quartet_atoms(1, 0, 1, 1) == Deriv1QuartetClass::BaBb, "BaBb");
    expect(classify_deriv1_quartet_atoms(1, 1, 0, 1) == Deriv1QuartetClass::BbAb, "BbAb");
    expect(classify_deriv1_quartet_atoms(1, 1, 1, 0) == Deriv1QuartetClass::BbBa, "BbBa");
    expect(classify_deriv1_quartet_atoms(0, 0, 1, 1) == Deriv1QuartetClass::AaBb, "AaBb");
    expect(classify_deriv1_quartet_atoms(0, 1, 0, 1) == Deriv1QuartetClass::AbAb, "AbAb");
    expect(classify_deriv1_quartet_atoms(0, 1, 1, 0) == Deriv1QuartetClass::AbBa, "AbBa");
    expect(classify_deriv1_quartet_atoms(0, 1, 2, 2) == Deriv1QuartetClass::AbCc, "AbCc");
    expect(classify_deriv1_quartet_atoms(2, 2, 0, 1) == Deriv1QuartetClass::CcAb, "CcAb");
    expect(classify_deriv1_quartet_atoms(1, 0, 1, 2) == Deriv1QuartetClass::BaBc, "BaBc");
    expect(classify_deriv1_quartet_atoms(1, 0, 2, 1) == Deriv1QuartetClass::BaCb, "BaCb");
    expect(classify_deriv1_quartet_atoms(0, 1, 1, 2) == Deriv1QuartetClass::AbBc, "AbBc");
    expect(classify_deriv1_quartet_atoms(0, 1, 2, 1) == Deriv1QuartetClass::AbCb, "AbCb");
    expect(classify_deriv1_quartet_atoms(0, 1, 2, 3) == Deriv1QuartetClass::AbCd, "AbCd");
    // Unassigned (< 0) centres are never coalesced with one another
    expect(classify_deriv1_quartet_atoms(-1, -1, -1, -1) == Deriv1QuartetClass::AbCd,
           "floating negative atom indices stay distinct");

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
    const std::uint8_t cls_mask = bounds.classify_quartet_axes(1, 0, 1, 0, tau);
    expect((cls_mask & 0x1u) != 0u, "CLASS Eq196 retains diffuse (AB|AB) x-derivative");

    Deriv1Screener scr_cls(bounds, tau, Deriv1ScreenMode::Class);
    Deriv1Screener scr_bil(bounds, tau, Deriv1ScreenMode::Bilinear, 1.0);
    bool found_cls = false, found_bil = false;
    scr_cls.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
        if (c.i == 1 && c.j == 0 && c.k == 1 && c.l == 0 && (c.axis_mask & 0x1u)) {
            found_cls = true;
        }
    });
    scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
        if (c.i == 1 && c.j == 0 && c.k == 1 && c.l == 0 && (c.axis_mask & 0x1u)) {
            found_bil = true;
        }
    });
    expect(found_cls, "Deriv1Screener(Class) retains diffuse (AB|AB)");
    expect(found_bil, "Deriv1Screener(Bilinear) retains diffuse (AB|AB)");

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

    // 4b. Test all thresholds: zero false omissions for Class, Bilinear (P=1 and P=3.5),
    //     AND partial atom-group dropping (`BOUND` + `skipped_group` error guard)!
    const std::array<double, 5> thresholds{{1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12}};
    std::vector<std::uint8_t> seen_cls(n_unique_q, 0);
    std::vector<std::uint8_t> seen_bil(n_unique_q, 0);
    std::vector<std::uint8_t> seen_bil_p(n_unique_q, 0);
    std::vector<double> recon_blocks;

    for (double tau : thresholds) {
        std::fill(seen_cls.begin(), seen_cls.end(), 0);
        std::fill(seen_bil.begin(), seen_bil.end(), 0);
        std::fill(seen_bil_p.begin(), seen_bil_p.end(), 0);

        const double p_scale = 3.5;
        Deriv1Screener scr_cls(bounds, tau, Deriv1ScreenMode::Class);
        Deriv1Screener scr_bil(bounds, tau, Deriv1ScreenMode::Bilinear, 1.0);
        Deriv1Screener scr_bil_p(bounds, tau, Deriv1ScreenMode::Bilinear, p_scale);

        std::size_t axis_count_cls = 0;
        std::size_t axis_count_bil = 0;

        scr_cls.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            seen_cls[qid] = c.axis_mask;
            for (int u = 0; u < 3; ++u) {
                if (c.axis_mask & (1u << u)) ++axis_count_cls;
            }
        });
        scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            seen_bil[qid] = c.axis_mask;
            for (int u = 0; u < 3; ++u) {
                if (c.axis_mask & (1u << u)) ++axis_count_bil;
            }
        });
        scr_bil_p.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const std::size_t qid = q_tri_idx(pair_idx(c.i, c.j), pair_idx(c.k, c.l));
            seen_bil_p[qid] = c.axis_mask;
        });

        // With a realistic core-1s W, Bilinear must screen more tightly than Class
        expect(axis_count_bil < axis_count_cls,
               "Bilinear eliminates core-1s W inflation and retains fewer quartet-axes than Class");

        std::size_t partial_drop_count = 0;
        for (const auto& rq : ref_quartets) {
            const std::size_t qid = q_tri_idx(rq.ij, rq.kl);
            const std::uint8_t direct_cls =
                bounds.classify_quartet_axes(rq.i, rq.j, rq.k, rq.l, tau);
            expect(direct_cls == seen_cls[qid],
                   "classify_quartet_axes matches streamed Deriv1Screener(Class) exactly");

            for (int u = 0; u < 3; ++u) {
                const double exact_max = rq.max_over_atoms[static_cast<std::size_t>(u)];
                if ((seen_cls[qid] & (1u << u)) == 0u) {
                    expect(exact_max < tau * (1.0 + 1e-11),
                           "Class mode zero false omissions");
                }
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
    //     4-thread `scan_bra_pair` vs `for_each_candidate` in both modes.
    for (Deriv1ScreenMode mode : {Deriv1ScreenMode::Bilinear, Deriv1ScreenMode::Class}) {
        Deriv1Screener scr(bounds, 1.0e-7, mode, 2.0);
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
        Deriv1Screener scr_bil(bounds, tau_grad, Deriv1ScreenMode::Bilinear, global_pmax);
        scr_bil.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const double pf = quartet_pfactor(c.i, c.j, c.k, c.l);
            const QuartetAtomPlan pl =
                eval_d1.plan_deriv1_atoms(c.i, c.j, c.k, c.l, c.axis_mask, &bounds, tau_grad, pf);
            eval_and_accum(c.i, c.j, c.k, c.l, pl, ws_g, work_buf, grad_bil);
        });

        std::vector<double> grad_cls(static_cast<std::size_t>(natoms * 3), 0.0);
        const double tau_cls = tau_grad / std::max(1.0, global_pmax);
        Deriv1Screener scr_cls(bounds, tau_cls, Deriv1ScreenMode::Class);
        scr_cls.for_each_candidate([&](const Deriv1QuartetCandidate& c) {
            const double pf = quartet_pfactor(c.i, c.j, c.k, c.l);
            const QuartetAtomPlan pl =
                eval_d1.plan_deriv1_atoms(c.i, c.j, c.k, c.l, c.axis_mask, &bounds, tau_grad, pf);
            eval_and_accum(c.i, c.j, c.k, c.l, pl, ws_g, work_buf, grad_cls);
        });

        for (int idx = 0; idx < natoms * 3; ++idx) {
            const auto s = static_cast<std::size_t>(idx);
            stats.check(grad_bil[s], grad_exact[s], 5.0e-8, 5.0e-8,
                        "Bilinear+BOUND screened 2e RHF gradient");
            stats.check(grad_cls[s], grad_exact[s], 5.0e-8, 5.0e-8,
                        "Class+BOUND screened 2e RHF gradient");
        }
        for (int u = 0; u < 3; ++u) {
            double sum_bil = 0.0, sum_cls = 0.0;
            for (int at = 0; at < natoms; ++at) {
                sum_bil += grad_bil[static_cast<std::size_t>(at * 3 + u)];
                sum_cls += grad_cls[static_cast<std::size_t>(at * 3 + u)];
            }
            stats.check(sum_bil, 0.0, 1e-13, 1e-13, "Bilinear+BOUND translational invariance");
            stats.check(sum_cls, 0.0, 1e-13, 1e-13, "Class+BOUND translational invariance");
        }
    }
}

}  // namespace

int main()
{
    libaoint::initialize();

    libaoint_test::Stats s_self, s_ops, s_diff, s_audit;
    test_exact_self_integral_bounds(s_self);
    test_operators_and_df_bounds(s_ops);
    test_diffuse_audit_case_and_class_labels(s_diff);
    test_zero_false_omissions_and_scf_gradient(s_audit);

    s_self.report("Phase 2: exact E / D^a / D^b / G & l=5 bounds");
    s_ops.report("Phase 2: PSD operators & 4c/3c/2c DF bounds");
    s_diff.report("Phase 2: diffuse s audit & 15 centre classes");
    s_audit.report("Phase 2: zero-omission audit & 2e RHF gradient");

    libaoint::finalize();

    const long long total_fail =
        static_cast<long long>(g_failures) +
        s_self.failed + s_ops.failed + s_diff.failed + s_audit.failed;
    return (total_fail == 0) ? 0 : 1;
}
