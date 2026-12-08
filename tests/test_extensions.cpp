// SPDX-License-Identifier: Apache-2.0
//
// Comprehensive verification of libaoint extensions:
//   1. Operator::opVop 1st & 2nd geometrical derivatives (d1, d2)
//   2. Per-atom finite Gaussian nuclear charge model (GaussianCharge)
//   3. Arbitrary-grid electrostatic potential engine (GridPotentialEngine / int1e_grids)
//   4. 3-center 1-electron overlap engine (ThreeCenterOverlapEngine / int3c1e)
//
// Verifies finite differences, translational invariance, permutational
// symmetry, exact algebraic identities, edge/error handling, and (when
// libquadmath is available) independent __float128 reference values.

#include "test_common.hpp"

#ifdef LIBAOINT_TEST_HAVE_QUADMATH
#include "reference_1e.hpp"
#include "reference_eri_elements.hpp"
#endif

#include <libaoint.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool ok, const char* msg)
{
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failed;
    }
}

template <class Ex, class Fn>
bool throws(Fn&& fn)
{
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

std::size_t tri_idx(std::size_t n, std::size_t p, std::size_t q)
{
    if (p > q) std::swap(p, q);
    return p * (2 * n - p + 1) / 2 + (q - p);
}

libaoint::Shell shifted_shell(const libaoint::Shell& s, int axis, double delta)
{
    libaoint::Shell out = s;
    out.O[static_cast<std::size_t>(axis)] += delta;
    return out;
}

std::vector<std::array<double, 3>> shifted_points(
    const std::vector<std::array<double, 3>>& pts, std::size_t idx, int axis, double delta)
{
    auto out = pts;
    out[idx][static_cast<std::size_t>(axis)] += delta;
    return out;
}

libaoint::Engine::point_charges_type shifted_charges(
    const libaoint::Engine::point_charges_type& q, std::size_t idx, int axis, double delta)
{
    auto out = q;
    out[idx].second[static_cast<std::size_t>(axis)] += delta;
    return out;
}

libaoint::GaussianCharges shifted_gcharges(
    const libaoint::GaussianCharges& q, std::size_t idx, int axis, double delta)
{
    auto out = q;
    out[idx].center[static_cast<std::size_t>(axis)] += delta;
    return out;
}

// ---------------------------------------------------------------------------
// 1. Operator::opVop 1st and 2nd geometrical derivatives
// ---------------------------------------------------------------------------
void test_opvop_derivatives()
{
    std::mt19937 rng(1001);
    const libaoint::Engine::point_charges_type charges = {
        {8.0, {{0.1, -0.2, 0.3}}},
        {1.0, {{-0.7, 0.5, -0.4}}},
        {6.0, {{0.9, 0.6, 0.2}}},
    };
    const std::size_t M = charges.size();
    const std::size_t ncoord = 6 + 3 * M;
    const double h = 1e-4;

    double max_fd1 = 0.0, max_ti1 = 0.0, max_sym1 = 0.0;
    double max_fd2 = 0.0, max_ti2 = 0.0, max_cross_zero = 0.0;

    // Test across angular momenta up to l=4 (d1) and l=3 (d2), pure & Cartesian
    const std::vector<std::tuple<int, bool, int, bool>> pairs = {
        {0, false, 0, false},
        {1, false, 2, true},
        {2, true, 1, false},
        {2, false, 3, true},
        {3, true, 3, true},
        {4, true, 2, false},
    };

    for (const auto& [la, pa, lb, pb] : pairs) {
        const auto sa = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, la, pa, 3));
        const auto sb = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, lb, pb, 2));
        const std::size_t block = sa.size() * sb.size();

        libaoint::Engine e0(libaoint::Operator::opVop, 3, 5, 0);
        e0.set_params(charges);
        e0.prescale_by(1.3);

        // d1 check
        libaoint::Engine e1(libaoint::Operator::opVop, 3, 4, 1);
        e1.set_params(charges);
        e1.prescale_by(1.3);
        expect(e1.nshellsets() == 4 * ncoord, "opVop d1 nshellsets == 4 * (6 + 3*M)");
        const auto res1 = libaoint_test::copy_sets(e1.compute(sa, sb), block);

        // 4-point central FD against d0 for every coordinate P in [0, ncoord)
        auto eval_d0 = [&](std::size_t P, double delta) {
            libaoint::Shell a_use = sa, b_use = sb;
            auto q_use = charges;
            if (P < 3) a_use = shifted_shell(sa, static_cast<int>(P), delta);
            else if (P < 6) b_use = shifted_shell(sb, static_cast<int>(P - 3), delta);
            else q_use = shifted_charges(charges, (P - 6) / 3, static_cast<int>((P - 6) % 3), delta);
            e0.set_params(q_use);
            return libaoint_test::copy_sets(e0.compute(a_use, b_use), block);
        };
        for (std::size_t P = 0; P < ncoord; ++P) {
            const auto fp1 = eval_d0(P, +h);
            const auto fm1 = eval_d0(P, -h);
            const auto fp2 = eval_d0(P, +2 * h);
            const auto fm2 = eval_d0(P, -2 * h);
            for (std::size_t m = 0; m < 4; ++m) {
                for (std::size_t k = 0; k < block; ++k) {
                    const double fd = (-fp2[m][k] + 8.0 * fp1[m][k] - 8.0 * fm1[m][k] + fm2[m][k]) /
                                      (12.0 * h);
                    const double an = res1[P * 4 + m][k];
                    const double sc = std::max(1.0, std::abs(an));
                    max_fd1 = std::max(max_fd1, std::abs(an - fd) / sc);
                }
            }
        }

        // Translational invariance for d1
        for (std::size_t ax = 0; ax < 3; ++ax) {
            for (std::size_t m = 0; m < 4; ++m) {
                for (std::size_t k = 0; k < block; ++k) {
                    double s = 0.0, scale = 1.0;
                    for (std::size_t ctr = 0; ctr < 2 + M; ++ctr) {
                        const double v = res1[(ctr * 3 + ax) * 4 + m][k];
                        s += v;
                        scale = std::max(scale, std::abs(v));
                    }
                    max_ti1 = std::max(max_ti1, std::abs(s) / scale);
                }
            }
        }

        // Hermiticity / (a,b) swap symmetry for d1
        const auto res1_sw = libaoint_test::copy_sets(e1.compute(sb, sa), block);
        for (std::size_t P = 0; P < ncoord; ++P) {
            const std::size_t P_sw = (P < 3) ? (P + 3) : ((P < 6) ? (P - 3) : P);
            for (std::size_t m = 0; m < 4; ++m) {
                const double sign = (m == 0) ? 1.0 : -1.0;
                for (std::size_t i = 0; i < sa.size(); ++i) {
                    for (std::size_t j = 0; j < sb.size(); ++j) {
                        const double v1 = res1[P * 4 + m][i * sb.size() + j];
                        const double v2 = res1_sw[P_sw * 4 + m][j * sa.size() + i];
                        const double sc = std::max(1.0, std::abs(v1));
                        max_sym1 = std::max(max_sym1, std::abs(v1 - sign * v2) / sc);
                    }
                }
            }
        }

        // d2 check (requires l <= 3)
        if (la <= 3 && lb <= 3) {
            libaoint::Engine e2(libaoint::Operator::opVop, 3, 3, 2);
            e2.set_params(charges);
            e2.prescale_by(1.3);
            const std::size_t ntri = ncoord * (ncoord + 1) / 2;
            expect(e2.nshellsets() == 4 * ntri, "opVop d2 nshellsets == 4 * ncoord*(ncoord+1)/2");
            const auto& ptrs2 = e2.compute(sa, sb);
            const auto res2 = libaoint_test::copy_sets(ptrs2, block);

            // Check cross-charge blocks vanish identically
            for (std::size_t P = 6; P < ncoord; ++P) {
                for (std::size_t Q = P; Q < ncoord; ++Q) {
                    if ((P - 6) / 3 == (Q - 6) / 3) continue;
                    const std::size_t t = tri_idx(ncoord, P, Q);
                    for (std::size_t m = 0; m < 4; ++m) {
                        for (std::size_t k = 0; k < block; ++k) {
                            max_cross_zero = std::max(max_cross_zero, std::abs(res2[t * 4 + m][k]));
                        }
                    }
                }
            }

            // FD of d1 against d2 for every coordinate Q
            auto eval_d1 = [&](std::size_t Q, double delta) {
                libaoint::Shell a_use = sa, b_use = sb;
                auto q_use = charges;
                if (Q < 3) a_use = shifted_shell(sa, static_cast<int>(Q), delta);
                else if (Q < 6) b_use = shifted_shell(sb, static_cast<int>(Q - 3), delta);
                else q_use = shifted_charges(charges, (Q - 6) / 3, static_cast<int>((Q - 6) % 3), delta);
                e1.set_params(q_use);
                return libaoint_test::copy_sets(e1.compute(a_use, b_use), block);
            };
            for (std::size_t Q = 0; Q < ncoord; ++Q) {
                const auto fp1 = eval_d1(Q, +h);
                const auto fm1 = eval_d1(Q, -h);
                const auto fp2 = eval_d1(Q, +2 * h);
                const auto fm2 = eval_d1(Q, -2 * h);
                for (std::size_t P = 0; P <= Q; ++P) {
                    const std::size_t t = tri_idx(ncoord, P, Q);
                    for (std::size_t m = 0; m < 4; ++m) {
                        for (std::size_t k = 0; k < block; ++k) {
                            const double fd = (-fp2[P * 4 + m][k] + 8.0 * fp1[P * 4 + m][k] -
                                               8.0 * fm1[P * 4 + m][k] + fm2[P * 4 + m][k]) /
                                              (12.0 * h);
                            const double an = res2[t * 4 + m][k];
                            const double sc = std::max(1.0, std::abs(an));
                            max_fd2 = std::max(max_fd2, std::abs(an - fd) / sc);
                        }
                    }
                }
            }

            // Translational invariance for every row P of the Hessian
            for (std::size_t P = 0; P < ncoord; ++P) {
                for (std::size_t ax = 0; ax < 3; ++ax) {
                    for (std::size_t m = 0; m < 4; ++m) {
                        for (std::size_t k = 0; k < block; ++k) {
                            double s = 0.0, scale = 1.0;
                            for (std::size_t ctr = 0; ctr < 2 + M; ++ctr) {
                                const std::size_t t = tri_idx(ncoord, P, ctr * 3 + ax);
                                const double v = res2[t * 4 + m][k];
                                s += v;
                                scale = std::max(scale, std::abs(v));
                            }
                            max_ti2 = std::max(max_ti2, std::abs(s) / scale);
                        }
                    }
                }
            }
        }
    }

    std::printf("opVop derivs: fd1=%.2e ti1=%.2e sym1=%.2e | fd2=%.2e ti2=%.2e cross0=%.2e\n",
                max_fd1, max_ti1, max_sym1, max_fd2, max_ti2, max_cross_zero);
    expect(max_fd1 < 1e-8 && max_ti1 < 1e-12 && max_sym1 < 1e-12, "opVop d1 FD/TI/symmetry");
    expect(max_fd2 < 1e-7 && max_ti2 < 1e-12 && max_cross_zero == 0.0, "opVop d2 FD/TI/cross-zero");
}

// ---------------------------------------------------------------------------
// 2. Per-atom Gaussian nuclear charge model
// ---------------------------------------------------------------------------
void test_gaussian_nuclear()
{
    std::mt19937 rng(2002);
    const std::vector<libaoint::Atom> atoms = {
        {8, 0.0, 0.0, 0.2},
        {1, 0.0, 1.4, -0.9},
        {79, 0.8, -0.7, 0.5},  // heavy atom with finite nuclear exponent
    };
    const std::vector<double> zetas = {0.0, 3.7, 1.4e8};  // mixed: point + broad + realistic heavy
    const auto gcharges = libaoint::make_gaussian_charges(atoms, zetas);
    expect(gcharges.size() == 3 && gcharges[2].zeta == 1.4e8, "make_gaussian_charges builds vector");
    expect(std::abs(libaoint::gaussian_nuclear_exponent_from_rms_radius(0.5) - 6.0) < 1e-15,
           "gaussian_nuclear_exponent_from_rms_radius exact");
    expect(throws<std::invalid_argument>([] {
               (void)libaoint::gaussian_nuclear_exponent_from_rms_radius(0.0);
           }) && throws<std::invalid_argument>([&] {
               (void)libaoint::make_gaussian_charges(atoms, {1.0});
           }),
           "gaussian nuclear helper validation");

    double max_equiv_d0 = 0.0, max_equiv_d1 = 0.0, max_equiv_d2 = 0.0;
    double max_atten_conv = 0.0, max_opvop_gfd = 0.0;

    for (const auto& [la, pa, lb, pb] : std::vector<std::tuple<int, bool, int, bool>>{
             {0, false, 2, true}, {2, false, 3, true}, {4, true, 3, true}}) {
        const auto sa = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, la, pa, 3));
        const auto sb = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, lb, pb, 2));
        const std::size_t block = sa.size() * sb.size();

        // Compare mixed Gaussian nuclear against explicit sum of point + erf_nuclear(sqrt(zeta))
        for (int d = 0; d <= 2; ++d) {
            libaoint::Engine eg(libaoint::Operator::nuclear, 3, 4, d);
            eg.set_params(gcharges);
            const auto rg = libaoint_test::copy_sets(eg.compute(sa, sb), block);

            // Reference: atom 0 (point) + atom 1 (erf sqrt(3.7)) + atom 2 (erf sqrt(1.4e8))
            libaoint::Engine ep(libaoint::Operator::nuclear, 3, 4, d);
            libaoint::Engine ee(libaoint::Operator::erf_nuclear, 3, 4, d);

            const std::size_t ncoord = 6 + 3 * atoms.size();
            const std::size_t nsets = rg.size();
            std::vector<std::vector<double>> ref_sum(nsets, std::vector<double>(block, 0.0));

            for (std::size_t c = 0; c < atoms.size(); ++c) {
                libaoint::Engine::point_charges_type one = {
                    {static_cast<double>(atoms[c].atomic_number), {{atoms[c].x, atoms[c].y, atoms[c].z}}}
                };
                std::vector<std::vector<double>> rc;
                if (zetas[c] == 0.0) {
                    ep.set_params(one);
                    rc = libaoint_test::copy_sets(ep.compute(sa, sb), block);
                } else {
                    ee.set_params(std::make_tuple(std::sqrt(zetas[c]), one));
                    rc = libaoint_test::copy_sets(ee.compute(sa, sb), block);
                }
                if (d == 0) {
                    for (std::size_t k = 0; k < block; ++k) ref_sum[0][k] += rc[0][k];
                } else if (d == 1) {
                    for (std::size_t p = 0; p < 6; ++p)
                        for (std::size_t k = 0; k < block; ++k) ref_sum[p][k] += rc[p][k];
                    for (std::size_t ax = 0; ax < 3; ++ax)
                        for (std::size_t k = 0; k < block; ++k)
                            ref_sum[6 + 3 * c + ax][k] += rc[6 + ax][k];
                } else {
                    // Map single-charge upper triangle (9 coords) into multi-charge (6+3M coords)
                    for (std::size_t P = 0; P < 9; ++P) {
                        const std::size_t Pm = (P < 6) ? P : (6 + 3 * c + (P - 6));
                        for (std::size_t Q = P; Q < 9; ++Q) {
                            const std::size_t Qm = (Q < 6) ? Q : (6 + 3 * c + (Q - 6));
                            const std::size_t ts = tri_idx(9, P, Q);
                            const std::size_t tm = tri_idx(ncoord, Pm, Qm);
                            for (std::size_t k = 0; k < block; ++k) ref_sum[tm][k] += rc[ts][k];
                        }
                    }
                }
            }

            double max_d = 0.0;
            for (std::size_t t = 0; t < nsets; ++t) {
                for (std::size_t k = 0; k < block; ++k) {
                    const double sc = std::max(1.0, std::abs(ref_sum[t][k]));
                    max_d = std::max(max_d, std::abs(rg[t][k] - ref_sum[t][k]) / sc);
                }
            }
            if (d == 0) max_equiv_d0 = std::max(max_equiv_d0, max_d);
            else if (d == 1) max_equiv_d1 = std::max(max_equiv_d1, max_d);
            else max_equiv_d2 = std::max(max_equiv_d2, max_d);
        }

        // Attenuated erf_nuclear + Gaussian charge convolution check
        {
            const double omega = 0.65;
            const double zc = 2.4;
            const double omega_eff = std::sqrt(zc * omega * omega / (zc + omega * omega));
            libaoint::GaussianCharges gc1 = {{5.0, {{0.3, -0.4, 0.2}}, zc}};
            libaoint::Engine::point_charges_type pc1 = {{5.0, {{0.3, -0.4, 0.2}}}};

            libaoint::Engine e_erf_g(libaoint::Operator::erf_nuclear, 3, 4, 1);
            e_erf_g.set_params(std::make_tuple(omega, gc1));
            const auto r_eg = libaoint_test::copy_sets(e_erf_g.compute(sa, sb), block);

            libaoint::Engine e_erf_p(libaoint::Operator::erf_nuclear, 3, 4, 1);
            e_erf_p.set_params(std::make_tuple(omega_eff, pc1));
            const auto r_ep = libaoint_test::copy_sets(e_erf_p.compute(sa, sb), block);

            libaoint::Engine e_erfc_g(libaoint::Operator::erfc_nuclear, 3, 4, 1);
            e_erfc_g.set_params(std::make_tuple(omega, gc1));
            const auto r_cg = libaoint_test::copy_sets(e_erfc_g.compute(sa, sb), block);

            libaoint::Engine e_full_g(libaoint::Operator::nuclear, 3, 4, 1);
            e_full_g.set_params(gc1);
            const auto r_fg = libaoint_test::copy_sets(e_full_g.compute(sa, sb), block);

            for (std::size_t t = 0; t < r_eg.size(); ++t) {
                for (std::size_t k = 0; k < block; ++k) {
                    const double sc = std::max(1.0, std::abs(r_fg[t][k]));
                    max_atten_conv = std::max(max_atten_conv, std::abs(r_eg[t][k] - r_ep[t][k]) / sc);
                    max_atten_conv = std::max(
                        max_atten_conv, std::abs((r_eg[t][k] + r_cg[t][k]) - r_fg[t][k]) / sc);
                }
            }
        }

        // opVop d1 with Gaussian charges via FD (l <= 3)
        if (la <= 3 && lb <= 3) {
            const double h = 1e-4;
            libaoint::Engine o0(libaoint::Operator::opVop, 3, 4, 0);
            libaoint::Engine o1(libaoint::Operator::opVop, 3, 4, 1);
            o1.set_params(gcharges);
            const auto r1 = libaoint_test::copy_sets(o1.compute(sa, sb), block);
            // Check charge 1 (broad Gaussian zeta=3.7) y-derivative
            const std::size_t P = 6 + 3 * 1 + 1;
            o0.set_params(shifted_gcharges(gcharges, 1, 1, +h));
            const auto fp = libaoint_test::copy_sets(o0.compute(sa, sb), block);
            o0.set_params(shifted_gcharges(gcharges, 1, 1, -h));
            const auto fm = libaoint_test::copy_sets(o0.compute(sa, sb), block);
            for (std::size_t m = 0; m < 4; ++m) {
                for (std::size_t k = 0; k < block; ++k) {
                    const double fd = (fp[m][k] - fm[m][k]) / (2.0 * h);
                    const double an = r1[P * 4 + m][k];
                    max_opvop_gfd = std::max(max_opvop_gfd, std::abs(an - fd) / std::max(1.0, std::abs(an)));
                }
            }
        }
    }

    // Error handling: negative zeta or NaN zeta rejected
    {
        const auto s = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 1));
        libaoint::Engine eg(libaoint::Operator::nuclear, 1, 1, 0);
        eg.set_params(libaoint::GaussianCharges{{1.0, {{0, 0, 0}}, -1.0}});
        expect(throws<std::invalid_argument>([&] { (void)eg.compute(s, s); }),
               "negative Gaussian nuclear zeta rejected");
        eg.set_params(libaoint::GaussianCharges{{1.0, {{0, 0, 0}}, std::numeric_limits<double>::quiet_NaN()}});
        expect(throws<std::invalid_argument>([&] { (void)eg.compute(s, s); }),
               "NaN Gaussian nuclear zeta rejected");
        // +inf zeta equals point charge
        eg.set_params(libaoint::GaussianCharges{{3.0, {{0.2, 0.1, -0.3}}, std::numeric_limits<double>::infinity()}});
        const double v_inf = eg.compute(s, s)[0][0];
        eg.set_params(libaoint::Engine::point_charges_type{{3.0, {{0.2, 0.1, -0.3}}}});
        const double v_pt = eg.compute(s, s)[0][0];
        expect(std::abs(v_inf - v_pt) < 1e-15, "+inf zeta reduces to point charge");
    }

    std::printf("Gaussian nuclear: d0=%.2e d1=%.2e d2=%.2e atten=%.2e opVop_fd=%.2e\n",
                max_equiv_d0, max_equiv_d1, max_equiv_d2, max_atten_conv, max_opvop_gfd);
    expect(max_equiv_d0 < 1e-13 && max_equiv_d1 < 1e-12 && max_equiv_d2 < 1e-12 &&
               max_atten_conv < 1e-12 && max_opvop_gfd < 1e-6,
           "per-atom Gaussian nuclear charges d0/d1/d2 + attenuation + opVop");
}

// ---------------------------------------------------------------------------
// 3. GridPotentialEngine (int1e_grids equivalent)
// ---------------------------------------------------------------------------
void test_grid_potential()
{
    std::mt19937 rng(3003);
    std::uniform_real_distribution<double> ucoord(-3.0, 3.0);

    // 135 grid points: crosses two 64-grid chunks + 3-lane SIMD tail!
    const std::size_t ngrids = 135;
    std::vector<std::array<double, 3>> grids(ngrids);
    for (auto& g : grids) g = {ucoord(rng), ucoord(rng), ucoord(rng)};

    double max_vs_nuc[3] = {0.0, 0.0, 0.0};
    double max_rsh = 0.0, max_fd1 = 0.0, max_fd2 = 0.0;

    // Test up to l=6 (d0), l=5 (d1), l=4 (d2)
    const std::vector<std::tuple<int, bool, int, bool, int>> cases = {
        {0, false, 0, false, 2},
        {1, false, 2, true,  2},
        {3, true,  2, false, 2},
        {4, true,  4, true,  2},
        {5, true,  3, true,  1},
        {6, true,  2, true,  0},
    };

    for (const auto& [la, pa, lb, pb, dmax] : cases) {
        const auto sa = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, la, pa, 3));
        const auto sb = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, lb, pb, 2));
        const std::size_t block = sa.size() * sb.size();

        for (int d = 0; d <= dmax; ++d) {
            libaoint::GridPotentialEngine ge(std::max(la, lb), d);
            ge.prescale_by(0.75);
            const auto& gbuf = ge.compute(sa, sb, grids);
            const std::size_t nsets = ge.nderiv_sets();
            expect(gbuf.size() == nsets * ngrids * block, "grid potential buffer size");

            // Check selected grid points (start, chunk boundary 63/64, tail 133/134)
            // against single-charge nuclear with q = -1.0
            libaoint::Engine ne(libaoint::Operator::nuclear, 3, std::max(la, lb), d);
            ne.prescale_by(0.75);
            for (const std::size_t g : std::vector<std::size_t>{0, 1, 3, 63, 64, 127, 134}) {
                ne.set_params(libaoint::Engine::point_charges_type{{-1.0, grids[g]}});
                const auto rn = libaoint_test::copy_sets(ne.compute(sa, sb), block);
                expect(rn.size() == nsets, "grid deriv set count matches single-charge nuclear");
                for (std::size_t s = 0; s < nsets; ++s) {
                    for (std::size_t k = 0; k < block; ++k) {
                        const double vg = gbuf[(s * ngrids + g) * block + k];
                        const double vn = rn[s][k];
                        const double sc = std::max(1.0, std::abs(vn));
                        max_vs_nuc[d] = std::max(max_vs_nuc[d], std::abs(vg - vn) / sc);
                    }
                }
            }
        }
    }

    // Attenuated grid potentials: erf, erfc, erfx (d0 & d1)
    {
        const auto sa = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true, 3));
        const auto sb = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 3, true, 2));
        const std::size_t block = sa.size() * sb.size();
        const std::vector<std::array<double, 3>> sub(grids.begin(), grids.begin() + 7);
        const double omega = 0.45;

        for (int d = 0; d <= 1; ++d) {
            libaoint::GridPotentialEngine g_c(3, d), g_erf(3, d), g_erfc(3, d), g_erfx(3, d);
            g_erf.set_erf(omega);
            g_erfc.set_erfc(omega);
            g_erfx.set_erfx(omega, 0.3, 0.8);
            const auto& vc = g_c.compute(sa, sb, sub);
            const auto& ve = g_erf.compute(sa, sb, sub);
            const auto& vs = g_erfc.compute(sa, sb, sub);
            const auto& vx = g_erfx.compute(sa, sb, sub);

            for (std::size_t i = 0; i < vc.size(); ++i) {
                const double sc = std::max(1.0, std::abs(vc[i]));
                max_rsh = std::max(max_rsh, std::abs((ve[i] + vs[i]) - vc[i]) / sc);
                max_rsh = std::max(max_rsh, std::abs((0.3 * ve[i] + 0.8 * vs[i]) - vx[i]) / sc);
            }
            // Also compare erf/erfc against erf_nuclear / erfc_nuclear
            libaoint::Engine ne(libaoint::Operator::erfc_nuclear, 3, 3, d);
            ne.set_params(std::make_tuple(omega, libaoint::Engine::point_charges_type{{-1.0, sub[5]}}));
            const auto rn = libaoint_test::copy_sets(ne.compute(sa, sb), block);
            for (std::size_t s = 0; s < rn.size(); ++s) {
                for (std::size_t k = 0; k < block; ++k) {
                    const double vg = vs[(s * sub.size() + 5) * block + k];
                    const double sc = std::max(1.0, std::abs(rn[s][k]));
                    max_rsh = std::max(max_rsh, std::abs(vg - rn[s][k]) / sc);
                }
            }
        }
    }

    // Independent FD verification on grid point coordinate + shell coordinates (d1 and d2)
    {
        const auto sa = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, false, 2));
        const auto sb = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, true, 2));
        const std::size_t block = sa.size() * sb.size();
        const std::vector<std::array<double, 3>> sub(grids.begin(), grids.begin() + 5);
        const double h = 1e-4;

        libaoint::GridPotentialEngine g0(2, 0), g1(2, 1), g2(2, 2);
        g0.set_erfc(0.5); g1.set_erfc(0.5); g2.set_erfc(0.5);
        const auto r1 = g1.compute(sa, sb, sub);
        const auto r2 = g2.compute(sa, sb, sub);

        for (std::size_t P = 0; P < 9; ++P) {
            auto eval0 = [&](double delta) {
                libaoint::Shell a_u = sa, b_u = sb;
                auto pts = sub;
                if (P < 3) a_u = shifted_shell(sa, static_cast<int>(P), delta);
                else if (P < 6) b_u = shifted_shell(sb, static_cast<int>(P - 3), delta);
                else pts = shifted_points(sub, 2, static_cast<int>(P - 6), delta);
                return g0.compute(a_u, b_u, pts);
            };
            const auto fp1 = eval0(+h), fm1 = eval0(-h), fp2 = eval0(+2 * h), fm2 = eval0(-2 * h);
            for (std::size_t k = 0; k < block; ++k) {
                const double fd = (-fp2[2 * block + k] + 8.0 * fp1[2 * block + k] -
                                   8.0 * fm1[2 * block + k] + fm2[2 * block + k]) /
                                  (12.0 * h);
                const double an = r1[(P * sub.size() + 2) * block + k];
                max_fd1 = std::max(max_fd1, std::abs(an - fd) / std::max(1.0, std::abs(an)));
            }

            auto eval1 = [&](double delta) {
                libaoint::Shell a_u = sa, b_u = sb;
                auto pts = sub;
                if (P < 3) a_u = shifted_shell(sa, static_cast<int>(P), delta);
                else if (P < 6) b_u = shifted_shell(sb, static_cast<int>(P - 3), delta);
                else pts = shifted_points(sub, 2, static_cast<int>(P - 6), delta);
                return g1.compute(a_u, b_u, pts);
            };
            const auto gp1 = eval1(+h), gm1 = eval1(-h), gp2 = eval1(+2 * h), gm2 = eval1(-2 * h);
            for (std::size_t Q = 0; Q <= P; ++Q) {
                const std::size_t t = tri_idx(9, Q, P);
                for (std::size_t k = 0; k < block; ++k) {
                    const double fd = (-gp2[(Q * sub.size() + 2) * block + k] +
                                       8.0 * gp1[(Q * sub.size() + 2) * block + k] -
                                       8.0 * gm1[(Q * sub.size() + 2) * block + k] +
                                       gm2[(Q * sub.size() + 2) * block + k]) /
                                      (12.0 * h);
                    const double an = r2[(t * sub.size() + 2) * block + k];
                    max_fd2 = std::max(max_fd2, std::abs(an - fd) / std::max(1.0, std::abs(an)));
                }
            }
        }
    }

    // Edge cases
    {
        libaoint::GridPotentialEngine ge(2, 0);
        const auto s = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 1));
        const auto& empty = ge.compute(s, s, nullptr, 0);
        expect(empty.empty(), "GridPotentialEngine ngrids=0 returns empty");
        expect(throws<std::invalid_argument>([&] {
                   ge.compute(s, s, grids.data(), 1, nullptr);
               }) && throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::GridPotentialEngine x(7, 0);
               }),
               "GridPotentialEngine rejects null out and lmax overflow");
    }

    std::printf("GridPotential: vs_nuc(d0/d1/d2)=%.2e/%.2e/%.2e rsh=%.2e fd1=%.2e fd2=%.2e\n",
                max_vs_nuc[0], max_vs_nuc[1], max_vs_nuc[2], max_rsh, max_fd1, max_fd2);
    expect(max_vs_nuc[0] < 1e-13 && max_vs_nuc[1] < 1e-13 && max_vs_nuc[2] < 1e-12 &&
               max_rsh < 1e-13 && max_fd1 < 1e-8 && max_fd2 < 1e-7,
           "GridPotentialEngine d0/d1/d2 + attenuation + FD");
}

// ---------------------------------------------------------------------------
// 4. ThreeCenterOverlapEngine (int3c1e equivalent)
// ---------------------------------------------------------------------------
void test_overlap_3c()
{
    std::mt19937 rng(4004);
    double max_analytic = 0.0, max_perm = 0.0, max_fd1 = 0.0, max_fd2 = 0.0;
    double max_ti1 = 0.0, max_ti2 = 0.0;

    // Analytical (s s s) check
    {
        const double a = 0.8, b = 1.3, c = 2.1;
        const std::array<double, 3> A{0.1, -0.2, 0.3}, B{-0.4, 0.5, -0.1}, C{0.6, 0.2, -0.5};
        libaoint::Shell sa({a}, {{0, false, {1.0}}}, A, false);
        libaoint::Shell sb({b}, {{0, false, {1.0}}}, B, false);
        libaoint::Shell sc({c}, {{0, false, {1.0}}}, C, false);
        libaoint::ThreeCenterOverlapEngine eng(0, 0);
        const double val = eng.compute(sa, sb, sc)[0][0];

        auto d2 = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
            return (u[0] - v[0]) * (u[0] - v[0]) + (u[1] - v[1]) * (u[1] - v[1]) +
                   (u[2] - v[2]) * (u[2] - v[2]);
        };
        const double eta = a + b + c;
        constexpr double kPi = 3.141592653589793238462643383279502884;
        const double exact = std::pow(kPi / eta, 1.5) *
                             std::exp(-(a * b * d2(A, B) + a * c * d2(A, C) + b * c * d2(B, C)) / eta);
        max_analytic = std::abs(val - exact);

        // 2-center reduction: third s-shell with tiny exponent gamma = 1e-12, coeff = 1
        libaoint::Shell s_near_unit({1e-12}, {{0, false, {1.0}}}, {0, 0, 0}, false);
        const auto s1 = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true, 2));
        const auto s2 = libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 3, false, 2));
        libaoint::ThreeCenterOverlapEngine eng3(3, 0);
        libaoint::Engine eng2(libaoint::Operator::overlap, 2, 3, 0);
        const auto r3 = eng3.compute(s1, s2, s_near_unit)[0];
        const auto r2 = eng2.compute(s1, s2)[0];
        for (std::size_t k = 0; k < s1.size() * s2.size(); ++k) {
            max_analytic = std::max(max_analytic, std::abs(r3[k] - r2[k]));
        }
    }

    // Permutational symmetry, FD, and TI across combinations covering Z=0, Z=1, Z=2
    const std::vector<std::tuple<int, bool, int, bool, int, bool, int>> cases = {
        {0, false, 0, false, 0, false, 2},
        {3, true,  1, false, 2, true,  2},  // Z = 0
        {1, false, 3, true,  2, false, 2},  // Z = 1
        {2, true,  1, true,  4, true,  2},  // Z = 2
        {5, true,  2, true,  3, true,  2},  // max l=5 for d2
        {6, true,  2, true,  1, false, 1},  // max l=6 for d1
        {7, true,  2, true,  1, false, 0},  // max l=7 for d0
    };

    const double h = 1e-4;
    for (const auto& [la, pa, lb, pb, lc, pc, dmax] : cases) {
        const auto sa = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, la, pa, 2));
        const auto sb = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, lb, pb, 2));
        const auto sc = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, lc, pc, 2));
        const std::size_t na = sa.size(), nb = sb.size(), nc = sc.size();
        const std::size_t block = na * nb * nc;
        const int ml = std::max({la, lb, lc});

        libaoint::ThreeCenterOverlapEngine e0(ml, 0);
        e0.prescale_by(1.25);
        const auto r0 = libaoint_test::copy_sets(e0.compute(sa, sb, sc), block);
        const auto r0_bac = libaoint_test::copy_sets(e0.compute(sb, sa, sc), block);
        const auto r0_cba = libaoint_test::copy_sets(e0.compute(sc, sb, sa), block);
        for (std::size_t i = 0; i < na; ++i)
        for (std::size_t j = 0; j < nb; ++j)
        for (std::size_t k = 0; k < nc; ++k) {
            const double v = r0[0][(i * nb + j) * nc + k];
            const double v1 = r0_bac[0][(j * na + i) * nc + k];
            const double v2 = r0_cba[0][(k * nb + j) * na + i];
            const double scale = std::max(1.0, std::abs(v));
            max_perm = std::max(max_perm, std::abs(v - v1) / scale);
            max_perm = std::max(max_perm, std::abs(v - v2) / scale);
        }

        if (dmax >= 1) {
            libaoint::ThreeCenterOverlapEngine e1(ml, 1);
            e1.prescale_by(1.25);
            const auto r1 = libaoint_test::copy_sets(e1.compute(sa, sb, sc), block);
            expect(r1.size() == 9, "3c1e d1 returns 9 shell sets");

            for (std::size_t P = 0; P < 9; ++P) {
                auto eval0 = [&](double delta) {
                    libaoint::Shell au = sa, bu = sb, cu = sc;
                    if (P < 3) au = shifted_shell(sa, static_cast<int>(P), delta);
                    else if (P < 6) bu = shifted_shell(sb, static_cast<int>(P - 3), delta);
                    else cu = shifted_shell(sc, static_cast<int>(P - 6), delta);
                    return libaoint_test::copy_sets(e0.compute(au, bu, cu), block)[0];
                };
                const auto fp1 = eval0(+h), fm1 = eval0(-h), fp2 = eval0(+2 * h), fm2 = eval0(-2 * h);
                for (std::size_t u = 0; u < block; ++u) {
                    const double fd = (-fp2[u] + 8.0 * fp1[u] - 8.0 * fm1[u] + fm2[u]) / (12.0 * h);
                    const double an = r1[P][u];
                    max_fd1 = std::max(max_fd1, std::abs(an - fd) / std::max(1.0, std::abs(an)));
                }
            }
            for (std::size_t ax = 0; ax < 3; ++ax) {
                for (std::size_t u = 0; u < block; ++u) {
                    const double s = r1[ax][u] + r1[3 + ax][u] + r1[6 + ax][u];
                    const double scale = std::max({1.0, std::abs(r1[ax][u]), std::abs(r1[3 + ax][u]),
                                                   std::abs(r1[6 + ax][u])});
                    max_ti1 = std::max(max_ti1, std::abs(s) / scale);
                }
            }

            if (dmax >= 2) {
                libaoint::ThreeCenterOverlapEngine e2(ml, 2);
                e2.prescale_by(1.25);
                const auto r2 = libaoint_test::copy_sets(e2.compute(sa, sb, sc), block);
                expect(r2.size() == 45, "3c1e d2 returns 45 shell sets");

                // Skip FD on very large l=5 block to keep test fast; still check TI on all cases
                if (ml <= 4) {
                    for (std::size_t Q = 0; Q < 9; ++Q) {
                        auto eval1 = [&](double delta) {
                            libaoint::Shell au = sa, bu = sb, cu = sc;
                            if (Q < 3) au = shifted_shell(sa, static_cast<int>(Q), delta);
                            else if (Q < 6) bu = shifted_shell(sb, static_cast<int>(Q - 3), delta);
                            else cu = shifted_shell(sc, static_cast<int>(Q - 6), delta);
                            return libaoint_test::copy_sets(e1.compute(au, bu, cu), block);
                        };
                        const auto fp1 = eval1(+h), fm1 = eval1(-h);
                        const auto fp2 = eval1(+2 * h), fm2 = eval1(-2 * h);
                        for (std::size_t P = 0; P <= Q; ++P) {
                            const std::size_t t = tri_idx(9, P, Q);
                            for (std::size_t u = 0; u < block; ++u) {
                                const double fd =
                                    (-fp2[P][u] + 8.0 * fp1[P][u] - 8.0 * fm1[P][u] + fm2[P][u]) /
                                    (12.0 * h);
                                const double an = r2[t][u];
                                max_fd2 = std::max(max_fd2,
                                                   std::abs(an - fd) / std::max(1.0, std::abs(an)));
                            }
                        }
                    }
                }
                for (std::size_t P = 0; P < 9; ++P) {
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        for (std::size_t u = 0; u < block; ++u) {
                            const double v0 = r2[tri_idx(9, P, ax)][u];
                            const double v1 = r2[tri_idx(9, P, 3 + ax)][u];
                            const double v2 = r2[tri_idx(9, P, 6 + ax)][u];
                            const double scale = std::max({1.0, std::abs(v0), std::abs(v1), std::abs(v2)});
                            max_ti2 = std::max(max_ti2, std::abs(v0 + v1 + v2) / scale);
                        }
                    }
                }
            }
        }
    }

    // Error handling
    {
        expect(throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::ThreeCenterOverlapEngine x(8, 0);
               }) && throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::ThreeCenterOverlapEngine x(7, 1);
               }) && throws<libaoint::Engine::lmax_exceeded>([] {
                   libaoint::ThreeCenterOverlapEngine x(6, 2);
               }),
               "ThreeCenterOverlapEngine enforces lmax 7/6/5");
    }

    std::printf("3c1e overlap: analytic=%.2e perm=%.2e fd1=%.2e ti1=%.2e fd2=%.2e ti2=%.2e\n",
                max_analytic, max_perm, max_fd1, max_ti1, max_fd2, max_ti2);
    expect(max_analytic < 1e-10 && max_perm < 1e-13 && max_fd1 < 1e-8 && max_ti1 < 1e-12 &&
               max_fd2 < 1e-7 && max_ti2 < 1e-12,
           "ThreeCenterOverlapEngine d0/d1/d2 accuracy/symmetry/FD/TI");
}

#ifdef LIBAOINT_TEST_HAVE_QUADMATH
// ---------------------------------------------------------------------------
// 5. Independent __float128 reference checks for the new engines
// ---------------------------------------------------------------------------
ref::real quad_overlap_3c_prim(
    const std::array<int, 3>& a, const std::array<int, 3>& b, const std::array<int, 3>& c,
    ref::real alpha, ref::real beta, ref::real gamma,
    const std::array<ref::real, 3>& A, const std::array<ref::real, 3>& B,
    const std::array<ref::real, 3>& C)
{
    const ref::real eta = alpha + beta + gamma;
    const ref::real pi = acosq(ref::real(-1));
    ref::real prod = powq(pi / eta, ref::real(1.5));
    for (int ax = 0; ax < 3; ++ax) {
        const auto x = static_cast<std::size_t>(ax);
        const ref::real G = (alpha * A[x] + beta * B[x] + gamma * C[x]) / eta;
        const ref::real ab = A[x] - B[x], ac = A[x] - C[x], bc = B[x] - C[x];
        prod *= expq(-(alpha * beta * ab * ab + alpha * gamma * ac * ac + beta * gamma * bc * bc) / eta);
        // Direct binomial expansion of (u + G - A)^ia (u + G - B)^ib (u + G - C)^ic integrated over u
        const int ia = a[x], ib = b[x], ic = c[x];
        const ref::real ga = G - A[x], gb = G - B[x], gc = G - C[x];
        auto binom = [](int n, int k) -> ref::real {
            ref::real r = 1;
            for (int j = 1; j <= k; ++j) r = r * (n - k + j) / j;
            return r;
        };
        std::vector<ref::real> poly(static_cast<std::size_t>(ia + ib + ic + 1), 0);
        for (int p = 0; p <= ia; ++p)
        for (int q = 0; q <= ib; ++q)
        for (int r = 0; r <= ic; ++r) {
            poly[static_cast<std::size_t>(p + q + r)] +=
                binom(ia, p) * powq(ga, ia - p) *
                binom(ib, q) * powq(gb, ib - q) *
                binom(ic, r) * powq(gc, ic - r);
        }
        ref::real s1d = 0;
        ref::real mom = 1;  // (2m-1)!! / (2 eta)^m
        for (std::size_t m = 0; 2 * m < poly.size(); ++m) {
            if (m > 0) mom *= ref::real(2 * m - 1) / (2 * eta);
            s1d += poly[2 * m] * mom;
        }
        prod *= s1d;
    }
    return prod;
}

void test_quad_reference()
{
    std::mt19937 rng(5005);
    double max_3c_q128 = 0.0, max_grid_q128 = 0.0;

    // 3c1e d0 (l=5,6,7) and d1/d2 against independent binomial-expansion __float128 reference
    for (const auto& [la, lb, lc, d] : std::vector<std::tuple<int, int, int, int>>{
             {2, 3, 1, 0}, {5, 2, 1, 0}, {7, 1, 0, 0}, {2, 1, 2, 1}, {2, 1, 1, 2}}) {
        const auto qa = libaoint_test::random_shell(rng, la, false, 2);
        const auto qb = libaoint_test::random_shell(rng, lb, false, 2);
        const auto qc = libaoint_test::random_shell(rng, lc, false, 2);
        const auto sa = libaoint_test::make_libaoint_shell(qa);
        const auto sb = libaoint_test::make_libaoint_shell(qb);
        const auto sc = libaoint_test::make_libaoint_shell(qc);
        const auto ra = ref::from_libaoint(sa);
        const auto rb = ref::from_libaoint(sb);
        const auto rc = ref::from_libaoint(sc);

        libaoint::ThreeCenterOverlapEngine eng(std::max({la, lb, lc}), d);
        const std::size_t block = sa.size() * sb.size() * sc.size();
        const auto res = libaoint_test::copy_sets(eng.compute(sa, sb, sc), block);

        const auto ca = ref::cart_components(la);
        const auto cb = ref::cart_components(lb);
        const auto cc = ref::cart_components(lc);

        // Check representative components across all derivative sets
        for (unsigned set_idx = 0; set_idx < res.size(); ++set_idx) {
            const auto derivs = ref::deriv_coords(d, set_idx, {0, 1, 2});
            const std::size_t ia = set_idx % sa.size();
            const std::size_t ib = (set_idx * 3) % sb.size();
            const std::size_t ic = (set_idx * 5) % sc.size();

            std::vector<ref::Term> ta{ref::Term{ca[ia], 1, 0}};
            std::vector<ref::Term> tb{ref::Term{cb[ib], 1, 0}};
            std::vector<ref::Term> tc{ref::Term{cc[ic], 1, 0}};
            for (const auto& [ctr, ax] : derivs) {
                if (ctr == 0) ta = ref::differentiate(ta, ax);
                else if (ctr == 1) tb = ref::differentiate(tb, ax);
                else tc = ref::differentiate(tc, ax);
            }
            ref::real sum = 0;
            for (std::size_t pa = 0; pa < ra.alpha.size(); ++pa)
            for (std::size_t pb = 0; pb < rb.alpha.size(); ++pb)
            for (std::size_t pc = 0; pc < rc.alpha.size(); ++pc) {
                const ref::real cprod = ra.coeff[pa] * rb.coeff[pb] * rc.coeff[pc];
                for (const auto& xa : ta)
                for (const auto& xb : tb)
                for (const auto& xc : tc) {
                    const ref::real f = xa.factor * xb.factor * xc.factor *
                                        powq(2 * ra.alpha[pa], xa.alpha_pow) *
                                        powq(2 * rb.alpha[pb], xb.alpha_pow) *
                                        powq(2 * rc.alpha[pc], xc.alpha_pow);
                    sum += cprod * f *
                           quad_overlap_3c_prim(xa.pw, xb.pw, xc.pw,
                                                ra.alpha[pa], rb.alpha[pb], rc.alpha[pc],
                                                ra.O, rb.O, rc.O);
                }
            }
            const double exact = static_cast<double>(sum);
            const double got = res[set_idx][(ia * sb.size() + ib) * sc.size() + ic];
            max_3c_q128 = std::max(max_3c_q128, std::abs(got - exact) / std::max(1.0, std::abs(exact)));
        }
    }

    // GridPotentialEngine d0/d1/d2 against __float128 ref::OneBodyEngine
    {
        const auto qa = libaoint_test::random_shell(rng, 2, false, 2);
        const auto qb = libaoint_test::random_shell(rng, 3, false, 2);
        const auto sa = libaoint_test::make_libaoint_shell(qa);
        const auto sb = libaoint_test::make_libaoint_shell(qb);
        const std::vector<std::array<double, 3>> pts = {
            {0.4, -0.7, 0.2}, {-1.2, 0.3, 0.9}, {0.0, 0.0, 0.0}
        };
        const std::size_t block = sa.size() * sb.size();

        for (int d = 0; d <= 2; ++d) {
            libaoint::GridPotentialEngine ge(3, d);
            const auto& buf = ge.compute(sa, sb, pts);
            for (std::size_t g = 0; g < pts.size(); ++g) {
                ref::OneBodyEngine re(
                    ref::OneBody::nuclear, ref::from_libaoint(sa), ref::from_libaoint(sb),
                    std::vector<ref::Charge>{{-1, {pts[g][0], pts[g][1], pts[g][2]}}}, d);
                for (unsigned s = 0; s < ge.nderiv_sets(); ++s) {
                    const auto derivs = ref::deriv_coords(d, s, {0, 1, 2});
                    const int ia = static_cast<int>((s + g) % sa.size());
                    const int ib = static_cast<int>((2 * s + g) % sb.size());
                    const double exact = static_cast<double>(re.cart(ia, ib, derivs));
                    const double got = buf[(s * pts.size() + g) * block +
                                           static_cast<std::size_t>(ia) * sb.size() +
                                           static_cast<std::size_t>(ib)];
                    max_grid_q128 = std::max(
                        max_grid_q128, std::abs(got - exact) / std::max(1.0, std::abs(exact)));
                }
            }
        }
    }

    std::printf("Quad (__float128) ref: 3c1e=%.2e grid=%.2e\n", max_3c_q128, max_grid_q128);
    expect(max_3c_q128 < 1e-13 && max_grid_q128 < 1e-12, "independent __float128 verification");
}
#endif

}  // namespace

int main()
{
    libaoint::initialize();
    test_opvop_derivatives();
    test_gaussian_nuclear();
    test_grid_potential();
    test_overlap_3c();
#ifdef LIBAOINT_TEST_HAVE_QUADMATH
    test_quad_reference();
#endif
    libaoint::finalize();

    if (g_failed == 0) {
        std::printf("test_extensions: ALL PASSED\n");
        return 0;
    }
    std::printf("test_extensions: %d FAILED\n", g_failed);
    return 1;
}
