// SPDX-License-Identifier: Apache-2.0
//
// libint2 API conformance tests: Engine interface, integral values,
// operator parameters, multipoles/opVop/attenuated operators, shell
// conventions, general two-body kernels, screening, and fitting shells.

#include "test_libint2_api_common.hpp"

namespace libint2_api_test {

// ---------------------------------------------------------------------------
void check_engine_interface()
{
    section("Engine: construction, accessors, setters");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    using libint2::operator_traits;
    using libint2::ScreeningMethod;

    {
        const Engine def;
        expect(def.oper() == Operator::invalid && def.braket() == BraKet::invalid &&
                   def.nshellsets() == 0 && def.deriv_order() == 0,
               "default-constructed Engine");
        const auto s = s_shell(1.0, {{0, 0, 0}});
        expect(throws<std::logic_error>([&] {
                   Engine e;
                   (void)e.compute(s, s, s, s);
               }),
               "computing with a default-constructed Engine throws std::logic_error");
        static_assert(std::is_base_of<std::logic_error, Engine::using_default_initialized>::value &&
                          std::is_base_of<std::logic_error, Engine::lmax_exceeded>::value,
                      "Engine exception types");
    }
    {
        Engine e(Operator::coulomb, 3, 2);
        static_assert(std::is_same<decltype(e.deriv_order()), int>::value &&
                          std::is_same<decltype(e.max_l()), std::size_t>::value &&
                          std::is_same<decltype(e.max_nprim()), std::size_t>::value &&
                          std::is_same<decltype(e.nshellsets()), unsigned int>::value &&
                          std::is_same<decltype(e.operator_rank()), int>::value &&
                          std::is_same<decltype(e.braket_rank()), int>::value &&
                          std::is_same<decltype(e.precision()), double>::value &&
                          std::is_same<decltype(e.prescaled_by()), double>::value,
                      "Engine accessor return types");
        expect(e.oper() == Operator::coulomb && e.braket() == BraKet::xx_xx && e.deriv_order() == 0 &&
                   e.max_l() == 2 && e.operator_rank() == 2 && e.braket_rank() == 4 &&
                   e.nshellsets() == 1 && e.precision() == kEps && e.prescaled_by() == 1.0 &&
                   e.screening_method() == ScreeningMethod::Original &&
                   e.cartesian_shell_normalization() == libint2::CartesianShellNormalization::standard &&
                   e.results().size() == 1,
               "Engine(oper, max_nprim, max_l): defaults");
        // limits only grow
        e.set_max_l(1).set_max_nprim(2);
        const bool kept = e.max_l() == 2;
        e.set_max_l(3).set_max_nprim(5);
        expect(kept && e.max_l() == 3 && e.max_nprim() == 5, "set_max_l / set_max_nprim only grow");
        expect(throws<Engine::lmax_exceeded>([&] { e.set_max_l(LIBINT2_MAX_AM_eri + 1); }),
               "set_max_l beyond the library limit throws lmax_exceeded");
        e.set_precision(1e-10);
        const bool prec = e.precision() == 1e-10;
        e.set_precision(-1.0);
        const bool negative = e.precision() == 0.0;
        e.set_precision(0.0);
        expect(prec && negative && e.precision() == 0.0, "set_precision; values <= 0 mean 0");
        e.prescale_by(2.5).set(ScreeningMethod::Conservative);
        expect(e.prescaled_by() == 2.5 && e.screening_method() == ScreeningMethod::Conservative,
               "prescale_by / prescaled_by, set(ScreeningMethod)");
        e.set(libint2::CartesianShellNormalization::standard);
        expect(e.cartesian_shell_normalization() == libint2::CartesianShellNormalization::standard,
               "set(CartesianShellNormalization::standard)");
        std::ostringstream os;
        e.print_timers(os);
        expect(os.str().empty(), "print_timers(os) prints nothing unless profiling is on");
        expect(Engine::max_ntargets >= 1, "Engine::max_ntargets");
    }
    {
        // every constructor argument
        const Engine e(Operator::coulomb, 2, 1, 1, 1e-11, operator_traits<Operator::coulomb>::default_params(),
                       BraKet::xs_xx, ScreeningMethod::Conservative);
        expect(e.braket() == BraKet::xs_xx && e.braket_rank() == 3 && e.deriv_order() == 1 &&
                   e.nshellsets() == 9 && e.precision() == 1e-11 &&
                   e.screening_method() == ScreeningMethod::Conservative,
               "Engine(oper, max_nprim, max_l, deriv, precision, params, braket, screening)");
        const Engine a(Operator::erf_coulomb, 2, 1, 0, 1e-11, libint2::default_params(Operator::erf_coulomb));
        const Engine b(Operator::erf_coulomb, 2, 1, 0, 1e-11, libint2::any(0.4), BraKet::xs_xs);
        expect(a.braket() == BraKet::xx_xx && b.braket() == BraKet::xs_xs && b.nshellsets() == 1,
               "params given as libint2::any");
    }
    {
        // nshellsets for every braket and derivative order
        bool ok = true;
        const std::pair<BraKet, int> brakets[] = {
            {BraKet::xx_xx, 4}, {BraKet::xs_xx, 3}, {BraKet::xx_xs, 3}, {BraKet::xs_xs, 2}};
        for (const auto& bk : brakets) {
            for (int deriv = 0; deriv <= LIBINT2_MAX_DERIV_ORDER; ++deriv) {
#if API_2_14
                // 2.14 refuses geometric derivatives with xx_xs (use xs_xx)
                if (bk.first == BraKet::xx_xs && deriv > 0) {
                    ok = ok && throws<std::invalid_argument>([&] {
                             Engine e(Operator::coulomb, 1, 1, deriv, kEps,
                                      libint2::default_params(Operator::coulomb), bk.first);
                         });
                    continue;
                }
#endif
                const Engine e(Operator::coulomb, 1, 1, deriv, kEps,
                               libint2::default_params(Operator::coulomb), bk.first);
                ok = ok && e.nshellsets() ==
                               libint2::num_geometrical_derivatives(static_cast<std::size_t>(bk.second),
                                                                    static_cast<std::size_t>(deriv)) &&
                     e.results().size() == e.nshellsets();
            }
        }
        expect(ok, "nshellsets() for xx_xx, xs_xx, xx_xs, xs_xs at every derivative order");
    }
    {
        // set(Operator) takes the default braket of the new operator; set(BraKet)
        Engine e(Operator::coulomb, 2, 1, 0, kEps, libint2::default_params(Operator::coulomb),
                 BraKet::xs_xx);
        e.set(Operator::coulomb);
        const bool same_kept = e.braket() == BraKet::xs_xx;
        e.set(Operator::erf_coulomb);
        const bool reset = e.braket() == BraKet::xx_xx;
        e.set(BraKet::xs_xs);
        const bool two = e.braket() == BraKet::xs_xs && e.braket_rank() == 2;
        e.set(Operator::overlap);
        const bool one = e.braket() == BraKet::x_x && e.operator_rank() == 1 && e.nshellsets() == 1;
        e.set(Operator::coulomb);
        expect(same_kept && reset && two && one && e.braket() == BraKet::xx_xx,
               "set(Operator) resets the braket to the operator's default; set(BraKet)");
    }
    {
        // copies and moves are independent engines
        Engine a(Operator::coulomb, 2, 1);
        Engine b = a;
        Engine c;
        c = a;
        Engine d = std::move(b);
        const auto s = s_shell(1.3, {{0, 0, 0}});
        const double ref = 2.0 * std::sqrt(1.3 / kPi);
        expect(close(a.compute(s, s, s, s)[0][0], ref) && close(c.compute(s, s, s, s)[0][0], ref) &&
                   close(d.compute(s, s, s, s)[0][0], ref),
               "copy / move construction and assignment");
    }
}

// ---------------------------------------------------------------------------
void check_engine_values()
{
    section("Engine: integrals");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    using libint2::Shell;
    using libint2::ShellPair;

    const double a = 1.3;
    const std::array<double, 3> A{{0.0, 0.0, 0.0}};
    const std::array<double, 3> B{{0.3, -0.4, 1.2}};
    const double R2 = 0.09 + 0.16 + 1.44;
    const Shell sA = s_shell(a, A);
    const Shell sB = s_shell(a, B);
    const double N = s_norm(a);

    // --- two-body, all brakets ------------------------------------------------
    {
        Engine e(Operator::coulomb, 1, 0);
        const auto& buf = e.compute(sA, sA, sA, sA);
        expect(&buf == &e.results() && close(buf[0][0], 2.0 * std::sqrt(a / kPi)),
               "(ss|ss) on one centre = 2 sqrt(a/pi); compute() returns results()");
        // bra on A, ket on B: p = q = 2a, rho = a, T = rho |AB|^2
        const double ref = ssss_same_centre(2 * a, 2 * a) * N * N * N * N * boys0(a * R2);
        expect(close(e.compute(sA, sA, sB, sB)[0][0], ref), "(s_A s_A|s_B s_B) = (ss|ss) F0(rho R^2)");
        expect(close(e.compute2<Operator::coulomb, BraKet::xx_xx, 0>(sA, sA, sB, sB)[0][0], ref),
               "compute2<coulomb, xx_xx, 0>()");
        const ShellPair bra(sA, sA, std::log(e.precision()));
        const ShellPair ket(sB, sB, std::log(e.precision()));
        expect(close(e.compute2<Operator::coulomb, BraKet::xx_xx, 0>(sA, sA, sB, sB, &bra, &ket)[0][0], ref),
               "compute2() with precomputed ShellPairs");
        // dispatch through the table of member-function pointers
        const auto index = [](Operator oper, BraKet braket, int deriv) {
            return ((static_cast<int>(oper) - static_cast<int>(Operator::first_2body_oper)) *
                        static_cast<int>(libint2::nbrakets_2body) +
                    (static_cast<int>(braket) - static_cast<int>(BraKet::first_2body_braket))) *
                       static_cast<int>(libint2::nderivorders_2body) +
                   deriv;
        };
        const std::vector<Engine::compute2_ptr_type>& ptrs = e.compute2_ptrs();
        const Engine::compute2_ptr_type ptr =
            ptrs[static_cast<std::size_t>(index(Operator::coulomb, BraKet::xx_xx, 0))];
        expect(ptrs.size() == libint2::nopers_2body * libint2::nbrakets_2body *
                                  libint2::nderivorders_2body &&
                   ptr != nullptr && close((e.*ptr)(sA, sA, sB, sB, nullptr, nullptr)[0][0], ref),
               "compute2_ptrs(): table indexed by (operator, braket, derivative order)");
        e.prescale_by(-3.0);
        const bool scaled = close(e.compute(sA, sA, sB, sB)[0][0], -3.0 * ref);
        e.prescale_by(1.0);
        expect(scaled, "prescale_by scales the integrals");
    }
    {
        // 3-centre (s|ss) and 2-centre (s|s) with the unit shell
        Engine e3(Operator::coulomb, 1, 0, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xx);
        const double ref3 = ssss_same_centre(a, 2 * a) * N * N * N;
        expect(close(e3.compute(sA, sA, sA)[0][0], ref3) &&
                   close(e3.compute2<Operator::coulomb, BraKet::xs_xx, 0>(sA, Shell::unit(), sA, sA)[0][0],
                         ref3),
               "xs_xx: (s|ss), with 3 shells and with Shell::unit()");
        Engine e2(Operator::coulomb, 1, 0, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xs);
        const double ref2 = ssss_same_centre(a, a) * N * N;
        expect(close(e2.compute(sA, sA)[0][0], ref2) &&
                   close(e2.compute(sA, sB)[0][0], ref2 * boys0(0.5 * a * R2)),
               "xs_xs: (s|s)");
#if SHIM
        // libint2 2.13.1 aborts in compute() for xx_xs
        Engine e3b(Operator::coulomb, 1, 0, 0, kEps, libint2::default_params(Operator::coulomb),
                   BraKet::xx_xs);
        expect(close(e3b.compute(sA, sA, sA)[0][0], ref3), "xx_xs: (ss|s) [not checked with libint2]");
#endif
    }
    {
        // attenuated operators: F0 -> theta F0(theta^2 T), theta^2 = w^2 / (w^2 + rho)
        const double w = 0.5;
        const double theta = std::sqrt(w * w / (w * w + a));
        const double full = 2.0 * std::sqrt(a / kPi);
        Engine erf(Operator::erf_coulomb, 1, 0, 0, kEps, w);
        Engine erfc(Operator::erfc_coulomb, 1, 0, 0, kEps, w);
        expect(close(erf.compute(sA, sA, sA, sA)[0][0], theta * full) &&
                   close(erfc.compute(sA, sA, sA, sA)[0][0], (1.0 - theta) * full),
               "erf_coulomb / erfc_coulomb with omega = 0.5");
        const double full_AB = ssss_same_centre(2 * a, 2 * a) * N * N * N * N;
        expect(close(erf.compute(sA, sA, sB, sB)[0][0], full_AB * theta * boys0(theta * theta * a * R2)),
               "erf_coulomb between two centres");
        // default parameters: omega = 0
        Engine erf0(Operator::erf_coulomb, 1, 0);
        Engine erfc0(Operator::erfc_coulomb, 1, 0);
        const auto& z = erf0.compute(sA, sA, sA, sA);
        expect(z[0] != nullptr && z[0][0] == 0.0 && close(erfc0.compute(sA, sA, sA, sA)[0][0], full),
               "default omega = 0: erf_coulomb vanishes, erfc_coulomb is coulomb");
        erf0.set_params(w);
        expect(close(erf0.compute(sA, sA, sA, sA)[0][0], theta * full), "set_params(omega)");
    }

    // --- one-body ---------------------------------------------------------------
    {
        Engine S(Operator::overlap, 1, 0);
        Engine T(Operator::kinetic, 1, 0);
        expect(S.braket() == BraKet::x_x && close(S.compute(sA, sA)[0][0], 1.0) &&
                   close(S.compute1(sA, sB)[0][0], std::exp(-0.5 * a * R2)) &&
                   close(T.compute(sA, sA)[0][0], 1.5 * a),
               "overlap and kinetic energy of s functions; compute1()");
        const std::vector<std::pair<double, std::array<double, 3>>> q{{8.0, A}, {1.0, B}};
        Engine V(Operator::nuclear, 1, 0, 0, kEps, q);
        const double R = std::sqrt(R2);
        const double ref = -8.0 * 2.0 * std::sqrt(2 * a / kPi) - std::erf(std::sqrt(2 * a) * R) / R;
        expect(close(V.compute(sA, sA)[0][0], ref), "nuclear attraction of two point charges");
        V.set_params(std::vector<std::pair<double, std::array<double, 3>>>{q[1]});
        expect(close(V.compute(sA, sA)[0][0], -std::erf(std::sqrt(2 * a) * R) / R),
               "set_params(point charges) replaces the charges");
        const std::vector<libint2::Atom> atoms{{8, A[0], A[1], A[2]}, {1, B[0], B[1], B[2]}};
        V.set_params(libint2::make_point_charges(atoms));
        expect(close(V.compute(sA, sA)[0][0], ref), "set_params(make_point_charges(atoms))");
    }

    // --- conventions of shells with l > 0 -------------------------------------------
    {
        const Shell p_cart{{0.9}, {{1, false, {1.0}}}, A};
        const Shell p_pure{{0.9}, {{1, true, {1.0}}}, A};
        const Shell d_cart{{0.7, 0.2}, {{2, false, {0.4, 0.8}}}, A};
        const Shell d_pure{{0.7, 0.2}, {{2, true, {0.4, 0.8}}}, A};
        Engine S(Operator::overlap, 2, 2);
        {
            // pure p functions are ordered m = -1, 0, 1, i.e. y, z, x
            const auto& buf = S.compute(p_cart, p_pure);
            const double expected[9] = {0, 0, 1, 1, 0, 0, 0, 1, 0};
            bool ok = true;
            for (int i = 0; i < 9; ++i) ok = ok && close(buf[0][i], expected[i], 1e-14);
            expect(ok, "pure p shell: functions ordered y, z, x");
        }
        {
            // Cartesian d: xx, xy, xz, yy, yz, zz, all with the norm factor of xx
            const auto& buf = S.compute(d_cart, d_cart);
            const double third = 1.0 / 3.0;
            const double expected[36] = {1, 0, 0, third, 0, third, 0, third, 0, 0, 0, 0,
                                         0, 0, third, 0, 0, 0, third, 0, 0, 1, 0, third,
                                         0, 0, 0, 0, third, 0, third, 0, 0, third, 0, 1};
            bool ok = true;
            for (int i = 0; i < 36; ++i) ok = ok && close(buf[0][i], expected[i], 1e-14);
            expect(ok, "Cartesian d shell: CCA order, common normalization (<xy|xy> = 1/3)");
        }
        {
            const auto& buf = S.compute(d_pure, d_pure);
            bool ok = true;
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j) ok = ok && close(buf[0][i * 5 + j], i == j ? 1.0 : 0.0, 1e-14);
            expect(ok, "pure d shell: orthonormal functions");
        }
        {
            // row-major layout over (bra1, bra2, ket1, ket2); 8-fold symmetry
            const Shell f{{0.6}, {{3, true, {1.0}}}, B};
            Engine e(Operator::coulomb, 2, 3);
            const std::size_t n1 = p_cart.size(), n2 = d_pure.size(), n3 = sB.size(), n4 = f.size();
            const auto& r1 = e.compute(p_cart, d_pure, sB, f);
            const std::vector<double> abcd(r1[0], r1[0] + n1 * n2 * n3 * n4);
            const auto& r2 = e.compute(d_pure, p_cart, f, sB);
            double dev = 0;
            for (std::size_t i = 0; i < n1; ++i)
                for (std::size_t j = 0; j < n2; ++j)
                    for (std::size_t k = 0; k < n3; ++k)
                        for (std::size_t l = 0; l < n4; ++l)
                            dev = std::max(dev, std::abs(abcd[((i * n2 + j) * n3 + k) * n4 + l] -
                                                         r2[0][((j * n1 + i) * n4 + l) * n3 + k]));
            expect(dev < 1e-13, "row-major shell sets: (ab|cd) = (ba|dc)");
        }
    }

    // --- derivatives ------------------------------------------------------------------
#if LIBINT2_DERIV_ERI_ORDER >= 1
    {
        const Shell p{{0.9}, {{1, false, {1.0}}}, {{0.2, 0.5, -0.4}}};
        Engine e(Operator::coulomb, 1, 1, 1);
        const auto& buf = e.compute(sA, p, sB, sB);
        // shell sets ordered (centre, axis); translational invariance
        double sum = 0, largest = 0;
        for (int axis = 0; axis < 3; ++axis)
            for (std::size_t i = 0; i < 3; ++i) {
                sum = std::max(sum, std::abs(buf[axis][i] + buf[3 + axis][i] + buf[6 + axis][i] +
                                             buf[9 + axis][i]));
                largest = std::max(largest, std::abs(buf[axis][i]));
            }
        // d/dA of the shell set = finite difference with centre A moved
        const double h = 1e-4;
        Engine e0(Operator::coulomb, 1, 1);
        Shell plus = sA, minus = sA;
        plus.move({{A[0], A[1], A[2] + h}});
        minus.move({{A[0], A[1], A[2] - h}});
        const std::vector<double> vp(e0.compute(plus, p, sB, sB)[0], e0.compute(plus, p, sB, sB)[0] + 3);
        const auto& vm = e0.compute(minus, p, sB, sB);
        double fd = 0;
        const auto& again = e.compute(sA, p, sB, sB);
        for (std::size_t i = 0; i < 3; ++i)
            fd = std::max(fd, std::abs((vp[i] - vm[0][i]) / (2 * h) - again[2][i]));
        expect(buf.size() == 12 && sum < 1e-13 && largest > 1e-3 && fd < 1e-8,
               "first derivatives: 12 shell sets ordered (centre, axis)");
    }
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 2
    {
        // second derivatives: upper triangle, row-major, over the 12 coordinates
        const Shell p{{0.9}, {{1, false, {1.0}}}, {{0.2, 0.5, -0.4}}};
        Engine e2(Operator::coulomb, 1, 1, 2);
        Engine e1(Operator::coulomb, 1, 1, 1);
        const auto& hess = e2.compute(sA, p, sB, sB);
        const std::vector<double> h02(hess[2], hess[2] + 3);    // d2/dAx dAz: (0, 2)
        const std::vector<double> h2_5(hess[2 * 12 - 1 + 3], hess[2 * 12 - 1 + 3] + 3);  // (2, 5)
        const double h = 1e-4;
        Shell plus = sA, minus = sA;
        plus.move({{A[0], A[1], A[2] + h}});
        minus.move({{A[0], A[1], A[2] - h}});
        const auto& gp = e1.compute(plus, p, sB, sB);
        const std::vector<double> gp0(gp[0], gp[0] + 3), gp5(gp[5], gp[5] + 3);
        const auto& gm = e1.compute(minus, p, sB, sB);
        double fd = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            fd = std::max(fd, std::abs((gp0[i] - gm[0][i]) / (2 * h) - h02[i]));
            fd = std::max(fd, std::abs((gp5[i] - gm[5][i]) / (2 * h) - h2_5[i]));
        }
        expect(hess.size() == 78 && fd < 1e-7,
               "second derivatives: 78 shell sets, upper triangle of the Hessian");
    }
#endif
#if LIBINT2_DERIV_ONEBODY_ORDER >= 1
    {
        // one-body derivatives; for nuclear the charges are centres too
        const Shell p{{0.9}, {{1, false, {1.0}}}, {{0.2, 0.5, -0.4}}};
        const std::vector<std::pair<double, std::array<double, 3>>> q{{8.0, A}, {1.0, B}};
        Engine S(Operator::overlap, 1, 1, 1);
        Engine V(Operator::nuclear, 1, 1, 1, kEps, q);
        const auto& s = S.compute(sA, p);
        double sum_s = 0;
        for (int axis = 0; axis < 3; ++axis)
            for (std::size_t i = 0; i < 3; ++i)
                sum_s = std::max(sum_s, std::abs(s[axis][i] + s[3 + axis][i]));
        const auto& v = V.compute(sA, p);
        double sum_v = 0;
        for (int axis = 0; axis < 3; ++axis)
            for (std::size_t i = 0; i < 3; ++i)
                sum_v = std::max(sum_v, std::abs(v[axis][i] + v[3 + axis][i] + v[6 + axis][i] +
                                                 v[9 + axis][i]));
        expect(S.nshellsets() == 6 && sum_s < 1e-13 && V.nshellsets() == 12 && sum_v < 1e-12,
               "one-body first derivatives: 6 shell sets; nuclear: 3 (2 + ncharges)");
    }
#endif
}

// ---------------------------------------------------------------------------
void check_engine_params()
{
    section("Engine: operator parameters");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    const auto s = s_shell(1.3, {{0, 0, 0}});
    const double full = 2.0 * std::sqrt(1.3 / kPi);
    const double theta = std::sqrt(0.25 / (0.25 + 1.3));
    const std::vector<std::pair<double, std::array<double, 3>>> q{{8.0, {{0.0, 0.0, 0.0}}}};
    const std::array<double, 3> triple{{0.3, 1.0, 0.5}};

    // A parameter of the wrong type is an error, never silently ignored.
    expect(throws<std::bad_cast>([&] { Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, triple); }) &&
               throws<std::bad_cast>([&] { Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, q); }) &&
               throws<std::bad_cast>([&] { Engine e(Operator::nuclear, 1, 0, 0, kEps, 0.5); }) &&
               throws<std::bad_cast>([&] { Engine e(Operator::nuclear, 1, 0, 0, kEps, triple); }) &&
               throws<std::bad_cast>(
                   [&] { Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, libint2::any()); }) &&
               throws<std::bad_cast>(
                   [&] { Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, libint2::any(triple)); }),
           "constructor: parameters of the wrong type throw std::bad_cast");
    // After set_params() the error surfaces in set_params() itself or in the
    // next compute(), depending on the operator; either way before any
    // integral is returned.
    {
        Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, 0.5);
        const bool wrong = throws<std::bad_cast>([&] {
            e.set_params(triple);
            (void)e.compute(s, s, s, s);
        });
        const bool charges = throws<std::bad_cast>([&] {
            e.set_params(q);
            (void)e.compute(s, s, s, s);
        });
        e.set_params(0.5);
        expect(wrong && charges && close(e.compute(s, s, s, s)[0][0], theta * full),
               "erf_coulomb: set_params() of the wrong type, then compute(): std::bad_cast");
    }
    {
        Engine v(Operator::nuclear, 1, 0, 0, kEps, q);
        const bool number = throws<std::bad_cast>([&] {
            v.set_params(0.5);
            (void)v.compute(s, s);
        });
        const bool wrong = throws<std::bad_cast>([&] {
            v.set_params(triple);
            (void)v.compute(s, s);
        });
        v.set_params(q);
        expect(number && wrong && close(v.compute(s, s)[0][0], -16.0 * std::sqrt(2.6 / kPi)),
               "nuclear: set_params() of the wrong type, then compute(): std::bad_cast");
        Engine none(Operator::nuclear, 1, 0);
        expect(throws<std::logic_error>([&] { (void)none.compute(s, s); }),
               "nuclear without charges: compute() throws std::logic_error");
    }
    {
        // operators without parameters ignore them
        Engine e(Operator::coulomb, 1, 0);
        e.set_params(triple);
        const bool ignored = close(e.compute(s, s, s, s)[0][0], full);
        Engine S(Operator::overlap, 1, 0);
        S.set_params(0.5);
        expect(ignored && close(S.compute(s, s)[0][0], 1.0),
               "operators without parameters ignore set_params()");
    }
#if API_2_14
    {
        // set(Operator) resets the parameters to the new operator's defaults
        // (omega = 0: erf(0 r)/r = 0, erfc(0 r)/r = 1/r); set_params() follows
        Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, 0.5);
        e.set(Operator::coulomb);
        const bool coulomb = close(e.compute(s, s, s, s)[0][0], full);
        e.set(Operator::erf_coulomb);
        const bool reset = std::abs(e.compute(s, s, s, s)[0][0]) <= 1e-14;
        e.set_params(0.5);
        const bool erf = close(e.compute(s, s, s, s)[0][0], theta * full);
        e.set(Operator::erfc_coulomb);
        expect(coulomb && reset && erf && close(e.compute(s, s, s, s)[0][0], full),
               "set(Operator) resets the range-separation parameter (omega = 0)");
        Engine c(Operator::coulomb, 1, 0);
        c.set(Operator::erf_coulomb).set_params(0.5);
        expect(close(c.compute(s, s, s, s)[0][0], theta * full),
               "coulomb -> set(erf_coulomb).set_params(omega)");
    }
#else
    {
        // set(Operator) does not forget the range-separation parameter ...
        Engine e(Operator::erf_coulomb, 1, 0, 0, kEps, 0.5);
        e.set(Operator::coulomb);
        const bool coulomb = close(e.compute(s, s, s, s)[0][0], full);
        e.set(Operator::erf_coulomb);
        const bool erf = close(e.compute(s, s, s, s)[0][0], theta * full);
        e.set(Operator::erfc_coulomb);
        expect(coulomb && erf && close(e.compute(s, s, s, s)[0][0], (1.0 - theta) * full),
               "set(Operator) keeps the range-separation parameter");
        // ... but an engine that never had one cannot compute attenuated integrals
        Engine c(Operator::coulomb, 1, 0);
        const bool unset = throws<std::bad_cast>([&] {
            c.set(Operator::erf_coulomb);
            (void)c.compute(s, s, s, s);
        });
        c.set(Operator::erf_coulomb).set_params(0.5);
        expect(unset && close(c.compute(s, s, s, s)[0][0], theta * full),
               "coulomb -> set(erf_coulomb) needs set_params(omega) before compute()");
    }
#endif
    {
        // the usual sequence for the potential of point charges
        Engine e(Operator::overlap, 1, 0);
        const bool overlap = close(e.compute(s, s)[0][0], 1.0);
        e.set(Operator::nuclear).set_params(q);
        const bool nuclear = close(e.compute(s, s)[0][0], -16.0 * std::sqrt(2.6 / kPi));
        e.set(Operator::kinetic);
        expect(overlap && nuclear && close(e.compute(s, s)[0][0], 1.5 * 1.3),
               "set(Operator::nuclear).set_params(charges)");
    }
}

// ---------------------------------------------------------------------------
// One-body operators with parameters of their own, and erfx_coulomb.  The
// expected values are moments of the normalized s Gaussian exp(-a r^2) at
// the origin: <x^2> = 1/(4a); potentials of a charge at its centre.
void check_more_operators()
{
    section("Engine: multipoles, opVop, attenuated potentials, erfx_coulomb");
    using libint2::Engine;
    using libint2::Operator;
    const double a = 1.3;
    const auto s = s_shell(a, {{0, 0, 0}});
    const std::array<double, 3> o{{0.1, -0.2, 0.3}};  // origin of the multipoles
    const double x2 = 1.0 / (4.0 * a);
    {
        Engine e1(Operator::emultipole1, 1, 0);
        e1.set_params(o);
        const auto& b1 = e1.compute(s, s);
        expect(e1.nshellsets() == 4 && b1.size() == 4 && close(b1[0][0], 1.0) &&
                   close(b1[1][0], -o[0]) && close(b1[2][0], -o[1]) && close(b1[3][0], -o[2]),
               "emultipole1: overlap and <r - origin>");
        Engine e2(Operator::emultipole2, 1, 0, 0, kEps, o);
        const auto& b2 = e2.compute(s, s);
        expect(e2.nshellsets() == 10 && close(b2[0][0], 1.0) && close(b2[3][0], -o[2]) &&
                   close(b2[4][0], x2 + o[0] * o[0]) && close(b2[5][0], o[0] * o[1]) &&
                   close(b2[6][0], o[0] * o[2]) && close(b2[7][0], x2 + o[1] * o[1]) &&
                   close(b2[8][0], o[1] * o[2]) && close(b2[9][0], x2 + o[2] * o[2]),
               "emultipole2: second moments in the order xx, xy, xz, yy, yz, zz");
        Engine e3(Operator::emultipole3, 1, 0, 0, kEps, o);
        const auto& b3 = e3.compute(s, s);
        expect(e3.nshellsets() == 20 && close(b3[9][0], x2 + o[2] * o[2]) &&
                   close(b3[10][0], -o[0] * (3 * x2 + o[0] * o[0])) &&
                   close(b3[11][0], -o[1] * (x2 + o[0] * o[0])) &&
                   close(b3[14][0], -o[0] * o[1] * o[2]) &&
                   close(b3[19][0], -o[2] * (3 * x2 + o[2] * o[2])),
               "emultipole3: third moments xxx, xxy, ..., xyz, ..., zzz");
        // without parameters the origin is (0, 0, 0)
        Engine e0(Operator::emultipole1, 1, 0);
        const auto& b0 = e0.compute(s_shell(a, {{0.5, 0, 0}}), s_shell(a, {{0.5, 0, 0}}));
        expect(close(b0[1][0], 0.5) && close(b0[2][0], 0.0), "emultipole1: default origin (0, 0, 0)");
    }
    {
        // regular solid harmonics N_lm of r - origin; l = 0..4, m = -l..l
        Engine e(Operator::sphemultipole, 1, 0);
        e.set_params(o);
        const auto& b = e.compute(s, s);
        expect(e.nshellsets() == 25 && b.size() == 25 && close(b[0][0], 1.0) &&
                   close(b[1][0], 0.5 * o[1]) && close(b[2][0], -o[2]) && close(b[3][0], 0.5 * o[0]) &&
                   close(b[6][0], 0.25 * (2 * o[2] * o[2] - o[0] * o[0] - o[1] * o[1])),
               "sphemultipole: N_00 = 1, N_1-1 = -y/2, N_10 = z, N_11 = -x/2, N_20 = (3z^2 - r^2)/4");
    }
    const std::vector<std::pair<double, std::array<double, 3>>> q{{8.0, {{0.0, 0.0, 0.0}}}};
    const std::vector<std::pair<double, std::array<double, 3>>> q2{{8.0, {{0.0, 0.0, 0.0}}},
                                                                   {-1.5, {{0.3, 0.1, -0.7}}}};
    const double v = -8.0 * 2.0 * std::sqrt(2.0 * a / kPi);  // (s| -Z/r |s)
    {
        // p.Vp of the s function: -Z int |grad s|^2 / r = -Z 2 pi (2a/pi)^(3/2)
        Engine e(Operator::opVop, 1, 1, 0, kEps, q);
        const auto& b = e.compute(s, s);
        expect(e.nshellsets() == 4 && b.size() == 4 &&
                   close(b[0][0], -8.0 * 2.0 * kPi * std::pow(2.0 * a / kPi, 1.5)) &&
                   close(b[1][0], 0.0) && close(b[2][0], 0.0) && close(b[3][0], 0.0),
               "opVop: p.Vp and the three components of p x Vp");
        // p x Vp is antisymmetric
        const libint2::Shell p1{{0.8}, {{1, false, {1.0}}}, {{0.2, 0.0, -0.3}}};
        const libint2::Shell p2{{1.7}, {{1, false, {1.0}}}, {{-0.4, 0.5, 0.1}}};
        e.set_params(q2);
        const auto& c = e.compute(p1, p2);
        const std::vector<double> scalar(c[0], c[0] + 9), lx(c[1], c[1] + 9);
        const auto& d = e.compute(p2, p1);
        bool ok = true;
        double largest = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                ok = ok && close(d[0][j * 3 + i], scalar[i * 3 + j]) &&
                     close(d[1][j * 3 + i], -lx[i * 3 + j]);
                largest = std::max(largest, std::abs(lx[i * 3 + j]));
            }
        }
        expect(ok && largest > 1e-3,
               "opVop: (a|p.Vp|b) = (b|p.Vp|a), (a|(p x Vp)_x|b) = -(b|(p x Vp)_x|a)");
        Engine none(Operator::opVop, 1, 0);
        expect(throws<std::logic_error>([&] { (void)none.compute(s, s); }),
               "opVop without charges: compute() throws std::logic_error");
    }
    {
        const double w = 0.5;
        const double theta = std::sqrt(w * w / (w * w + 2.0 * a));
        Engine erf(Operator::erf_nuclear, 1, 0, 0, kEps, std::make_tuple(w, q));
        Engine erfc(Operator::erfc_nuclear, 1, 0);
        erfc.set_params(std::make_tuple(w, q));
        Engine erfx(Operator::erfx_nuclear, 1, 0, 0, kEps,
                    std::make_tuple(std::array<double, 3>{{w, 0.7, 0.2}}, q));
        expect(erf.nshellsets() == 1 && close(erf.compute(s, s)[0][0], theta * v) &&
                   close(erfc.compute(s, s)[0][0], (1.0 - theta) * v) &&
                   close(erfx.compute(s, s)[0][0], (0.7 * theta + 0.2 * (1.0 - theta)) * v),
               "erf_nuclear, erfc_nuclear, erfx_nuclear: (omega, charges), ((omega, lambda, sigma), charges)");
    }
    {
        // (ss|ss) of (lambda erf(w r) + sigma erfc(w r)) / r
        const double w = 0.5;
        const double full = 2.0 * std::sqrt(a / kPi);
        const double theta = std::sqrt(w * w / (w * w + a));
        Engine erfx(Operator::erfx_coulomb, 1, 0, 0, kEps, std::array<double, 3>{{w, 0.7, 0.2}});
        const bool first = close(erfx.compute(s, s, s, s)[0][0],
                                 (0.7 * theta + 0.2 * (1.0 - theta)) * full);
        erfx.set_params(std::array<double, 3>{{w, 1.0, 1.0}});
        expect(first && close(erfx.compute(s, s, s, s)[0][0], full),
               "erfx_coulomb: (omega, lambda, sigma)");
    }
#if LIBINT2_DERIV_ONEBODY_ORDER >= 1
    {
        // every component of the operator has its own derivatives
        Engine n(Operator::erf_nuclear, 1, 0, 1, kEps, std::make_tuple(0.5, q2));
        expect(n.nshellsets() == 3 * (2 + 2) && n.compute(s, s).size() == 12,
               "nshellsets() of derivatives: coordinates of the shells and charges");
        // derivatives of the property integrals (multipoles) are generated
        // only when libint2 is configured with
        // LIBINT2_DISABLE_ONEBODY_PROPERTY_DERIVS=OFF (the default is ON)
#if defined(LIBINT2_MAX_AM_1emultipole1)
        Engine e(Operator::emultipole1, 1, 0, 1);
        expect(e.nshellsets() == 4 * 6 && e.compute(s, s).size() == 24,
               "nshellsets() of derivatives: components x coordinates of the shells");
#endif
    }
#endif
}

// ---------------------------------------------------------------------------
// The functions of a shell: normalization of Cartesian functions and the
// orders other programs use.
std::string shell_string(int l, const std::function<void(int, int&, int&, int&)>& at)
{
    std::string out;
    for (int c = 0; c < (l + 1) * (l + 2) / 2; ++c) {
        int i = -1, j = -1, k = -1;
        at(c, i, j, k);
        if (c != 0) out += ' ';
        out += std::string(static_cast<std::size_t>(i), 'x') +
               std::string(static_cast<std::size_t>(j), 'y') +
               std::string(static_cast<std::size_t>(k), 'z');
    }
    return out;
}

template <libint2::CGShellOrdering Ord, unsigned int lmax>
std::string shell_order(int l)
{
    using Info = libint2::CGShellInfo<libint2::CGShellOrderingData<Ord, lmax>>;
    bool consistent = true;
    const std::string out = shell_string(l, [&](int c, int& i, int& j, int& k) {
        Info::cartindex_to_ijk(l, c, i, j, k);
        consistent = consistent && i + j + k == l &&
                     Info::cartindex(static_cast<unsigned int>(l), i, j) == c;
    });
    return consistent ? out : "cartindex and cartindex_to_ijk disagree";
}

void check_shell_conventions()
{
    section("Cartesian shells: normalization and orderings");
    using libint2::Engine;
    using libint2::Operator;
    {
        // uniform: every Cartesian function has unit norm; standard: the
        // factor of x^l for all, so that <xy|xy> = 1/3
        const libint2::Shell dc{{0.9}, {{2, false, {1.0}}}, {{0, 0, 0}}};
        const libint2::Shell dp{{0.9}, {{2, true, {1.0}}}, {{0, 0, 0}}};
        const auto s = s_shell(0.7, {{0.1, 0.2, 0.3}});
        Engine S(Operator::overlap, 1, 2);
        const double standard = S.compute(dc, dc)[0][7];
        const double pure_standard = S.compute(dc, dp)[0][1 * 5 + 0];
        S.set(libint2::CartesianShellNormalization::uniform);
        const auto& u = S.compute(dc, dc);
        const bool cart = close(standard, 1.0 / 3.0) && close(u[0][7], 1.0) && close(u[0][0], 1.0) &&
                          close(u[0][3], 1.0 / 3.0);
        // <xy|m=-2>: only the Cartesian shell is rescaled
        const bool mixed = close(S.compute(dc, dp)[0][1 * 5 + 0], std::sqrt(3.0) * pure_standard) &&
                           close(S.compute(dp, dp)[0][0], 1.0);
        expect(cart && mixed &&
                   S.cartesian_shell_normalization() == libint2::CartesianShellNormalization::uniform,
               "CartesianShellNormalization::uniform: <xy|xy> = 1, <xx|yy> = 1/3; pure shells unchanged");
        Engine J(Operator::coulomb, 1, 2);
        const double j_xy = J.compute(dc, dc, s, s)[0][7];
        const double j_xx = J.compute(dc, dc, s, s)[0][0];
        J.set(libint2::CartesianShellNormalization::uniform);
        const auto& ju = J.compute(dc, dc, s, s);
        const bool two_body = close(ju[0][7], 3.0 * j_xy) && close(ju[0][0], j_xx);
        J.set(libint2::CartesianShellNormalization::standard);
        expect(two_body && close(J.compute(dc, dc, s, s)[0][7], j_xy),
               "CartesianShellNormalization: two-body integrals, and back to standard");
    }
    {
        using libint2::CGShellOrdering_GAMESS;
        using libint2::CGShellOrdering_MOLDEN;
        using libint2::CGShellOrdering_ORCA;
        using libint2::CGShellOrdering_Standard;
        expect(shell_order<CGShellOrdering_Standard, 5u>(2) == "xx xy xz yy yz zz" &&
                   shell_order<CGShellOrdering_Standard, 5u>(3) ==
                       "xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz",
               "CGShellInfo: standard order");
        const std::string g = "xxxx yyyy zzzz xxxy xxxz xyyy yyyz xzzz yzzz xxyy xxzz yyzz xxyz xyyz xyzz";
        expect(shell_order<CGShellOrdering_MOLDEN, 4u>(0) == "" &&
                   shell_order<CGShellOrdering_MOLDEN, 4u>(1) == "x y z" &&
                   shell_order<CGShellOrdering_MOLDEN, 4u>(2) == "xx yy zz xy xz yz" &&
                   shell_order<CGShellOrdering_MOLDEN, 4u>(3) ==
                       "xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz" &&
                   shell_order<CGShellOrdering_MOLDEN, 4u>(4) == g,
               "CGShellInfo: Molden order of p, d, f, g shells");
        expect(shell_order<CGShellOrdering_GAMESS, 5u>(1) == "x y z" &&
                   shell_order<CGShellOrdering_GAMESS, 5u>(2) == "xx yy zz xy xz yz" &&
                   shell_order<CGShellOrdering_GAMESS, 5u>(3) ==
                       "xxx yyy zzz xxy xxz xyy yyz xzz yzz xyz" &&
                   shell_order<CGShellOrdering_GAMESS, 5u>(4) == g &&
                   shell_order<CGShellOrdering_GAMESS, 5u>(5) ==
                       "xxxxx yyyyy zzzzz xxxxy xxxxz xyyyy yyyyz xzzzz yzzzz xxxyy xxxzz xxxyz "
                       "xxyyy yyyzz xyyyz xxzzz yyzzz xyzzz xxyyz xxyzz xyyzz",
               "CGShellInfo: GAMESS order");
        expect(shell_order<CGShellOrdering_ORCA, 5u>(1) == "z x y" &&
                   shell_order<CGShellOrdering_ORCA, 5u>(2) == "xx yy zz xy xz yz" &&
                   shell_order<CGShellOrdering_ORCA, 5u>(3) ==
                       shell_order<CGShellOrdering_GAMESS, 5u>(3) &&
                   shell_order<CGShellOrdering_ORCA, 5u>(4) == g &&
                   shell_order<CGShellOrdering_ORCA, 5u>(5) ==
                       shell_order<CGShellOrdering_Standard, 5u>(5),
               "CGShellInfo: ORCA order (p: z, x, y; standard from h on)");
        // the Molden helpers of cgshell_ordering.h; libint2's FOR_CART_MOLDEN
        // names CGShellInfo and the (deprecated, global) INT_NCART unqualified
        using libint2::CGShellInfo;
        using libint2::CGShellOrderingData;
        std::string f;
        int i, j, k;
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        FOR_CART_MOLDEN(i, j, k, 3)
            f += std::string(static_cast<std::size_t>(i), 'x') +
                 std::string(static_cast<std::size_t>(j), 'y') +
                 std::string(static_cast<std::size_t>(k), 'z') + " ";
        END_FOR_CART_MOLDEN
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        expect(f == "xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz " &&
                   libint2::INT_CARTINDEX_MOLDEN(3, 1, 2) == 3 &&
                   libint2::INT_CARTINDEX_MOLDEN(2, 1, 1) == 3 &&
                   libint2::INT_CARTINDEX_MOLDEN(4, 0, 0) == 2 &&
                   libint2::INT_CARTINDEX_MOLDEN(1, 0, 0) == 2,
               "FOR_CART_MOLDEN, INT_CARTINDEX_MOLDEN");
    }
}

// ---------------------------------------------------------------------------
// The two-body operators other than 1/r12 and its attenuated forms, screening
// and the fitting shells beyond the common limit.
//
// Four s functions of exponent a on one centre make two unit charges whose
// relative coordinate is distributed as (a/pi)^(3/2) exp(-a r^2): their
// integral over a kernel g(r12) is the mean of g over that distribution.
void check_two_body_kernels()
{
    section("two-body kernels, screening, fitting shells");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    const double a = 1.3;
    const auto s = s_shell(a, {{0, 0, 0}});
    const auto value = [&s](Engine& e) { return e.compute(s, s, s, s)[0][0]; };
    {
        // sum_i c_i exp(-g_i r^2), the same times 1/r, and the square of its gradient
        const libint2::ContractedGaussianGeminal g{{1.0, 0.5}, {0.3, 0.25}};
        Engine cgtg(Operator::cgtg, 1, 0, 0, kEps, g);
        Engine cgtg_x(Operator::cgtg_x_coulomb, 1, 0, 0, kEps, g);
        Engine del(Operator::delcgtg2, 1, 0, 0, kEps, g);
        double ref = 0.0, ref_x = 0.0, ref_del = 0.0;
        for (const auto& gi : g) {
            ref += gi.second * std::pow(a / (a + gi.first), 1.5);
            ref_x += gi.second * 2.0 * std::pow(a, 1.5) / (std::sqrt(kPi) * (a + gi.first));
            for (const auto& gj : g) {
                ref_del += gi.second * gj.second * 4.0 * gi.first * gj.first * 1.5 *
                           std::pow(a, 1.5) / std::pow(a + gi.first + gj.first, 2.5);
            }
        }
        expect(close(value(cgtg), ref, 1e-11), "cgtg: (ss|sum c exp(-g r12^2)|ss)");
        expect(close(value(cgtg_x), ref_x, 1e-11), "cgtg_x_coulomb: (ss|sum c exp(-g r12^2) / r12|ss)");
        expect(close(value(del), ref_del, 1e-11),
               "delcgtg2: (ss||grad sum c exp(-g r12^2)|^2|ss)");
        // the parameters can be replaced
        const libint2::ContractedGaussianGeminal one{{0.0, 2.0}};
        cgtg.set_params(one);
        expect(close(value(cgtg), 2.0, 1e-11), "cgtg with exponent 0: twice the product of overlaps");
    }
    {
        Engine delta(Operator::delta, 1, 0);
        expect(close(value(delta), std::pow(a / kPi, 1.5), 1e-11), "delta: (ss|delta(r12)|ss)");
        // exp(-z r12) and exp(-z r12) / r12
        const double z = 1.2;
        const double u = z / (2.0 * std::sqrt(a));
        const double erfcx = std::exp(u * u) * std::erfc(u);
        const double weight = 4.0 * kPi * std::pow(a / kPi, 1.5);
        const double ref_stg = weight * (std::sqrt(kPi) * (2.0 * a + z * z) * erfcx /
                                             (8.0 * std::pow(a, 2.5)) -
                                         z / (4.0 * a * a));
        const double ref_yukawa =
            weight * (1.0 / (2.0 * a) - std::sqrt(kPi) * z * erfcx / (4.0 * std::pow(a, 1.5)));
        Engine stg(Operator::stg, 1, 0, 0, kEps, z);
        Engine yukawa(Operator::yukawa, 1, 0, 0, kEps, z);
        expect(close(value(stg), ref_stg, 1e-10), "stg: (ss|exp(-z r12)|ss)");
        expect(close(value(yukawa), ref_yukawa, 1e-10), "yukawa: (ss|exp(-z r12) / r12|ss)");
        expect(Operator::yukawa == Operator::stg_x_coulomb, "yukawa is stg_x_coulomb");
        // Operator::r12: with exponent 1 for all four functions, where
        // rho = p q / (p + q) = 1.  (libint2 2.13.1 returns rho times the
        // integral; libaoint returns the integral, 2 / sqrt(pi rho).)
        const auto s1 = s_shell(1.0, {{0, 0, 0}});
        Engine r12(Operator::r12, 1, 0);
        expect(close(r12.compute(s1, s1, s1, s1)[0][0], 2.0 / std::sqrt(kPi), 1e-11),
               "r12: (ss|r12|ss) for rho = 1");
#if SHIM
        expect(close(value(r12), 2.0 / std::sqrt(kPi * a), 1e-11),
               "r12: (ss|r12|ss) = 2 / sqrt(pi rho) for any rho (libint2 2.13.1: rho times it)");
#endif
        // derivatives and the 3- and 2-centre forms exist for all of them
        Engine d1(Operator::stg, 1, 1, 1, kEps, z);
        const auto p = libint2::Shell{{0.9}, {{1, false, {1.0}}}, {{0.2, 0.0, -0.1}}};
        expect(d1.compute(p, s, s, p).size() == 12 && d1.results()[0] != nullptr,
               "stg: 12 first-derivative shell sets");
        Engine c3(Operator::cgtg, 1, 1, 0, kEps, libint2::ContractedGaussianGeminal{{0.5, 1.0}},
                  BraKet::xs_xx);
        expect(c3.compute(p, s, s)[0] != nullptr, "cgtg: 3-centre shell set");
    }
    {
        // Screening.  The estimate of a primitive pair is
        //   ln_scr = -a b / (a + b) |AB|^2 + ln|c_a| + ln|c_b|;
        // a pair counts when exp(ln_scr) reaches the precision, a primitive
        // quartet when the two estimates together exceed it.  With no
        // primitive quartet left, results()[0] is null.
        const libint2::Shell t = s_shell(50.0, {{0, 0, 0}});
        Engine e(Operator::coulomb, 1, 0);
        const auto at = [](double z) { return s_shell(50.0, {{0, 0, z}}); };
        expect(e.compute(t, at(3.0), t, at(3.0))[0] == nullptr,
               "screened-out pair: results()[0] == nullptr");
        // -25 + 2 ln c = -19.8 for each pair: above ln(eps) = -36.0, twice it is below
        expect(e.compute(t, at(1.0), t, at(1.0))[0] == nullptr,
               "screened-out quartet (each pair above, their product below the precision)");
        expect(e.compute(t, t, t, at(1.0))[0] != nullptr && e.compute(t, at(0.8), t, at(0.8))[0] != nullptr,
               "quartets above the precision are computed");
        e.set_precision(1e-40);
        expect(e.compute(t, at(1.0), t, at(1.0))[0] != nullptr,
               "set_precision() moves the screening threshold");
        Engine e1(Operator::coulomb, 1, 0, 1);
        expect(e1.compute(t, at(3.0), t, at(3.0))[0] == nullptr,
               "screened-out quartet of a derivative engine");
    }
#if LIBINT2_MAX_AM_3eri >= 7 && LIBINT2_MAX_AM_2eri >= 7
    {
        // k shells on the fitting centre.  The Coulomb metric of the solid
        // harmonics of one shell is a multiple of the unit matrix.
        const libint2::Shell k{{1.1}, {{7, true, {1.0}}}, {{0, 0, 0}}};
        Engine e2(Operator::coulomb, 1, 7, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xs);
        Engine e3(Operator::coulomb, 1, 7, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xx);
        const double* m = e2.compute(k, k)[0];
        bool diagonal = m != nullptr && m[0] > 0.0;
        for (int i = 0; diagonal && i < 15; ++i) {
            for (int j = 0; j < 15; ++j) {
                const double expected = i == j ? m[0] : 0.0;
                if (std::abs(m[i * 15 + j] - expected) > 1e-11 * m[0]) diagonal = false;
            }
        }
        expect(diagonal, "l = 7 on both centres of xs_xs: (k|k) is a multiple of the unit matrix");
        // (k s|s s) with all centres equal vanishes by symmetry; off centre it does not
        const auto off = s_shell(0.8, {{0.3, -0.5, 0.7}});
        const double* v = e3.compute(k, off, off)[0];
        double largest = 0.0;
        for (int i = 0; v != nullptr && i < 15; ++i) largest = std::max(largest, std::abs(v[i]));
        expect(v != nullptr && largest > 1e-8, "l = 7 on the fitting centre of xs_xx");
    }
#if LIBINT2_MAX_AM_2eri1 >= 6
    {
        const libint2::Shell i6{{0.9}, {{6, true, {1.0}}}, {{0, 0, 0}}};
        const libint2::Shell j6{{0.7}, {{6, true, {1.0}}}, {{0.4, 0.1, -0.3}}};
        Engine e2(Operator::coulomb, 1, 6, 1, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xs);
        const auto& r = e2.compute(i6, j6);
        // translational invariance: d/dA + d/dB = 0
        bool ok = r.size() == 6 && r[0] != nullptr;
        for (int x = 0; ok && x < 3; ++x) {
            for (int i = 0; i < 13 * 13; ++i) {
                if (std::abs(r[x][i] + r[3 + x][i]) > 1e-12) ok = false;
            }
        }
        expect(ok, "l = 6 on both centres of xs_xs with first derivatives");
    }
#endif
#endif
}

// ---------------------------------------------------------------------------
// Shell::unit(), the constant function 1, in the place of an ordinary shell.
// One of the two functions of a shell pair can be the unit shell: a client gets
// the potential of a single charge distribution from the one-body integrals
// (a | V | unit), and three-centre integrals from the four-shell call
// (a b | c unit) of an engine for BraKet::xx_xx.
namespace {

// Copies of the shell sets of a call that gives `n` values per set.
std::vector<std::vector<double>> sets_of(const libint2::Engine::target_ptr_vec& r, std::size_t n)
{
    std::vector<std::vector<double>> out;
    for (const double* p : r) {
        out.push_back(p != nullptr ? std::vector<double>(p, p + n) : std::vector<double>{});
    }
    return out;
}

bool all_close(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-12)
{
    bool ok = !a.empty() && a.size() == b.size();
    for (std::size_t i = 0; ok && i < a.size(); ++i) ok = close(a[i], b[i], tol);
    return ok;
}

bool all_zero(const std::vector<double>& a)
{
    return all_close(a, std::vector<double>(a.size(), 0.0));
}

}  // namespace

void check_unit_shell()
{
    section("Shell::unit() in the place of an ordinary shell");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    using libint2::Shell;
    using Charges = std::vector<std::pair<double, std::array<double, 3>>>;

    const double a = 0.8;
    const std::array<double, 3> A{{0.1, 0.3, 0.7}};
    const std::array<double, 3> C{{0.4, -0.2, 0.1}};
    const double N = s_norm(a);
    const double R2 = 0.3 * 0.3 + 0.5 * 0.5 + 0.6 * 0.6;
    const Shell& unit = Shell::unit();
    const Shell sA = s_shell(a, A);
    const double volume = N * std::pow(kPi / a, 1.5);  // int s_A(r) dr

    // --- one-body operators -------------------------------------------------
    {
        Engine S(Operator::overlap, 1, 0);
        expect(close(S.compute(sA, unit)[0][0], volume) && close(S.compute(unit, sA)[0][0], volume),
               "overlap (s|unit) = (unit|s) = integral of the function");
        Engine T(Operator::kinetic, 1, 0);
        expect(close(T.compute(sA, unit)[0][0], 0.0) && close(T.compute(unit, sA)[0][0], 0.0),
               "kinetic (s|T|unit) = 0");
        const Charges charges{{1.5, C}};
        const double potential = -1.5 * 2.0 * kPi / a * N * boys0(a * R2);
        Engine V(Operator::nuclear, 1, 0);
        V.set_params(charges);
        expect(close(V.compute(sA, unit)[0][0], potential) &&
                   close(V.compute(unit, sA)[0][0], potential),
               "nuclear (s|V|unit) = (unit|V|s) = potential of the function at the charge");
        Engine M(Operator::emultipole1, 1, 0);
        const auto& m = M.compute(sA, unit);
        expect(close(m[0][0], volume) && close(m[1][0], volume * A[0]) &&
                   close(m[2][0], volume * A[1]) && close(m[3][0], volume * A[2]),
               "emultipole1 (s|r|unit): the function's moments");
        // the unit shell is the same constant function wherever its centre is
        Shell moved = unit;
        moved.O = {{0.5, -1.0, 2.0}};
        expect(close(S.compute(sA, moved)[0][0], volume) &&
                   close(V.compute(moved, sA)[0][0], potential),
               "the centre of the unit shell does not matter");

        const Shell d{{1.1, 0.4}, {{2, true, {0.6, 0.5}}}, A};
        Engine V2(Operator::nuclear, 2, 2);
        V2.set_params(charges);
        const std::size_t nd = d.size();
        expect(all_close(sets_of(V2.compute(d, unit), nd)[0], sets_of(V2.compute(unit, d), nd)[0]),
               "nuclear (d|V|unit) = (unit|V|d)");
#if LIBINT2_DERIV_ONEBODY_ORDER >= 1
        const Shell p{{a}, {{1, false, {1.0}}}, A};
        // d/dA_i exp(-a r_A^2) = 2 a (r - A)_i exp(-a r_A^2)
        const double ratio = 2.0 * std::sqrt(a);  // N_p / N_s
        const auto vp = sets_of(V2.compute(p, unit), 3)[0];
        Engine V1(Operator::nuclear, 1, 0, 1);
        V1.set_params(charges);
        const auto bra = sets_of(V1.compute(sA, unit), 1);
        const auto ket = sets_of(V1.compute(unit, sA), 1);
        bool ok = bra.size() == 9 && ket.size() == 9;
        for (std::size_t x = 0; ok && x < 3; ++x) {
            const double g = 2.0 * a / ratio * vp[x];
            ok = close(bra[x][0], g) && close(bra[3 + x][0], 0.0) && close(bra[6 + x][0], -g) &&
                 close(ket[x][0], 0.0) && close(ket[3 + x][0], g) && close(ket[6 + x][0], -g);
        }
        expect(ok, "nuclear, 1st derivatives: 9 sets, those of the unit shell are zero");
#endif
#if LIBINT2_DERIV_ONEBODY_ORDER >= 2
        Engine W2(Operator::nuclear, 1, 1, 2);
        W2.set_params(charges);
        const auto h = sets_of(W2.compute(p, unit), 3);
        // coordinates 0..2: p shell, 3..5: unit shell, 6..8: charge
        const auto idx = [](std::size_t P, std::size_t Q) { return P * (17 - P) / 2 + Q; };
        bool ok2 = h.size() == 45;
        for (std::size_t P = 0; ok2 && P < 9; ++P) {
            for (std::size_t Q = P; ok2 && Q < 9; ++Q) {
                const bool of_unit = (P >= 3 && P < 6) || (Q >= 3 && Q < 6);
                if (of_unit) ok2 = all_zero(h[idx(P, Q)]);
            }
            // moving the shell and the charge together changes nothing
            for (std::size_t x = 0; ok2 && P < 3 && x < 3; ++x) {
                const auto& ss = h[idx(std::min(P, x), std::max(P, x))];
                const auto& sc = h[idx(P, 6 + x)];
                for (std::size_t i = 0; i < 3; ++i) ok2 = ok2 && close(ss[i] + sc[i], 0.0);
            }
        }
        expect(ok2 && !all_zero(h[0]),
               "nuclear, 2nd derivatives: 45 sets, those of the unit shell are zero");
#endif
    }

    // --- four-shell calls with BraKet::xx_xx ----------------------------------
    {
        // the overlap of three s functions, and their repulsion integral
        const double b = 1.3;
        const Shell sC = s_shell(b, C);
        const double Nb = s_norm(b);
        Engine D(Operator::delta, 1, 0);
        const double abc = 2.0 * a + b;
        const double ref3 = N * N * Nb * std::pow(kPi / abc, 1.5) * std::exp(-2.0 * a * b / abc * R2);
        expect(close(D.compute(sA, sA, sC, unit)[0][0], ref3) &&
                   close(D.compute(sA, unit, sA, sC)[0][0], ref3) &&
                   close(D.compute(unit, sC, sA, sA)[0][0], ref3) &&
                   close(D.compute(sC, sA, unit, sA)[0][0], ref3),
               "delta (ss|s unit): the overlap of three functions, unit shell in every place");
        Engine J(Operator::coulomb, 1, 0);
        const double p2 = 2.0 * a;
        const double coul = ssss_same_centre(p2, b) * N * N * Nb * boys0(p2 * b / (p2 + b) * R2);
        expect(close(J.compute(sA, sA, sC, unit)[0][0], coul) &&
                   close(J.compute(sC, unit, sA, sA)[0][0], coul) &&
                   close(J.compute(unit, sC, sA, sA)[0][0], coul) &&
                   close(J.compute(sA, sA, unit, sC)[0][0], coul),
               "coulomb (ss|s unit), unit shell in every place");
        const double two = ssss_same_centre(a, b) * N * Nb * boys0(a * b / (a + b) * R2);
        expect(close(J.compute(sA, unit, sC, unit)[0][0], two) &&
                   close(J.compute(unit, sA, unit, sC)[0][0], two) &&
                   close(J.compute(unit, sA, sC, unit)[0][0], two),
               "coulomb (s unit|s unit)");
    }
    {
        // the same integrals from an engine for three centres
        const Shell x{{1.1, 0.4}, {{2, true, {0.6, 0.5}}}, {{0.1, 0.3, 0.7}}};
        const Shell y{{2.1, 0.7}, {{1, false, {0.5, 0.6}}}, {{-0.6, 0.2, -0.4}}};
        const Shell z{{0.9}, {{1, false, {1.0}}}, {{0.4, -0.2, 0.1}}};
        const std::size_t n = x.size() * y.size() * z.size();
        const auto params = libint2::default_params(Operator::coulomb);
        const auto four = [&](int deriv) { return Engine(Operator::coulomb, 2, 2, deriv); };
        const auto three = [&](int deriv) {
            return Engine(Operator::coulomb, 2, 2, deriv, kEps, params, BraKet::xs_xx);
        };
        Engine e4 = four(0);
        Engine e3 = three(0);
        const auto ref = sets_of(e3.compute(x, y, z), n)[0];
        expect(all_close(sets_of(e4.compute(x, unit, y, z), n)[0], ref) &&
                   all_close(sets_of(e4.compute(unit, x, y, z), n)[0], ref),
               "coulomb (d unit|pp) = (unit d|pp) = (d|pp) with BraKet::xs_xx");
        const auto right = sets_of(e4.compute(y, z, x, unit), n)[0];
        bool transposed = right.size() == n;
        for (std::size_t i = 0; transposed && i < x.size(); ++i) {
            for (std::size_t jk = 0; jk < y.size() * z.size(); ++jk) {
                transposed = transposed &&
                             close(right[jk * x.size() + i], ref[i * y.size() * z.size() + jk]);
            }
        }
        expect(transposed, "coulomb (pp|d unit): the transpose of (d|pp)");
#if LIBINT2_DERIV_ERI_ORDER >= 1 && LIBINT2_DERIV_ERI3_ORDER >= 1
        {
            Engine f4 = four(1);
            Engine f3 = three(1);
            const auto r3 = sets_of(f3.compute(x, y, z), n);
            const auto r4 = sets_of(f4.compute(x, unit, y, z), n);
            const auto l4 = sets_of(f4.compute(unit, x, y, z), n);
            bool ok = r3.size() == 9 && r4.size() == 12 && l4.size() == 12;
            for (std::size_t c = 0; ok && c < 3; ++c) {
                ok = all_close(r4[c], r3[c]) && all_zero(r4[3 + c]) &&
                     all_close(r4[6 + c], r3[3 + c]) && all_close(r4[9 + c], r3[6 + c]) &&
                     all_zero(l4[c]) && all_close(l4[3 + c], r3[c]) &&
                     all_close(l4[6 + c], r3[3 + c]) && all_close(l4[9 + c], r3[6 + c]);
            }
            expect(ok, "coulomb, 1st derivatives: 12 sets, those of the unit shell are zero");
        }
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 2 && LIBINT2_DERIV_ERI3_ORDER >= 2
        {
            Engine f4 = four(2);
            Engine f3 = three(2);
            const auto r3 = sets_of(f3.compute(x, y, z), n);
            const auto r4 = sets_of(f4.compute(x, unit, y, z), n);
            bool ok = r3.size() == 45 && r4.size() == 78;
            std::size_t t = 0;
            for (std::size_t P = 0; ok && P < 12; ++P) {
                for (std::size_t Q = P; ok && Q < 12; ++Q, ++t) {
                    if ((P >= 3 && P < 6) || (Q >= 3 && Q < 6)) {
                        ok = all_zero(r4[t]);
                        continue;
                    }
                    const std::size_t p = P < 3 ? P : P - 3;
                    const std::size_t q = Q < 3 ? Q : Q - 3;
                    ok = all_close(r4[t], r3[p * (17 - p) / 2 + q], 1e-11);
                }
            }
            expect(ok, "coulomb, 2nd derivatives: 78 sets, those of the unit shell are zero");
        }
#endif
    }
}

}  // namespace libint2_api_test
