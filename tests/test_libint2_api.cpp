// SPDX-License-Identifier: Apache-2.0
//
// libint2 API conformance test.
//
// This file is written against libint2's public C++ API only (<libint2.hpp>
// and the <libint2/...> headers, namespace libint2) and is built twice:
//
//   * test_libint2_api            against libaoint's compatibility shim
//                                 (include/libaoint/compat), always;
//   * test_libint2_api_reference  against the real libint2, when one is
//                                 installed.
//
// The second build is what makes this a conformance test: it shows that
// every snippet below is valid libint2 code and that every expected value is
// libint2's behaviour, not libaoint's.  Expected values are therefore either
// closed formulas or numbers printed by libint2 2.13.1.
//
// The shim defines LIBAOINT_LIBINT2_COMPAT.  Parts of the API that the shim
// does not provide yet are compiled for the real libint2 only and recorded
// with gap(); the list printed at the end is the list of known gaps.  When a
// gap is closed, move its snippet out of the `#if !SHIM` block.


#include "test_libint2_api_common.hpp"

namespace libint2_api_test {

namespace {

int g_checked = 0;
int g_failed = 0;
std::vector<std::string> g_gaps;

}  // namespace

void expect(bool cond, const std::string& what)
{
    ++g_checked;
    if (!cond) {
        ++g_failed;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void gap(const std::string& what) { g_gaps.push_back(what); }

void section(const char* name) { std::printf("%s\n", name); }

namespace {

// ---------------------------------------------------------------------------
void check_macros()
{
    section("configuration macros");
    const std::string version = LIBINT_VERSION;
    expect(version == std::to_string(LIBINT_MAJOR_VERSION) + "." +
                          std::to_string(LIBINT_MINOR_VERSION) + "." +
                          std::to_string(LIBINT_MICRO_VERSION),
           "LIBINT_VERSION is MAJOR.MINOR.MICRO");
    expect(LIBINT_MAJOR_VERSION == 2 && LIBINT_MINOR_VERSION >= 8, "libint2 API >= 2.8");
    static_assert(std::is_same<LIBINT2_REALTYPE, double>::value, "LIBINT2_REALTYPE");
    expect(LIBINT2_MAX_VECLEN == 1, "LIBINT2_MAX_VECLEN");
    expect(std::string(LIBINT_AM2SYMBOL) == "spdfghiklmnoqrtuvwxyz", "LIBINT_AM2SYMBOL");
    expect(LIBINT_CGSHELL_ORDERING == LIBINT_CGSHELL_ORDERING_STANDARD &&
               LIBINT2_CGSHELL_ORDERING == LIBINT_CGSHELL_ORDERING,
           "Cartesian functions in the standard (CCA) order");
    expect(LIBINT_SHGSHELL_ORDERING == LIBINT_SHGSHELL_ORDERING_STANDARD,
           "solid harmonics in the standard order by default");
    expect(LIBINT2_SUPPORT_ONEBODY == 1 && LIBINT2_SUPPORT_ERI == 1 && LIBINT2_SUPPORT_ERI3 == 1 &&
               LIBINT2_SUPPORT_ERI2 == 1,
           "LIBINT2_SUPPORT_{ONEBODY,ERI,ERI3,ERI2}");
    expect(LIBINT2_MAX_DERIV_ORDER >= LIBINT2_DERIV_ERI_ORDER &&
               LIBINT2_MAX_DERIV_ORDER >= LIBINT2_DERIV_ERI3_ORDER &&
               LIBINT2_MAX_DERIV_ORDER >= LIBINT2_DERIV_ERI2_ORDER &&
               LIBINT2_MAX_DERIV_ORDER >= LIBINT2_DERIV_ONEBODY_ORDER,
           "LIBINT2_MAX_DERIV_ORDER bounds the per-class derivative orders");
    expect(LIBINT_MAX_AM == LIBINT2_MAX_AM && LIBINT2_MAX_AM_default == LIBINT2_MAX_AM,
           "LIBINT_MAX_AM == LIBINT2_MAX_AM == LIBINT2_MAX_AM_default");
    expect(LIBINT_MULTIPOLE_MAX_ORDER >= 0, "LIBINT_MULTIPOLE_MAX_ORDER");

    // The angular-momentum macros are the engine's actual limits.  libint2
    // 2.13 reports the first unsupported value as lmax_limit(), 2.14 the
    // largest supported one.
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    struct Case {
        const char* task;
        Operator oper;
        BraKet braket;
        int deriv;
        int lmax;
    };
    std::vector<Case> cases{
        {"eri", Operator::coulomb, BraKet::xx_xx, 0, LIBINT2_MAX_AM_eri},
        {"3eri", Operator::coulomb, BraKet::xs_xx, 0, LIBINT2_MAX_AM_3eri},
        {"2eri", Operator::coulomb, BraKet::xs_xs, 0, LIBINT2_MAX_AM_2eri},
        {"overlap", Operator::overlap, BraKet::x_x, 0, LIBINT2_MAX_AM_overlap},
        {"kinetic", Operator::kinetic, BraKet::x_x, 0, LIBINT2_MAX_AM_kinetic},
        {"elecpot", Operator::nuclear, BraKet::x_x, 0, LIBINT2_MAX_AM_elecpot},
#if LIBINT2_DERIV_ERI_ORDER >= 1
        {"eri1", Operator::coulomb, BraKet::xx_xx, 1, LIBINT2_MAX_AM_eri1},
#endif
#if LIBINT2_DERIV_ERI3_ORDER >= 1
        {"3eri1", Operator::coulomb, BraKet::xs_xx, 1, LIBINT2_MAX_AM_3eri1},
#endif
#if LIBINT2_DERIV_ERI2_ORDER >= 1
        {"2eri1", Operator::coulomb, BraKet::xs_xs, 1, LIBINT2_MAX_AM_2eri1},
#endif
#if LIBINT2_DERIV_ONEBODY_ORDER >= 1
        {"overlap1", Operator::overlap, BraKet::x_x, 1, LIBINT2_MAX_AM_overlap1},
        {"kinetic1", Operator::kinetic, BraKet::x_x, 1, LIBINT2_MAX_AM_kinetic1},
        {"elecpot1", Operator::nuclear, BraKet::x_x, 1, LIBINT2_MAX_AM_elecpot1},
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 2
        {"eri2", Operator::coulomb, BraKet::xx_xx, 2, LIBINT2_MAX_AM_eri2},
#endif
#if LIBINT2_DERIV_ERI3_ORDER >= 2
        {"3eri2", Operator::coulomb, BraKet::xs_xx, 2, LIBINT2_MAX_AM_3eri2},
#endif
#if LIBINT2_DERIV_ERI2_ORDER >= 2
        {"2eri2", Operator::coulomb, BraKet::xs_xs, 2, LIBINT2_MAX_AM_2eri2},
#endif
#if LIBINT2_DERIV_ONEBODY_ORDER >= 2
        {"overlap2", Operator::overlap, BraKet::x_x, 2, LIBINT2_MAX_AM_overlap2},
        {"kinetic2", Operator::kinetic, BraKet::x_x, 2, LIBINT2_MAX_AM_kinetic2},
        {"elecpot2", Operator::nuclear, BraKet::x_x, 2, LIBINT2_MAX_AM_elecpot2},
#endif
    };
    for (const auto& c : cases) {
        const std::string task = c.task;
        bool ok = true;
        try {
            Engine e(c.oper, 1, c.lmax, c.deriv, kEps, libint2::default_params(c.oper), c.braket);
            ok = static_cast<int>(e.max_l()) == c.lmax;
        } catch (...) {
            ok = false;
        }
        expect(ok, "Engine accepts max_l = LIBINT2_MAX_AM_" + task);
        bool thrown = false;
        try {
            Engine e(c.oper, 1, c.lmax + 1, c.deriv, kEps, libint2::default_params(c.oper),
                     c.braket);
        } catch (const Engine::lmax_exceeded& ex) {
            thrown = std::string(ex.task_name()) == task &&
                     ex.lmax_requested() == static_cast<std::size_t>(c.lmax + 1) &&
                     ex.lmax_limit() == static_cast<std::size_t>(API_2_14 ? c.lmax : c.lmax + 1);
        } catch (...) {
        }
        expect(thrown, "max_l = LIBINT2_MAX_AM_" + task +
                           " + 1 throws lmax_exceeded (task name, limit, requested)");
    }
    expect(throws<std::logic_error>([] { Engine e(Operator::coulomb, 1, LIBINT2_MAX_AM_eri + 1); }),
           "lmax_exceeded is a std::logic_error");

    // iteration macros of the standard orderings
    {
        std::vector<std::array<int, 3>> order;
        int i, j, k;
        FOR_CART(i, j, k, 2)
        order.push_back({i, j, k});
        END_FOR_CART
        const std::vector<std::array<int, 3>> cca{{2, 0, 0}, {1, 1, 0}, {1, 0, 1},
                                                  {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
        bool index_ok = true;
        for (std::size_t n = 0; n < order.size(); ++n) {
            index_ok = index_ok && libint2::INT_CARTINDEX(2, order[n][0], order[n][1]) ==
                                       static_cast<int>(n);
        }
        expect(order == cca && index_ok && libint2::INT_NCART(2) == 6 && libint2::INT_NCART(5) == 21,
               "FOR_CART / INT_CARTINDEX / INT_NCART (xx, xy, xz, yy, yz, zz)");
        expect(libint2::INT_NCART_DEC(2, 6) == 3 && libint2::INT_NCART_INC(2, 6) == 10,
               "INT_NCART_DEC / INT_NCART_INC");
        // old code calls these without the namespace (deprecated in libint2)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        expect(::INT_NCART(3) == 10 && ::INT_CARTINDEX(2, 0, 1) == 4 && ::INT_NCART_DEC(2, 6) == 3 &&
                   ::INT_NCART_INC(2, 6) == 10 && libint2::INT_SOLIDHARMINDEX(3, -3) == 0,
               "INT_NCART, INT_CARTINDEX, ... at global scope; 2-argument INT_SOLIDHARMINDEX");
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        std::vector<int> ms;
        int m;
        FOR_SOLIDHARM(3, m)
        ms.push_back(m);
        END_FOR_SOLIDHARM
        expect(ms == std::vector<int>({-3, -2, -1, 0, 1, 2, 3}) &&
                   libint2::INT_SOLIDHARMINDEX_STANDARD(3, -3) == 0 &&
                   libint2::INT_SOLIDHARMINDEX_STANDARD(3, 2) == 5,
               "FOR_SOLIDHARM / INT_SOLIDHARMINDEX_STANDARD (m = -l..l)");
        std::vector<int> gs;
        FOR_SOLIDHARM_GAUSSIAN(2, m)
        gs.push_back(m);
        END_FOR_SOLIDHARM
        expect(gs == std::vector<int>({0, 1, -1, 2, -2}) &&
                   libint2::INT_SOLIDHARMINDEX_GAUSSIAN(2, -1) == 2 &&
                   libint2::INT_SOLIDHARMINDEX_GAUSSIAN(2, 2) == 3 &&
                   libint2::INT_SOLIDHARMINDEX(libint2::SHGShellOrdering_Standard, 2, -2) == 0 &&
                   libint2::INT_SOLIDHARMINDEX(libint2::SHGShellOrdering_Gaussian, 2, -2) == 4,
               "FOR_SOLIDHARM_GAUSSIAN / INT_SOLIDHARMINDEX_GAUSSIAN (m = 0, 1, -1, ...)");
    }
}

// ---------------------------------------------------------------------------
void check_enums_and_traits()
{
    section("Operator, BraKet, operator_traits");
    using libint2::BraKet;
    using libint2::Operator;
    using libint2::operator_traits;

    // Integer values are part of the API: client code stores them and indexes
    // tables with them (see Engine::compute2_ptrs()).
    const std::vector<std::pair<Operator, int>> values{
        {Operator::overlap, 0},       {Operator::kinetic, 1},         {Operator::nuclear, 2},
        {Operator::erf_nuclear, 3},   {Operator::erfc_nuclear, 4},    {Operator::erfx_nuclear, 5},
        {Operator::emultipole1, 6},   {Operator::emultipole2, 7},     {Operator::emultipole3, 8},
        {Operator::sphemultipole, 9}, {Operator::opVop, 10},          {Operator::delta, 11},
        {Operator::coulomb, 12},      {Operator::cgtg, 13},           {Operator::cgtg_x_coulomb, 14},
        {Operator::delcgtg2, 15},     {Operator::r12, 16},            {Operator::erf_coulomb, 17},
        {Operator::erfc_coulomb, 18}, {Operator::erfx_coulomb, 19},   {Operator::stg, 20},
        {Operator::stg_x_coulomb, 21}, {Operator::invalid, -1}};
#if API_2_14
    // renumbered in 2.14 (operators were inserted); not part of its API
    std::printf("  [skip] Operator integer values (libint2 2.13)\n");
    (void)values;
#else
    bool ok = true;
    for (const auto& v : values) ok = ok && static_cast<int>(v.first) == v.second;
    expect(ok, "Operator integer values (libint2 2.13)");
#endif
    expect(Operator::r12_m1 == Operator::coulomb && Operator::r12_1 == Operator::r12 &&
               Operator::yukawa == Operator::stg_x_coulomb,
           "Operator aliases r12_m1, r12_1, yukawa");
#if API_2_14
    // 2.14 has more 1- and 2-body operators; the ranges stay adjacent
    expect(Operator::first_1body_oper == Operator::overlap &&
               Operator::last_1body_oper >= Operator::opVop &&
               static_cast<int>(Operator::last_1body_oper) + 1 ==
                   static_cast<int>(Operator::first_2body_oper) &&
               Operator::first_2body_oper == Operator::delta &&
               Operator::last_2body_oper >= Operator::stg_x_coulomb &&
               Operator::first_oper == Operator::overlap &&
               Operator::last_oper == Operator::last_2body_oper,
           "Operator range markers");
#else
    expect(Operator::first_1body_oper == Operator::overlap &&
               Operator::last_1body_oper == Operator::opVop &&
               Operator::first_2body_oper == Operator::delta &&
               Operator::last_2body_oper == Operator::stg_x_coulomb &&
               Operator::first_oper == Operator::overlap &&
               Operator::last_oper == Operator::stg_x_coulomb,
           "Operator range markers");
#endif
    expect(static_cast<int>(BraKet::x_x) == 0 && static_cast<int>(BraKet::xx_xx) == 1 &&
               static_cast<int>(BraKet::xs_xx) == 2 && static_cast<int>(BraKet::xx_xs) == 3 &&
               static_cast<int>(BraKet::xs_xs) == 4 && static_cast<int>(BraKet::invalid) == -1 &&
               BraKet::first_2body_braket == BraKet::xx_xx &&
               BraKet::last_2body_braket == BraKet::xs_xs,
           "BraKet integer values and range markers");

    static_assert(libint2::rank(Operator::kinetic) == 1 && libint2::rank(Operator::opVop) == 1 &&
                      libint2::rank(Operator::delta) == 2 && libint2::rank(Operator::yukawa) == 2,
                  "rank(Operator) is constexpr");
    static_assert(libint2::rank(BraKet::x_x) == 2 && libint2::rank(BraKet::xs_xs) == 2 &&
                      libint2::rank(BraKet::xs_xx) == 3 && libint2::rank(BraKet::xx_xs) == 3 &&
                      libint2::rank(BraKet::xx_xx) == 4,
                  "rank(BraKet) is constexpr");
    static_assert(libint2::default_braket(Operator::overlap) == BraKet::x_x &&
                      libint2::default_braket(Operator::coulomb) == BraKet::xx_xx,
                  "default_braket is constexpr");
    static_assert(libint2::num_geometrical_derivatives(4, 0) == 1 &&
                      libint2::num_geometrical_derivatives(4, 1) == 12 &&
                      libint2::num_geometrical_derivatives(4, 2) == 78 &&
                      libint2::num_geometrical_derivatives(3, 2) == 45,
                  "num_geometrical_derivatives is constexpr");
    expect(throws<std::logic_error>([] {
               volatile Operator o = Operator::invalid;
               (void)libint2::rank(o);
           }) &&
               throws<std::logic_error>([] {
                   volatile BraKet b = BraKet::invalid;
                   (void)libint2::rank(b);
               }),
           "rank() of an invalid operator / braket throws std::logic_error");
    constexpr std::size_t nopers_2body_expected =
        API_2_14 ? static_cast<std::size_t>(static_cast<int>(Operator::last_2body_oper) -
                                            static_cast<int>(Operator::first_2body_oper) + 1)
                 : 11;
    expect(libint2::nopers_2body == nopers_2body_expected && libint2::nbrakets_2body == 4 &&
               libint2::nderivorders_2body == LIBINT2_MAX_DERIV_ORDER + 1,
           "nopers_2body, nbrakets_2body, nderivorders_2body");

    // scalar types
    static_assert(std::is_same<libint2::value_type, double>::value &&
                      std::is_same<libint2::scalar_type, double>::value &&
                      std::is_same<libint2::Engine::target_ptr_vec::value_type, const double*>::value,
                  "value_type / scalar_type");

    // parameter types of the operators
    using charges_t = std::vector<std::pair<double, std::array<double, 3>>>;
    static_assert(std::is_same<operator_traits<Operator::nuclear>::oper_params_type, charges_t>::value &&
                      std::is_same<operator_traits<Operator::opVop>::oper_params_type, charges_t>::value,
                  "nuclear / opVop take point charges");
    static_assert(
        std::is_same<operator_traits<Operator::erf_nuclear>::oper_params_type,
                     std::tuple<double, charges_t>>::value &&
            std::is_same<operator_traits<Operator::erfc_nuclear>::oper_params_type,
                         std::tuple<double, charges_t>>::value &&
            std::is_same<operator_traits<Operator::erfx_nuclear>::oper_params_type,
                         std::tuple<std::array<double, 3>, charges_t>>::value,
        "erf / erfc / erfx_nuclear take (attenuation, point charges)");
    static_assert(
        std::is_same<operator_traits<Operator::emultipole1>::oper_params_type, std::array<double, 3>>::value &&
            std::is_same<operator_traits<Operator::emultipole3>::oper_params_type,
                         std::array<double, 3>>::value &&
            std::is_same<operator_traits<Operator::sphemultipole>::oper_params_type,
                         std::array<double, 3>>::value,
        "multipoles take the origin");
    static_assert(
        std::is_same<operator_traits<Operator::erf_coulomb>::oper_params_type, double>::value &&
            std::is_same<operator_traits<Operator::erfc_coulomb>::oper_params_type, double>::value &&
            std::is_same<operator_traits<Operator::stg>::oper_params_type, double>::value &&
            std::is_same<operator_traits<Operator::yukawa>::oper_params_type, double>::value &&
            std::is_same<operator_traits<Operator::erfx_coulomb>::oper_params_type,
                         std::array<double, 3>>::value,
        "erf / erfc / stg / yukawa take a number, erfx_coulomb three");
    static_assert(
        std::is_same<operator_traits<Operator::cgtg>::oper_params_type,
                     libint2::ContractedGaussianGeminal>::value &&
            std::is_same<operator_traits<Operator::cgtg_x_coulomb>::oper_params_type,
                         libint2::ContractedGaussianGeminal>::value &&
            std::is_same<operator_traits<Operator::delcgtg2>::oper_params_type,
                         libint2::ContractedGaussianGeminal>::value &&
            std::is_same<libint2::ContractedGaussianGeminal, std::vector<std::pair<double, double>>>::value,
        "Gaussian geminal operators take a ContractedGaussianGeminal");
    static_assert(std::is_empty<operator_traits<Operator::coulomb>::oper_params_type>::value &&
                      std::is_empty<operator_traits<Operator::overlap>::oper_params_type>::value,
                  "operators without parameters have an empty parameter type");
    expect(operator_traits<Operator::overlap>::nopers == 1 &&
               operator_traits<Operator::emultipole1>::nopers == 4 &&
               operator_traits<Operator::emultipole2>::nopers == 10 &&
               operator_traits<Operator::emultipole3>::nopers == 20 &&
               operator_traits<Operator::sphemultipole>::nopers ==
                   (LIBINT_MULTIPOLE_MAX_ORDER + 1) * (LIBINT_MULTIPOLE_MAX_ORDER + 1) &&
               operator_traits<Operator::opVop>::nopers == 4 &&
               operator_traits<Operator::coulomb>::nopers == 1,
           "operator_traits<>::nopers");
    expect(operator_traits<Operator::opVop>::intrinsic_deriv_order == 2 &&
               operator_traits<Operator::nuclear>::intrinsic_deriv_order == 0,
           "operator_traits<>::intrinsic_deriv_order");
    expect(operator_traits<Operator::erf_coulomb>::default_params() == 0.0 &&
               operator_traits<Operator::nuclear>::default_params().empty() &&
               operator_traits<Operator::emultipole1>::default_params() ==
                   std::array<double, 3>{{0.0, 0.0, 0.0}} &&
               std::get<0>(operator_traits<Operator::erf_nuclear>::default_params()) == 0.0,
           "operator_traits<>::default_params()");

    // the run-time form returns libint2::any
    const libint2::any pc = libint2::default_params(Operator::coulomb);
    const libint2::any pe = libint2::default_params(Operator::erf_coulomb);
    const libint2::any pn = libint2::default_params(Operator::nuclear);
    expect(libint2::any_cast<operator_traits<Operator::coulomb>::oper_params_type>(&pc) != nullptr &&
               libint2::any_cast<double>(pe) == 0.0 && libint2::any_cast<charges_t>(pn).empty() &&
               throws<libint2::bad_any_cast>([&] { (void)libint2::any_cast<double>(pn); }),
           "default_params(Operator) returns libint2::any");
}

// ---------------------------------------------------------------------------
void check_shell()
{
    section("Shell");
    using libint2::Shell;
    const Shell d{{0.8, 0.25}, {{2, true, {0.6, 0.5}}}, {{0.0, 1.4, 0.3}}};
    expect(d.size() == 5 && d.cartesian_size() == 6 && d.nprim() == 2 && d.ncontr() == 1 &&
               d.contr[0].size() == 5 && d.contr[0].cartesian_size() == 6 && d.contr[0].l == 2 &&
               d.contr[0].pure && d.alpha.size() == 2 && d.O[1] == 1.4,
           "sizes and members");
    // normalization is embedded in the coefficients (numbers from libint2 2.13.1)
    expect(close(d.contr[0].coeff[0], 0.684830695321, 1e-11) &&
               close(d.contr[0].coeff[1], 0.074540020841, 1e-11) &&
               close(d.coeff_normalized(0, 0), 0.614845904473, 1e-11) &&
               close(d.coeff_normalized(0, 1), 0.512371587061, 1e-11),
           "coefficients include the normalization; coeff_normalized()");
    expect(close(d.max_ln_coeff[0], -0.378583631385, 1e-11) &&
               close(d.max_ln_coeff[1], -2.596419105338, 1e-11),
           "max_ln_coeff");
    // contraction with unit norm: sum_pq c_p c_q S_pq = 1
    double norm2 = 0;
    for (std::size_t p = 0; p < 2; ++p)
        for (std::size_t q = 0; q < 2; ++q)
            norm2 += d.coeff_normalized(0, p) * d.coeff_normalized(0, q) *
                     std::pow(2 * std::sqrt(d.alpha[p] * d.alpha[q]) / (d.alpha[p] + d.alpha[q]), 3.5);
    expect(close(norm2, 1.0, 1e-14), "contractions are normalized to 1");

    const Shell prim = d.extract_primitive(1);
    const Shell raw = d.extract_primitive(1, false);
    expect(prim.nprim() == 1 && prim.alpha[0] == 0.25 && prim.contr[0].l == 2 && prim.contr[0].pure &&
               prim.O == d.O && close(prim.contr[0].coeff[0], 0.145480394938, 1e-11) &&
               close(prim.coeff_normalized(0, 0), 1.0, 1e-14) && raw.contr[0].coeff[0] == 1.0,
           "extract_primitive()");

    const Shell not_embedded{{0.8, 0.25}, {{2, true, {0.6, 0.5}}}, {{0.0, 1.4, 0.3}}, false};
    expect(not_embedded.contr[0].coeff[0] == 0.6 && not_embedded.contr[0].coeff[1] == 0.5,
           "embed_normalization_into_coefficients = false keeps the coefficients");

    const Shell& unit = Shell::unit();
    expect(unit.alpha.size() == 1 && unit.alpha[0] == 0.0 && unit.contr.size() == 1 &&
               unit.contr[0].l == 0 && !unit.contr[0].pure && unit.contr[0].coeff[0] == 1.0 &&
               unit.max_ln_coeff[0] == 0.0 && unit.O == std::array<double, 3>{{0.0, 0.0, 0.0}},
           "Shell::unit()");

    Shell moved = d;
    moved.move({{1.0, 2.0, 3.0}});
    expect(moved != d && moved.O[2] == 3.0 && Shell(d) == d && !(d.contr[0] != d.contr[0]),
           "move(), operator== / !=");

    std::string symbols;
    for (std::size_t l = 0; l <= 20; ++l) symbols += Shell::am_symbol(l);
    bool roundtrip = symbols == "spdfghiklmnoqrtuvwxyz";
    for (std::size_t l = 0; l <= 20; ++l) {
        roundtrip = roundtrip && Shell::am_symbol_to_l(symbols[l]) == l &&
                    Shell::am_symbol_to_l(static_cast<char>(std::toupper(symbols[l]))) == l;
    }
    expect(roundtrip, "am_symbol / am_symbol_to_l for l = 0..20 (..., i, k, l, m, ...)");
    expect(throws<std::invalid_argument>([] { (void)Shell::am_symbol_to_l('j'); }) &&
               throws<std::invalid_argument>([] { (void)Shell::am_symbol_to_l('?'); }),
           "am_symbol_to_l rejects 'j' and non-letters");

    // the flag is returned as it is after the call
    const bool was = Shell::do_enforce_unit_normalization();
    const bool off = Shell::do_enforce_unit_normalization(false);
    const Shell unnormalized{{0.8, 0.25}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}};
    const bool on = Shell::do_enforce_unit_normalization(true);
    const Shell normalized{{0.8, 0.25}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}};
    expect(was && !off && on && Shell::do_enforce_unit_normalization() &&
               close(unnormalized.coeff_normalized(0, 0), 0.6, 1e-14) &&
               !close(normalized.coeff_normalized(0, 0), 0.6, 1e-3),
           "do_enforce_unit_normalization() returns and applies the new setting");

    std::ostringstream os;
    os << d;
    expect(!os.str().empty(), "operator<<(std::ostream&, Shell)");

    libint2::svector<double> sv{1.0, 2.0};
    expect(sv.size() == 2, "svector");
}

// ---------------------------------------------------------------------------
void check_math()
{
    section("libint2::math");
    namespace math = libint2::math;
    expect(math::fac[0] == 1 && math::fac[5] == 120 && math::fac[20] == 2432902008176640000LL &&
               math::fac.size() == 21,
           "math::fac");
    expect(math::df_Kminus1[0] == 1 && math::df_Kminus1[1] == 1 && math::df_Kminus1[2] == 1 &&
               math::df_Kminus1[7] == 48 && math::df_Kminus1[8] == 105 &&
               math::df_Kminus1.size() == 35,
           "math::df_Kminus1 ((k-1)!!)");
    expect(math::fac_int(6) == 720 && math::df_Kminus1_int(6) == 15 && math::bc_int(7, 3) == 35 &&
               math::fac_real<double>(5) == 120.0 && math::df_Kminus1_real<double>(8) == 105.0 &&
               math::bc_real<double>(7, 3) == 35.0,
           "fac_int, df_Kminus1_int, bc_int and the _real forms");
    expect(close(math::fac_real<double>(22), 1.12400072777760768e+21, 1e-15) &&
               close(math::df_Kminus1_real<double>(40), 3.19830986772877752e+23, 1e-15),
           "fac_real / df_Kminus1_real beyond the integer tables");
}

// ---------------------------------------------------------------------------
void check_shellpair()
{
    section("ShellPair, ScreeningMethod");
    using libint2::ScreeningMethod;
    using libint2::Shell;
    using libint2::ShellPair;
    expect(static_cast<int>(ScreeningMethod::Original) == 0x0001 &&
               static_cast<int>(ScreeningMethod::Conservative) == 0x0010 &&
               static_cast<int>(ScreeningMethod::Schwarz) == 0x0100 &&
               static_cast<int>(ScreeningMethod::SchwarzInf) == 0x1000 &&
               static_cast<int>(ScreeningMethod::Invalid) == 0,
           "ScreeningMethod values");
    expect(libint2::default_screening_method() == ScreeningMethod::Original,
           "default_screening_method() is Original");
    libint2::default_screening_method(ScreeningMethod::Conservative);
    const bool changed = libint2::default_screening_method() == ScreeningMethod::Conservative &&
                         libint2::Engine(libint2::Operator::coulomb, 1, 0).screening_method() ==
                             ScreeningMethod::Conservative;
    libint2::default_screening_method(ScreeningMethod::Original);
    expect(changed && libint2::default_screening_method() == ScreeningMethod::Original,
           "default_screening_method(method) sets the default of new engines");

    const Shell p{{1.1, 0.3}, {{1, false, {0.4, 0.7}}}, {{0.3, -0.2, 0.9}}};
    const Shell d{{0.8, 0.25}, {{2, true, {0.6, 0.5}}}, {{0.0, 1.4, 0.3}}};
    const double ln_prec = std::log(1e-12);

    // numbers printed by libint2 2.13.1 for this pair
    const double K[4] = {7.722297251860e-01, 2.373185645959e+00, 2.788345739463e+00,
                         7.133973718079e+00};
    const double oog[4] = {0.526315789474, 0.740740740741, 0.909090909091, 1.818181818182};
    const double P[4][3] = {{0.1736842105, 0.4736842105, 0.6473684211},
                            {0.2444444444, 0.0962962963, 0.7888888889},
                            {0.0818181818, 0.9636363636, 0.4636363636},
                            {0.1636363636, 0.5272727273, 0.6272727273}};
    const double ln_scr_original[4] = {-2.211190779359, -3.648069138303, -2.538300731156,
                                       -4.509863477837};
    const double ln_scr_conservative[4] = {0.310735643180, -0.784393422042, 0.937386038898,
                                           1.738412014457};
    const double nonsph[4] = {5.780621081790e-01, 8.128842148047e-01, 1.502629601803e+00,
                              1.202103681443e+01};
    const double ln_scr_schwarz[4] = {-0.817085516201, -1.936308701487, -1.188426277869,
                                      -2.713114571263};

    auto common_ok = [&](const ShellPair& sp) {
        bool ok = sp.primpairs.size() == 4 && close(sp.AB[0], 0.3) && close(sp.AB[1], -1.6) &&
                  close(sp.AB[2], 0.6) && sp.ln_prec == ln_prec;
        for (std::size_t i = 0; ok && i < 4; ++i) {
            const auto& pp = sp.primpairs[i];
            ok = pp.p1 == static_cast<int>(i / 2) && pp.p2 == static_cast<int>(i % 2) &&
                 close(pp.K, K[i], 1e-11) && close(pp.one_over_gamma, oog[i], 1e-11) &&
                 close(pp.P[0], P[i][0], 1e-9) && close(pp.P[1], P[i][1], 1e-9) &&
                 close(pp.P[2], P[i][2], 1e-9);
        }
        return ok;
    };
    {
        const ShellPair sp(p, d, ln_prec);
        bool ok = common_ok(sp) && sp.screening_method_ == ScreeningMethod::Original;
        for (std::size_t i = 0; ok && i < 4; ++i) {
            ok = close(sp.primpairs[i].ln_scr, ln_scr_original[i], 1e-11) &&
                 sp.primpairs[i].nonsph_screen_fac == 0.0;
        }
        expect(ok, "ShellPair(s1, s2, ln_prec): Original screening data");
    }
    {
        const ShellPair sp(p, d, ln_prec, ScreeningMethod::Conservative);
        bool ok = common_ok(sp) && sp.screening_method_ == ScreeningMethod::Conservative;
        for (std::size_t i = 0; ok && i < 4; ++i) {
            ok = close(sp.primpairs[i].ln_scr, ln_scr_conservative[i], 1e-11) &&
                 close(sp.primpairs[i].nonsph_screen_fac, nonsph[i], 1e-11);
        }
        expect(ok, "ShellPair(..., ScreeningMethod::Conservative)");
    }
    {
        const ShellPair sp(p, d, ln_prec, ScreeningMethod::SchwarzInf,
                           [](const Shell&, std::size_t p1, const Shell&, std::size_t p2) {
                               return 0.25 * static_cast<double>(1 + p1 + 2 * p2);
                           });
        bool ok = common_ok(sp) && sp.screening_method_ == ScreeningMethod::SchwarzInf;
        for (std::size_t i = 0; ok && i < 4; ++i) {
            ok = close(sp.primpairs[i].ln_scr, ln_scr_schwarz[i], 1e-11) &&
                 sp.primpairs[i].nonsph_screen_fac == 0.0;
        }
        expect(ok, "ShellPair(..., ScreeningMethod::SchwarzInf, evaluator)");
    }
    {
        // pairs below the threshold are dropped: only the most diffuse pair survives
        const ShellPair loose(p, d, -2.3);
        ShellPair none(p, d, 0.0);
        const bool dropped = loose.primpairs.size() == 1 && loose.primpairs[0].p1 == 0 &&
                             loose.primpairs[0].p2 == 0 && none.primpairs.empty();
        none.init(p, d, ln_prec, ScreeningMethod::Conservative);
        expect(dropped && none.primpairs.size() == 4, "screened primitive pairs are dropped; init()");
    }
    {
        ShellPair def;
        const bool def_ok = def.primpairs.empty() &&
                            def.ln_prec == std::numeric_limits<double>::lowest() &&
                            def.screening_method_ == ScreeningMethod::Invalid && def.AB[0] == 0.0;
        ShellPair sized(std::size_t(3));
        const bool reserved = sized.primpairs.empty() && sized.primpairs.capacity() >= 9;
        sized.resize(4);
        const bool resized = sized.primpairs.size() == 16;
        ShellPair sp(p, d, ln_prec);
        sp.reset();
        expect(def_ok && reserved && resized && sp.primpairs.empty() &&
                   sp.ln_prec == std::numeric_limits<double>::lowest() &&
                   sp.screening_method_ == ScreeningMethod::Invalid,
               "ShellPair(), ShellPair(max_nprim), resize(), reset()");
    }
}

// ---------------------------------------------------------------------------
void check_atoms()
{
    section("Atom, read_dotxyz, constants, elements");
    using libint2::Atom;
    const Atom o{8, 0.0, 0.0, 0.0};
    expect(o.atomic_number == 8 && o == Atom{8, 0.0, 0.0, 0.0} && !(o == Atom{8, 0.0, 0.0, 0.1}),
           "Atom aggregate, operator==");
    namespace constants = libint2::constants;
    expect(constants::codata_2018::bohr_to_angstrom == 0.529177210903 &&
               constants::codata_2014::bohr_to_angstrom == 0.52917721067 &&
               constants::codata_2010::bohr_to_angstrom == 0.52917721092 &&
               constants::codata_2022::bohr_to_angstrom == 0.529177210544 &&
               close(constants::codata_2018::angstrom_to_bohr * constants::codata_2018::bohr_to_angstrom,
                     1.0, 1e-15),
           "constants::codata_20xx");
    {
        std::istringstream xyz("3\nwater\nO 0 0 0\nH 0 0.757 0.587\nh 0 -0.757 0.587\n");
        const std::vector<Atom> atoms = libint2::read_dotxyz(xyz);
        expect(atoms.size() == 3 && atoms[0].atomic_number == 8 && atoms[2].atomic_number == 1 &&
                   close(atoms[1].y, 1.430522676341708, 1e-15) && atoms[2].y == -atoms[1].y,
               "read_dotxyz (Angstrom -> Bohr with CODATA 2018, case-insensitive symbols)");
        std::istringstream xyz2("1\n\nNe 1 2 3\n");
        const auto atoms2 = libint2::read_dotxyz(xyz2, 0.5);
        expect(atoms2.size() == 1 && atoms2[0].atomic_number == 10 && atoms2[0].x == 2.0 &&
                   atoms2[0].z == 6.0,
               "read_dotxyz with an explicit conversion factor");
        std::istringstream bad("1\n\nQq 1 2 3\n");
        expect(throws<std::logic_error>([&] { (void)libint2::read_dotxyz(bad); }),
               "read_dotxyz rejects unknown elements with std::logic_error");
        const auto q = libint2::make_point_charges(atoms);
        expect(q.size() == 3 && q[0].first == 8.0 && q[1].first == 1.0 &&
                   q[1].second == std::array<double, 3>{{atoms[1].x, atoms[1].y, atoms[1].z}},
               "make_point_charges");
    }
    {
        const auto& info = libint2::chemistry::get_element_info();
        bool ok = info.size() == 118;
        for (std::size_t i = 0; ok && i < info.size(); ++i) ok = info[i].Z == i + 1;
        expect(ok && info[0].symbol == "H" && info[0].name == "hydrogen" && info[7].symbol == "O" &&
                   info[25].symbol == "Fe" && info[25].name == "iron" && info[117].symbol == "Og",
               "chemistry::get_element_info()");
        // lower-case English names, in the American spelling
        expect(info[12].name == "aluminum" && info[54].name == "cesium" &&
                   info[15].name == "sulfur" && info[117].name == "oganesson",
               "chemistry::get_element_info(): names (aluminum, cesium, sulfur)");
    }
    {
        // the unit cell vectors are lines labelled AA, BB, CC among the atoms
        std::istringstream xyz("2\n\nHe 0 0 0\naa 2 0 0\nBB 0 3 0\nNe 1 1 1\nCc 0.5 0 4\n");
        const std::tuple<std::vector<Atom>, std::array<std::array<double, 3>, 3>> cell =
            libint2::read_dotxyz_pbc(xyz);
        const double b = libint2::constants::codata_2018::angstrom_to_bohr;
        const auto& atoms = std::get<0>(cell);
        const auto& abc = std::get<1>(cell);
        expect(atoms.size() == 2 && atoms[0].atomic_number == 2 && atoms[1].atomic_number == 10 &&
                   close(atoms[1].z, b) && close(abc[0][0], 2 * b) && abc[0][1] == 0.0 &&
                   close(abc[1][1], 3 * b) && close(abc[2][0], 0.5 * b) && close(abc[2][2], 4 * b),
               "read_dotxyz_pbc: atoms and unit cell vectors AA, BB, CC in Bohr");
        std::istringstream xyz2("1\n\nHe 0 0 0\nAA 1 0 0\nBB 0 1 0\nCC 0 0 1\n");
        expect(close(std::get<1>(libint2::read_dotxyz_pbc(xyz2, 0.5))[2][2], 2.0),
               "read_dotxyz_pbc with an explicit conversion factor");
        std::istringstream missing("1\n\nHe 0 0 0\nAA 1 0 0\nBB 0 1 0\n");
        std::istringstream twice("1\n\nHe 0 0 0\nAA 1 0 0\nAA 0 1 0\nCC 0 0 1\n");
        std::istringstream many("1\n\nHe 0 0 0\nAA 1 0 0\nBB 0 1 0\nNe 0 0 1\n");
        expect(throws<std::logic_error>([&] { (void)libint2::read_dotxyz_pbc(missing); }) &&
                   throws<std::logic_error>([&] { (void)libint2::read_dotxyz_pbc(twice); }) &&
                   throws<std::logic_error>([&] { (void)libint2::read_dotxyz_pbc(many); }),
               "read_dotxyz_pbc: a missing or repeated cell vector, or too many atoms, "
               "throws std::logic_error");
    }
}

// ---------------------------------------------------------------------------
void check_basis(const std::filesystem::path& dir)
{
    section("BasisSet");
    using libint2::Atom;
    using libint2::BasisSet;
    using libint2::Shell;
    {
        std::ofstream os(dir / "conformance.g94");
        os << "! old-style header: the data start after a line of stars\n****\n"
              "H     0\nS   2   1.00\n      3.0  0.4\n      0.6  0.7\n"
              "P   1   1.00\n      0.8D+00  1.0D+00\n****\n"
              "O     0\nSP   2   1.00\n      5.0  0.3  0.2\n      1.0  0.8  0.9\n"
              "D   1   1.00\n      1.2  1.0\nI   1   1.00\n      1.1  1.0\n"
              "J   1   1.00\n      1.0  1.0\nK   1   1.00\n      0.9  1.0\n****\n";
    }
    {
        // Basis Set Exchange (MolSSI) style: comments, then the first element
        std::ofstream os(dir / "3-21g.g94");
        os << "!----------------\n! Basis Set Exchange\n!----------------\n\n\n"
              "C     0\nS    1   1.00\n      0.5  1.0\nD    1   1.00\n      0.8  1.0\n"
              "F    1   1.00\n      0.9  1.0\n****\n";
    }
    {
        std::ofstream a(dir / "cc-pvtest.g94");
        a << "****\nH     0\nS   1   1.00\n      1.3  1.0\n****\n";
        std::ofstream b(dir / "augmentation-cc-pvtest.g94");
        b << "****\nH     0\nS   1   1.00\n      0.1  1.0\nP   1   1.00\n      0.2  1.0\n****\n";
    }

    const std::string file = (dir / "conformance.g94").string();
    {
        const auto lib = BasisSet::read_g94_basis_library(file);
        bool ok = lib.size() == 119 && lib[1].size() == 2 && lib[8].size() == 6 && lib[2].empty();
        if (ok) {
            const int expected_l[6] = {0, 1, 2, 6, 7, 8};
            for (std::size_t i = 0; i < 6; ++i) {
                ok = ok && lib[8][i].contr[0].l == expected_l[i] &&
                     lib[8][i].contr[0].pure == (expected_l[i] > 1) &&
                     lib[8][i].O == std::array<double, 3>{{0.0, 0.0, 0.0}};
            }
            ok = ok && lib[8][0].nprim() == 2 && lib[8][1].nprim() == 2 &&
                 close(lib[1][1].alpha[0], 0.8, 1e-15);
        }
        expect(ok, "read_g94_basis_library: SP split, D exponents, Gaussian labels I, J, K = l 6, 7, 8");
        const auto with_locale = BasisSet::read_g94_basis_library(file, true, true, "POSIX");
        expect(with_locale[8].size() == 6 && !with_locale[8][2].contr[0].pure &&
                   with_locale[8][3].contr[0].pure,
               "read_g94_basis_library(file, force_cartesian_d, throw_if_missing, locale)");
        const auto missing = BasisSet::read_g94_basis_library((dir / "nope.g94").string(), false, false);
        bool all_empty = missing.size() == 119;
        for (const auto& shells : missing) all_empty = all_empty && shells.empty();
        expect(all_empty && throws<std::ios_base::failure>([&] {
                   (void)BasisSet::read_g94_basis_library((dir / "nope.g94").string());
               }),
               "a missing file gives an empty library or std::ios_base::failure");
    }

    const std::vector<Atom> water{{8, 0.0, 0.0, 0.0}, {1, 0.0, 1.43, 1.11}, {1, 0.0, -1.43, 1.11}};
    BasisSet bs("Conformance", water);  // names are case-insensitive
    {
        expect(bs.size() == 10 && bs.nbf() == 62 && bs.max_l() == 8 && bs.max_nprim() == 2 &&
                   !bs.empty(),
               "BasisSet(name, atoms): size, nbf, max_l, max_nprim");
        static_assert(std::is_same<decltype(bs.nbf()), long>::value &&
                          std::is_same<decltype(bs.max_l()), long>::value &&
                          std::is_same<decltype(bs.max_nprim()), std::size_t>::value,
                      "BasisSet return types");
        const std::vector<Shell>& shells = bs.shells();
        std::size_t count = 0;
        for (const auto& sh : bs) count += sh.size();
        expect(shells.size() == 10 && count == 62 && &bs[3] == &shells[3] && &bs.at(9) == &shells[9] &&
                   bs[6].O == std::array<double, 3>{{0.0, 1.43, 1.11}} &&
                   std::distance(bs.begin(), bs.end()) == 10 &&
                   std::distance(bs.cbegin(), bs.cend()) == 10,
               "shells(), operator[], at(), iteration");
        const std::vector<std::size_t> bf{0, 1, 4, 9, 22, 37, 54, 55, 58, 59};
        expect(bs.shell2bf() == bf, "shell2bf()");
        const std::vector<long> s2a{0, 0, 0, 0, 0, 0, 1, 1, 2, 2};
        const auto a2s = bs.atom2shell(water);
        expect(bs.shell2atom(water) == s2a && a2s.size() == 3 && a2s[0].size() == 6 &&
                   a2s[1] == std::vector<long>({6, 7}) && a2s[2] == std::vector<long>({8, 9}),
               "shell2atom(atoms), atom2shell(atoms)");
        const std::vector<Atom> other{{1, 0.0, 1.43, 1.11}};
        const auto partial = BasisSet::shell2atom(bs.shells(), other);
        expect(partial[0] == -1 && partial[6] == 0 && partial[8] == -1 &&
                   BasisSet::atom2shell(other, bs.shells())[0] == std::vector<long>({6, 7}) &&
                   throws<std::logic_error>([&] { (void)BasisSet::shell2atom(bs.shells(), other, true); }),
               "static shell2atom(shells, atoms, throw_if_no_match), atom2shell(atoms, shells)");
        expect(libint2::nbf(bs.shells()) == 62 && libint2::max_nprim(bs.shells()) == 2 &&
                   libint2::max_l(bs.shells()) == 8 && libint2::nbf(bs) == 62 &&
                   BasisSet::compute_shell2bf(bs.shells()) == bf,
               "free nbf(), max_nprim(), max_l(); compute_shell2bf()");
    }
    {
        BasisSet copy = bs;
        const bool same = copy == bs && copy == bs.shells() && bs.shells() == copy;
        copy.set_pure(false);
        expect(same && copy.nbf() == 127 && !(copy == bs) && copy.shell2bf()[9] == 124,
               "copy, operator==, set_pure(false)");
        copy.set_pure(true);
        expect(copy.nbf() == 62 && copy[1].contr[0].pure, "set_pure(true) marks every shell");
    }
    {
        // from a vector of shells: implicit, by copy and by move
        std::vector<Shell> v{bs[0], bs[2]};
        const BasisSet a = v;
        const BasisSet b(std::move(v));
        auto take = [](const BasisSet& x) { return x.nbf(); };
        expect(a.size() == 2 && a.nbf() == 6 && a.max_l() == 2 && b == a &&
                   take(std::vector<Shell>{bs[1]}) == 3,
               "BasisSet from std::vector<Shell> (implicit conversion)");
        const BasisSet def;
        expect(def.size() == 0 && def.empty() && def.nbf() == -1 && def.max_l() == -1 &&
                   def.max_nprim() == 0,
               "default-constructed BasisSet: nbf = max_l = -1");
    }
    {
        // per-element shells
        const auto lib = BasisSet::read_g94_basis_library(file);
        const BasisSet elem(water, lib);
        const std::vector<Atom> with_ne{{8, 0.0, 0.0, 0.0}, {10, 0.0, 0.0, 2.0}};
        const BasisSet skipped(with_ne, lib, "conformance");
        expect(elem == bs && skipped.size() == 6 &&
                   throws<std::logic_error>([&] { BasisSet x(with_ne, lib, "conformance", true); }),
               "BasisSet(atoms, element_bases, name, throw_if_no_match)");
    }
    {
        // Pople-style names use Cartesian d shells; other shells stay pure
        const std::vector<Atom> c{{6, 0.0, 0.0, 0.0}};
        const BasisSet pople("3-21G", c);
        expect(pople.size() == 3 && !pople[1].contr[0].pure && pople[2].contr[0].pure &&
                   pople.nbf() == 1 + 6 + 7,
               "3-21G: Cartesian d, pure f; file without a leading line of stars");
        // aug-cc-pVXZ = cc-pVXZ + augmentation-cc-pVXZ
        const std::vector<Atom> h{{1, 0.0, 0.0, 0.5}};
        const BasisSet aug("aug-cc-pVTest", h);
        expect(aug.size() == 3 && aug[0].alpha[0] == 1.3 && aug[1].alpha[0] == 0.1 &&
                   aug[2].contr[0].l == 1 && aug[2].O[2] == 0.5,
               "aug-cc-pV*: assembled from the base set and its augmentation file");
    }
    {
        // nothing to read: an empty basis unless throw_if_no_match
        const BasisSet none("no-such-basis", water);
        expect(none.size() == 0 && none.nbf() == 0 && none.max_l() == 0 && none.max_nprim() == 0,
               "unknown basis name: empty BasisSet");
        expect(throws<std::ios_base::failure>([&] { BasisSet x("no-such-basis", water, true); }),
               "unknown basis name with throw_if_no_match: std::ios_base::failure");
        const std::vector<Atom> with_ne{{8, 0.0, 0.0, 0.0}, {10, 0.0, 0.0, 2.0}};
        const BasisSet skipped("conformance", with_ne);
        expect(skipped.size() == 6 &&
                   throws<std::logic_error>([&] { BasisSet x("conformance", with_ne, true); }),
               "element without functions: skipped, or std::logic_error with throw_if_no_match");
    }
}

// ---------------------------------------------------------------------------
void check_library()
{
    section("initialize, configuration, version");
    expect(libint2::initialized(), "initialized()");
    expect(!libint2::verbose(), "verbose() is false by default");
    expect(libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Standard &&
               libint2::SHGShellOrdering_Standard == LIBINT_SHGSHELL_ORDERING_STANDARD &&
               libint2::SHGShellOrdering_Gaussian == LIBINT_SHGSHELL_ORDERING_GAUSSIAN &&
               libint2::SHGShellOrdering_MOLDEN != libint2::SHGShellOrdering_Standard &&
               libint2::CGShellOrdering_Standard == LIBINT_CGSHELL_ORDERING_STANDARD,
           "solid_harmonics_ordering() is Standard; ordering enums");
    libint2::set_solid_harmonics_ordering(libint2::SHGShellOrdering_Standard);
    expect(libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Standard,
           "set_solid_harmonics_ordering(Standard)");

    const std::tuple<int, int, int> v = libint2::libint_version();
    const std::string vs = libint2::libint_version_string();
    expect(std::get<0>(v) == LIBINT_MAJOR_VERSION && std::get<1>(v) == LIBINT_MINOR_VERSION &&
               std::get<2>(v) == LIBINT_MICRO_VERSION && vs.rfind(LIBINT_VERSION, 0) == 0 &&
               libint2::libint_version_string(false) == LIBINT_VERSION,
           "libint_version(), libint_version_string()");
    const std::string commit = libint2::libint_commit();
    expect(!libint2::libint_reference().empty() && !libint2::libint_bibtex().empty() &&
               libint2::libint_reference_doi().size() == libint2::libint_reference_doi().size() &&
               commit.size() == commit.size(),
           "libint_reference(), libint_reference_doi(), libint_bibtex(), libint_commit()");

    // components: what the build can compute
    const std::string conf = libint2::configuration_accessor();
    expect(!conf.empty() && conf.find(';') != std::string::npos && libint2::supports("eri_ssss_d0") &&
               libint2::supports("eri_ssS_d0") && libint2::supports("eri_sss_d0") &&
               libint2::supports("eri_SS_d0") && libint2::supports("eri_ss_d0") &&
               libint2::supports("onebody_ss_d0") && !libint2::supports("no_such_component"),
           "configuration_accessor(), supports()");
    {
        // the component names agree with the angular-momentum macros
        const std::string am = LIBINT_AM2SYMBOL;
        auto eri4 = [&](int l, int d) {
            return std::string("eri_") + std::string(4, am[static_cast<std::size_t>(l)]) + "_d" +
                   std::to_string(d);
        };
        auto eri2 = [&](int l, int d) {
            const char upper = static_cast<char>(std::toupper(am[static_cast<std::size_t>(l)]));
            return std::string("eri_") + std::string(2, upper) + "_d" + std::to_string(d);
        };
        auto one = [&](int l, int d) {
            return std::string("onebody_") + std::string(2, am[static_cast<std::size_t>(l)]) + "_d" +
                   std::to_string(d);
        };
        bool ok = libint2::supports(eri4(LIBINT2_MAX_AM_eri, 0)) &&
                  !libint2::supports(eri4(LIBINT2_MAX_AM_eri + 1, 0)) &&
                  libint2::supports(eri2(LIBINT2_MAX_AM_2eri, 0)) &&
                  !libint2::supports(eri2(LIBINT2_MAX_AM_2eri + 1, 0)) &&
                  libint2::supports(one(LIBINT2_MAX_AM_overlap, 0)) &&
                  !libint2::supports(one(LIBINT2_MAX_AM_overlap + 1, 0)) &&
                  !libint2::supports(eri4(0, LIBINT2_DERIV_ERI_ORDER + 1)) &&
                  !libint2::supports(one(0, LIBINT2_DERIV_ONEBODY_ORDER + 1));
#if LIBINT2_DERIV_ERI_ORDER >= 1
        ok = ok && libint2::supports(eri4(LIBINT2_MAX_AM_eri1, 1)) &&
             !libint2::supports(eri4(LIBINT2_MAX_AM_eri1 + 1, 1));
#endif
        expect(ok, "supports(): components match LIBINT2_MAX_AM_* and LIBINT2_DERIV_*_ORDER");
    }
}

// ---------------------------------------------------------------------------
void check_verbose(const std::filesystem::path& dir)
{
    section("initialize(std::ostream&), finalize");
    // must run last: it restarts the library
    libint2::finalize();
    expect(!libint2::initialized() && !libint2::verbose(), "finalize()");
    std::ostringstream log;
    libint2::initialize(log);
    const bool on = libint2::initialized() && libint2::verbose() && &libint2::verbose_stream() == &log;
    const std::vector<libint2::Atom> h{{1, 0.0, 0.0, 0.0}};
    const libint2::BasisSet bs("conformance", h);
    expect(on && bs.size() == 2 && log.str().find((dir / "conformance.g94").string()) != std::string::npos,
           "initialize(std::ostream&): verbose, the stream receives the name of the basis file");
    libint2::finalize();
    libint2::initialize();
    expect(libint2::initialized() && !libint2::verbose() && &libint2::verbose_stream() == &std::clog,
           "initialize() after finalize(): quiet again, messages go to std::clog");
    libint2::finalize();
    libint2::initialize(true);
    const bool verbose = libint2::verbose();
    libint2::finalize();
    libint2::initialize();
    expect(verbose && !libint2::verbose(), "initialize(true) is verbose");
}

// ---------------------------------------------------------------------------
void check_timers()
{
    section("Timers");
    libint2::Timers<3> timers;
    timers.set_now_overhead(0);
    timers.start(1);
    volatile double x = 0;
    for (int i = 0; i < 1000; ++i) x = x + std::sqrt(static_cast<double>(i));
    const libint2::Timers<3>::dur_t d = timers.stop(1);
    const bool ran = d.count() >= 0.0 && timers.read(1) == d.count() && timers.read(0) == 0.0;
    timers.start(1);
    timers.stop(1);
    const bool accumulated = timers.read(1) >= d.count();
    timers.clear();
    const libint2::Timers<3>::time_point_t t0 = libint2::Timers<3>::now();
    const libint2::Timers<3>::time_point_t t1 = libint2::Timers<3>::now();
    expect(ran && accumulated && timers.read(1) == 0.0 && t0 <= t1,
           "Timers<N>: start, stop, read, clear, now");
}

// ---------------------------------------------------------------------------
// What libint2 2.13.1 offers and the shim does not.
void check_known_gaps()
{
    section("not provided by the shim");
#if SHIM
    gap("<libint2/lcao/1body.h>: in libint2 this header is its Hartree-Fock example program "
        "(it defines main()), not an interface; including the shim's stops with #error");
    gap("the C API of <libint2.h> (Libint_t, libint2_build_*) and the Fortran / Python interfaces");
#endif
}

// ---------------------------------------------------------------------------
// set_solid_harmonics_ordering() takes effect only before the first Engine is
// created, so this check needs a process of its own: run the test with the
// argument "gaussian-ordering".
void run_gaussian_ordering()
{
    section("set_solid_harmonics_ordering(SHGShellOrdering_Gaussian)");
    libint2::set_solid_harmonics_ordering(libint2::SHGShellOrdering_Gaussian);
    libint2::initialize();
    {
        // pure d functions in the order m = 0, +1, -1, +2, -2
        const libint2::Shell dc{{0.9}, {{2, false, {1.0}}}, {{0, 0, 0}}};
        const libint2::Shell dp{{0.9}, {{2, true, {1.0}}}, {{0, 0, 0}}};
        libint2::Engine S(libint2::Operator::overlap, 1, 2);
        const auto& buf = S.compute(dc, dp);
        // <zz|m=0> = 2/3, <xz|m=+1> = <yz|m=-1> = <xy|m=-2> = 1/sqrt(3)
        expect(libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Gaussian &&
                   close(buf[0][5 * 5 + 0], 2.0 / 3.0) && close(buf[0][2 * 5 + 1], 1.0 / std::sqrt(3.0)) &&
                   close(buf[0][4 * 5 + 2], 1.0 / std::sqrt(3.0)) &&
                   close(buf[0][1 * 5 + 4], 1.0 / std::sqrt(3.0)),
               "pure d functions ordered m = 0, +1, -1, +2, -2");
        // ... in two-body integrals too: pure p functions are (z, x, y), and
        // a charge distribution on the z axis singles out p_z = function 0
        const libint2::Shell pp{{1.1}, {{1, true, {1.0}}}, {{0, 0, 0}}};
        const libint2::Shell sz = s_shell(0.8, {{0.0, 0.0, 1.5}});
        libint2::Engine J(libint2::Operator::coulomb, 1, 2);
        const auto& j = J.compute(pp, pp, sz, sz);
        expect(j[0][0] > j[0][4] && close(j[0][4], j[0][8]) && close(j[0][1], 0.0) &&
                   close(j[0][5], 0.0),
               "pure p functions ordered z, x, y in two-body integrals");
        // the coefficient tables follow: row 0 is m = 0
        const auto c2 = libint2::solidharmonics::SolidHarmonicsCoefficients<double>::make_instance(2);
        expect(c2.nnz(0) == 3 && c2.nnz(1) == 1 && c2.row_idx(1)[0] == 2 && c2.nnz(2) == 1 &&
                   c2.row_idx(2)[0] == 4 && c2.nnz(3) == 2 && c2.nnz(4) == 1 && c2.row_idx(4)[0] == 1,
               "SolidHarmonicsCoefficients rows ordered m = 0, +1, -1, +2, -2");
    }
    libint2::finalize();
    expect(libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Standard,
           "finalize() restores the standard ordering");
}

int report()
{
    std::printf("%d checks, %d failed\n", g_checked, g_failed);
    if (!g_gaps.empty()) {
        std::printf("known gaps of the shim (%zu):\n", g_gaps.size());
        for (const auto& g : g_gaps) std::printf("  - %s\n", g.c_str());
    }
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}

}  // namespace

}  // namespace libint2_api_test

int main(int argc, char** argv)
{
    using namespace libint2_api_test;
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);  // keep the log if a check aborts
    std::printf("libint2 API conformance test, built against %s\n",
                SHIM ? "libaoint's libint2 shim" : "the real libint2");
    if (argc > 1 && std::string(argv[1]) == "gaussian-ordering") {
        run_gaussian_ordering();
        return report();
    }

    // basis-set files of this test only
    const auto dir = std::filesystem::temp_directory_path() /
                     ("libint2_api_test_" + std::to_string(std::random_device{}()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
#if defined(_WIN32)
    _putenv_s("LIBINT_DATA_PATH", dir.string().c_str());
    _putenv_s("LIBAOINT_DATA_PATH", "");
#else
    setenv("LIBINT_DATA_PATH", dir.string().c_str(), 1);
    unsetenv("LIBAOINT_DATA_PATH");
#endif

    libint2::initialize();
    check_macros();
    check_enums_and_traits();
    check_shell();
    check_math();
    check_shellpair();
    check_atoms();
    check_basis(dir);
    check_engine_interface();
    check_engine_values();
    check_engine_params();
    check_more_operators();
    check_shell_conventions();
    check_boys();
    check_solidharmonics();
    check_library();
    check_timers();
    check_two_body_kernels();
    check_core_integral_evaluators();
    check_utilities();
    check_known_gaps();
    check_verbose(dir);
    libint2::finalize();
    std::filesystem::remove_all(dir);
    return report();
}
