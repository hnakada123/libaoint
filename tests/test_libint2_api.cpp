// SPDX-License-Identifier: Apache-2.0
//
// libint2 API conformance test.
//
// This file is written against libint2's public C++ API only (<libint2.hpp>
// and the <libint2/...> headers, namespace libint2) and is built twice:
//
//   * test_libint2_api            against gtoint's compatibility shim
//                                 (include/gtoint/compat), always;
//   * test_libint2_api_reference  against the real libint2, when one is
//                                 installed.
//
// The second build is what makes this a conformance test: it shows that
// every snippet below is valid libint2 code and that every expected value is
// libint2's behaviour, not gtoint's.  Expected values are therefore either
// closed formulas or numbers printed by libint2 2.13.1.
//
// The shim defines GTOINT_LIBINT2_COMPAT.  Parts of the API that the shim
// does not provide yet are compiled for the real libint2 only and recorded
// with gap(); the list printed at the end is the list of known gaps.  When a
// gap is closed, move its snippet out of the `#if !SHIM` block.

#include <libint2.hpp>

// The individual headers must be usable too.
#include <libint2/atom.h>
#include <libint2/basis.h>
#include <libint2/boys.h>
#include <libint2/braket.h>
#include <libint2/cgshell_ordering.h>
#include <libint2/chemistry/elements.h>
#include <libint2/config.h>
#include <libint2/cxxapi.h>
#include <libint2/engine.h>
#include <libint2/initialize.h>
#include <libint2/shell.h>
#include <libint2/shgshell_ordering.h>
#include <libint2/solidharmonics.h>
#include <libint2/util/any.h>
#include <libint2/util/timer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#ifdef GTOINT_LIBINT2_COMPAT
#define SHIM 1
#else
#define SHIM 0
#endif

// The macros of a class of integrals that is not available are undefined
// (client code tests them with #ifdef); the shim has no Gaussian geminals,
// no one-body operators beyond overlap / kinetic / nuclear, and the same
// limits for all centres of a 3-centre integral.
#if SHIM && (defined(LIBINT_INCLUDE_G12) || defined(LIBINT_INCLUDE_G12DKH) ||      \
             defined(LIBINT2_SUPPORT_G12) || defined(LIBINT2_SUPPORT_G12DKH) ||    \
             defined(LIBINT_SUPPORT_T1G12) || defined(LIBINT2_MAX_AM_1emultipole) || \
             defined(LIBINT2_MAX_AM_opVop) || defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri))
#error "the shim announces a class of integrals that gtoint does not have"
#endif

// Configuration macros that client code tests with #if: a macro the shim
// forgot would make such code silently take the "not available" branch.
#if !defined(LIBINT_VERSION) || !defined(LIBINT_MAJOR_VERSION) || \
    !defined(LIBINT_MINOR_VERSION) || !defined(LIBINT_MICRO_VERSION)
#error "LIBINT_*VERSION macros are missing"
#endif
#if !defined(LIBINT_MAX_AM) || !defined(LIBINT2_MAX_AM) || !defined(LIBINT2_MAX_AM_eri) || \
    !defined(LIBINT2_MAX_AM_3eri) || !defined(LIBINT2_MAX_AM_2eri) ||                     \
    !defined(LIBINT2_MAX_AM_overlap) || !defined(LIBINT2_MAX_AM_kinetic) ||                \
    !defined(LIBINT2_MAX_AM_elecpot) || !defined(LIBINT2_MAX_AM_default)
#error "LIBINT2_MAX_AM* macros are missing"
#endif
#if !defined(LIBINT2_MAX_DERIV_ORDER) || !defined(LIBINT2_DERIV_ONEBODY_ORDER) || \
    !defined(LIBINT2_DERIV_ERI_ORDER) || !defined(LIBINT2_DERIV_ERI3_ORDER) ||   \
    !defined(LIBINT2_DERIV_ERI2_ORDER)
#error "LIBINT2_*DERIV* macros are missing"
#endif
#if !defined(LIBINT2_SUPPORT_ONEBODY) || !defined(LIBINT2_SUPPORT_ERI) || \
    !defined(LIBINT2_SUPPORT_ERI3) || !defined(LIBINT2_SUPPORT_ERI2)
#error "LIBINT2_SUPPORT_* macros are missing"
#endif
#if !defined(LIBINT_CGSHELL_ORDERING) || !defined(LIBINT_CGSHELL_ORDERING_STANDARD) ||     \
    !defined(LIBINT_SHGSHELL_ORDERING) || !defined(LIBINT_SHGSHELL_ORDERING_STANDARD) || \
    !defined(LIBINT_SHGSHELL_ORDERING_GAUSSIAN) || !defined(LIBINT2_CGSHELL_ORDERING)
#error "ordering macros are missing"
#endif
#if !defined(LIBINT2_REALTYPE) || !defined(LIBINT2_MAX_VECLEN) || !defined(LIBINT_AM2SYMBOL) || \
    !defined(LIBINT_MULTIPOLE_MAX_ORDER)
#error "LIBINT2_REALTYPE / LIBINT2_MAX_VECLEN / LIBINT_AM2SYMBOL / LIBINT_MULTIPOLE_MAX_ORDER missing"
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 1 && !defined(LIBINT2_MAX_AM_eri1)
#error "LIBINT2_MAX_AM_eri1 is missing"
#endif
#if LIBINT2_DERIV_ERI_ORDER >= 2 && !defined(LIBINT2_MAX_AM_eri2)
#error "LIBINT2_MAX_AM_eri2 is missing"
#endif

namespace {

int g_checked = 0;
int g_failed = 0;
std::vector<std::string> g_gaps;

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

template <class E, class F>
bool throws(F&& f)
{
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

bool close(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

const double kPi = std::acos(-1.0);
const double kEps = std::numeric_limits<double>::epsilon();

// norm of the primitive s Gaussian exp(-a r^2)
double s_norm(double a) { return std::pow(2.0 * a / kPi, 0.75); }

// (ab|cd) of four s primitives on one centre, unnormalized:
// 2 pi^(5/2) / (p q sqrt(p + q)), p = a + b, q = c + d
double ssss_same_centre(double p, double q)
{
    return 2.0 * std::pow(kPi, 2.5) / (p * q * std::sqrt(p + q));
}

// Boys function F_0
double boys0(double T)
{
    return T < 1e-12 ? 1.0 - T / 3.0 : 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
}

libint2::Shell s_shell(double a, std::array<double, 3> O)
{
    return libint2::Shell{{a}, {{0, false, {1.0}}}, O};
}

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
    // reports the first unsupported value as lmax_limit().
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
                     ex.lmax_limit() == static_cast<std::size_t>(c.lmax + 1);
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
    bool ok = true;
    for (const auto& v : values) ok = ok && static_cast<int>(v.first) == v.second;
    expect(ok, "Operator integer values (libint2 2.13)");
    expect(Operator::r12_m1 == Operator::coulomb && Operator::r12_1 == Operator::r12 &&
               Operator::yukawa == Operator::stg_x_coulomb,
           "Operator aliases r12_m1, r12_1, yukawa");
    expect(Operator::first_1body_oper == Operator::overlap &&
               Operator::last_1body_oper == Operator::opVop &&
               Operator::first_2body_oper == Operator::delta &&
               Operator::last_2body_oper == Operator::stg_x_coulomb &&
               Operator::first_oper == Operator::overlap &&
               Operator::last_oper == Operator::stg_x_coulomb,
           "Operator range markers");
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
    expect(libint2::nopers_2body == 11 && libint2::nbrakets_2body == 4 &&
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
#if !SHIM
    {
        std::istringstream xyz("1\n\nHe 0 0 0\nAA 2 0 0\nBB 0 2 0\nCC 0 0 2\n");
        const auto cell = libint2::read_dotxyz_pbc(xyz);
        expect(std::get<0>(cell).size() == 1 && std::get<1>(cell)[0][0] > 0.0, "read_dotxyz_pbc");
    }
#else
    gap("read_dotxyz_pbc (periodic .xyz reader)");
#endif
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
void check_boys()
{
    section("Boys function");
    // F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt; references: F_m(0) = 1/(2m+1),
    // F_0 by erf and the upward recursion F_(m+1) = ((2m+1) F_m - exp(-T)) / (2T)
    // where it is stable (T >= m).
    const int mmax = 12;
    auto reference = [&](double T, std::vector<double>& F) {
        F.assign(mmax + 1, 0.0);
        if (T == 0.0) {
            for (int m = 0; m <= mmax; ++m) F[m] = 1.0 / (2 * m + 1);
            return true;
        }
        F[0] = 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - std::exp(-T)) / (2 * T);
        return T >= 30.0;
    };
    const auto cheb = libint2::FmEval_Chebyshev7<double>::instance(mmax);
    const libint2::FmEval_Taylor<double, 7> taylor(mmax);
    bool ok = cheb->max_m() >= mmax && taylor.max_m() >= mmax;
    // FmEval_Taylor promises an absolute precision, the others are compared
    // relative to the (possibly tiny) value
    double worst = 0, worst_taylor = 0;
    for (const double T : {0.0, 30.0, 47.5, 99.0, 150.0, 1.0e3, 2.5e4}) {
        std::vector<double> ref;
        const bool all_m = reference(T, ref);
        double c[mmax + 1], t[mmax + 1], r[mmax + 1], r2[mmax + 1];
        cheb->eval(c, T, mmax);
        taylor.eval(t, T, mmax);
        libint2::FmEval_Reference2<double>::eval(r2, T, mmax);
        // the series of FmEval_Reference is limited to T where exp(-T) is a
        // normal number (libint2 throws std::overflow_error beyond)
        if (T < 700.0) {
            libint2::FmEval_Reference<double>::eval(r, T, mmax);
        } else {
            std::copy(r2, r2 + mmax + 1, r);
        }
        for (int m = 0; m <= (all_m || T == 0.0 ? mmax : 0); ++m) {
            for (const double v : {c[m], r[m], r2[m]}) {
                worst = std::max(worst, std::abs(v - ref[m]) / ref[m]);
            }
            worst_taylor = std::max(worst_taylor, std::abs(t[m] - ref[m]));
        }
    }
    expect(ok && worst < 1e-12 && worst_taylor < 2e-15,
           "FmEval_Chebyshev7, FmEval_Taylor, FmEval_Reference, FmEval_Reference2");
    {
        // values from libint2 2.13.1
        double c[mmax + 1], r[mmax + 1];
        cheb->eval(c, 1.5, mmax);
        libint2::FmEval_Reference<double>::eval(r, 1.5, mmax);
        expect(close(c[0], 6.6335094584033483e-01, 1e-14) && close(c[12], 1.0030399205215548e-02, 1e-13) &&
                   close(r[12] / 1.0030399205215548e-02, 1.0, 1e-13) &&
                   close(libint2::FmEval_Reference<double>::eval(1.5, 3) / 4.6229183030231803e-02, 1.0, 1e-13),
               "Boys function at T = 1.5 (m = 0, 3, 12)");
        cheb->eval(c, 25.0, mmax);
        libint2::FmEval_Reference<double>::eval(r, 1e-3, mmax);
        expect(close(c[12] / 2.2909578939562183e-10, 1.0, 1e-12) &&
                   close(r[12] / 3.9962980198967192e-02, 1.0, 1e-13),
               "Boys function at T = 25 and T = 0.001 (m = 12)");
    }
}

// ---------------------------------------------------------------------------
void check_solidharmonics()
{
    section("solid harmonics");
    namespace sh = libint2::solidharmonics;
    using Coefs = sh::SolidHarmonicsCoefficients<double>;
    {
        const Coefs& c2 = Coefs::instance(2);
        // rows m = -2..2 over (xx, xy, xz, yy, yz, zz), Cartesians normalized like xx
        const double r3 = std::sqrt(3.0);
        bool ok = c2.nnz(0) == 1 && c2.row_idx(0)[0] == 1 && close(c2.row_values(0)[0], r3) &&
                  c2.nnz(1) == 1 && c2.row_idx(1)[0] == 4 && close(c2.row_values(1)[0], r3) &&
                  c2.nnz(2) == 3 && c2.row_idx(2)[0] == 0 && c2.row_idx(2)[1] == 3 &&
                  c2.row_idx(2)[2] == 5 && close(c2.row_values(2)[0], -0.5) &&
                  close(c2.row_values(2)[1], -0.5) && close(c2.row_values(2)[2], 1.0) &&
                  c2.nnz(3) == 1 && c2.row_idx(3)[0] == 2 && close(c2.row_values(3)[0], r3) &&
                  c2.nnz(4) == 2 && c2.row_idx(4)[0] == 0 && c2.row_idx(4)[1] == 3 &&
                  close(c2.row_values(4)[0], 0.5 * r3) && close(c2.row_values(4)[1], -0.5 * r3);
        expect(ok, "SolidHarmonicsCoefficients<double>::instance(2): sparse rows");
        const Coefs c1 = Coefs::make_instance(1);
        Coefs c3;
        c3.init(3);
        expect(c1.nnz(0) == 1 && c1.row_idx(0)[0] == 1 && c1.row_idx(1)[0] == 2 && c1.row_idx(2)[0] == 0 &&
                   c3.nnz(0) == 2 && c3.row_idx(0)[0] == 1 && c3.row_idx(0)[1] == 6 &&
                   close(c3.row_values(0)[0], 2.371708245126, 1e-11) &&
                   close(c3.row_values(0)[1], -0.790569415042, 1e-11) && c3.nnz(3) == 3 &&
                   close(c3.row_values(3)[2], 1.0),
               "make_instance(), init(); l = 1 is (y, z, x); l = 3 rows");
        expect(close(Coefs::coeff(2, 0, 0, 0, 2), 1.0) && close(Coefs::coeff(2, 0, 2, 0, 0), -0.5) &&
                   close(Coefs::coeff(2, -2, 1, 1, 0), r3) &&
                   close(Coefs::coeff(3, 3, 3, 0, 0), 0.790569415042, 1e-11) &&
                   Coefs::coeff(2, 1, 2, 0, 0) == 0.0,
               "SolidHarmonicsCoefficients::coeff(l, m, lx, ly, lz)");
    }
    {
        // every transform agrees with the dense coefficient matrix
        auto dense = [](int l) {
            const Coefs& c = Coefs::instance(static_cast<unsigned>(l));
            const int nc = (l + 1) * (l + 2) / 2, np = 2 * l + 1;
            std::vector<double> m(static_cast<std::size_t>(np * nc), 0.0);
            for (int r = 0; r < np; ++r)
                for (unsigned k = 0; k < c.nnz(static_cast<std::size_t>(r)); ++k)
                    m[static_cast<std::size_t>(r * nc) + c.row_idx(static_cast<std::size_t>(r))[k]] =
                        c.row_values(static_cast<std::size_t>(r))[k];
            return m;
        };
        const int l1 = 2, l2 = 3, n = 4;
        const int nc1 = 6, np1 = 5, nc2 = 10, np2 = 7;
        const auto C1 = dense(l1), C2 = dense(l2);
        auto fill = [](std::size_t size) {
            std::vector<double> v(size);
            for (std::size_t i = 0; i < size; ++i) v[i] = std::sin(0.37 * static_cast<double>(i + 1));
            return v;
        };
        auto max_diff = [](const std::vector<double>& x, const std::vector<double>& y) {
            double d = x.size() == y.size() ? 0.0 : 1.0;
            for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) d = std::max(d, std::abs(x[i] - y[i]));
            return d;
        };
        double worst = 0;
        {
            // rows: (nc1, n) -> (np1, n)
            const auto src = fill(static_cast<std::size_t>(nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(np1 * n), 0.0), a(ref.size()), b(ref.size());
            for (int r = 0; r < np1; ++r)
                for (int c = 0; c < nc1; ++c)
                    for (int i = 0; i < n; ++i) ref[r * n + i] += C1[r * nc1 + c] * src[c * n + i];
            sh::tform_rows(l1, static_cast<std::size_t>(n), src.data(), a.data());
            sh::transform_first(static_cast<std::size_t>(l1), static_cast<std::size_t>(n), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // columns: (n, nc2) -> (n, np2)
            const auto src = fill(static_cast<std::size_t>(n * nc2));
            std::vector<double> ref(static_cast<std::size_t>(n * np2), 0.0), a(ref.size()), b(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np2; ++r)
                    for (int c = 0; c < nc2; ++c) ref[i * np2 + r] += C2[r * nc2 + c] * src[i * nc2 + c];
            sh::tform_cols(static_cast<std::size_t>(n), l2, src.data(), a.data());
            sh::transform_last(static_cast<std::size_t>(n), static_cast<std::size_t>(l2), src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});
        }
        {
            // middle index: (n, nc1, n) -> (n, np1, n)
            const auto src = fill(static_cast<std::size_t>(n * nc1 * n));
            std::vector<double> ref(static_cast<std::size_t>(n * np1 * n), 0.0), a(ref.size());
            for (int i = 0; i < n; ++i)
                for (int r = 0; r < np1; ++r)
                    for (int c = 0; c < nc1; ++c)
                        for (int k = 0; k < n; ++k)
                            ref[(i * np1 + r) * n + k] += C1[r * nc1 + c] * src[(i * nc1 + c) * n + k];
            sh::transform_inner(static_cast<std::size_t>(n), static_cast<std::size_t>(l1),
                                static_cast<std::size_t>(n), src.data(), a.data());
            worst = std::max(worst, max_diff(a, ref));
        }
        {
            // both indices of a matrix, and the first / last two of a rank-3 block
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            std::vector<double> ref(static_cast<std::size_t>(np1 * np2), 0.0), a(ref.size()), b(ref.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            ref[r1 * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] * src[c1 * nc2 + c2];
            sh::tform(l1, l2, src.data(), a.data());
            const libint2::Shell::Contraction row{l1, true, {1.0}}, col{l2, true, {1.0}};
            sh::tform(row, col, src.data(), b.data());
            worst = std::max({worst, max_diff(a, ref), max_diff(b, ref)});

            const auto src3 = fill(static_cast<std::size_t>(nc1 * nc2 * n));
            std::vector<double> ref3(static_cast<std::size_t>(np1 * np2 * n), 0.0), a3(ref3.size());
            for (int r1 = 0; r1 < np1; ++r1)
                for (int r2 = 0; r2 < np2; ++r2)
                    for (int c1 = 0; c1 < nc1; ++c1)
                        for (int c2 = 0; c2 < nc2; ++c2)
                            for (int k = 0; k < n; ++k)
                                ref3[(r1 * np2 + r2) * n + k] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                 src3[(c1 * nc2 + c2) * n + k];
            sh::transform_first2(l1, l2, static_cast<std::size_t>(n), src3.data(), a3.data());
            worst = std::max(worst, max_diff(a3, ref3));

            const auto src4 = fill(static_cast<std::size_t>(n * nc1 * nc2));
            std::vector<double> ref4(static_cast<std::size_t>(n * np1 * np2), 0.0), a4(ref4.size());
            for (int i = 0; i < n; ++i)
                for (int r1 = 0; r1 < np1; ++r1)
                    for (int r2 = 0; r2 < np2; ++r2)
                        for (int c1 = 0; c1 < nc1; ++c1)
                            for (int c2 = 0; c2 < nc2; ++c2)
                                ref4[(i * np1 + r1) * np2 + r2] += C1[r1 * nc1 + c1] * C2[r2 * nc2 + c2] *
                                                                   src4[(i * nc1 + c1) * nc2 + c2];
            sh::tform_last2(static_cast<std::size_t>(n), l1, l2, src4.data(), a4.data());
            worst = std::max(worst, max_diff(a4, ref4));
        }
        {
            // mixed Cartesian / pure contractions transform only the pure index
            const auto src = fill(static_cast<std::size_t>(nc1 * nc2));
            const libint2::Shell::Contraction pure_row{l1, true, {1.0}}, cart_col{l2, false, {1.0}};
            const libint2::Shell::Contraction cart_row{l1, false, {1.0}}, pure_col{l2, true, {1.0}};
            std::vector<double> a(static_cast<std::size_t>(np1 * nc2)), b(a.size());
            sh::tform(pure_row, cart_col, src.data(), a.data());
            sh::tform_rows(l1, static_cast<std::size_t>(nc2), src.data(), b.data());
            worst = std::max(worst, max_diff(a, b));
            std::vector<double> c(static_cast<std::size_t>(nc1 * np2)), d(c.size());
            sh::tform(cart_row, pure_col, src.data(), c.data());
            sh::tform_cols(static_cast<std::size_t>(nc1), l2, src.data(), d.data());
            worst = std::max(worst, max_diff(c, d));
        }
        expect(worst < 1e-13,
               "tform, tform_rows, tform_cols, tform_last2, transform_first / first2 / inner / last");
    }
    {
        // the engine's pure shells are these transforms of its Cartesian shells
        using libint2::Engine;
        using libint2::Operator;
        using libint2::Shell;
        const std::array<double, 3> A{{0.1, -0.3, 0.2}}, B{{0.4, 0.5, -0.6}};
        const Shell fc{{0.7, 0.2}, {{3, false, {0.4, 0.8}}}, A}, fp{{0.7, 0.2}, {{3, true, {0.4, 0.8}}}, A};
        const Shell dc{{0.9}, {{2, false, {1.0}}}, B}, dp{{0.9}, {{2, true, {1.0}}}, B};
        Engine S(Operator::overlap, 2, 3);
        const std::vector<double> cart(S.compute(fc, dc)[0], S.compute(fc, dc)[0] + 60);
        std::vector<double> tformed(35);
        sh::tform(3, 2, cart.data(), tformed.data());
        const auto& pure = S.compute(fp, dp);
        double dev = 0;
        for (std::size_t i = 0; i < 35; ++i) dev = std::max(dev, std::abs(pure[0][i] - tformed[i]));
        expect(dev < 1e-14, "Engine: pure shells = solidharmonics::tform of Cartesian shells");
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
// What libint2 2.13.1 offers and the shim does not (yet).  Every block is
// compiled and run with the real libint2, so the snippets stay valid.
void check_known_gaps()
{
    section("not provided by the shim");
    using libint2::BraKet;
    using libint2::Engine;
    using libint2::Operator;
    const auto s = s_shell(1.3, {{0, 0, 0}});
    const std::array<double, 3> origin{{0.0, 0.0, 0.0}};
    const std::vector<std::pair<double, std::array<double, 3>>> q{{8.0, {{0.0, 0.0, 0.5}}}};
    (void)origin;
    (void)q;

#if !SHIM
    {
        Engine e(Operator::emultipole1, 1, 0);
        e.set_params(origin);
        Engine e3(Operator::emultipole3, 1, 0, 0, kEps, origin);
        expect(e.nshellsets() == 4 && close(e.compute(s, s)[0][0], 1.0) && e3.nshellsets() == 20,
               "emultipole1, emultipole2, emultipole3");
    }
#else
    gap("Operator::emultipole1, emultipole2, emultipole3 (Cartesian multipole moments)");
#endif
#if !SHIM
    {
        Engine e(Operator::sphemultipole, 1, 0);
        expect(e.nshellsets() == 25 && close(e.compute(s, s)[0][0], 1.0), "sphemultipole");
    }
#else
    gap("Operator::sphemultipole (spherical multipole moments)");
#endif
#if !SHIM
    {
        Engine e(Operator::opVop, 1, 0, 0, kEps, q);
        expect(e.nshellsets() == 4 && e.compute(s, s)[0] != nullptr, "opVop");
    }
#else
    gap("Operator::opVop (sigma.p V sigma.p)");
#endif
#if !SHIM
    {
        Engine erf(Operator::erf_nuclear, 1, 0, 0, kEps, std::make_tuple(0.5, q));
        Engine erfc(Operator::erfc_nuclear, 1, 0, 0, kEps, std::make_tuple(0.5, q));
        Engine erfx(Operator::erfx_nuclear, 1, 0, 0, kEps,
                    std::make_tuple(std::array<double, 3>{{0.5, 1.0, 1.0}}, q));
        Engine full(Operator::nuclear, 1, 0, 0, kEps, q);
        const double v = full.compute(s, s)[0][0];
        expect(close(erf.compute(s, s)[0][0] + erfc.compute(s, s)[0][0], v) &&
                   close(erfx.compute(s, s)[0][0], v),
               "erf_nuclear, erfc_nuclear, erfx_nuclear");
    }
#else
    gap("Operator::erf_nuclear, erfc_nuclear, erfx_nuclear (attenuated point-charge potential)");
#endif
#if !SHIM
    {
        Engine erfx(Operator::erfx_coulomb, 1, 0, 0, kEps, std::array<double, 3>{{0.5, 1.0, 1.0}});
        expect(close(erfx.compute(s, s, s, s)[0][0], 2.0 * std::sqrt(1.3 / kPi)), "erfx_coulomb");
    }
#else
    gap("Operator::erfx_coulomb (lambda erf + sigma erfc mixture)");
#endif
#if !SHIM
    {
        const libint2::ContractedGaussianGeminal g{{1.0, 0.5}, {0.3, 0.5}};
        Engine cgtg(Operator::cgtg, 1, 0, 0, kEps, g);
        Engine cgtg_x(Operator::cgtg_x_coulomb, 1, 0, 0, kEps, g);
        Engine del(Operator::delcgtg2, 1, 0, 0, kEps, g);
        expect(cgtg.compute(s, s, s, s)[0][0] > 0.0 && cgtg_x.compute(s, s, s, s)[0][0] > 0.0 &&
                   del.compute(s, s, s, s)[0][0] > 0.0,
               "cgtg, cgtg_x_coulomb, delcgtg2");
    }
#else
    gap("Operator::cgtg, cgtg_x_coulomb, delcgtg2 (Gaussian geminals)");
#endif
#if !SHIM
    {
        Engine delta(Operator::delta, 1, 0);
        Engine r12(Operator::r12, 1, 0);
        Engine stg(Operator::stg, 1, 0, 0, kEps, 1.2);
        Engine yukawa(Operator::yukawa, 1, 0, 0, kEps, 1.2);
        expect(delta.compute(s, s, s, s)[0][0] > 0.0 && r12.compute(s, s, s, s)[0][0] > 0.0 &&
                   stg.compute(s, s, s, s)[0][0] > 0.0 && yukawa.compute(s, s, s, s)[0][0] > 0.0,
               "delta, r12, stg, stg_x_coulomb");
    }
#else
    gap("Operator::delta, r12, stg, stg_x_coulomb / yukawa");
#endif
#if SHIM
    // checked in a process of its own, see run_gaussian_ordering()
    gap("set_solid_harmonics_ordering(SHGShellOrdering_Gaussian): throws std::invalid_argument");
#endif
#if !SHIM
    {
        const libint2::Shell dc{{0.9}, {{2, false, {1.0}}}, {{0, 0, 0}}};
        Engine S(Operator::overlap, 1, 2);
        S.set(libint2::CartesianShellNormalization::uniform);
        expect(close(S.compute(dc, dc)[0][7], 1.0), "CartesianShellNormalization::uniform: <xy|xy> = 1");
    }
#else
    expect(throws<std::invalid_argument>([] {
               Engine S(Operator::overlap, 1, 2);
               S.set(libint2::CartesianShellNormalization::uniform);
           }),
           "set(CartesianShellNormalization::uniform) is refused, not ignored");
    gap("Engine::set(CartesianShellNormalization::uniform): throws std::invalid_argument");
#endif
#if !SHIM
    {
        // primitive quartets below the precision are skipped: no integrals at all
        const libint2::Shell t = s_shell(50.0, {{0, 0, 0}});
        const libint2::Shell u = s_shell(50.0, {{0, 0, 3.0}});
        Engine e(Operator::coulomb, 1, 0);
        expect(e.compute(t, u, t, u)[0] == nullptr, "screened-out quartet: results()[0] == nullptr");
    }
#else
    gap("primitive-quartet screening (negligible quartets are computed, never reported as nullptr)");
#endif
#if !SHIM && LIBINT2_MAX_AM_3eri >= 7 && LIBINT2_MAX_AM_2eri >= 7
    {
        const libint2::Shell k{{1.1}, {{7, true, {1.0}}}, {{0, 0, 0}}};
        Engine e2(Operator::coulomb, 1, 7, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xs);
        Engine e3(Operator::coulomb, 1, 7, 0, kEps, libint2::default_params(Operator::coulomb),
                  BraKet::xs_xx);
        expect(e2.compute(k, k)[0][0] > 0.0 && e3.compute(k, s, s)[0] != nullptr,
               "l = 7 on the fitting centre of xs_xx / xs_xs");
    }
#elif SHIM
    gap("l = 7 (k shells) on the fitting centre of xs_xx / xs_xs; l = 6 with first derivatives");
#endif
#if SHIM
    // Headers that are not provided: including them stops with #error.
    gap("<libint2/diis.h>, <libint2/soad_fock.h>, <libint2/dfbs_generator.h>, <libint2/lcao/molden.h>, "
        "<libint2/lcao/1body.h>, <libint2/deriv_map.h>, <libint2/pivoted_cholesky.h>, "
        "<libint2/chemistry/sto3g_atomic_density.h>");
    gap("Cartesian orderings other than the standard one: FOR_CART_MOLDEN, INT_CARTINDEX_MOLDEN, "
        "CGShellInfo");
    gap("the C API of <libint2.h> (Libint_t, libint2_build_*) and the Fortran / Python interfaces");
    gap("core-integral evaluators TennoGmEval, GaussianGmEval, GenericGmEval and stg_ng_fit of <libint2/boys.h>");
#endif
}

// ---------------------------------------------------------------------------
// set_solid_harmonics_ordering() takes effect only before the first Engine is
// created, so this check needs a process of its own: run the test with the
// argument "gaussian-ordering".
void run_gaussian_ordering()
{
    section("set_solid_harmonics_ordering(SHGShellOrdering_Gaussian)");
#if !SHIM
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
    }
    libint2::finalize();
    expect(libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Standard,
           "finalize() restores the standard ordering");
#else
    expect(throws<std::invalid_argument>([] {
               libint2::set_solid_harmonics_ordering(libint2::SHGShellOrdering_Gaussian);
           }) &&
               libint2::solid_harmonics_ordering() == libint2::SHGShellOrdering_Standard,
           "set_solid_harmonics_ordering(Gaussian) is refused, not ignored");
    gap("set_solid_harmonics_ordering(SHGShellOrdering_Gaussian): throws std::invalid_argument");
#endif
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

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);  // keep the log if a check aborts
    std::printf("libint2 API conformance test, built against %s\n",
                SHIM ? "gtoint's libint2 shim" : "the real libint2");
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
    _putenv_s("GTOINT_DATA_PATH", "");
#else
    setenv("LIBINT_DATA_PATH", dir.string().c_str(), 1);
    unsetenv("GTOINT_DATA_PATH");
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
    check_boys();
    check_solidharmonics();
    check_library();
    check_timers();
    check_known_gaps();
    check_verbose(dir);
    libint2::finalize();
    std::filesystem::remove_all(dir);
    return report();
}
