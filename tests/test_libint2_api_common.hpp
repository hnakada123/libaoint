// SPDX-License-Identifier: Apache-2.0
//
// Shared declarations and helpers for the libint2 API conformance test
// suite (test_libint2_api.cpp, test_libint2_api_engine.cpp,
// test_libint2_api_utilities.cpp).
//
// Written against libint2's public C++ API only (<libint2.hpp> and the
// <libint2/...> headers, namespace libint2) and built against both
// libaoint's compatibility shim and (when installed) the real libint2.

#pragma once

#include <libint2.hpp>

// The individual headers must be usable too.
#include <libint2/atom.h>
#include <libint2/basis.h>
#include <libint2/boys.h>
#include <libint2/braket.h>
#include <libint2/cgshell_ordering.h>
#include <libint2/cgshellinfo.h>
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
#include <functional>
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

#ifdef LIBAOINT_LIBINT2_COMPAT
#define SHIM 1
#else
#define SHIM 0
#endif

// libint2 2.14.0 changed behaviour that this test pins down (see its CHANGES):
// the Operator enumerators were renumbered (operators were inserted),
// lmax_exceeded reports the largest supported angular momentum rather than
// the first unsupported one, Engine rejects geometric derivatives with
// BraKet::xx_xs, and set(Operator) resets the operator parameters to their
// defaults (2.13.1 kept those of the previous operator).  The expected values
// are those of 2.13.1, which the shim follows, unless this is built against
// libint2 2.14 or newer.
#if !SHIM && (LIBINT_MAJOR_VERSION > 2 || (LIBINT_MAJOR_VERSION == 2 && LIBINT_MINOR_VERSION >= 14))
#define API_2_14 1
#else
#define API_2_14 0
#endif

// The macros of a class of integrals that is not available are undefined
// (client code tests them with #ifdef); the shim has no G12 class (libint2's
// low-level class of Gaussian geminal integrals with their commutators; the
// geminal operators of Engine do not depend on it).
#if SHIM && (defined(LIBINT_INCLUDE_G12) || defined(LIBINT_INCLUDE_G12DKH) ||   \
             defined(LIBINT2_SUPPORT_G12) || defined(LIBINT2_SUPPORT_G12DKH) || \
             defined(LIBINT_SUPPORT_T1G12))
#error "the shim announces a class of integrals that libaoint does not have"
#endif
// Fitting shells beyond the limit of the other shells are announced by
// LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri.
#if LIBINT2_MAX_AM_3eri > LIBINT2_MAX_AM_eri && !defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri)
#error "LIBINT2_MAX_AM_3eri exceeds LIBINT2_MAX_AM_eri without LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri"
#endif
#if !defined(LIBINT2_MAX_AM_1emultipole) || !defined(LIBINT2_MAX_AM_2emultipole) ||   \
    !defined(LIBINT2_MAX_AM_3emultipole) || !defined(LIBINT2_MAX_AM_sphemultipole) || \
    !defined(LIBINT2_MAX_AM_opVop) || !defined(LIBINT2_CARTGAUSS_MAX_AM)
#error "LIBINT2_MAX_AM_{1,2,3}emultipole / _sphemultipole / _opVop / LIBINT2_CARTGAUSS_MAX_AM missing"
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


namespace libint2_api_test {

void expect(bool cond, const std::string& what);
void gap(const std::string& what);
void section(const char* name);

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

inline bool close(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

inline const double kPi = std::acos(-1.0);
inline const double kEps = std::numeric_limits<double>::epsilon();

inline double s_norm(double a) { return std::pow(2.0 * a / kPi, 0.75); }

inline double ssss_same_centre(double p, double q)
{
    return 2.0 * std::pow(kPi, 2.5) / (p * q * std::sqrt(p + q));
}

inline double boys0(double T)
{
    return T < 1e-12 ? 1.0 - T / 3.0 : 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
}

inline libint2::Shell s_shell(double a, std::array<double, 3> O)
{
    return libint2::Shell{{a}, {{0, false, {1.0}}}, O};
}

// Engine checks (test_libint2_api_engine.cpp)
void check_engine_interface();
void check_engine_values();
void check_engine_params();
void check_more_operators();
void check_shell_conventions();
void check_two_body_kernels();

// Boys, solid harmonics, core evaluators, and utilities (test_libint2_api_utilities.cpp)
void check_boys();
void check_solidharmonics();
void check_core_integral_evaluators();
void check_utilities();

}  // namespace libint2_api_test
