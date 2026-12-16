// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: the configuration macros of <libint2/config.h>
// and <libint2.h>, with libaoint's values, and namespace libint2 importing
// ::libaoint.
//
// Written with reference to libint2's headers and documentation: the macro
// names are libint2's, as compatibility requires; the values describe
// libaoint.

#pragma once

#include "../../config.h"

/// Defined by libaoint's shim only: lets code tell it from the real libint2.
#define LIBAOINT_LIBINT2_COMPAT 1

// The libint2 release whose C++ interface the shim follows.
#define LIBINT_MAJOR_VERSION 2
#define LIBINT_MINOR_VERSION 13
#define LIBINT_MICRO_VERSION 1
#define LIBINT_VERSION "2.13.1"

// ---- what can be computed ---------------------------------------------------
// Largest angular momentum, in general and per class of integrals ("task")
// and derivative order.  Orbital shells follow LIBAOINT_MAX_AM*, while fitting
// shells of 3- and 2-centre integrals go one unit higher (LIBAOINT_MAX_AM_FITTING*).
#define LIBINT_MAX_AM LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_default LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_default1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_default2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_overlap LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_overlap1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_overlap2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_kinetic LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_kinetic1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_kinetic2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_elecpot LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_elecpot1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_elecpot2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_eri LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_eri1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_eri2 LIBAOINT_MAX_AM_DERIV2
// the fitting shells of 3- and 2-centre integrals go one unit higher; the
// other two shells of a 3-centre integral follow LIBINT2_MAX_AM_default*
#define LIBINT2_MAX_AM_3eri LIBAOINT_MAX_AM_FITTING
#define LIBINT2_MAX_AM_3eri1 LIBAOINT_MAX_AM_FITTING_DERIV1
#define LIBINT2_MAX_AM_3eri2 LIBAOINT_MAX_AM_FITTING_DERIV2
#define LIBINT2_MAX_AM_2eri LIBAOINT_MAX_AM_FITTING
#define LIBINT2_MAX_AM_2eri1 LIBAOINT_MAX_AM_FITTING_DERIV1
#define LIBINT2_MAX_AM_2eri2 LIBAOINT_MAX_AM_FITTING_DERIV2
#define LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri 1
#define LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri1 1
#define LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri2 1
#define LIBINT2_MAX_AM_1emultipole LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_1emultipole1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_1emultipole2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_2emultipole LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_2emultipole1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_2emultipole2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_3emultipole LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_3emultipole1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_3emultipole2 LIBAOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_sphemultipole LIBAOINT_MAX_AM
#define LIBINT2_MAX_AM_sphemultipole1 LIBAOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_sphemultipole2 LIBAOINT_MAX_AM_DERIV2
// p.Vp / p x Vp: one unit less than orbital shells (the functions are
// differentiated once), with 1st and 2nd geometrical derivatives.
#define LIBINT2_MAX_AM_opVop (LIBAOINT_MAX_AM - 1)
#define LIBINT2_MAX_AM_opVop1 (LIBAOINT_MAX_AM_DERIV1 - 1)
#define LIBINT2_MAX_AM_opVop2 (LIBAOINT_MAX_AM_DERIV2 - 1)
/// Largest angular momentum of the Cartesian shell orderings (cgshellinfo.h).
#define LIBINT_CARTGAUSS_MAX_AM 32
#define LIBINT2_CARTGAUSS_MAX_AM 32

// Classes of integrals and the highest order of their geometrical
// derivatives.  As in libint2's own config.h, the macros of a class that is
// not available are left undefined, because client code tests them with
// #ifdef: there is no LIBINT_INCLUDE_G12 / LIBINT2_SUPPORT_G12.  Those name
// libint2's separate G12 class of integrals (the geminal integrals together
// with their commutators), which the Engine does not use: the operators
// cgtg, cgtg_x_coulomb, delcgtg2, stg, stg_x_coulomb, r12 and delta are
// available without it, here as in a libint2 built without that class.
#define LIBINT2_SUPPORT_ONEBODY 1
#define LIBINT2_DERIV_ONEBODY_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT2_DERIV_ONEBODY_PROPERTY_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI 1
#define LIBINT2_DERIV_ERI_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI3 1
#define LIBINT2_DERIV_ERI3_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI2 1
#define LIBINT2_DERIV_ERI2_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT2_MAX_DERIV_ORDER LIBAOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ONEBODY LIBAOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI LIBAOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI3 LIBAOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI2 LIBAOINT_MAX_DERIV_ORDER
// Order of Operator::sphemultipole: the operator set holds the moments of
// orders 0 to 4.
#define LIBINT_MULTIPOLE_MAX_ORDER 4
#define LIBINT_CONTRACTED_INTS 1
#define LIBINT2_CONTRACTED_INTS 1

// ---- conventions --------------------------------------------------------------
#define LIBINT_CGSHELL_ORDERING_STANDARD 1
#define LIBINT_CGSHELL_ORDERING_INTV3 2
#define LIBINT_CGSHELL_ORDERING_GAMESS 3
#define LIBINT_CGSHELL_ORDERING_ORCA 4
#define LIBINT_CGSHELL_ORDERING_BAGEL 5
#define LIBINT_CGSHELL_ORDERING LIBINT_CGSHELL_ORDERING_STANDARD
#define LIBINT2_CGSHELL_ORDERING_STANDARD 1
#define LIBINT2_CGSHELL_ORDERING_INTV3 2
#define LIBINT2_CGSHELL_ORDERING_GAMESS 3
#define LIBINT2_CGSHELL_ORDERING_ORCA 4
#define LIBINT2_CGSHELL_ORDERING_BAGEL 5
#define LIBINT2_CGSHELL_ORDERING LIBINT2_CGSHELL_ORDERING_STANDARD
#define LIBINT_SHGSHELL_ORDERING_STANDARD 1
#define LIBINT_SHGSHELL_ORDERING_GAUSSIAN 2
#define LIBINT_SHGSHELL_ORDERING LIBINT_SHGSHELL_ORDERING_STANDARD
#define LIBINT_SHELL_SET_STANDARD 1
#define LIBINT_SHELL_SET_ORCA 2
#define LIBINT_SHELL_SET LIBINT_SHELL_SET_STANDARD
#define LIBINT2_SHELLQUARTET_SET_STANDARD 1
#define LIBINT2_SHELLQUARTET_SET_ORCA 2
#define LIBINT2_SHELLQUARTET_SET LIBINT2_SHELLQUARTET_SET_STANDARD

#define LIBINT2_REALTYPE double
#define LIBINT2_MAX_VECLEN 1
#define LIBINT_DEPRECATED(msg) [[deprecated(msg)]]
#define LIBINT2_DEPRECATED [[deprecated]]
#define LIBINT_MAYBE_UNUSED [[maybe_unused]]
/// Letters of the angular momenta 0..20 (no j).
#define LIBINT_AM2SYMBOL "spdfghiklmnoqrtuvwxyz"

namespace libaoint {
}
namespace libint2 {
using namespace ::libaoint;
}  // namespace libint2
