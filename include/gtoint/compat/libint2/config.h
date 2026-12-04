// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: the configuration macros of <libint2/config.h>
// and <libint2.h>, with gtoint's values, and the namespace alias
// libint2 = gtoint.
//
// Written from libint2's documented interface; contains no libint2 code.

#pragma once

#include "../../config.h"

/// Defined by gtoint's shim only: lets code tell it from the real libint2.
#define GTOINT_LIBINT2_COMPAT 1

// The libint2 release whose C++ interface the shim follows.
#define LIBINT_MAJOR_VERSION 2
#define LIBINT_MINOR_VERSION 13
#define LIBINT_MICRO_VERSION 1
#define LIBINT_VERSION "2.13.1"

// ---- what can be computed ---------------------------------------------------
// Largest angular momentum, in general and per class of integrals ("task")
// and derivative order.  The limits do not depend on the class or on the
// centre: 3- and 2-centre integrals have the same limit on the fitting shell.
#define LIBINT_MAX_AM GTOINT_MAX_AM
#define LIBINT2_MAX_AM GTOINT_MAX_AM
#define LIBINT2_MAX_AM_default GTOINT_MAX_AM
#define LIBINT2_MAX_AM_default1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_default2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_overlap GTOINT_MAX_AM
#define LIBINT2_MAX_AM_overlap1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_overlap2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_kinetic GTOINT_MAX_AM
#define LIBINT2_MAX_AM_kinetic1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_kinetic2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_elecpot GTOINT_MAX_AM
#define LIBINT2_MAX_AM_elecpot1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_elecpot2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_eri GTOINT_MAX_AM
#define LIBINT2_MAX_AM_eri1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_eri2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_3eri GTOINT_MAX_AM
#define LIBINT2_MAX_AM_3eri1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_3eri2 GTOINT_MAX_AM_DERIV2
#define LIBINT2_MAX_AM_2eri GTOINT_MAX_AM
#define LIBINT2_MAX_AM_2eri1 GTOINT_MAX_AM_DERIV1
#define LIBINT2_MAX_AM_2eri2 GTOINT_MAX_AM_DERIV2

// Classes of integrals and the highest order of their geometrical
// derivatives.  As in libint2's own config.h, the macros of a class that is
// not available are left undefined, because client code tests them with
// #ifdef: there is no LIBINT_INCLUDE_G12 / LIBINT2_SUPPORT_G12 (Gaussian
// geminals), no LIBINT2_MAX_AM_1emultipole, _opVop, ... (one-body operators
// other than overlap, kinetic and nuclear), and no
// LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri (the limits of 3-centre integrals are
// the same for all centres).
#define LIBINT2_SUPPORT_ONEBODY 1
#define LIBINT2_DERIV_ONEBODY_ORDER GTOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI 1
#define LIBINT2_DERIV_ERI_ORDER GTOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI3 1
#define LIBINT2_DERIV_ERI3_ORDER GTOINT_MAX_DERIV_ORDER
#define LIBINT2_SUPPORT_ERI2 1
#define LIBINT2_DERIV_ERI2_ORDER GTOINT_MAX_DERIV_ORDER
#define LIBINT2_MAX_DERIV_ORDER GTOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ONEBODY GTOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI GTOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI3 GTOINT_MAX_DERIV_ORDER
#define LIBINT_INCLUDE_ERI2 GTOINT_MAX_DERIV_ORDER
// Order of Operator::sphemultipole, which fixes the size of its operator
// set (the operator itself is not implemented).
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

namespace gtoint {
}
namespace libint2 = ::gtoint;
