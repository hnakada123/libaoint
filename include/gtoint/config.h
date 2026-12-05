// SPDX-License-Identifier: Apache-2.0
//
// gtoint -- integrals over Gaussian-type orbitals and their first / second
// nuclear derivatives, behind a libint2-style interface: limits and version.

#pragma once

#define GTOINT_MAJOR_VERSION 0
#define GTOINT_MINOR_VERSION 1
#define GTOINT_MICRO_VERSION 0
#define GTOINT_VERSION "0.1.0"

// Largest shell angular momentum supported for plain ERIs (i shells).
#define GTOINT_MAX_AM 6
// The derivative integrals are assembled from ERIs over shells whose angular
// momentum is raised by one (first derivatives) or two (second
// derivatives), so the per-shell limits are one / two lower.
#define GTOINT_MAX_AM_DERIV1 5
#define GTOINT_MAX_AM_DERIV2 4
#define GTOINT_MAX_DERIV_ORDER 2
// A fitting shell of a 3- or 2-centre integral (the shell that stands alone
// on its side of BraKet::xs_xx, xx_xs or xs_xs) may be one unit higher: up to
// k shells.
#define GTOINT_MAX_AM_FITTING 7
#define GTOINT_MAX_AM_FITTING_DERIV1 6
#define GTOINT_MAX_AM_FITTING_DERIV2 5

// Ordering conventions (same meaning as libint2's LIBINT_CGSHELL_ORDERING /
// LIBINT_SHGSHELL_ORDERING "standard"): Cartesian components in CCA order
// (xx, xy, xz, yy, yz, zz, ...), solid harmonics ordered m = -l, ..., +l.
#define GTOINT_CGSHELL_ORDERING_STANDARD 1
#define GTOINT_SHGSHELL_ORDERING_STANDARD 1
#define GTOINT_CGSHELL_ORDERING GTOINT_CGSHELL_ORDERING_STANDARD
#define GTOINT_SHGSHELL_ORDERING GTOINT_SHGSHELL_ORDERING_STANDARD

namespace gtoint {

/// Largest shell angular momentum for which integrals of derivative order
/// `deriv_order` (0, 1 or 2) can be computed.
constexpr int max_am(int deriv_order = 0)
{
    return deriv_order <= 0 ? GTOINT_MAX_AM
         : deriv_order == 1 ? GTOINT_MAX_AM_DERIV1
         : deriv_order == 2 ? GTOINT_MAX_AM_DERIV2
                            : -1;
}

/// The same for a fitting shell of a 3- or 2-centre integral.
constexpr int max_am_fitting(int deriv_order = 0)
{
    return deriv_order <= 0 ? GTOINT_MAX_AM_FITTING
         : deriv_order == 1 ? GTOINT_MAX_AM_FITTING_DERIV1
         : deriv_order == 2 ? GTOINT_MAX_AM_FITTING_DERIV2
                            : -1;
}

}  // namespace gtoint
