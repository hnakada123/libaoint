// SPDX-License-Identifier: Apache-2.0
//
// liberi -- two-electron integrals (and their first / second nuclear
// derivatives) from the KAGAMI PH+MD / Rys engine, behind a libint2-style
// interface.

#pragma once

#define LIBERI_MAJOR_VERSION 0
#define LIBERI_MINOR_VERSION 1
#define LIBERI_MICRO_VERSION 0
#define LIBERI_VERSION "0.1.0"

// Largest shell angular momentum supported for plain ERIs (i shells).
#define LIBERI_MAX_AM 6
// The derivative integrals are assembled from ERIs over shells whose angular
// momentum is raised by one (first derivatives) or two (second
// derivatives), so the per-shell limits are one / two lower.
#define LIBERI_MAX_AM_DERIV1 5
#define LIBERI_MAX_AM_DERIV2 4
#define LIBERI_MAX_DERIV_ORDER 2

// Ordering conventions (same meaning as libint2's LIBINT_CGSHELL_ORDERING /
// LIBINT_SHGSHELL_ORDERING "standard"): Cartesian components in CCA order
// (xx, xy, xz, yy, yz, zz, ...), solid harmonics ordered m = -l, ..., +l.
#define LIBERI_CGSHELL_ORDERING_STANDARD 1
#define LIBERI_SHGSHELL_ORDERING_STANDARD 1
#define LIBERI_CGSHELL_ORDERING LIBERI_CGSHELL_ORDERING_STANDARD
#define LIBERI_SHGSHELL_ORDERING LIBERI_SHGSHELL_ORDERING_STANDARD

namespace liberi {

/// Largest shell angular momentum for which integrals of derivative order
/// `deriv_order` (0, 1 or 2) can be computed.
constexpr int max_am(int deriv_order = 0)
{
    return deriv_order <= 0 ? LIBERI_MAX_AM
         : deriv_order == 1 ? LIBERI_MAX_AM_DERIV1
         : deriv_order == 2 ? LIBERI_MAX_AM_DERIV2
                            : -1;
}

}  // namespace liberi
