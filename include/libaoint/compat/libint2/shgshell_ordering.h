// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/shgshell_ordering.h> -- the order of
// the real solid harmonics in a shell.
//
// Standard order: m = -l, ..., +l.  Gaussian (= Molden) order:
// m = 0, +1, -1, ..., +l, -l.  Which one Engine uses is selected at run time
// with set_solid_harmonics_ordering() (initialize.h); the index functions and
// loops of both orders are always available.

#pragma once

#include "config.h"
#include "../../initialize.h"

namespace libint2 {

/// Position of the solid harmonic m in a shell of angular momentum l.
inline int INT_SOLIDHARMINDEX_STANDARD(int l, int m) { return m + l; }
inline int INT_SOLIDHARMINDEX_GAUSSIAN(int /* l */, int m) { return m > 0 ? 2 * m - 1 : -2 * m; }
inline int INT_SOLIDHARMINDEX_MOLDEN(int l, int m) { return INT_SOLIDHARMINDEX_GAUSSIAN(l, m); }

/// ... in the order the library is built for (standard).  Deprecated in
/// libint2 in favour of the overload below.
[[deprecated("use libint2::INT_SOLIDHARMINDEX(libint2::solid_harmonics_ordering(), l, m)")]]
inline int INT_SOLIDHARMINDEX(int l, int m)
{
    return INT_SOLIDHARMINDEX_STANDARD(l, m);
}

/// ... in the order `sho` (LIBINT_SHGSHELL_ORDERING_STANDARD or _GAUSSIAN,
/// or a SHGShellOrdering).
inline int INT_SOLIDHARMINDEX(int sho, int l, int m)
{
    return sho == LIBINT_SHGSHELL_ORDERING_STANDARD ? INT_SOLIDHARMINDEX_STANDARD(l, m)
                                                    : INT_SOLIDHARMINDEX_GAUSSIAN(l, m);
}

}  // namespace libint2

/// Loops over the solid harmonics of a shell in order:
///   int m;
///   FOR_SOLIDHARM(l, m)
///     ...
///   END_FOR_SOLIDHARM
#define FOR_SOLIDHARM_STANDARD(l, m) for ((m) = -(l); (m) <= (l); ++(m)) {
#define FOR_SOLIDHARM_GAUSSIAN(l, m) \
    for ((m) = 0; (l) >= 0 && (m) != (l) + 1; (m) = (m) > 0 ? -(m) : 1 - (m)) {
#define FOR_SOLIDHARM_MOLDEN(l, m) FOR_SOLIDHARM_GAUSSIAN(l, m)
#define FOR_SOLIDHARM FOR_SOLIDHARM_STANDARD
#define END_FOR_SOLIDHARM }
#define END_FOR_SOLIDHARM_MOLDEN END_FOR_SOLIDHARM
