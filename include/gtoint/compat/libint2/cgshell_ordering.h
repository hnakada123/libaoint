// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/cgshell_ordering.h> -- the order of
// the Cartesian functions in a shell.
//
// gtoint computes in the standard (CCA) order: the exponent of x decreases
// from l to 0 and, for each, the exponent of y decreases:
// xx, xy, xz, yy, yz, zz for l = 2.

#pragma once

#include "config.h"
#include "../../initialize.h"

namespace gtoint {

/// Number of Cartesian functions in a shell of angular momentum am.
inline int INT_NCART(int am) { return (am + 1) * (am + 2) / 2; }

/// Given n = INT_NCART(am): the number for am - 1 and for am + 1.
inline int INT_NCART_DEC(int am, int n) { return n - (am + 1); }
inline int INT_NCART_INC(int am, int n) { return n + (am + 2); }

/// Position in the shell of angular momentum am of the function whose
/// exponents of x and y are i and j.
inline int INT_CARTINDEX(unsigned int am, int i, int j)
{
    const int rest = static_cast<int>(am) - i;  // exponent of y plus that of z
    return rest * (rest + 1) / 2 + rest - j;
}

}  // namespace gtoint

// libint2 still has these at global scope, deprecated, for old code.
[[deprecated("use libint2::INT_NCART")]] inline int INT_NCART(int am)
{
    return gtoint::INT_NCART(am);
}
[[deprecated("use libint2::INT_NCART_DEC")]] inline int INT_NCART_DEC(int am, int n)
{
    return gtoint::INT_NCART_DEC(am, n);
}
[[deprecated("use libint2::INT_NCART_INC")]] inline int INT_NCART_INC(int am, int n)
{
    return gtoint::INT_NCART_INC(am, n);
}
[[deprecated("use libint2::INT_CARTINDEX")]] inline int INT_CARTINDEX(unsigned int am, int i, int j)
{
    return gtoint::INT_CARTINDEX(am, i, j);
}

/// Loops over the functions of a shell in order:
///   int i, j, k;
///   FOR_CART(i, j, k, am)
///     ... x^i y^j z^k ...
///   END_FOR_CART
#define FOR_CART(i, j, k, am)                    \
    for ((i) = (am); (i) >= 0; --(i)) {          \
        for ((j) = (am) - (i); (j) >= 0; --(j)) { \
            (k) = (am) - (i) - (j);
#define END_FOR_CART \
    }                \
    }
