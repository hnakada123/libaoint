// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/cgshell_ordering.h> -- the order of
// the Cartesian functions in a shell.
//
// libaoint computes in the standard (CCA) order: the exponent of x decreases
// from l to 0 and, for each, the exponent of y decreases:
// xx, xy, xz, yy, yz, zz for l = 2.  The order of the Molden format (shells
// up to g) is available besides, for code that writes such files.

#pragma once

#include "config.h"
#include "../../initialize.h"
#include "cgshellinfo.h"

#include <limits>
#include <stdexcept>

namespace libint2 {

/// Number of Cartesian functions in a shell of angular momentum am.
inline int INT_NCART(int am)
{
    if (am < 0) return 0;
    const long long a = static_cast<long long>(am);
    const long long n = (a + 1) * (a + 2) / 2;
    if (n > static_cast<long long>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("libint2::INT_NCART: angular momentum overflow");
    }
    return static_cast<int>(n);
}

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

/// Position of x^i y^j z^(am-i-j) in a shell of angular momentum am in
/// the order of the Molden format (Standard order for am > 4).
inline int INT_CARTINDEX_MOLDEN(unsigned int am, int i, int j)
{
    return CGShellInfo<
        CGShellOrderingData<CGShellOrdering_MOLDEN, LIBINT_CARTGAUSS_MAX_AM>>::cartindex(am, i, j);
}

}  // namespace libint2

// libint2 still has these at global scope, deprecated, for old code.
[[deprecated("use libint2::INT_CARTINDEX_MOLDEN")]] inline int INT_CARTINDEX_MOLDEN(
    unsigned int am, int i, int j)
{
    return ::libint2::INT_CARTINDEX_MOLDEN(am, i, j);
}
[[deprecated("use libint2::INT_NCART")]] inline int INT_NCART(int am)
{
    return ::libint2::INT_NCART(am);
}
[[deprecated("use libint2::INT_NCART_DEC")]] inline int INT_NCART_DEC(int am, int n)
{
    return ::libint2::INT_NCART_DEC(am, n);
}
[[deprecated("use libint2::INT_NCART_INC")]] inline int INT_NCART_INC(int am, int n)
{
    return ::libint2::INT_NCART_INC(am, n);
}
[[deprecated("use libint2::INT_CARTINDEX")]] inline int INT_CARTINDEX(unsigned int am, int i, int j)
{
    return ::libint2::INT_CARTINDEX(am, i, j);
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

/// The same loop in the order of the Molden format (am <= 4):
///   FOR_CART_MOLDEN(i, j, k, am)
///     ...
///   END_FOR_CART_MOLDEN
#define FOR_CART_MOLDEN(i, j, k, am)                                                           \
    for (int libaoint_molden_position_ = 0;                                                    \
         libaoint_molden_position_ < ::libint2::INT_NCART(am); ++libaoint_molden_position_) {  \
        ::libint2::CGShellInfo<::libint2::CGShellOrderingData<                                 \
            ::libint2::CGShellOrdering_MOLDEN, LIBINT_CARTGAUSS_MAX_AM>>::cartindex_to_ijk(    \
            am, libaoint_molden_position_, i, j, k);
#define END_FOR_CART_MOLDEN }
