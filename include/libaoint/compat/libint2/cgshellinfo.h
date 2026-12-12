// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/cgshellinfo.h> --
// CartesianShellNormalization and the orders of the functions of a Cartesian
// shell that other programs use (CGShellOrderingGenerator,
// CGShellOrderingData, CGShellInfo).
//
// libaoint itself computes in the standard (CCA) order only; the other orders
// are tables for client code that reorders by itself, e.g. to write Molden
// files.  Written from the conventions of the programs concerned and with
// reference to libint2's public headers and documentation: the names and
// signatures are libint2's, as compatibility requires; no implementation
// code of libint2 is copied.

#pragma once

#include "config.h"
#include "../../initialize.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace libint2 {

namespace compat_detail {

/// The functions x^i y^j z^k of a Cartesian shell of angular momentum l, as
/// (i, j, k), in the order `ord`:
///   Standard  the exponent of x decreases and, for each, that of y decreases
///   IntV3     the exponent of x increases and, for each, that of z increases
///   BAGEL     the exponent of z increases and, for each, that of y increases
///   GAMESS    by "shape": functions with a larger highest exponent first
///             (xxx before xxy before xyz); see below for the order within
///   ORCA      p: z, x, y; d, f, g as GAMESS; from h on as Standard
///   MOLDEN    the order of the Molden format, which is defined up to g: as
///             GAMESS except for f (xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz);
///             shells beyond g are given in the Standard order
/// Each function is described by its largest exponent a, the first axis
/// that carries it, the larger of the two other exponents b and the first
/// of the two other axes that carries it.  GAMESS itself lists the functions
/// by decreasing a, then decreasing b, then the two axes; libint2 does so
/// for g shells only and lists by decreasing a, first axis, decreasing b,
/// second axis otherwise (the two rules agree up to f).  This follows
/// libint2.
inline std::vector<std::array<int, 3>> cartesian_shell_order(CGShellOrdering ord, int l)
{
    std::vector<std::array<int, 3>> shell;
    if (ord == CGShellOrdering_IntV3) {
        for (int i = 0; i <= l; ++i) {
            for (int k = 0; k <= l - i; ++k) shell.push_back({i, l - i - k, k});
        }
        return shell;
    }
    if (ord == CGShellOrdering_BAGEL) {
        for (int k = 0; k <= l; ++k) {
            for (int j = 0; j <= l - k; ++j) shell.push_back({l - j - k, j, k});
        }
        return shell;
    }
    for (int i = l; i >= 0; --i) {
        for (int j = l - i; j >= 0; --j) shell.push_back({i, j, l - i - j});
    }
    const bool by_shape = ord == CGShellOrdering_GAMESS ||
                          (ord == CGShellOrdering_ORCA && l <= 4) ||
                          (ord == CGShellOrdering_MOLDEN && l <= 4);
    if (!by_shape) return shell;
    if (ord == CGShellOrdering_ORCA && l == 1) return {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};
    if (ord == CGShellOrdering_MOLDEN && l == 3) {
        return {{3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {1, 2, 0}, {2, 1, 0},
                {2, 0, 1}, {1, 0, 2}, {0, 1, 2}, {0, 2, 1}, {1, 1, 1}};
    }
    const bool shape_first = ord != CGShellOrdering_GAMESS || l == 4;
    auto key = [shape_first](const std::array<int, 3>& f) {
        const int a = std::max({f[0], f[1], f[2]});
        const int axis1 = f[0] == a ? 0 : (f[1] == a ? 1 : 2);
        int b = -1;
        int axis2 = -1;
        for (int axis = 0; axis < 3; ++axis) {
            if (axis != axis1 && f[static_cast<std::size_t>(axis)] > b) {
                b = f[static_cast<std::size_t>(axis)];
                axis2 = axis;
            }
        }
        return shape_first ? std::make_tuple(-a, -b, axis1, axis2)
                           : std::make_tuple(-a, axis1, -b, axis2);
    };
    std::sort(shell.begin(), shell.end(),
              [&key](const std::array<int, 3>& f, const std::array<int, 3>& g) {
                  return key(f) < key(g);
              });
    return shell;
}

}  // namespace compat_detail

/// Fills cartindex[l][i][j], the position of x^i y^j z^(l-i-j) in a shell of
/// angular momentum l <= lmax in the order Ord.
template <CGShellOrdering Ord, unsigned int lmax>
struct CGShellOrderingGenerator {
    static void compute(int (&cartindex)[lmax + 1][lmax + 1][lmax + 1])
    {
        for (unsigned int l = 0; l <= lmax; ++l) {
            const auto shell = compat_detail::cartesian_shell_order(Ord, static_cast<int>(l));
            for (std::size_t c = 0; c < shell.size(); ++c) {
                cartindex[l][shell[c][0]][shell[c][1]] = static_cast<int>(c);
            }
        }
    }
};

/// The order Ord for all shells up to lmax, in both directions.
template <CGShellOrdering Ord, unsigned int lmax = LIBINT_CARTGAUSS_MAX_AM>
struct CGShellOrderingData {
    static constexpr unsigned int max_am = lmax;

    struct Triple {
        Triple() : i(0), j(0), k(0) {}
        Triple(int ii, int jj, int kk) : i(ii), j(jj), k(kk) {}
        int i, j, k;
    };

    CGShellOrderingData() : cartindex{}
    {
        CGShellOrderingGenerator<Ord, lmax>::compute(cartindex);
        for (int l = 0; l <= static_cast<int>(lmax); ++l) {
            for (int i = 0; i <= l; ++i) {
                for (int j = 0; j <= l - i; ++j) {
                    cartindex_to_ijk[l][cartindex[l][i][j]] = Triple(i, j, l - i - j);
                }
            }
        }
    }

    /// cartindex[l][i][j]: position of x^i y^j z^(l-i-j)
    int cartindex[lmax + 1][lmax + 1][lmax + 1];
    /// cartindex_to_ijk[l][position]: the exponents
    Triple cartindex_to_ijk[lmax + 1][(lmax + 1) * (lmax + 2) / 2];
};

/// Look-up in the tables of an OrderingData = CGShellOrderingData<Ord, lmax>.
template <typename OrderingData>
struct CGShellInfo {
    /// Position of x^i y^j z^(am-i-j) in the shell.
    static int cartindex(unsigned int am, int i, int j)
    {
        if (am > OrderingData::max_am || i < 0 || j < 0 ||
            i > static_cast<int>(am) || j > static_cast<int>(am) - i) {
            throw std::out_of_range("libint2::CGShellInfo::cartindex: index out of range");
        }
        return data().cartindex[am][i][j];
    }

    /// The exponents of the function at position xyz of the shell.
    template <typename I1, typename I2, typename I3>
    static void cartindex_to_ijk(I1 am, I2 xyz, I3& i, I3& j, I3& k)
    {
        if constexpr (std::is_signed_v<I1>) {
            if (am < 0) {
                throw std::out_of_range("libint2::CGShellInfo::cartindex_to_ijk: negative am");
            }
        }
        if constexpr (std::is_signed_v<I2>) {
            if (xyz < 0) {
                throw std::out_of_range("libint2::CGShellInfo::cartindex_to_ijk: negative xyz");
            }
        }
        const auto uam = static_cast<unsigned int>(am);
        if (uam > OrderingData::max_am) {
            throw std::out_of_range("libint2::CGShellInfo::cartindex_to_ijk: am out of range");
        }
        const auto uxyz = static_cast<std::size_t>(xyz);
        const std::size_t ncart =
            (static_cast<std::size_t>(uam) + 1u) * (static_cast<std::size_t>(uam) + 2u) / 2u;
        if (uxyz >= ncart) {
            throw std::out_of_range("libint2::CGShellInfo::cartindex_to_ijk: xyz out of range");
        }
        const typename OrderingData::Triple& t = data().cartindex_to_ijk[uam][uxyz];
        i = t.i;
        j = t.j;
        k = t.k;
    }

private:
    static const OrderingData& data()
    {
        static const std::unique_ptr<const OrderingData> tables =
            std::make_unique<OrderingData>();
        return *tables;
    }
};

}  // namespace libint2
