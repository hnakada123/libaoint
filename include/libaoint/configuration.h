// SPDX-License-Identifier: Apache-2.0
//
// What this build of the library can compute, in the vocabulary of
// libint2::configuration_accessor() / libint2::supports().

#pragma once

#include <string>

namespace libaoint {

/// The semicolon-separated list of the classes of integrals libaoint
/// computes, named as libint2 names its build components:
///   ss                  the standard orderings of the functions in a shell
///   onebody_ll_dN       overlap, kinetic and nuclear integrals of shells up
///                       to l, with geometrical derivatives of order N
///   eri_llll_dN         4-centre two-electron integrals
///   eri_llF_dN          3-centre integrals of orbital shells up to l with a
///                       fitting shell up to F (upper case: Cartesian or
///                       solid harmonic; lower case: solid harmonic)
///   eri_FF_dN, eri_ff_dN   2-centre integrals
/// with l one of s, p, d, f, g, h, i, F also k, and N one of 0, 1, 2.  Every
/// class is listed for each angular momentum up to its limit (max_am() for
/// l, max_am_fitting() for F).
std::string configuration_accessor();

/// Whether `component` is in configuration_accessor().
bool supports(std::string component);

}  // namespace libaoint
