// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim.
//
// Putting this directory on the include path (with CMake: linking
// gtoint::libint2_compat instead of gtoint::gtoint) makes
//
//     #include <libint2.hpp>          (or the individual <libint2/...> headers)
//     libint2::initialize();
//     libint2::Engine engine(libint2::Operator::coulomb, max_nprim, max_l, 1);
//     ...
//
// compile against gtoint: `libint2` is a namespace alias of `gtoint`, and the
// LIBINT* / LIBINT2_* configuration macros describe what gtoint computes.
//
// The interface is re-implemented from libint2's documented behaviour; no
// libint2 code is included.  tests/test_libint2_api.cpp checks it, and is
// built against the real libint2 as well when one is installed.
//
// What the shim does not cover:
//   * operators other than overlap, kinetic, nuclear, coulomb, erf_coulomb
//     and erfc_coulomb (an Engine for them cannot be constructed), the
//     Gaussian ordering of solid harmonics, the uniform normalization and
//     the non-standard orderings of Cartesian shells, read_dotxyz_pbc;
//   * the headers diis.h, soad_fock.h, dfbs_generator.h, lcao/*.h, ...:
//     including them stops the compilation with a message;
//   * the C interface of <libint2.h>;
//   * because `libint2` is an alias, client code cannot declare things
//     inside it: `namespace libint2 { class Engine; }` does not compile.
//     Include <libint2/engine.h> (etc.) instead of forward-declaring.
// GTOINT_LIBINT2_COMPAT is defined for code that has to tell the shim from
// the real library.

#pragma once

#include "../../gtoint.hpp"
#include "libint2/config.h"
#include "libint2/cxxapi.h"
