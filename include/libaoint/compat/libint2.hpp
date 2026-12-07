// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim.
//
// Putting this directory on the include path (with CMake: linking
// libaoint::libint2_compat instead of libaoint::libaoint) makes
//
//     #include <libint2.hpp>          (or the individual <libint2/...> headers)
//     libint2::initialize();
//     libint2::Engine engine(libint2::Operator::coulomb, max_nprim, max_l, 1);
//     ...
//
// compile against libaoint: `namespace libint2` imports `::libaoint` and houses
// libint2-only compatibility helpers, while the LIBINT* / LIBINT2_*
// configuration macros describe what libaoint computes.
//
// The interface is re-implemented from libint2's documented behaviour; no
// libint2 code is included.  tests/test_libint2_api.cpp checks it, and is
// built against the real libint2 as well when one is installed.
//
// What the shim does not cover:
//   * <libint2/lcao/1body.h>, which in libint2 is the source of its
//     Hartree-Fock example program (it defines main()), not an interface;
//   * the C interface of <libint2.h> (Libint_t, libint2_build_*), and the
//     Fortran and Python interfaces built on it;
//   * libint2's low-level G12 class (geminal integrals with their
//     commutators): its macros (LIBINT_INCLUDE_G12, ...) are left undefined,
//     as a libint2 build without it leaves them.  The geminal operators of
//     Engine (cgtg, ...) do not depend on it;
//   * because core classes are defined in `::libaoint` and imported into
//     `namespace libint2`, forward-declaring them directly inside
//     `namespace libint2` (`namespace libint2 { class Engine; }`) conflicts
//     with the imported types; include <libint2/engine.h> (etc.) instead.
//     Reopening `namespace libint2` for client helpers and specializing
//     `libint2::diis::traits` are supported.
// The headers that work with matrices (diis.h, soad_fock.h,
// dfbs_generator.h, lcao/molden.h, pivoted_cholesky.h) need Eigen, as
// libint2's do.  Where libaoint's behaviour differs from libint2 2.13.1 on
// purpose (r12 integrals, the error DIIS returns when asked to extrapolate
// it, Molden export of shells off the atoms) the header concerned says so.
// LIBAOINT_LIBINT2_COMPAT is defined for code that has to tell the shim from
// the real library.

#pragma once

#include "../../libaoint.hpp"
#include "libint2/config.h"
#include "libint2/cxxapi.h"
