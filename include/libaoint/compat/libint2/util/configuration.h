// SPDX-License-Identifier: Apache-2.0
//
// libint2 compatibility shim: <libint2/util/configuration.h> --
// configuration_accessor, supports, and the version / citation functions.
//
// The version is that of the libint2 interface the shim follows
// (LIBINT_VERSION); the citation describes libaoint, the library that does
// the computing.

#pragma once

#include "../config.h"
#include "../../../configuration.h"

#include <string>
#include <tuple>

namespace libint2 {

/// (major, minor, micro) of the libint2 interface the shim follows.
inline std::tuple<int, int, int> libint_version()
{
    return std::tuple<int, int, int>(LIBINT_MAJOR_VERSION, LIBINT_MINOR_VERSION,
                                     LIBINT_MICRO_VERSION);
}

/// LIBINT_VERSION; `ext` (libint2: append the distance from the release)
/// makes no difference.
inline std::string libint_version_string(bool ext = true)
{
    (void)ext;
    return LIBINT_VERSION;
}

/// libint2: the git commit the library was generated from.  Empty here.
inline std::string libint_commit() { return std::string(); }

/// What to cite: libaoint, not Libint.
inline std::string libint_reference()
{
    return "libaoint " LIBAOINT_VERSION
           ": integrals over Gaussian-type orbitals behind a libint2-compatible interface "
           "(interface of Libint " LIBINT_VERSION ")";
}

/// libaoint has no DOI.
inline std::string libint_reference_doi() { return std::string(); }

inline std::string libint_bibtex()
{
    return "@Misc{libaoint,\n"
           "  Title = {libaoint: integrals over Gaussian-type orbitals behind a "
           "libint2-compatible interface},\n"
           "  Note = {version " LIBAOINT_VERSION "}\n"
           "}\n";
}

}  // namespace libint2
