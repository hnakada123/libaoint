// SPDX-License-Identifier: Apache-2.0
//
// Library start-up / shut-down and the global conventions, modelled on
// libint2's initialize.h.
//
// libaoint needs no global set-up to compute integrals: initialize() and
// finalize() only switch the state reported by initialized() and the
// diagnostic output on and off.

#pragma once

#include <iosfwd>
#include <string>

namespace libaoint {

/// Orderings of the real solid harmonics within a shell.
enum SHGShellOrdering {
    SHGShellOrdering_Standard = 1,  ///< m = -l, ..., +l
    SHGShellOrdering_Gaussian = 2,  ///< m = 0, +1, -1, ..., +l, -l
    SHGShellOrdering_MOLDEN         ///< same as Gaussian
};

/// Orderings of the Cartesian functions within a shell.  libaoint computes in
/// the standard (CCA) order: xx, xy, xz, yy, yz, zz, ...
enum CGShellOrdering {
    CGShellOrdering_Standard = 1,
    CGShellOrdering_IntV3 = 2,
    CGShellOrdering_GAMESS = 3,
    CGShellOrdering_ORCA = 4,
    CGShellOrdering_BAGEL = 5,
    CGShellOrdering_MOLDEN
};

/// Normalization of the Cartesian functions of a shell.
enum class CartesianShellNormalization {
    standard,  ///< every function carries the factor that normalizes x^l
    uniform    ///< every function has unit norm
};

/// Whether initialize() has been called since the last finalize().
bool initialized();

/// Starts the library; does nothing if it is already started.
/// @param verbose whether diagnostics may be written to verbose_stream()
void initialize(bool verbose = false);

/// Starts the library with diagnostics written to `os`; does nothing if it
/// is already started.  The caller must ensure `os` remains alive until
/// finalize() has been called (and no concurrent diagnostic writes remain in
/// flight).
void initialize(std::ostream& os);

/// Stops the library: diagnostics are switched off, verbose_stream() and
/// solid_harmonics_ordering() return to their defaults, and the calling
/// thread's internal caches and scratch buffers are released.
void finalize();

/// Selects the order in which Engine and SolidHarmonicsCoefficients present
/// the solid harmonics of a shell.  An Engine uses the ordering that was
/// selected when it was constructed; as in libint2, select it before
/// creating engines (or shared SolidHarmonicsCoefficients) and before any
/// other thread uses the library.
/// @throw std::invalid_argument for a value that is not an ordering
void set_solid_harmonics_ordering(SHGShellOrdering sho);
SHGShellOrdering solid_harmonics_ordering();

/// Stream for diagnostics (std::clog unless initialize(os) was used).
std::ostream& verbose_stream();

/// Whether diagnostics may be written; false whenever !initialized().
bool verbose();

namespace detail {

/// Writes one diagnostic line to verbose_stream() under the initialization
/// mutex when verbose() is true (safe for concurrent callers).
void write_verbose_line(const std::string& message);

}  // namespace detail

}  // namespace libaoint
