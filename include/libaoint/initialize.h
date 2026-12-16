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

namespace libaoint {

/// Orderings of the real solid harmonics within a shell.
enum SHGShellOrdering {
    SHGShellOrdering_Standard = 1,  ///< m = -l, ..., +l
    SHGShellOrdering_Gaussian = 2,  ///< m = 0, +1, -1, ..., +l, -l
    SHGShellOrdering_MOLDEN = 3     ///< same as Gaussian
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

/// Stops the library: diagnostics are switched off, global conventions
/// (`verbose_stream()`, `solid_harmonics_ordering()`,
/// `Shell::do_enforce_unit_normalization()`, `default_screening_method()`)
/// return to their defaults, and the calling thread's internal caches and
/// scratch buffers are released.
void finalize();

/// Selects the default order in which engines and SolidHarmonicsCoefficients
/// present the solid harmonics of a shell when constructed without an explicit
/// per-instance ordering.
/// @throw std::invalid_argument for a value that is not an ordering
void set_solid_harmonics_ordering(SHGShellOrdering sho);
SHGShellOrdering solid_harmonics_ordering();

/// Stream for diagnostics (`std::clog` when `!initialized()`, or unless
/// `initialize(os)` was used).  Note: `std::ostream` is not internally
/// thread-safe, so external writes to the returned stream must not race with
/// `finalize()` or concurrent library diagnostic output.
std::ostream& verbose_stream();

/// Whether diagnostics may be written; false whenever !initialized().
bool verbose();

}  // namespace libaoint
