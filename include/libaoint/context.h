// SPDX-License-Identifier: Apache-2.0
//
// Immutable pre-validated basis context for index-based integral evaluation
// and Schwarz / derivative-Schwarz screening.
//
// Unlike passing mutable `libaoint::Shell` objects to `Engine::compute()` on
// every quartet, `BasisContext` validates shells, precomputes function-offset
// and shell-to-atom maps, and assigns collision-free internal UIDs once at
// construction time.  A `BasisContext` is immutable and safe to share across
// any number of threads without synchronization.

#pragma once

#include "libaoint/shell.h"
#include "libaoint/span.h"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace libaoint {

struct Atom;
class BasisSet;

namespace detail {
struct BasisContextImpl;
struct InternalAccess;
}

class BasisContext {
public:
    /// Empty context (`nshells() == 0`).
    BasisContext();

    /// Builds a context from `BasisSet`, using `basis.shell2atom()` when
    /// available (otherwise shells have `shell_atom(sh) == -1`).
    explicit BasisContext(const BasisSet& basis);

    /// Builds a context from `BasisSet` and matches shell centres to `atoms`.
    BasisContext(const BasisSet& basis, const std::vector<Atom>& atoms);

    /// Builds a context from an explicit shell list and optional atom indices
    /// (`shell2atom[sh] < 0` marks a floating centre not tied to any atom).
    explicit BasisContext(const std::vector<Shell>& shells,
                          const int* shell2atom = nullptr,
                          std::size_t shell2atom_len = 0);

    BasisContext(const std::vector<Shell>& shells, const std::vector<int>& shell2atom);
    BasisContext(const std::vector<Shell>& shells, const std::vector<long>& shell2atom);

    /// Builds a context from contiguous shell and optional atom-index views
    /// (`Span<const Shell>`, `std::array`, C arrays, `svector<Shell>`, etc.).
    explicit BasisContext(Span<const Shell> shells, Span<const int> shell2atom = {});
    static BasisContext from_shells(Span<const Shell> shells, Span<const int> shell2atom = {});

    /// Builds a context from flat C-compatible arrays (reading the global
    /// `Shell::do_enforce_unit_normalization()` flag when `embed_norm != 0`).
    static BasisContext from_flat(
        std::size_t nshells,
        const int* angular_momenta,
        const int* pure_flags,
        const std::size_t* nprims,
        const double* exponents,
        const double* coeffs,
        const double* origins_xyz,
        int embed_norm = 1,
        const int* shell2atom = nullptr);

    /// Thread-safe overload taking an explicit `enforce_unit_norm` flag
    /// instead of reading `Shell::do_enforce_unit_normalization()`.
    static BasisContext from_flat(
        std::size_t nshells,
        const int* angular_momenta,
        const int* pure_flags,
        const std::size_t* nprims,
        const double* exponents,
        const double* coeffs,
        const double* origins_xyz,
        bool embed_norm,
        bool enforce_unit_norm,
        const int* shell2atom = nullptr);

    BasisContext(const BasisContext&) = default;
    BasisContext(BasisContext&&) noexcept;
    BasisContext& operator=(const BasisContext&) = default;
    BasisContext& operator=(BasisContext&&) noexcept;
    ~BasisContext() = default;

    bool empty() const noexcept;
    int nshells() const noexcept;
    std::size_t nbf() const noexcept;
    /// Largest angular momentum in the basis, or -1 if empty.
    int max_l() const noexcept;
    std::size_t max_nprim() const noexcept;
    std::size_t max_shell_size() const noexcept;
    /// 1 + largest non-negative atom index in `shell2atom()`, or 0 if none.
    int natoms() const noexcept;

    /// Returns true if `other` shares the same underlying context or has
    /// identical shells.
    bool same_shells(const BasisContext& other) const noexcept;

    int shell_l(int sh) const;
    bool shell_pure(int sh) const;
    std::size_t shell_size(int sh) const;
    std::size_t shell_nprim(int sh) const;
    std::size_t shell_bf_offset(int sh) const;
    /// Number of basis functions in the half-open shell range `[sh_begin, sh_end)`.
    std::size_t shell_range_nbf(int sh_begin, int sh_end) const;
    /// Atom index of shell `sh`, or -1 if unassigned / floating.
    int shell_atom(int sh) const;
    std::array<double, 3> shell_origin(int sh) const;

    const Shell& shell(int sh) const;
    const std::vector<Shell>& shells() const noexcept;
    const std::vector<std::size_t>& shell2bf() const noexcept;
    const std::vector<int>& shell2atom() const noexcept;

private:
    friend struct detail::InternalAccess;
    const detail::BasisContextImpl& impl() const noexcept { return *impl_; }

    std::shared_ptr<const detail::BasisContextImpl> impl_;
};

}  // namespace libaoint
