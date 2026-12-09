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

#include "libaoint/atom.h"
#include "libaoint/basis.h"
#include "libaoint/shell.h"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace libaoint {

namespace detail {
struct BasisContextImpl;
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

    /// Builds a context from flat C-compatible arrays.
    ///   - `angular_momenta[nshells]` : shell angular momentum l >= 0
    ///   - `pure_flags[nshells]`      : 0 = Cartesian, non-zero = solid harmonics
    ///   - `nprims[nshells]`          : number of primitives (> 0) for each shell
    ///   - `exponents`                : packed primitive exponents (sum of nprims)
    ///   - `coeffs`                   : packed contraction coefficients (sum of nprims)
    ///   - `origins_xyz`              : packed shell centres (3 * nshells, Bohr)
    ///   - `embed_norm`               : non-zero absorbs primitive norm and normalizes x^l
    ///   - `shell2atom`               : optional atom index per shell (may be nullptr)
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

    BasisContext(const BasisContext&) = default;
    BasisContext(BasisContext&&) noexcept = default;
    BasisContext& operator=(const BasisContext&) = default;
    BasisContext& operator=(BasisContext&&) noexcept = default;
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

    /// Internal implementation access.
    const detail::BasisContextImpl& impl() const noexcept { return *impl_; }

private:
    explicit BasisContext(std::shared_ptr<const detail::BasisContextImpl> impl) noexcept;
    std::shared_ptr<const detail::BasisContextImpl> impl_;
};

}  // namespace libaoint
