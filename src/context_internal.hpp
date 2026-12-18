// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal representation of `libaoint::BasisContext` shared with `Evaluator`
// and `SchwarzBounds`.  1st- and 2nd-derivative shifted shell tables are
// populated lazily via `std::call_once` when a derivative `Evaluator` or
// `SchwarzBounds` is constructed, keeping `d0`-only contexts lightweight.

#include "libaoint/context.h"

#include "internal_access.hpp"

#include "engine/engine_types.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint::detail {

struct BasisContextImpl {
    std::vector<Shell> shells;
    mutable std::vector<engine::md_eri::Shell> engine_shells;
    mutable std::once_flag d1_once;
    mutable std::once_flag d2_once;
    mutable std::vector<engine::md_eri::Shell> shells_up1;
    mutable std::vector<engine::md_eri::Shell> shells_dn1;
    mutable std::vector<engine::md_eri::Shell> shells_up2;
    mutable std::vector<engine::md_eri::Shell> shells_mid2;
    mutable std::vector<engine::md_eri::Shell> shells_dn2;
    std::vector<std::size_t> shell_sizes;
    std::vector<std::size_t> shell2bf;
    std::vector<int> shell2atom;
    std::size_t nbf = 0;
    std::size_t max_nprim = 0;
    std::size_t max_shell_size = 0;
    std::uint64_t shell2atom_hash = 0;
    int max_l = -1;
    int natoms = 0;
    bool has_negative_atom = false;

    void ensure_shifted_shells(int max_deriv_order) const;
};

inline bool same_atom_map(const BasisContext& a, const BasisContext& b) noexcept
{
    const auto& ia = impl_of(a);
    const auto& ib = impl_of(b);
    if (&ia == &ib) return true;
    if (ia.shell2atom_hash != ib.shell2atom_hash ||
        ia.shell2atom.size() != ib.shell2atom.size() ||
        ia.natoms != ib.natoms ||
        ia.has_negative_atom != ib.has_negative_atom) {
        return false;
    }
    return ia.shell2atom == ib.shell2atom;
}

}  // namespace libaoint::detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
