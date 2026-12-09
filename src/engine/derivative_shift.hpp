// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "md_eri.hpp"

#include <array>
#include <stdexcept>
#include <string>

namespace libaoint::engine {

// Precomputed component-index and scale lookup for one centre-derivative shift
// (l -> l + 1 or l -> l - 1) along a single Cartesian axis, indexed both by
// source component index in [0, md_eri::kMaxShellCartesian) and as a compact
// sparse list of nonzero `(source, target, scale)` entries.
struct DerivativeShiftMap {
    bool present = false;
    int nnz = 0;
    std::array<int, md_eri::kMaxShellCartesian> source_idx{};
    std::array<int, md_eri::kMaxShellCartesian> target_idx{};
    std::array<double, md_eri::kMaxShellCartesian> nz_scale{};
    std::array<int, md_eri::kMaxShellCartesian> shifted_by_source{};
    std::array<double, md_eri::kMaxShellCartesian> scale_by_source{};
};

struct DerivativeShiftSource {
    DerivativeShiftMap raised;
    DerivativeShiftMap lowered;
};

// Precomposed same-centre 2nd-derivative shift `(l, v1, v2, ax_i, ax_j)`.
struct ComposedSecondShiftMap {
    int nnz = 0;
    std::array<int, md_eri::kMaxShellCartesian> source_idx{};
    std::array<int, md_eri::kMaxShellCartesian> target_idx{};
    std::array<double, md_eri::kMaxShellCartesian> nz_scale{};
};

namespace detail {

using AllDerivativeShiftTables =
    std::array<std::array<DerivativeShiftSource, 3>, md_eri::kMaxShellL>;

// Indexed as [l][v1][v2][ax_i][ax_j] for 0 <= l < md_eri::kMaxShellL - 1.
using AllComposedSecondShiftTables =
    std::array<std::array<std::array<std::array<std::array<ComposedSecondShiftMap, 3>, 3>, 2>, 2>,
               md_eri::kMaxShellL>;

const AllDerivativeShiftTables& derivative_shift_table_storage();
const AllComposedSecondShiftTables& composed_second_shift_table_storage();

}  // namespace detail

// Cached (l, axis) -> raised/lowered shift lookup tables for
// 0 <= l < md_eri::kMaxShellL and 0 <= axis < 3.
inline const DerivativeShiftSource& derivative_shift_tables(int l, int axis)
{
    if (static_cast<unsigned>(axis) >= 3u) [[unlikely]] {
        throw std::out_of_range(
            "derivative axis " + std::to_string(axis) + " is outside [0, 3)");
    }
    if (static_cast<unsigned>(l) >= static_cast<unsigned>(md_eri::kMaxShellL)) [[unlikely]] {
        throw std::length_error(
            "derivative of angular momentum " + std::to_string(l) +
            " requires l+1 support beyond the integral engine limit " +
            std::to_string(md_eri::kMaxShellL));
    }
    return detail::derivative_shift_table_storage()
        [static_cast<std::size_t>(l)][static_cast<std::size_t>(axis)];
}

inline const ComposedSecondShiftMap& composed_second_shift_map(
    int l, int v1, int v2, int ax_i, int ax_j)
{
    if (l < 0 || l >= md_eri::kMaxShellL - 1) [[unlikely]] {
        throw std::out_of_range(
            "second-derivative angular momentum " + std::to_string(l) +
            " is outside [0, " + std::to_string(md_eri::kMaxShellL - 1) + ")");
    }
    if (static_cast<unsigned>(v1) >= 2u || static_cast<unsigned>(v2) >= 2u) [[unlikely]] {
        throw std::out_of_range("second-derivative shift variant is outside [0, 2)");
    }
    if (static_cast<unsigned>(ax_i) >= 3u || static_cast<unsigned>(ax_j) >= 3u) [[unlikely]] {
        throw std::out_of_range("second-derivative axis index is outside [0, 3)");
    }
    return detail::composed_second_shift_table_storage()
        [static_cast<std::size_t>(l)][static_cast<std::size_t>(v1)]
        [static_cast<std::size_t>(v2)][static_cast<std::size_t>(ax_i)]
        [static_cast<std::size_t>(ax_j)];
}

// Build a copy of `src` (whose primitive coefficients already include the x^l
// normalization N(alpha, l, 0, 0)) shifted to angular momentum `new_l` for
// `order` (1 or 2) centre derivatives:
//   * order == 1: new_l is l + 1 or l - 1;
//   * order == 2: new_l is l + 2, l, or l - 2.
// When `update_uid` is true (order == 1), encodes the shift into `out.uid`
// so the ERI pair-data cache can key shifted shells without recomputing pairs.
void make_derivative_shifted_shell(
    const md_eri::Shell& src,
    int order,
    int new_l,
    md_eri::Shell& out,
    bool update_uid = false);

// Return prebuilt order-1 shifted shell (`variant == 0`: raised l+1;
// `variant == 1`: lowered l-1) attached to `src` by `BasisContext` when
// available, otherwise populate `fallback`.
inline const md_eri::Shell& get_or_make_shifted_shell(
    const md_eri::Shell& src,
    int variant,
    md_eri::Shell& fallback)
{
    const md_eri::Shell* pre = (variant == 0) ? src.shifted_up : src.shifted_dn;
    if (pre != nullptr) return *pre;
    make_derivative_shifted_shell(
        src, 1, src.l + (variant == 0 ? 1 : -1), fallback, /*update_uid=*/true);
    return fallback;
}

}  // namespace libaoint::engine
