// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "md_eri.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace gtoint::engine {

struct DerivativeFoldedShiftTerm {
    md_eri::Shell shell;
    std::vector<int> source_component_indices;
    std::vector<int> shifted_component_indices;
    std::vector<double> component_scales;
    // Precomputed lookups indexed by source_component_index in [0, kMaxShellCartesian).
    // shifted_by_source_table[idx] = shifted_component_index, or -1 if not present.
    // scale_by_source_table[idx]   = corresponding scale (0 if not present).
    std::array<int, md_eri::kMaxShellCartesian> shifted_by_source_table{};
    std::array<double, md_eri::kMaxShellCartesian> scale_by_source_table{};
    bool present = false;
};

struct DerivativeFoldedShiftSource {
    DerivativeFoldedShiftTerm raised;
    DerivativeFoldedShiftTerm lowered;
};

DerivativeFoldedShiftSource make_folded_derivative_shift_source(
    const md_eri::Shell& shell,
    int derivative_axis);

class DerivativeShiftShellCache {
public:
    explicit DerivativeShiftShellCache(const std::vector<md_eri::Shell>& shells);

    [[nodiscard]] const DerivativeFoldedShiftSource& folded_terms(
        int shell_index,
        int derivative_axis);

private:
    struct ShellEntry {
        std::array<DerivativeFoldedShiftSource, 3> folded_by_axis;
        std::array<bool, 3> ready{};
    };

    void build_axis(int shell_index, int derivative_axis);

    const std::vector<md_eri::Shell>& shells_;
    std::vector<ShellEntry> entries_;
};

enum class DerivativeShellVariant : int {
    original = 0,
    raised = 1,
    lowered = 2,
};

constexpr int kDerivativeShellVariantCount = 3;

// Folded derivative shift shells are axis-independent; axis-specific component
// maps and scales stay in DerivativeFoldedShiftTerm.
struct DerivativeShiftedShellSignature {
    int shell_index = 0;
    int angular_delta = 0;
    int derivative_order = 0;

    [[nodiscard]] bool operator==(
        const DerivativeShiftedShellSignature& other) const noexcept = default;
};

struct DerivativeShiftedEriQuartetKey {
    std::array<DerivativeShiftedShellSignature, 4> shells{};

    [[nodiscard]] bool operator==(
        const DerivativeShiftedEriQuartetKey& other) const noexcept = default;
};

class DerivativeShiftedEriQuartetCache {
public:
    void clear() noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] const md_eri::Result* find(
        const DerivativeShiftedEriQuartetKey& key) const noexcept;
    md_eri::Result& store(DerivativeShiftedEriQuartetKey key, md_eri::Result result);

private:
    struct Entry {
        DerivativeShiftedEriQuartetKey key;
        md_eri::Result result;
    };

    std::vector<Entry> entries_;
};

inline int derivative_shell_variant_angular_delta(
    DerivativeShellVariant variant) noexcept
{
    switch (variant) {
    case DerivativeShellVariant::raised:
        return 1;
    case DerivativeShellVariant::lowered:
        return -1;
    case DerivativeShellVariant::original:
        break;
    }
    return 0;
}

inline DerivativeShiftedShellSignature original_derivative_shell_signature(
    int shell_index) noexcept
{
    return {shell_index, 0, 0};
}

inline void apply_derivative_shell_variant(
    DerivativeShiftedShellSignature& signature,
    DerivativeShellVariant variant) noexcept
{
    if (variant == DerivativeShellVariant::original) {
        return;
    }
    signature.angular_delta += derivative_shell_variant_angular_delta(variant);
    ++signature.derivative_order;
}

inline DerivativeShiftedEriQuartetKey original_derivative_eri_quartet_key(
    const std::array<int, 4>& shell_indices) noexcept
{
    return {{
        original_derivative_shell_signature(shell_indices[0]),
        original_derivative_shell_signature(shell_indices[1]),
        original_derivative_shell_signature(shell_indices[2]),
        original_derivative_shell_signature(shell_indices[3]),
    }};
}

inline int derivative_shell_cache_id(
    int shell_index,
    DerivativeShellVariant variant) noexcept
{
    return shell_index * kDerivativeShellVariantCount +
        static_cast<int>(variant);
}

inline std::array<int, 4> original_derivative_shell_ids(
    const std::array<int, 4>& shell_indices) noexcept
{
    return {
        derivative_shell_cache_id(shell_indices[0], DerivativeShellVariant::original),
        derivative_shell_cache_id(shell_indices[1], DerivativeShellVariant::original),
        derivative_shell_cache_id(shell_indices[2], DerivativeShellVariant::original),
        derivative_shell_cache_id(shell_indices[3], DerivativeShellVariant::original),
    };
}

inline std::array<int, 4> shifted_derivative_shell_ids(
    const std::array<int, 4>& shell_indices,
    int shifted_position,
    DerivativeShellVariant shifted_variant) noexcept
{
    auto ids = original_derivative_shell_ids(shell_indices);
    ids[static_cast<std::size_t>(shifted_position)] =
        derivative_shell_cache_id(
            shell_indices[static_cast<std::size_t>(shifted_position)],
            shifted_variant);
    return ids;
}

struct DerivativeShiftGroup {
    std::vector<md_eri::Shell> terms;
};

std::vector<DerivativeShiftGroup> make_derivative_shift_groups(
    const md_eri::Shell& shell,
    int derivative_axis);

} // namespace gtoint::engine
