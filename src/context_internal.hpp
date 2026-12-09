// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal representation of `libaoint::BasisContext` shared with `Evaluator`
// and `SchwarzBounds`.

#include "libaoint/context.h"
#include "libaoint/evaluator.h"

#include "engine/engine_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::detail {

struct BasisContextImpl {
    std::vector<Shell> shells;
    std::vector<engine::md_eri::Shell> engine_shells;
    std::vector<engine::md_eri::Shell> shells_up1;
    std::vector<engine::md_eri::Shell> shells_dn1;
    std::vector<engine::md_eri::Shell> shells_up2;
    std::vector<engine::md_eri::Shell> shells_mid2;
    std::vector<engine::md_eri::Shell> shells_dn2;
    std::vector<std::size_t> shell_sizes;
    std::vector<std::size_t> shell2bf;
    std::vector<int> shell2atom;
    std::size_t nbf = 0;
    std::size_t max_nprim = 0;
    std::size_t max_shell_size = 0;
    int max_l = -1;
    int natoms = 0;
};

struct QuartetAtomGroups {
    int group_count = 0;
    std::array<int, 4> atom_of_group{{-1, -1, -1, -1}};
    std::array<std::uint8_t, 4> center_mask_of_group{{0, 0, 0, 0}};
};

// Group 4 shell centres by nuclear atom index (`>= 0`); floating centres (`< 0`)
// receive distinct negative group tags `(-1 - pos)`.
inline QuartetAtomGroups group_quartet_atoms(const std::array<int, 4>& atoms) noexcept
{
    QuartetAtomGroups out;
    for (int pos = 0; pos < 4; ++pos) {
        const int atom = atoms[static_cast<std::size_t>(pos)];
        int g = -1;
        if (atom >= 0) {
            for (int idx = 0; idx < out.group_count; ++idx) {
                if (out.atom_of_group[static_cast<std::size_t>(idx)] == atom) {
                    g = idx;
                    break;
                }
            }
        }
        if (g < 0) {
            g = out.group_count++;
            out.atom_of_group[static_cast<std::size_t>(g)] = (atom >= 0) ? atom : (-1 - pos);
        }
        out.center_mask_of_group[static_cast<std::size_t>(g)] |=
            static_cast<std::uint8_t>(1u << pos);
    }
    return out;
}

// Allocate a block of `count` unique non-zero 64-bit internal shell UIDs in
// `[0x80000ULL, 0x03FFFFFFFFFFFFFFULL]` (disjoint from `ShellUidRegistry`'s
// `[1, 32768]` across all derivative shift depths).  Returns 0 only if the
// 58-bit counter space would be exceeded.
std::uint64_t allocate_context_uid_block(std::size_t count) noexcept;

// Optional hooks implemented in `src/schwarz.cpp` (Phase 2); return `true`
// (keep) when `bounds == nullptr`.
bool check_schwarz_cutoff_2body(
    const SchwarzBounds* bounds,
    BraKet braket,
    int deriv_order,
    int s0, int s1, int s2, int s3,
    double cutoff) noexcept;

void apply_deriv1_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomPlan& plan) noexcept;

void apply_deriv2_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomHessianPlan& plan) noexcept;

}  // namespace libaoint::detail
