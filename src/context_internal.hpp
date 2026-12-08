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

// Allocate a block of `count` unique non-zero internal shell UIDs in
// `[0x10000u, 0x3FFFFFFFu]` (disjoint from `ShellUidRegistry`'s `[1, 32768]`).
// Returns 0 if the 30-bit counter space would be exceeded, in which case
// callers fall back to `uid = 0` (content-hashed pair caching).
std::uint32_t allocate_context_uid_block(std::size_t count) noexcept;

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
