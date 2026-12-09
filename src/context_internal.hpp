// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal representation of `libaoint::BasisContext` shared with `Evaluator`
// and `SchwarzBounds`.

#include "libaoint/context.h"

#include "engine/engine_types.hpp"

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

// Allocate a block of `count` unique non-zero 64-bit internal shell UIDs in
// `[0x80000ULL, 0x03FFFFFFFFFFFFFFULL]` (disjoint from `ShellUidRegistry`'s
// `[1, 32768]` across all derivative shift depths).  Returns 0 only if the
// 58-bit counter space would be exceeded.
std::uint64_t allocate_context_uid_block(std::size_t count) noexcept;

}  // namespace libaoint::detail
