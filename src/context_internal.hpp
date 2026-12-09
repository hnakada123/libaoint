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

}  // namespace libaoint::detail
