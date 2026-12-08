// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "math_tables.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace libaoint::engine {

namespace md_eri {

constexpr int kMaxAngularMomentum = 6;          // up to i
constexpr int kMaxCartesian = 28;               // i shell size
// Shells the general path (md_general) and the derivative shifts accept:
// the optimized kernels and their tables stop at kMaxAngularMomentum.
constexpr int kMaxShellL = 8;
constexpr int kMaxShellCartesian = 45;

struct AngularIndex {
    int lx;
    int ly;
    int lz;
};

struct Primitive {
    double exponent = 0.0;
    double coefficient = 0.0;
};

struct Shell {
    int l = 0;
    std::array<double, 3> center{0.0, 0.0, 0.0};
    std::vector<Primitive> primitives;
    std::uint32_t uid = 0;
    std::uint8_t uid_shift_depth = 0;
    double single_prim_inv_exp = 0.0;
    const Shell* shifted_up = nullptr;
    const Shell* shifted_dn = nullptr;
};

inline constexpr int num_cartesian(int l) noexcept
{
    return ncart(l);
}
const std::vector<AngularIndex>& cartesian_components(int l);

}  // namespace md_eri

// Whether `s` is the constant unit shell (s-type, single primitive with
// exponent 0 and coefficient 1) used in 3- and 2-centre integrals.
inline bool is_unit_shell(const md_eri::Shell& s) noexcept
{
    return s.l == 0 && s.primitives.size() == 1 &&
           s.primitives[0].exponent == 0.0 && s.primitives[0].coefficient == 1.0;
}

}  // namespace libaoint::engine
