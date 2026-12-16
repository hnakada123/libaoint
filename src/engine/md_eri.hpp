// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "math_tables.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace libaoint::engine {

/// Thrown by internal engines when an angular momentum or Hermite order exceeds
/// compiled kernel/table limits.  Inherits from `std::length_error` so existing
/// C++ catch blocks remain compatible while the C ABI can map it by type.
class am_limit_exceeded : public std::length_error {
public:
    using std::length_error::length_error;
};

/// Collision-free typed shell identifier encoding origin domain (`thread_local`
/// registry, immutable `BasisContext`, or unit shell), 56-bit base index, and
/// derivative-shift path (`depth <= 2` ternary shift code in `0..6`).
/// Bit 63 is kept 0 so pair-screening caches can tag `Conservative` vs `Original`.
class ShellId {
public:
    enum class Domain : std::uint8_t {
        none = 0,
        thread_local_reg = 1,
        context = 2,
        unit = 3,
    };

    static constexpr std::uint64_t kMaxIndex = (1ULL << 56) - 1ULL;

    constexpr ShellId() noexcept = default;

    static constexpr ShellId thread_local_id(std::uint32_t idx) noexcept
    {
        return idx == 0u
                   ? ShellId{}
                   : make(Domain::thread_local_reg, static_cast<std::uint64_t>(idx), 0u);
    }

    static constexpr ShellId context_id(std::uint64_t idx) noexcept
    {
        return (idx == 0ULL || idx > kMaxIndex) ? ShellId{} : make(Domain::context, idx, 0u);
    }

    static constexpr ShellId unit() noexcept
    {
        return make(Domain::unit, 0ULL, 0u);
    }

    constexpr bool valid() const noexcept { return raw_ != 0ULL; }
    constexpr std::uint64_t raw() const noexcept { return raw_; }

    constexpr Domain domain() const noexcept
    {
        return static_cast<Domain>((raw_ >> 4) & 0x3ULL);
    }

    constexpr std::uint8_t shift_code() const noexcept
    {
        return static_cast<std::uint8_t>(raw_ & 0xFULL);
    }

    constexpr ShellId shifted(bool raise) const noexcept
    {
        if (!valid() || domain() == Domain::unit) return ShellId{};
        const std::uint8_t code = shift_code();
        if (code >= 3u) return ShellId{};
        const std::uint8_t next_code =
            (code == 0u)
                ? static_cast<std::uint8_t>(raise ? 1u : 2u)
                : static_cast<std::uint8_t>(code * 2u + (raise ? 1u : 2u));
        return ShellId{(raw_ & ~0xFULL) | static_cast<std::uint64_t>(next_code)};
    }

    constexpr std::uint64_t screening_key(bool conservative) const noexcept
    {
        return valid() ? (raw_ | (conservative ? (1ULL << 63) : 0ULL)) : 0ULL;
    }

    constexpr bool operator==(const ShellId& other) const noexcept = default;

private:
    explicit constexpr ShellId(std::uint64_t raw) noexcept : raw_(raw) {}

    static constexpr ShellId make(Domain dom, std::uint64_t idx, std::uint8_t shift) noexcept
    {
        return ShellId{(idx << 6) |
                       (static_cast<std::uint64_t>(dom) << 4) |
                       static_cast<std::uint64_t>(shift & 0xFu)};
    }

    std::uint64_t raw_ = 0;
};

namespace md_eri {

constexpr int kMaxAngularMomentum = 6;          // up to i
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
    ShellId id{};
    double single_prim_inv_exp = 0.0;
    const Shell* shifted_up = nullptr;
    const Shell* shifted_dn = nullptr;
};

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
