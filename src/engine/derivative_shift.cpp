// SPDX-License-Identifier: Apache-2.0

#include "derivative_shift.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace gtoint::engine {

namespace {

int component_power(const md_eri::AngularIndex& c, int axis)
{
    switch (axis) {
    case 0: return c.lx;
    case 1: return c.ly;
    case 2: return c.lz;
    default: throw std::out_of_range("Cartesian component axis is outside [0, 3)");
    }
}

md_eri::AngularIndex shifted_component(
    const md_eri::AngularIndex& c, int axis, int delta)
{
    md_eri::AngularIndex s = c;
    switch (axis) {
    case 0: s.lx += delta; break;
    case 1: s.ly += delta; break;
    case 2: s.lz += delta; break;
    default: throw std::out_of_range("Cartesian component axis is outside [0, 3)");
    }
    return s;
}

int odd_double_factorial(int n) noexcept
{
    int result = 1;
    for (int k = 2 * n - 1; k >= 1; k -= 2) {
        result *= k;
    }
    return result;
}

int component_df_product(const md_eri::AngularIndex& c) noexcept
{
    return odd_double_factorial(c.lx) *
           odd_double_factorial(c.ly) *
           odd_double_factorial(c.lz);
}

int cartesian_component_index(int l, const md_eri::AngularIndex& target)
{
    const auto& comps = md_eri::cartesian_components(l);
    for (std::size_t idx = 0; idx < comps.size(); ++idx) {
        if (comps[idx].lx == target.lx &&
            comps[idx].ly == target.ly &&
            comps[idx].lz == target.lz) {
            return static_cast<int>(idx);
        }
    }
    throw std::logic_error("Cartesian component was not found in shell ordering");
}

DerivativeShiftSource build_shift_source(int l, int axis)
{
    DerivativeShiftSource src;
    src.raised.shifted_by_source.fill(-1);
    src.raised.scale_by_source.fill(0.0);
    src.lowered.shifted_by_source.fill(-1);
    src.lowered.scale_by_source.fill(0.0);

    const auto& comps = md_eri::cartesian_components(l);
    src.raised.present = true;
    for (std::size_t s = 0; s < comps.size(); ++s) {
        const auto& c = comps[s];
        const double src_df = static_cast<double>(component_df_product(c));

        const auto up = shifted_component(c, axis, +1);
        src.raised.shifted_by_source[s] = cartesian_component_index(l + 1, up);
        src.raised.scale_by_source[s] =
            std::sqrt(static_cast<double>(component_df_product(up)) / src_df);

        const int power = component_power(c, axis);
        if (power > 0) {
            const auto down = shifted_component(c, axis, -1);
            src.lowered.shifted_by_source[s] = cartesian_component_index(l - 1, down);
            src.lowered.scale_by_source[s] =
                -2.0 * static_cast<double>(power) *
                std::sqrt(static_cast<double>(component_df_product(down)) / src_df);
            src.lowered.present = true;
        }
    }
    return src;
}

}  // namespace

const DerivativeShiftSource& derivative_shift_tables(int l, int axis)
{
    if (axis < 0 || axis >= 3) {
        throw std::out_of_range(
            "derivative axis " + std::to_string(axis) + " is outside [0, 3)");
    }
    if (l < 0 || l >= md_eri::kMaxShellL) {
        throw std::length_error(
            "derivative of angular momentum " + std::to_string(l) +
            " requires l+1 support beyond the integral engine limit " +
            std::to_string(md_eri::kMaxShellL));
    }
    static const auto table = [] {
        std::array<std::array<DerivativeShiftSource, 3>, md_eri::kMaxShellL> t;
        for (int am = 0; am < md_eri::kMaxShellL; ++am) {
            for (int ax = 0; ax < 3; ++ax) {
                t[static_cast<std::size_t>(am)][static_cast<std::size_t>(ax)] =
                    build_shift_source(am, ax);
            }
        }
        return t;
    }();
    return table[static_cast<std::size_t>(l)][static_cast<std::size_t>(axis)];
}

void make_derivative_shifted_shell(
    const md_eri::Shell& src,
    int order,
    int new_l,
    md_eri::Shell& out,
    bool update_uid)
{
    const int l = src.l;
    out.l = new_l;
    out.center = src.center;
    if (update_uid && order == 1 && src.uid > 0 && src.uid_shift_depth < 2) {
        out.uid = src.uid * 3u + (new_l > l ? 1u : 2u);
        out.uid_shift_depth = static_cast<std::uint8_t>(src.uid_shift_depth + 1u);
    } else {
        out.uid = 0;
        out.uid_shift_depth = 0;
    }

    const std::size_t nprim = src.primitives.size();
    out.primitives.resize(nprim);

    if (order == 1) {
        if (new_l == l + 1) {
            const double fac = 2.0 / std::sqrt(static_cast<double>(2 * l + 1));
            for (std::size_t p = 0; p < nprim; ++p) {
                const double a = src.primitives[p].exponent;
                out.primitives[p] = {a, src.primitives[p].coefficient * (fac * a)};
            }
        } else if (new_l == l - 1) {
            const double fac = 0.5 * std::sqrt(static_cast<double>(2 * l - 1));
            for (std::size_t p = 0; p < nprim; ++p) {
                const double a = src.primitives[p].exponent;
                out.primitives[p] = {a, src.primitives[p].coefficient * fac};
            }
        } else {
            throw std::invalid_argument("invalid 1st-order shifted angular momentum");
        }
        return;
    }
    if (order == 2) {
        if (new_l == l + 2) {
            const double fac = 4.0 / std::sqrt(static_cast<double>((2 * l + 1) * (2 * l + 3)));
            for (std::size_t p = 0; p < nprim; ++p) {
                const double a = src.primitives[p].exponent;
                out.primitives[p] = {a, src.primitives[p].coefficient * (fac * a * a)};
            }
        } else if (new_l == l) {
            for (std::size_t p = 0; p < nprim; ++p) {
                const double a = src.primitives[p].exponent;
                out.primitives[p] = {a, src.primitives[p].coefficient * a};
            }
        } else if (new_l == l - 2) {
            const double fac = 0.25 * std::sqrt(static_cast<double>((2 * l - 3) * (2 * l - 1)));
            for (std::size_t p = 0; p < nprim; ++p) {
                const double a = src.primitives[p].exponent;
                out.primitives[p] = {a, src.primitives[p].coefficient * fac};
            }
        } else {
            throw std::invalid_argument("invalid 2nd-order shifted angular momentum");
        }
        return;
    }
    throw std::invalid_argument("derivative shift order must be 1 or 2");
}

}  // namespace gtoint::engine
