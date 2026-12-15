// SPDX-License-Identifier: Apache-2.0

#include "derivative_shift.hpp"
#include "math_tables.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace libaoint::engine {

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
        const int up_idx = cartesian_component_index(l + 1, up);
        const double up_sc =
            std::sqrt(static_cast<double>(component_df_product(up)) / src_df);
        src.raised.shifted_by_source[s] = up_idx;
        src.raised.scale_by_source[s] = up_sc;
        const auto nr = static_cast<std::size_t>(src.raised.nnz++);
        src.raised.source_idx[nr] = static_cast<int>(s);
        src.raised.target_idx[nr] = up_idx;
        src.raised.nz_scale[nr] = up_sc;

        const int power = component_power(c, axis);
        if (power > 0) {
            const auto down = shifted_component(c, axis, -1);
            const int dn_idx = cartesian_component_index(l - 1, down);
            const double dn_sc =
                -2.0 * static_cast<double>(power) *
                std::sqrt(static_cast<double>(component_df_product(down)) / src_df);
            src.lowered.shifted_by_source[s] = dn_idx;
            src.lowered.scale_by_source[s] = dn_sc;
            src.lowered.present = true;
            const auto nl = static_cast<std::size_t>(src.lowered.nnz++);
            src.lowered.source_idx[nl] = static_cast<int>(s);
            src.lowered.target_idx[nl] = dn_idx;
            src.lowered.nz_scale[nl] = dn_sc;
        }
    }
    return src;
}

}  // namespace

namespace detail {

const AllDerivativeShiftTables& derivative_shift_table_storage()
{
    static const AllDerivativeShiftTables table = [] {
        AllDerivativeShiftTables t{};
        for (int am = 0; am < md_eri::kMaxShellL; ++am) {
            for (int ax = 0; ax < 3; ++ax) {
                t[static_cast<std::size_t>(am)][static_cast<std::size_t>(ax)] =
                    build_shift_source(am, ax);
            }
        }
        return t;
    }();
    return table;
}

const AllComposedSecondShiftTables& composed_second_shift_table_storage()
{
    static const AllComposedSecondShiftTables table = [] {
        AllComposedSecondShiftTables out{};
        const auto& base = derivative_shift_table_storage();
        for (int l = 0; l < md_eri::kMaxShellL - 1; ++l) {
            const auto& comps0 = md_eri::cartesian_components(l);
            const int nc = ncart(l);
            for (int v1 = 0; v1 < 2; ++v1) {
                const int l1 = l + (v1 == 0 ? 1 : -1);
                if (l1 < 0 || l1 >= md_eri::kMaxShellL) continue;
                const auto& comps1 = md_eri::cartesian_components(l1);
                for (int v2 = 0; v2 < 2; ++v2) {
                    const int l2 = l1 + (v2 == 0 ? 1 : -1);
                    if (l2 < 0 || l2 >= md_eri::kMaxShellL) continue;
                    const auto& comps2 = md_eri::cartesian_components(l2);
                    for (int i = 0; i < 3; ++i) {
                        const auto& m1 =
                            (v1 == 0) ? base[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)].raised
                                      : base[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)].lowered;
                        if (!m1.present) continue;
                        for (int j = 0; j < 3; ++j) {
                            const auto& m2 =
                                (v2 == 0) ? base[static_cast<std::size_t>(l1)][static_cast<std::size_t>(j)].raised
                                          : base[static_cast<std::size_t>(l1)][static_cast<std::size_t>(j)].lowered;
                            if (!m2.present) continue;
                            auto& dst =
                                out[static_cast<std::size_t>(l)][static_cast<std::size_t>(v1)]
                                   [static_cast<std::size_t>(v2)][static_cast<std::size_t>(i)]
                                   [static_cast<std::size_t>(j)];
                            for (int a = 0; a < nc; ++a) {
                                const int t1 = m1.shifted_by_source[static_cast<std::size_t>(a)];
                                if (t1 < 0) continue;
                                const int t2 = m2.shifted_by_source[static_cast<std::size_t>(t1)];
                                if (t2 < 0) continue;
                                const auto& c0 = comps0[static_cast<std::size_t>(a)];
                                const auto& c1 = comps1[static_cast<std::size_t>(t1)];
                                const auto& c2 = comps2[static_cast<std::size_t>(t2)];
                                const int p1 = (v1 == 0) ? 1 : (-2 * component_power(c0, i));
                                const int p2 = (v2 == 0) ? 1 : (-2 * component_power(c1, j));
                                const int df0 = component_df_product(c0);
                                const int df2 = component_df_product(c2);
                                const double ratio_sqrt =
                                    (df2 == df0) ? 1.0
                                                 : std::sqrt(static_cast<double>(df2) /
                                                             static_cast<double>(df0));
                                const auto k = static_cast<std::size_t>(dst.nnz++);
                                dst.source_idx[k] = a;
                                dst.target_idx[k] = t2;
                                dst.nz_scale[k] = static_cast<double>(p1 * p2) * ratio_sqrt;
                            }
                        }
                    }
                }
            }
        }
        return out;
    }();
    return table;
}

}  // namespace detail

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
    out.shifted_up = nullptr;
    out.shifted_dn = nullptr;
    if (update_uid && order == 1 && src.uid > 0 && src.uid_shift_depth < 2) {
        out.uid = src.uid * 3ULL + (new_l > l ? 1ULL : 2ULL);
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
        out.single_prim_inv_exp =
            (nprim == 1) ? src.single_prim_inv_exp : 0.0;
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
        out.single_prim_inv_exp =
            (nprim == 1) ? src.single_prim_inv_exp : 0.0;
        return;
    }
    throw std::invalid_argument("derivative shift order must be 1 or 2");
}

}  // namespace libaoint::engine
