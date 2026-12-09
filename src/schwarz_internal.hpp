// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal representation of `libaoint::SchwarzBounds::Impl` and quartet
// atom-group screening hooks shared across `src/schwarz.cpp`,
// `src/quartet_screener.cpp`, and `src/evaluator*.cpp`.

#include "libaoint/schwarz.h"

#include "engine/two_body_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint {

namespace detail {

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

bool check_schwarz_cutoff_2body(
    const SchwarzBounds* bounds,
    BraKet braket,
    int deriv_order,
    int s0, int s1, int s2, int s3,
    double cutoff,
    double abs_prescale = 1.0) noexcept;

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

struct PairDeriv1Norms {
    std::array<double, 3> sqrt_d_first{{0.0, 0.0, 0.0}};
    std::array<double, 3> sqrt_d_second{{0.0, 0.0, 0.0}};
};

inline std::size_t tri3_index(int a, int b) noexcept
{
    if (a > b) std::swap(a, b);
    return static_cast<std::size_t>(a * (5 - a) / 2 + b);
}

inline std::size_t tri6_index(int p, int q) noexcept
{
    if (p > q) std::swap(p, q);
    return static_cast<std::size_t>(p * (11 - p) / 2 + q);
}

}  // namespace detail

struct SchwarzBounds::Impl {
    BasisContext basis;
    BasisContext aux_basis;
    Operator oper = Operator::coulomb;
    int max_deriv_order = 0;
    CartesianShellNormalization cartesian_norm = CartesianShellNormalization::standard;
    SHGShellOrdering shg_ordering = SHGShellOrdering_Standard;
    bool zero_op = false;
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega = 0.0;
    std::vector<engine::KernelTerm> kernel_terms;
    bool aux_has_deriv1 = false;
    bool aux_has_deriv2 = false;

    std::vector<double> pairs_sqrt_d0;
    std::vector<detail::PairDeriv1Norms> pairs_sqrt_d1;
    std::vector<double> pair_max_sqrt_d1;
    std::vector<std::array<double, 21>> pairs_sqrt_d2;
    std::vector<double> pair_max_sqrt_d2;

    std::vector<double> aux_sqrt_d0;
    std::vector<std::array<double, 3>> aux_sqrt_d1;
    std::vector<double> aux_max_sqrt_d1;
    std::vector<std::array<double, 6>> aux_sqrt_d2;
    std::vector<double> aux_max_sqrt_d2;

    double emax = 0.0;
    double sqrt_emax = 0.0;
    double dmax = 0.0;
    double hmax = 0.0;

    std::size_t tri_index(int i, int j) const noexcept
    {
        const int p = (i >= j) ? i : j;
        const int q = (i >= j) ? j : i;
        return static_cast<std::size_t>(p) * (static_cast<std::size_t>(p) + 1u) / 2u +
               static_cast<std::size_t>(q);
    }

    void check_shell(int sh) const
    {
        if (sh < 0 || sh >= basis.nshells()) {
            throw std::out_of_range("libaoint::SchwarzBounds: shell index out of range");
        }
    }

    void check_aux_shell(int p) const
    {
        if (p < 0 || p >= aux_basis.nshells()) {
            throw std::out_of_range("libaoint::SchwarzBounds: auxiliary shell index out of range");
        }
    }

    void check_deriv1_axis(int axis) const
    {
        if (max_deriv_order < 1) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: 1st-derivative bounds were not computed (max_deriv_order < 1)");
        }
        if (axis < 0 || axis >= 3) {
            throw std::out_of_range("libaoint::SchwarzBounds: axis must be 0, 1 or 2");
        }
    }

    void check_aux_deriv1_axis(int axis) const
    {
        if (!aux_has_deriv1) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: auxiliary 1st-derivative bounds were not computed");
        }
        if (axis < 0 || axis >= 3) {
            throw std::out_of_range("libaoint::SchwarzBounds: axis must be 0, 1 or 2");
        }
    }

    void check_aux_deriv2_axes(int ax1, int ax2) const
    {
        if (!aux_has_deriv2) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: auxiliary 2nd-derivative bounds were not computed");
        }
        if (ax1 < 0 || ax1 >= 3 || ax2 < 0 || ax2 >= 3) {
            throw std::out_of_range("libaoint::SchwarzBounds: axis must be 0, 1 or 2");
        }
    }

    double first_norm_unchecked(int a, int b, int axis) const noexcept
    {
        const auto& rec = pairs_sqrt_d1[tri_index(a, b)];
        const auto ax = static_cast<std::size_t>(axis);
        return (a < b) ? rec.sqrt_d_second[ax] : rec.sqrt_d_first[ax];
    }

    double second_norm_unchecked(int a, int b, int axis) const noexcept
    {
        const auto& rec = pairs_sqrt_d1[tri_index(a, b)];
        const auto ax = static_cast<std::size_t>(axis);
        return (a < b) ? rec.sqrt_d_first[ax] : rec.sqrt_d_second[ax];
    }

    void check_deriv2_local(int p_local, int q_local) const
    {
        if (max_deriv_order < 2) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
        }
        if (p_local < 0 || p_local >= 6 || q_local < 0 || q_local >= 6) {
            throw std::out_of_range(
                "libaoint::SchwarzBounds: local pair derivative index must be in 0..5");
        }
    }

    std::size_t oriented_tri6_index(int a, int b, int p_local, int q_local) const noexcept
    {
        if (a < b) {
            p_local = (p_local < 3) ? (p_local + 3) : (p_local - 3);
            q_local = (q_local < 3) ? (q_local + 3) : (q_local - 3);
        }
        return detail::tri6_index(p_local, q_local);
    }

    double deriv1_local_norm_unchecked(int a, int b, int p_local) const noexcept
    {
        return (p_local < 3)
                   ? first_norm_unchecked(a, b, p_local)
                   : second_norm_unchecked(a, b, p_local - 3);
    }

    double deriv2_pair_norm_unchecked(int a, int b, int p_local, int q_local) const noexcept
    {
        return pairs_sqrt_d2[tri_index(a, b)][oriented_tri6_index(a, b, p_local, q_local)];
    }
};

}  // namespace libaoint
