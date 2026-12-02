// SPDX-License-Identifier: Apache-2.0

#include "derivative_shift.hpp"

#include "integral_validation.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace liberi::kagami {

namespace {

const md_eri::AngularIndex& cart_component(int l, int idx)
{
    return md_eri::cartesian_components(l)[static_cast<std::size_t>(idx)];
}

int component_power(const md_eri::AngularIndex& component, int axis)
{
    switch (axis) {
    case 0: return component.lx;
    case 1: return component.ly;
    case 2: return component.lz;
    default: throw std::out_of_range("Cartesian component axis is outside [0, 3)");
    }
}

md_eri::AngularIndex shifted_component(
    const md_eri::AngularIndex& component,
    int axis,
    int delta)
{
    md_eri::AngularIndex shifted = component;
    switch (axis) {
    case 0: shifted.lx += delta; break;
    case 1: shifted.ly += delta; break;
    case 2: shifted.lz += delta; break;
    default: throw std::out_of_range("Cartesian component axis is outside [0, 3)");
    }
    return shifted;
}

int cartesian_component_df_product(const md_eri::AngularIndex& component)
{
    const auto odd_double_factorial = [](int power) {
        if (power <= 0) {
            return 1;
        }
        int result = 1;
        for (int item = 2 * power - 1; item >= 1; item -= 2) {
            result *= item;
        }
        return result;
    };
    return odd_double_factorial(component.lx) *
        odd_double_factorial(component.ly) *
        odd_double_factorial(component.lz);
}

double derivative_folded_component_scale(
    const md_eri::AngularIndex& source_component,
    int derivative_axis,
    int angular_delta)
{
    const auto target_component =
        shifted_component(source_component, derivative_axis, angular_delta);
    const double source_df =
        static_cast<double>(cartesian_component_df_product(source_component));
    const double target_df =
        static_cast<double>(cartesian_component_df_product(target_component));
    const double normalization_ratio = std::sqrt(target_df / source_df);
    if (angular_delta > 0) {
        return normalization_ratio;
    }
    return -2.0 *
        static_cast<double>(component_power(source_component, derivative_axis)) *
        normalization_ratio;
}

int cartesian_component_index(int l, const md_eri::AngularIndex& target)
{
    const int ncart = md_eri::num_cartesian(l);
    for (int idx = 0; idx < ncart; ++idx) {
        const auto& component = cart_component(l, idx);
        if (component.lx == target.lx &&
            component.ly == target.ly &&
            component.lz == target.lz) {
            return idx;
        }
    }
    throw std::logic_error("Cartesian component was not found in shell ordering");
}

md_eri::Shell make_derivative_shift_shell(
    const md_eri::Shell& shell,
    const md_eri::AngularIndex& source_component,
    int derivative_axis,
    int angular_delta)
{
    const int shifted_l = shell.l + angular_delta;
    if (shifted_l < 0 || shifted_l > md_eri::kMaxAngularMomentum) {
        throw std::length_error(
            "ERI derivative requires angular momentum " + std::to_string(shifted_l) +
            ", but the ERI engine supports up to " +
            std::to_string(md_eri::kMaxAngularMomentum));
    }

    const auto target_component =
        shifted_component(source_component, derivative_axis, angular_delta);
    const int source_power = component_power(source_component, derivative_axis);

    md_eri::Shell shifted;
    shifted.l = shifted_l;
    shifted.center = shell.center;
    shifted.primitives.reserve(shell.primitives.size());
    for (const auto& primitive : shell.primitives) {
        const double source_norm = md_eri::primitive_cartesian_normalization(
            primitive.exponent, source_component);
        const double target_norm = md_eri::primitive_cartesian_normalization(
            primitive.exponent, target_component);
        double scale = 0.0;
        if (angular_delta > 0) {
            scale = 2.0 * primitive.exponent * source_norm / target_norm;
        } else {
            scale = -static_cast<double>(source_power) * source_norm / target_norm;
        }
        shifted.primitives.push_back({
            primitive.exponent,
            primitive.coefficient * scale,
        });
    }
    return shifted;
}

md_eri::Shell make_common_derivative_shift_shell(
    const md_eri::Shell& shell,
    int angular_delta)
{
    const int shifted_l = shell.l + angular_delta;
    if (shifted_l < 0 || shifted_l > md_eri::kMaxAngularMomentum) {
        throw std::length_error(
            "ERI derivative requires angular momentum " + std::to_string(shifted_l) +
            ", but the ERI engine supports up to " +
            std::to_string(md_eri::kMaxAngularMomentum));
    }

    md_eri::Shell shifted;
    shifted.l = shifted_l;
    shifted.center = shell.center;
    shifted.primitives.reserve(shell.primitives.size());
    for (const auto& primitive : shell.primitives) {
        shifted.primitives.push_back({
            primitive.exponent,
            primitive.coefficient * std::sqrt(primitive.exponent),
        });
    }
    return shifted;
}

} // namespace

DerivativeFoldedShiftSource make_folded_derivative_shift_source(
    const md_eri::Shell& shell,
    int derivative_axis)
{
    validate_derivative_axis(derivative_axis);
    if (shell.l >= md_eri::kMaxAngularMomentum) {
        throw std::length_error(
            "ERI derivative of angular momentum " + std::to_string(shell.l) +
            " requires l+1 support beyond the integral engine limit " +
            std::to_string(md_eri::kMaxAngularMomentum));
    }

    DerivativeFoldedShiftSource folded_terms;
    const int nsource = md_eri::num_cartesian(shell.l);
    folded_terms.raised.shell = make_common_derivative_shift_shell(shell, +1);
    folded_terms.raised.present = true;
    if (shell.l > 0) {
        folded_terms.lowered.shell = make_common_derivative_shift_shell(shell, -1);
        folded_terms.lowered.present = true;
    }
    for (int source_idx = 0; source_idx < nsource; ++source_idx) {
        const auto source_component = cart_component(shell.l, source_idx);

        const auto raised_component =
            shifted_component(source_component, derivative_axis, +1);
        folded_terms.raised.source_component_indices.push_back(source_idx);
        folded_terms.raised.shifted_component_indices.push_back(
            cartesian_component_index(folded_terms.raised.shell.l, raised_component));
        folded_terms.raised.component_scales.push_back(
            derivative_folded_component_scale(
                source_component, derivative_axis, +1));

        if (component_power(source_component, derivative_axis) > 0) {
            const auto lowered_component =
                shifted_component(source_component, derivative_axis, -1);
            folded_terms.lowered.source_component_indices.push_back(source_idx);
            folded_terms.lowered.shifted_component_indices.push_back(
                cartesian_component_index(folded_terms.lowered.shell.l, lowered_component));
            folded_terms.lowered.component_scales.push_back(
                derivative_folded_component_scale(
                    source_component, derivative_axis, -1));
        }
    }
    if (folded_terms.lowered.source_component_indices.empty()) {
        folded_terms.lowered.present = false;
    }
    // Precompute the flat (source -> shifted) lookup tables so the gradient
    // hot path can skip rebuilding them per kernel call.
    auto fill_table = [](DerivativeFoldedShiftTerm& term) {
        term.shifted_by_source_table.fill(-1);
        term.scale_by_source_table.fill(0.0);
        if (!term.present) return;
        const std::size_t nterms = term.source_component_indices.size();
        for (std::size_t idx = 0; idx < nterms; ++idx) {
            const int source = term.source_component_indices[idx];
            if (source < 0 ||
                source >= static_cast<int>(md_eri::kMaxCartesian)) {
                continue;
            }
            term.shifted_by_source_table[static_cast<std::size_t>(source)] =
                term.shifted_component_indices[idx];
            term.scale_by_source_table[static_cast<std::size_t>(source)] =
                term.component_scales[idx];
        }
    };
    fill_table(folded_terms.raised);
    fill_table(folded_terms.lowered);
    return folded_terms;
}

DerivativeShiftShellCache::DerivativeShiftShellCache(
    const std::vector<md_eri::Shell>& shells)
    : shells_(shells), entries_(shells.size())
{
}

const DerivativeFoldedShiftSource& DerivativeShiftShellCache::folded_terms(
    int shell_index,
    int derivative_axis)
{
    validate_derivative_axis(derivative_axis);
    if (shell_index < 0 || shell_index >= static_cast<int>(shells_.size())) {
        throw std::out_of_range("derivative folded shifted-shell cache index is out of range");
    }
    auto& entry = entries_[static_cast<std::size_t>(shell_index)];
    const auto axis = static_cast<std::size_t>(derivative_axis);
    if (!entry.ready[axis]) {
        build_axis(shell_index, derivative_axis);
    }
    return entry.folded_by_axis[axis];
}

void DerivativeShiftShellCache::build_axis(int shell_index, int derivative_axis)
{
    const auto& shell = shells_[static_cast<std::size_t>(shell_index)];
    auto& entry = entries_[static_cast<std::size_t>(shell_index)];
    entry.folded_by_axis[static_cast<std::size_t>(derivative_axis)] =
        make_folded_derivative_shift_source(shell, derivative_axis);
    entry.ready[static_cast<std::size_t>(derivative_axis)] = true;
}

void DerivativeShiftedEriQuartetCache::clear() noexcept
{
    entries_.clear();
}

std::size_t DerivativeShiftedEriQuartetCache::size() const noexcept
{
    return entries_.size();
}

const md_eri::Result* DerivativeShiftedEriQuartetCache::find(
    const DerivativeShiftedEriQuartetKey& key) const noexcept
{
    for (const auto& entry : entries_) {
        if (entry.key == key) {
            return &entry.result;
        }
    }
    return nullptr;
}

md_eri::Result& DerivativeShiftedEriQuartetCache::store(
    DerivativeShiftedEriQuartetKey key,
    md_eri::Result result)
{
    entries_.push_back({key, std::move(result)});
    return entries_.back().result;
}

std::vector<DerivativeShiftGroup> make_derivative_shift_groups(
    const md_eri::Shell& shell,
    int derivative_axis)
{
    validate_derivative_axis(derivative_axis);
    if (shell.l >= md_eri::kMaxAngularMomentum) {
        throw std::length_error(
            "derivative Schwarz bound requires angular momentum " +
            std::to_string(shell.l + 1) +
            ", but the ERI engine supports up to " +
            std::to_string(md_eri::kMaxAngularMomentum));
    }

    const int nsource = md_eri::num_cartesian(shell.l);
    std::vector<DerivativeShiftGroup> groups(static_cast<std::size_t>(nsource));
    for (int source_idx = 0; source_idx < nsource; ++source_idx) {
        const auto source_component = cart_component(shell.l, source_idx);

        groups[static_cast<std::size_t>(source_idx)].terms.push_back(
            make_derivative_shift_shell(
                shell, source_component, derivative_axis, +1));

        if (component_power(source_component, derivative_axis) > 0) {
            groups[static_cast<std::size_t>(source_idx)].terms.push_back(
                make_derivative_shift_shell(
                    shell, source_component, derivative_axis, -1));
        }
    }
    return groups;
}

} // namespace liberi::kagami
