// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Evaluator` atom-grouped translational-invariance planning and
// masked 1st / 2nd derivative evaluation drivers.

#include "evaluator_internal.hpp"

#include "schwarz_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint {

namespace {

inline void check_quartet_shell_indices(
    const detail::BasisContextImpl& bra_impl,
    const detail::BasisContextImpl& ket_impl,
    int i, int j, int k, int l,
    const char* caller)
{
    const auto nb = bra_impl.engine_shells.size();
    const auto nk = ket_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range(std::string(caller) + ": shell index out of range");
    }
}

struct TwoBodySlotView {
    unsigned real_mask = 0xFu;
    std::array<int, 4> atoms{{-1, -1, -1, -1}};
    std::array<const engine::md_eri::Shell*, 4> kshells{};
    std::array<engine::ShellAxisMode, 4> modes{};
    std::size_t out_size = 1u;
};

TwoBodySlotView resolve_two_body_slot_view(
    const EvaluatorImpl& ev,
    int i, int j, int k, int l,
    engine::md_eri::Shell& unit_bra,
    engine::md_eri::Shell& unit_ket,
    const char* caller)
{
    const auto& b_impl = detail::impl_of(ev.bra_basis);
    const auto& k_impl = detail::impl_of(ev.ket_basis);
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();

    auto check_bra = [&](int s) {
        if (s < 0 || static_cast<std::size_t>(s) >= nb) {
            throw std::out_of_range(std::string(caller) + ": shell index out of range");
        }
        return static_cast<std::size_t>(s);
    };
    auto check_ket = [&](int s) {
        if (s < 0 || static_cast<std::size_t>(s) >= nk) {
            throw std::out_of_range(std::string(caller) + ": shell index out of range");
        }
        return static_cast<std::size_t>(s);
    };

    TwoBodySlotView v;
    switch (ev.braket) {
    case BraKet::xx_xx: {
        const auto si = check_bra(i);
        const auto sj = check_bra(j);
        const auto sk = check_ket(k);
        const auto sl = check_ket(l);
        v.real_mask = 0b1111u;
        v.atoms = {
            b_impl.shell2atom[si], b_impl.shell2atom[sj],
            k_impl.shell2atom[sk], k_impl.shell2atom[sl],
        };
        v.kshells = {
            &b_impl.engine_shells[si], &b_impl.engine_shells[sj],
            &k_impl.engine_shells[sk], &k_impl.engine_shells[sl],
        };
        v.modes = {ev.bra_modes[si], ev.bra_modes[sj], ev.ket_modes[sk], ev.ket_modes[sl]};
        v.out_size = b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
                     k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];
        return v;
    }
    case BraKet::xs_xx: {
        const auto si = check_bra(i);
        const auto sk = check_ket(k);
        const auto sl = check_ket(l);
        unit_bra.center = b_impl.engine_shells[si].center;
        v.real_mask = 0b1101u;
        v.atoms = {b_impl.shell2atom[si], -1, k_impl.shell2atom[sk], k_impl.shell2atom[sl]};
        v.kshells = {
            &b_impl.engine_shells[si], &unit_bra,
            &k_impl.engine_shells[sk], &k_impl.engine_shells[sl],
        };
        v.modes = {
            ev.bra_modes[si], engine::ShellAxisMode::uniform_cartesian,
            ev.ket_modes[sk], ev.ket_modes[sl],
        };
        v.out_size = b_impl.shell_sizes[si] * k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];
        return v;
    }
    case BraKet::xx_xs: {
        const auto si = check_bra(i);
        const auto sj = check_bra(j);
        const auto sk = check_ket(k);
        unit_ket.center = k_impl.engine_shells[sk].center;
        v.real_mask = 0b0111u;
        v.atoms = {b_impl.shell2atom[si], b_impl.shell2atom[sj], k_impl.shell2atom[sk], -1};
        v.kshells = {
            &b_impl.engine_shells[si], &b_impl.engine_shells[sj],
            &k_impl.engine_shells[sk], &unit_ket,
        };
        v.modes = {
            ev.bra_modes[si], ev.bra_modes[sj],
            ev.ket_modes[sk], engine::ShellAxisMode::uniform_cartesian,
        };
        v.out_size = b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] * k_impl.shell_sizes[sk];
        return v;
    }
    case BraKet::xs_xs: {
        const auto si = check_bra(i);
        const auto sk = check_ket(k);
        unit_bra.center = b_impl.engine_shells[si].center;
        unit_ket.center = k_impl.engine_shells[sk].center;
        v.real_mask = 0b0101u;
        v.atoms = {b_impl.shell2atom[si], -1, k_impl.shell2atom[sk], -1};
        v.kshells = {
            &b_impl.engine_shells[si], &unit_bra,
            &k_impl.engine_shells[sk], &unit_ket,
        };
        v.modes = {
            ev.bra_modes[si], engine::ShellAxisMode::uniform_cartesian,
            ev.ket_modes[sk], engine::ShellAxisMode::uniform_cartesian,
        };
        v.out_size = b_impl.shell_sizes[si] * k_impl.shell_sizes[sk];
        return v;
    }
    default:
        throw std::logic_error(std::string(caller) + ": requires a two-body braket");
    }
}

inline void validate_atom_group_plan(
    int group_count,
    int skipped_group,
    const std::array<std::uint8_t, 4>& center_mask_of_group,
    unsigned allowed_mask,
    const char* caller)
{
    if (group_count < 0 || group_count > 4) {
        throw std::invalid_argument(
            std::string(caller) + ": plan.group_count must be in 0..4");
    }
    if (skipped_group < -1 ||
        (group_count == 0 ? skipped_group != -1 : skipped_group >= group_count)) {
        throw std::invalid_argument(
            std::string(caller) + ": plan.skipped_group is out of range");
    }
    std::uint8_t seen = 0u;
    for (int g = 0; g < group_count; ++g) {
        const std::uint8_t cmask = center_mask_of_group[static_cast<std::size_t>(g)];
        if ((cmask & ~static_cast<std::uint8_t>(allowed_mask)) != 0u) {
            throw std::invalid_argument(
                std::string(caller) + ": plan.center_mask_of_group references inactive/unit slots");
        }
        if ((seen & cmask) != 0u) {
            throw std::invalid_argument(
                std::string(caller) + ": plan.center_mask_of_group masks must be pairwise disjoint");
        }
        seen |= cmask;
    }
}

void check_no_output_aliasing(
    double* const* ptrs,
    std::size_t nptrs,
    std::size_t out_size,
    const char* caller)
{
    if (out_size == 0) return;
    std::less<const double*> lt{};
    for (std::size_t a = 0; a < nptrs; ++a) {
        const double* pa = ptrs[a];
        if (pa == nullptr) continue;
        for (std::size_t b = a + 1; b < nptrs; ++b) {
            const double* pb = ptrs[b];
            if (pb == nullptr) continue;
            if (lt(pb, pa + out_size) && lt(pa, pb + out_size)) {
                throw std::invalid_argument(
                    std::string(caller) + ": active output buffers must not overlap");
            }
        }
    }
}

}  // namespace

QuartetAtomPlan Evaluator::plan_deriv1_atoms(
    int i, int j, int k, int l,
    std::uint8_t initial_axis_mask,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    (void)require_evaluator_impl(impl_);
    if (!detail::is_2body_braket(impl_->braket)) {
        throw std::logic_error(
            "libaoint::Evaluator::plan_deriv1_atoms: requires a two-body braket");
    }
    if (!std::isfinite(threshold) || !std::isfinite(density_factor) || density_factor < 0.0) {
        throw std::invalid_argument(
            "libaoint::Evaluator::plan_deriv1_atoms: threshold and density_factor must be valid finite numbers");
    }
    if (bounds != nullptr) {
        impl_->validate_schwarz_bounds(
            *bounds, "libaoint::Evaluator::plan_deriv1_atoms",
            std::max(1, impl_->deriv_order));
    }

    engine::md_eri::Shell unit_bra, unit_ket;
    if (impl_->braket != BraKet::xx_xx) {
        detail::make_unit_shell({0.0, 0.0, 0.0}, unit_bra);
        detail::make_unit_shell({0.0, 0.0, 0.0}, unit_ket);
    }
    const auto view = resolve_two_body_slot_view(
        *impl_, i, j, k, l, unit_bra, unit_ket, "libaoint::Evaluator::plan_deriv1_atoms");

    const auto groups = detail::group_quartet_atoms(view.atoms, view.real_mask);
    QuartetAtomPlan plan;
    plan.group_count = groups.group_count;
    plan.atom_of_group = groups.atom_of_group;
    plan.center_mask_of_group = groups.center_mask_of_group;
    const std::uint8_t ax_init = static_cast<std::uint8_t>(initial_axis_mask & 0x07u);

    if (plan.group_count <= 1 || ax_init == 0) {
        plan.skipped_group = (plan.group_count == 1) ? 0 : -1;
        plan.active_axes = 0;
        return plan;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config(view.modes);
    if (impl_->braket == BraKet::xs_xs) {
        // 2-centre DF (group 0 = bra shell P, group 1 = ket shell Q): omit Q so P
        // is evaluated directly by the 2-centre DF Hermite block evaluator.
        plan.skipped_group = 1;
    } else if (impl_->braket != BraKet::xx_xx && plan.group_count == 3) {
        const int dropped_pos =
            detail::choose_dropped_center_2body(cfg, view.kshells, 1, view.real_mask);
        plan.skipped_group = plan.group_count - 1;
        if (dropped_pos >= 0) {
            for (int g = 0; g < plan.group_count; ++g) {
                if (plan.center_mask_of_group[static_cast<std::size_t>(g)] &
                    static_cast<std::uint8_t>(1u << dropped_pos)) {
                    plan.skipped_group = g;
                    break;
                }
            }
        }
    } else {
        plan.skipped_group = detail::choose_dropped_atom_group_2body(
            cfg, view.kshells, 1, plan.group_count, plan.center_mask_of_group);
    }

    for (int g = 0; g < plan.group_count; ++g) {
        plan.axis_mask_of_group[static_cast<std::size_t>(g)] =
            (g == plan.skipped_group) ? 0u : ax_init;
    }
    plan.active_axes = ax_init;

    const SchwarzBounds* eff_bounds = (bounds != nullptr) ? bounds : impl_->schwarz_bounds();
    if (eff_bounds != nullptr && threshold > 0.0) {
        if (bounds == nullptr) {
            impl_->validate_schwarz_bounds(
                *eff_bounds, "libaoint::Evaluator::plan_deriv1_atoms",
                std::max(1, impl_->deriv_order));
        }
        detail::apply_deriv1_bound_screening_2body(
            *eff_bounds, impl_->braket, i, j, k, l, threshold, density_factor, plan);
    }
    return plan;
}

QuartetAtomPlan Evaluator::plan_deriv1_atoms_3c(
    int s1, int s2, int s3,
    std::uint8_t initial_axis_mask,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    (void)require_evaluator_impl(impl_);
    if (impl_->braket == BraKet::xs_xx) {
        return plan_deriv1_atoms(s1, -1, s2, s3, initial_axis_mask, bounds, threshold, density_factor);
    }
    if (impl_->braket == BraKet::xx_xs) {
        return plan_deriv1_atoms(s1, s2, s3, -1, initial_axis_mask, bounds, threshold, density_factor);
    }
    throw std::logic_error(
        "libaoint::Evaluator::plan_deriv1_atoms_3c: requires BraKet::xs_xx or BraKet::xx_xs");
}

QuartetAtomPlan Evaluator::plan_deriv1_atoms_2c(
    int p, int q,
    std::uint8_t initial_axis_mask,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    (void)require_evaluator_impl(impl_);
    if (impl_->braket != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::plan_deriv1_atoms_2c: requires BraKet::xs_xs");
    }
    return plan_deriv1_atoms(p, -1, q, -1, initial_axis_mask, bounds, threshold, density_factor);
}

bool Evaluator::compute_deriv1_masked(
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    const std::array<double*, 12>& slot_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 1) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv1_masked: requires BraKet::xx_xx and deriv_order == 1");
    }
    impl_->ensure_ready_for_compute();

    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    check_quartet_shell_indices(
        b_impl, k_impl, i, j, k, l, "libaoint::Evaluator::compute_deriv1_masked");

    unsigned eff_mask = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_center_mask & (1u << c)) == 0) continue;
        if (slot_out[static_cast<std::size_t>(3 * c + 0)] != nullptr ||
            slot_out[static_cast<std::size_t>(3 * c + 1)] != nullptr ||
            slot_out[static_cast<std::size_t>(3 * c + 2)] != nullptr) {
            eff_mask |= (1u << c);
        }
    }
    if (eff_mask == 0) return false;
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff, ws_impl)) return false;

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::size_t out_size =
        b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
        k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];

    std::array<double*, 12> active_out{};
    for (int c = 0; c < 4; ++c) {
        if ((eff_mask & (1u << c)) == 0) continue;
        for (int ax = 0; ax < 3; ++ax) {
            active_out[static_cast<std::size_t>(3 * c + ax)] =
                slot_out[static_cast<std::size_t>(3 * c + ax)];
        }
    }
    check_no_output_aliasing(
        active_out.data(), active_out.size(), out_size,
        "libaoint::Evaluator::compute_deriv1_masked");

    if (impl_->baked.zero_two_body) {
        for (double* p : active_out) {
            if (p != nullptr) std::fill_n(p, out_size, 0.0);
        }
        return true;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config({
        impl_->bra_modes[si],
        impl_->bra_modes[sj],
        impl_->ket_modes[sk],
        impl_->ket_modes[sl],
    });
    const std::array<const engine::md_eri::Shell*, 4> kshells{
        &b_impl.engine_shells[si],
        &b_impl.engine_shells[sj],
        &k_impl.engine_shells[sk],
        &k_impl.engine_shells[sl],
    };

    detail::evaluate_two_body_deriv1_masked(cfg, kshells, eff_mask, active_out);
    return true;
}

bool Evaluator::compute_deriv1_atoms(
    int i, int j, int k, int l,
    const QuartetAtomPlan& plan,
    double* const* group_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (!detail::is_2body_braket(impl_->braket) || impl_->deriv_order != 1) [[unlikely]] {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv1_atoms: requires a two-body braket and deriv_order == 1");
    }
    impl_->ensure_ready_for_compute();

    const auto view = resolve_two_body_slot_view(
        *impl_, i, j, k, l, ws_impl.unit_shells[0], ws_impl.unit_shells[1],
        "libaoint::Evaluator::compute_deriv1_atoms");

    validate_atom_group_plan(
        plan.group_count, plan.skipped_group, plan.center_mask_of_group, view.real_mask,
        "libaoint::Evaluator::compute_deriv1_atoms");
    if (plan.group_count <= 1 || plan.active_axes == 0) return false;
    if (group_out == nullptr) [[unlikely]] {
        throw std::invalid_argument(
            "libaoint::Evaluator::compute_deriv1_atoms: null group_out pointer array");
    }

    const std::size_t out_size = view.out_size;

    struct ExtraAdd {
        double* dst;
        std::size_t scratch_block;
    };
    ExtraAdd extra_adds[9];
    std::size_t nextra = 0;

    unsigned eval_center_mask = 0;
    std::array<int, 4> primary_slot_of_group{-1, -1, -1, -1};
    std::array<std::uint8_t, 4> eff_group_axes{0, 0, 0, 0};

    std::array<double*, 12> active_grp_ptrs{};
    std::size_t n_active_grp = 0;

    for (int g = 0; g < plan.group_count && g < 4; ++g) {
        if (g == plan.skipped_group) continue;
        const std::uint8_t cmask =
            static_cast<std::uint8_t>(plan.center_mask_of_group[static_cast<std::size_t>(g)] &
                                      static_cast<std::uint8_t>(view.real_mask));
        const std::uint8_t amask =
            static_cast<std::uint8_t>(plan.axis_mask_of_group[static_cast<std::size_t>(g)] & 0x07u);
        if (cmask == 0 || amask == 0) continue;

        std::uint8_t g_axes = 0;
        for (int ax = 0; ax < 3; ++ax) {
            double* gptr = group_out[static_cast<std::size_t>(3 * g + ax)];
            if ((amask & (1u << ax)) != 0 && gptr != nullptr) {
                g_axes |= static_cast<std::uint8_t>(1u << ax);
                active_grp_ptrs[n_active_grp++] = gptr;
            }
        }
        if (g_axes == 0) continue;

        eff_group_axes[static_cast<std::size_t>(g)] = g_axes;
        eval_center_mask |= cmask;
        const int first_slot = std::countr_zero(static_cast<unsigned>(cmask));
        primary_slot_of_group[static_cast<std::size_t>(g)] = first_slot;

        unsigned rest = static_cast<unsigned>(cmask) & ~(1u << first_slot);
        while (rest != 0u) {
            rest &= (rest - 1u);
            for (int ax = 0; ax < 3; ++ax) {
                if (g_axes & (1u << ax)) ++nextra;
            }
        }
    }

    if (eval_center_mask == 0) return false;
    check_no_output_aliasing(
        active_grp_ptrs.data(), n_active_grp, out_size,
        "libaoint::Evaluator::compute_deriv1_atoms");
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff, ws_impl)) return false;

    auto& scratch = ws_impl.scratch;
    if (nextra > 0) {
        const std::size_t scratch_needed =
            detail::checked_mul(nextra, out_size, "libaoint::Evaluator::compute_deriv1_atoms");
        if (scratch.size() < scratch_needed) scratch.resize(scratch_needed);
    }

    std::array<double*, 12> slot_ptrs{};
    std::size_t extra_idx = 0;
    for (int g = 0; g < plan.group_count && g < 4; ++g) {
        const std::uint8_t g_axes = eff_group_axes[static_cast<std::size_t>(g)];
        if (g_axes == 0) continue;
        const int first_slot = primary_slot_of_group[static_cast<std::size_t>(g)];
        for (int ax = 0; ax < 3; ++ax) {
            if (g_axes & (1u << ax)) {
                slot_ptrs[static_cast<std::size_t>(3 * first_slot + ax)] =
                    group_out[static_cast<std::size_t>(3 * g + ax)];
            }
        }
        unsigned rest =
            static_cast<unsigned>(plan.center_mask_of_group[static_cast<std::size_t>(g)] &
                                  static_cast<std::uint8_t>(view.real_mask)) &
            ~(1u << first_slot);
        while (rest != 0u) {
            const int slot = std::countr_zero(rest);
            rest &= (rest - 1u);
            for (int ax = 0; ax < 3; ++ax) {
                if ((g_axes & (1u << ax)) == 0) continue;
                if (extra_idx >= 9u) [[unlikely]] {
                    throw std::invalid_argument(
                        "libaoint::Evaluator::compute_deriv1_atoms: invalid overlapping atom plan");
                }
                double* extra_buf = scratch.data() + extra_idx * out_size;
                slot_ptrs[static_cast<std::size_t>(3 * slot + ax)] = extra_buf;
                extra_adds[extra_idx] = {
                    group_out[static_cast<std::size_t>(3 * g + ax)],
                    extra_idx,
                };
                ++extra_idx;
            }
        }
    }

    if (impl_->baked.zero_two_body) [[unlikely]] {
        for (double* p : slot_ptrs) {
            if (p != nullptr) std::fill_n(p, out_size, 0.0);
        }
    } else {
        const engine::QuartetConfig cfg = impl_->make_quartet_config(view.modes);
        detail::evaluate_two_body_deriv1_masked(
            cfg, view.kshells, eval_center_mask, slot_ptrs);
    }

    for (std::size_t e = 0; e < extra_idx; ++e) {
        double* __restrict__ dst = extra_adds[e].dst;
        const double* __restrict__ src = scratch.data() + extra_adds[e].scratch_block * out_size;
        for (std::size_t m = 0; m < out_size; ++m) {
            dst[m] += src[m];
        }
    }
    return true;
}

bool Evaluator::compute_deriv1_atoms_3c(
    int s1, int s2, int s3,
    const QuartetAtomPlan& plan,
    double* const* group_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    if (impl_->braket == BraKet::xs_xx) {
        return compute_deriv1_atoms(s1, -1, s2, s3, plan, group_out, ws, cutoff);
    }
    if (impl_->braket == BraKet::xx_xs) {
        return compute_deriv1_atoms(s1, s2, s3, -1, plan, group_out, ws, cutoff);
    }
    throw std::logic_error(
        "libaoint::Evaluator::compute_deriv1_atoms_3c: requires BraKet::xs_xx or BraKet::xx_xs");
}

bool Evaluator::compute_deriv1_atoms_2c(
    int p, int q,
    const QuartetAtomPlan& plan,
    double* const* group_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    if (impl_->braket != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv1_atoms_2c: requires BraKet::xs_xs");
    }
    return compute_deriv1_atoms(p, -1, q, -1, plan, group_out, ws, cutoff);
}

bool Evaluator::compute_deriv2_masked(
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    const std::array<double*, 144>& slot_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 2) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv2_masked: requires BraKet::xx_xx and deriv_order == 2");
    }
    impl_->ensure_ready_for_compute();

    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    check_quartet_shell_indices(
        b_impl, k_impl, i, j, k, l, "libaoint::Evaluator::compute_deriv2_masked");

    const unsigned cmask = eval_center_mask & 0xFu;
    bool any_ptr = false;
    std::array<double*, 144> active_out{};
    for (int p = 0; p < 12; ++p) {
        if ((cmask & (1u << (p / 3))) == 0) continue;
        for (int q = p; q < 12; ++q) {
            if ((cmask & (1u << (q / 3))) == 0) continue;
            double* ptr = slot_out[static_cast<std::size_t>(p * 12 + q)];
            if (ptr != nullptr) {
                active_out[static_cast<std::size_t>(p * 12 + q)] = ptr;
                any_ptr = true;
            }
        }
    }
    if (!any_ptr) return false;
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff, ws_impl)) return false;

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::size_t out_size =
        b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
        k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];
    check_no_output_aliasing(
        active_out.data(), active_out.size(), out_size,
        "libaoint::Evaluator::compute_deriv2_masked");

    if (impl_->baked.zero_two_body) {
        for (double* ptr : active_out) {
            if (ptr != nullptr) std::fill_n(ptr, out_size, 0.0);
        }
        return true;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config({
        impl_->bra_modes[si],
        impl_->bra_modes[sj],
        impl_->ket_modes[sk],
        impl_->ket_modes[sl],
    });
    const std::array<const engine::md_eri::Shell*, 4> kshells{
        &b_impl.engine_shells[si],
        &b_impl.engine_shells[sj],
        &k_impl.engine_shells[sk],
        &k_impl.engine_shells[sl],
    };
    detail::evaluate_two_body_deriv2_masked(cfg, kshells, cmask, active_out);
    return true;
}

QuartetAtomHessianPlan Evaluator::plan_deriv2_atoms(
    int i, int j, int k, int l,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    (void)require_evaluator_impl(impl_);
    if (impl_->braket != BraKet::xx_xx) {
        throw std::logic_error(
            "libaoint::Evaluator::plan_deriv2_atoms: requires BraKet::xx_xx");
    }
    if (!std::isfinite(threshold) || !std::isfinite(density_factor) || density_factor < 0.0) {
        throw std::invalid_argument(
            "libaoint::Evaluator::plan_deriv2_atoms: threshold and density_factor must be valid finite numbers");
    }
    if (bounds != nullptr) {
        impl_->validate_schwarz_bounds(
            *bounds, "libaoint::Evaluator::plan_deriv2_atoms",
            std::max(2, impl_->deriv_order));
    }
    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    check_quartet_shell_indices(
        b_impl, k_impl, i, j, k, l, "libaoint::Evaluator::plan_deriv2_atoms");

    const auto groups = detail::group_quartet_atoms({
        b_impl.shell2atom[static_cast<std::size_t>(i)],
        b_impl.shell2atom[static_cast<std::size_t>(j)],
        k_impl.shell2atom[static_cast<std::size_t>(k)],
        k_impl.shell2atom[static_cast<std::size_t>(l)],
    });
    QuartetAtomHessianPlan plan;
    plan.group_count = groups.group_count;
    plan.atom_of_group = groups.atom_of_group;
    plan.center_mask_of_group = groups.center_mask_of_group;

    if (plan.group_count <= 1) {
        plan.skipped_group = (plan.group_count == 1) ? 0 : -1;
        plan.any_active = false;
        return plan;
    }

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::array<const engine::md_eri::Shell*, 4> kshells{
        &b_impl.engine_shells[si],
        &b_impl.engine_shells[sj],
        &k_impl.engine_shells[sk],
        &k_impl.engine_shells[sl],
    };
    const engine::QuartetConfig cfg = impl_->make_quartet_config({
        impl_->bra_modes[si],
        impl_->bra_modes[sj],
        impl_->ket_modes[sk],
        impl_->ket_modes[sl],
    });
    plan.skipped_group = detail::choose_dropped_atom_group_2body(
        cfg, kshells, 2, plan.group_count, plan.center_mask_of_group);

    const int ncoord = 3 * plan.group_count;
    for (int p = 0; p < ncoord; ++p) {
        if ((p / 3) == plan.skipped_group) continue;
        std::uint16_t rmask = 0u;
        for (int q = p; q < ncoord; ++q) {
            if ((q / 3) == plan.skipped_group) continue;
            rmask |= static_cast<std::uint16_t>(1u << (q - p));
        }
        plan.active_row_mask[static_cast<std::size_t>(p)] = rmask;
        if (rmask != 0u) plan.any_active = true;
    }

    const SchwarzBounds* eff_bounds = (bounds != nullptr) ? bounds : impl_->schwarz_bounds();
    if (eff_bounds != nullptr && threshold > 0.0) {
        if (bounds == nullptr) {
            impl_->validate_schwarz_bounds(
                *eff_bounds, "libaoint::Evaluator::plan_deriv2_atoms",
                std::max(2, impl_->deriv_order));
        }
        detail::apply_deriv2_bound_screening(
            *eff_bounds, i, j, k, l, threshold, density_factor, plan);
    }
    return plan;
}

bool Evaluator::compute_deriv2_atoms(
    int i, int j, int k, int l,
    const QuartetAtomHessianPlan& plan,
    const std::array<double*, 144>& group_out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 2) [[unlikely]] {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv2_atoms: requires BraKet::xx_xx and deriv_order == 2");
    }
    impl_->ensure_ready_for_compute();
    validate_atom_group_plan(
        plan.group_count, plan.skipped_group, plan.center_mask_of_group, 0xFu,
        "libaoint::Evaluator::compute_deriv2_atoms");
    if (plan.group_count <= 1 || !plan.any_active) return false;

    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    check_quartet_shell_indices(
        b_impl, k_impl, i, j, k, l, "libaoint::Evaluator::compute_deriv2_atoms");

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::size_t out_size =
        b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
        k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];

    struct ExtraHessianAdd {
        double* dst;
        std::size_t scratch_block;
        double weight;
    };
    ExtraHessianAdd extra_adds[78];
    std::size_t nextra = 0;

    struct PendingExtra {
        int slot_idx;
        double* dst;
        double weight;
    };
    PendingExtra pending[78];

    std::array<double*, 144> slot_ptrs{};
    unsigned eval_center_mask = 0u;
    bool any_target = false;

    std::array<double*, 78> active_grp_ptrs{};
    std::size_t n_active_grp = 0;

    const int ngroup = std::min(plan.group_count, 4);
    const int ncoord = 3 * ngroup;

    for (int p = 0; p < ncoord; ++p) {
        const int g1 = p / 3;
        if (g1 == plan.skipped_group) continue;
        const int ax1 = p % 3;
        const std::uint8_t cm1 =
            static_cast<std::uint8_t>(plan.center_mask_of_group[static_cast<std::size_t>(g1)] & 0x0Fu);
        if (cm1 == 0u) continue;

        for (int q = p; q < ncoord; ++q) {
            const int g2 = q / 3;
            if (g2 == plan.skipped_group) continue;
            if (!plan.is_block_active(p, q)) continue;
            double* dst = group_out[static_cast<std::size_t>(p * 12 + q)];
            if (dst == nullptr) continue;

            const int ax2 = q % 3;
            const std::uint8_t cm2 =
                static_cast<std::uint8_t>(plan.center_mask_of_group[static_cast<std::size_t>(g2)] & 0x0Fu);
            if (cm2 == 0u) continue;
            active_grp_ptrs[n_active_grp++] = dst;

            bool primary_bound = false;
            auto bind_slot_pair = [&](int ps, int qs, double w) {
                if (ps > qs) std::swap(ps, qs);
                eval_center_mask |= (1u << (ps / 3)) | (1u << (qs / 3));
                const int sidx = ps * 12 + qs;
                if (!primary_bound && w == 1.0) {
                    slot_ptrs[static_cast<std::size_t>(sidx)] = dst;
                    primary_bound = true;
                    any_target = true;
                } else {
                    if (nextra >= 78u) [[unlikely]] {
                        throw std::invalid_argument(
                            "libaoint::Evaluator::compute_deriv2_atoms: invalid overlapping atom plan");
                    }
                    pending[nextra++] = {sidx, dst, w};
                    any_target = true;
                }
            };

            if (g1 == g2) {
                for (int c = 0; c < 4; ++c) {
                    if ((cm1 & (1u << c)) != 0u) {
                        bind_slot_pair(3 * c + ax1, 3 * c + ax2, 1.0);
                    }
                }
                for (int c1 = 0; c1 < 4; ++c1) {
                    if ((cm1 & (1u << c1)) == 0u) continue;
                    for (int c2 = c1 + 1; c2 < 4; ++c2) {
                        if ((cm1 & (1u << c2)) == 0u) continue;
                        if (ax1 == ax2) {
                            bind_slot_pair(3 * c1 + ax1, 3 * c2 + ax1, 2.0);
                        } else {
                            bind_slot_pair(3 * c1 + ax1, 3 * c2 + ax2, 1.0);
                            bind_slot_pair(3 * c1 + ax2, 3 * c2 + ax1, 1.0);
                        }
                    }
                }
            } else {
                for (int c1 = 0; c1 < 4; ++c1) {
                    if ((cm1 & (1u << c1)) == 0u) continue;
                    for (int c2 = 0; c2 < 4; ++c2) {
                        if ((cm2 & (1u << c2)) == 0u) continue;
                        bind_slot_pair(3 * c1 + ax1, 3 * c2 + ax2, 1.0);
                    }
                }
            }
        }
    }

    if (!any_target || eval_center_mask == 0u) return false;
    check_no_output_aliasing(
        active_grp_ptrs.data(), n_active_grp, out_size,
        "libaoint::Evaluator::compute_deriv2_atoms");
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff, ws_impl)) return false;

    auto& scratch = ws_impl.scratch;
    if (nextra > 0) {
        const std::size_t scratch_needed =
            detail::checked_mul(nextra, out_size, "libaoint::Evaluator::compute_deriv2_atoms");
        if (scratch.size() < scratch_needed) scratch.resize(scratch_needed);
        for (std::size_t e = 0; e < nextra; ++e) {
            double* extra_buf = scratch.data() + e * out_size;
            slot_ptrs[static_cast<std::size_t>(pending[e].slot_idx)] = extra_buf;
            extra_adds[e] = {pending[e].dst, e, pending[e].weight};
        }
    }

    if (impl_->baked.zero_two_body) [[unlikely]] {
        for (double* ptr : slot_ptrs) {
            if (ptr != nullptr) std::fill_n(ptr, out_size, 0.0);
        }
    } else {
        const engine::QuartetConfig cfg = impl_->make_quartet_config({
            impl_->bra_modes[si],
            impl_->bra_modes[sj],
            impl_->ket_modes[sk],
            impl_->ket_modes[sl],
        });
        const std::array<const engine::md_eri::Shell*, 4> kshells{
            &b_impl.engine_shells[si],
            &b_impl.engine_shells[sj],
            &k_impl.engine_shells[sk],
            &k_impl.engine_shells[sl],
        };
        detail::evaluate_two_body_deriv2_masked(
            cfg, kshells, eval_center_mask & 0xFu, slot_ptrs);
    }

    for (std::size_t e = 0; e < nextra; ++e) {
        double* __restrict__ dst = extra_adds[e].dst;
        const double* __restrict__ src = scratch.data() + extra_adds[e].scratch_block * out_size;
        const double w = extra_adds[e].weight;
        if (w == 1.0) {
            for (std::size_t m = 0; m < out_size; ++m) dst[m] += src[m];
        } else {
            for (std::size_t m = 0; m < out_size; ++m) dst[m] += w * src[m];
        }
    }
    return true;
}

}  // namespace libaoint
