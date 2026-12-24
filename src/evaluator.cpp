// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Evaluator` lifecycle, configuration, unified two-body slot
// resolution, and single-shellset 1-body / 2-body / 3c / 2c evaluation methods.

#include "evaluator_internal.hpp"

#include "initialize_internal.hpp"
#include "schwarz_internal.hpp"
#include "shell_screening_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint {

Evaluator::Impl& Evaluator::impl()
{
    return require_evaluator_impl(impl_);
}

const Evaluator::Impl& Evaluator::impl() const
{
    return require_evaluator_impl(impl_);
}

void Evaluator::Impl::rebuild_axis_modes()
{
    const detail::ShellConvention sc = conv.shell_convention();
    const auto& b_impl = detail::impl_of(bra_basis);
    bra_modes.resize(b_impl.shells.size());
    for (std::size_t i = 0; i < b_impl.shells.size(); ++i) {
        const auto& c = b_impl.shells[i].contr[0];
        bra_modes[i] = detail::to_shell_axis_mode(c.l, c.pure, sc);
    }
    const auto& k_impl = detail::impl_of(ket_basis);
    ket_modes.resize(k_impl.shells.size());
    for (std::size_t i = 0; i < k_impl.shells.size(); ++i) {
        const auto& c = k_impl.shells[i].contr[0];
        ket_modes[i] = detail::to_shell_axis_mode(c.l, c.pure, sc);
    }
}

void Evaluator::Impl::validate_params_and_bake(bool from_ctor)
{
    baked.bake(oper, params, precision, conv.prescale, "libaoint::Evaluator");
    if (!baked.validation_status &&
        from_ctor &&
        baked.validation_status.kind != detail::ParamErrorKind::missing_charges) {
        baked.validation_status.rethrow();
    }
}

TwoBodySlotView Evaluator::Impl::resolve_two_body_slots(
    int i, int j, int k, int l,
    engine::md_eri::Shell& unit_bra,
    engine::md_eri::Shell& unit_ket,
    const char* caller) const
{
    const auto& b_impl = detail::impl_of(bra_basis);
    const auto& k_impl = detail::impl_of(ket_basis);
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
    switch (braket) {
    case BraKet::xx_xx: {
        const auto si = check_bra(i);
        const auto sj = check_bra(j);
        const auto sk = check_ket(k);
        const auto sl = check_ket(l);
        v.real_mask = 0b1111u;
        v.ncenter = 4;
        v.center_of_pos = {0, 1, 2, 3};
        v.atoms = {
            b_impl.shell2atom[si], b_impl.shell2atom[sj],
            k_impl.shell2atom[sk], k_impl.shell2atom[sl],
        };
        v.kshells = {
            &b_impl.engine_shells[si], &b_impl.engine_shells[sj],
            &k_impl.engine_shells[sk], &k_impl.engine_shells[sl],
        };
        v.modes = {bra_modes[si], bra_modes[sj], ket_modes[sk], ket_modes[sl]};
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
        v.ncenter = 3;
        v.center_of_pos = {0, -1, 1, 2};
        v.atoms = {b_impl.shell2atom[si], -1, k_impl.shell2atom[sk], k_impl.shell2atom[sl]};
        v.kshells = {
            &b_impl.engine_shells[si], &unit_bra,
            &k_impl.engine_shells[sk], &k_impl.engine_shells[sl],
        };
        v.modes = {
            bra_modes[si], engine::ShellAxisMode::uniform_cartesian,
            ket_modes[sk], ket_modes[sl],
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
        v.ncenter = 3;
        v.center_of_pos = {0, 1, 2, -1};
        v.atoms = {b_impl.shell2atom[si], b_impl.shell2atom[sj], k_impl.shell2atom[sk], -1};
        v.kshells = {
            &b_impl.engine_shells[si], &b_impl.engine_shells[sj],
            &k_impl.engine_shells[sk], &unit_ket,
        };
        v.modes = {
            bra_modes[si], bra_modes[sj],
            ket_modes[sk], engine::ShellAxisMode::uniform_cartesian,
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
        v.ncenter = 2;
        v.center_of_pos = {0, -1, 1, -1};
        v.atoms = {b_impl.shell2atom[si], -1, k_impl.shell2atom[sk], -1};
        v.kshells = {
            &b_impl.engine_shells[si], &unit_bra,
            &k_impl.engine_shells[sk], &unit_ket,
        };
        v.modes = {
            bra_modes[si], engine::ShellAxisMode::uniform_cartesian,
            ket_modes[sk], engine::ShellAxisMode::uniform_cartesian,
        };
        v.out_size = b_impl.shell_sizes[si] * k_impl.shell_sizes[sk];
        return v;
    }
    default:
        throw std::logic_error(std::string(caller) + ": requires a two-body braket");
    }
}

std::array<int, 4> Evaluator::Impl::map_3c_slots(int s1, int s2, int s3, const char* caller) const
{
    if (braket == BraKet::xs_xx) return {s1, -1, s2, s3};
    if (braket == BraKet::xx_xs) return {s1, s2, s3, -1};
    throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
}

std::array<int, 4> Evaluator::Impl::map_2c_slots(int p, int q, const char* caller) const
{
    if (braket == BraKet::xs_xs) return {p, -1, q, -1};
    throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
}

bool Evaluator::Impl::pass_2body_screening(
    int s0, int s1, int s2, int s3,
    double cutoff,
    WorkspaceImpl& ws_impl) const
{
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::Evaluator: cutoff must be finite");
    }
    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : precision;
    if (!(eff_cutoff > 0.0)) return true;

    const SchwarzBounds* sb = schwarz_bounds();
    if (sb != nullptr) {
        return detail::check_schwarz_cutoff_2body(
            sb, braket, deriv_order, s0, s1, s2, s3, eff_cutoff, std::abs(conv.prescale));
    }
    if (screening_method == ScreeningMethod::Invalid) {
        return true;
    }

    const double ln_cut = (cutoff >= 0.0) ? std::log(eff_cutoff) : ln_precision;
    const auto& b_impl = detail::impl_of(bra_basis);
    const auto& k_impl = detail::impl_of(ket_basis);

    double bra_est = 0.0;
    const auto i0 = static_cast<std::size_t>(s0);
    if (braket == BraKet::xx_xx || braket == BraKet::xx_xs) {
        const auto i1 = static_cast<std::size_t>(s1);
        bra_est = detail::estimate_pair_screening_uid(
            b_impl.shells[i0],
            b_impl.shells[i1],
            false, false,
            screening_method,
            b_impl.engine_shells[i0].id,
            b_impl.engine_shells[i1].id,
            ws_impl.pair_scr_cache);
    } else {
        bra_est = detail::estimate_pair_screening_uid(
            b_impl.shells[i0],
            Shell::unit(),
            false, true,
            screening_method,
            b_impl.engine_shells[i0].id,
            engine::ShellId{},
            ws_impl.pair_scr_cache);
    }
    if (bra_est < ln_cut) return false;

    double ket_est = 0.0;
    const auto i2 = static_cast<std::size_t>(s2);
    if (braket == BraKet::xx_xx || braket == BraKet::xs_xx) {
        const auto i3 = static_cast<std::size_t>(s3);
        ket_est = detail::estimate_pair_screening_uid(
            k_impl.shells[i2],
            k_impl.shells[i3],
            false, false,
            screening_method,
            k_impl.engine_shells[i2].id,
            k_impl.engine_shells[i3].id,
            ws_impl.pair_scr_cache);
    } else {
        ket_est = detail::estimate_pair_screening_uid(
            k_impl.shells[i2],
            Shell::unit(),
            false, true,
            screening_method,
            k_impl.engine_shells[i2].id,
            engine::ShellId{},
            ws_impl.pair_scr_cache);
    }
    return detail::pass_pair_ln_screening(bra_est, ket_est, ln_cut);
}

Evaluator::Evaluator(
    const BasisContext& bra_basis,
    const BasisContext& ket_basis,
    Operator oper,
    int deriv_order,
    double precision,
    BraKet braket,
    detail::OperatorParamSlot init_params,
    bool apply_defaults)
{
    if (oper < Operator::first_oper || oper > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Evaluator: invalid operator");
    }
    const bool one_body = detail::is_1body_operator(oper);
    const BraKet eff_braket =
        (braket != BraKet::invalid) ? braket : (one_body ? BraKet::x_x : BraKet::xx_xx);
    if (one_body) {
        if (eff_braket != BraKet::x_x) {
            throw std::invalid_argument(
                "libaoint::Evaluator: invalid braket for a one-body operator");
        }
    } else if (!detail::is_2body_braket(eff_braket)) {
        throw std::invalid_argument(
            "libaoint::Evaluator: invalid braket for a two-body operator");
    }
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument("libaoint::Evaluator: deriv_order must be 0, 1 or 2");
    }

    const int bra_l = std::max(0, bra_basis.max_l());
    const int ket_l = std::max(0, ket_basis.max_l());
    if (one_body) {
        const int limit = detail::largest_l(oper, eff_braket, deriv_order);
        const int req = std::max(bra_l, ket_l);
        if (req > limit) {
            detail::throw_lmax_exceeded(oper, eff_braket, deriv_order,
                                        static_cast<std::size_t>(limit),
                                        static_cast<std::size_t>(req));
        }
    } else {
        const int reg_limit = max_am(deriv_order);
        const int fit_limit = max_am_fitting(deriv_order);
        const int bra_limit = (eff_braket == BraKet::xs_xx || eff_braket == BraKet::xs_xs)
                                  ? fit_limit
                                  : reg_limit;
        const int ket_limit = (eff_braket == BraKet::xx_xs || eff_braket == BraKet::xs_xs)
                                  ? fit_limit
                                  : reg_limit;
        if (bra_l > bra_limit) {
            detail::throw_lmax_exceeded(oper, eff_braket, deriv_order,
                                        static_cast<std::size_t>(bra_limit),
                                        static_cast<std::size_t>(bra_l));
        }
        if (ket_l > ket_limit) {
            detail::throw_lmax_exceeded(oper, eff_braket, deriv_order,
                                        static_cast<std::size_t>(ket_limit),
                                        static_cast<std::size_t>(ket_l));
        }
    }

    if (!one_body && deriv_order >= 1) {
        detail::impl_of(bra_basis).ensure_shifted_shells(deriv_order);
        detail::impl_of(ket_basis).ensure_shifted_shells(deriv_order);
    }

    impl_ = std::make_unique<Impl>();
    impl_->bra_basis = bra_basis;
    impl_->ket_basis = ket_basis;
    impl_->oper = oper;
    impl_->braket = eff_braket;
    impl_->deriv_order = deriv_order;
    impl_->conv.init_from_global();
    impl_->precision = (precision > 0.0 && std::isfinite(precision)) ? precision : 0.0;
    impl_->ln_precision = impl_->precision > 0.0
                              ? std::log(impl_->precision)
                              : std::numeric_limits<double>::lowest();
    impl_->rebuild_axis_modes();

    impl_->params = std::move(init_params);
    if (apply_defaults) impl_->params.apply_defaults_if_empty(oper);
    impl_->validate_params_and_bake(/*from_ctor=*/true);
}

Evaluator::Evaluator(const Evaluator& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr)
{
}

Evaluator::Evaluator(Evaluator&&) noexcept = default;

Evaluator& Evaluator::operator=(const Evaluator& other)
{
    if (this != &other) {
        if (!other.impl_) {
            impl_.reset();
        } else if (impl_) {
            *impl_ = *other.impl_;
        } else {
            impl_ = std::make_unique<Impl>(*other.impl_);
        }
    }
    return *this;
}

Evaluator& Evaluator::operator=(Evaluator&&) noexcept = default;
Evaluator::~Evaluator() = default;

namespace {

struct SchwarzBraketCompat {
    bool shells_match = false;
    bool atoms_match = false;
    int max_deriv = 0;
};

SchwarzBraketCompat inspect_schwarz_braket(
    const SchwarzBounds& bounds,
    BraKet braket,
    const BasisContext& bra_basis,
    const BasisContext& ket_basis) noexcept
{
    const BasisContext* exp_bra = nullptr;
    const BasisContext* exp_ket = nullptr;
    bool has_d1 = false;
    bool has_d2 = false;

    switch (braket) {
    case BraKet::xx_xx:
        exp_bra = &bounds.basis();
        exp_ket = &bounds.basis();
        has_d1 = bounds.has_deriv1();
        has_d2 = bounds.has_deriv2();
        break;
    case BraKet::xs_xx:
        if (!bounds.has_aux()) return {};
        exp_bra = &bounds.aux_basis();
        exp_ket = &bounds.basis();
        has_d1 = bounds.has_deriv1() && bounds.has_aux_deriv1();
        has_d2 = bounds.has_deriv2() && bounds.has_aux_deriv2();
        break;
    case BraKet::xx_xs:
        if (!bounds.has_aux()) return {};
        exp_bra = &bounds.basis();
        exp_ket = &bounds.aux_basis();
        has_d1 = bounds.has_deriv1() && bounds.has_aux_deriv1();
        has_d2 = bounds.has_deriv2() && bounds.has_aux_deriv2();
        break;
    case BraKet::xs_xs:
        if (!bounds.has_aux()) return {};
        exp_bra = &bounds.aux_basis();
        exp_ket = &bounds.aux_basis();
        has_d1 = bounds.has_aux_deriv1();
        has_d2 = bounds.has_aux_deriv2();
        break;
    default:
        return {};
    }

    SchwarzBraketCompat out;
    out.shells_match = exp_bra->same_shells(bra_basis) && exp_ket->same_shells(ket_basis);
    out.atoms_match = detail::same_atom_map(*exp_bra, bra_basis) &&
                      detail::same_atom_map(*exp_ket, ket_basis);
    out.max_deriv = has_d2 ? 2 : (has_d1 ? 1 : 0);
    return out;
}

bool schwarz_kernel_matches_evaluator(
    const SchwarzImpl& sb,
    const EvaluatorImpl& ev) noexcept
{
    if (sb.cartesian_norm != ev.conv.cartesian_normalization ||
        detail::canonical_shg_ordering(sb.shg_ordering) !=
            detail::canonical_shg_ordering(ev.conv.solid_harmonics_ordering)) {
        return false;
    }
    return detail::same_two_body_baked_kernel(sb.baked, ev.baked);
}

}  // namespace

void Evaluator::Impl::validate_schwarz_bounds(
    const SchwarzBounds& bounds, const char* caller, int required_deriv) const
{
    if (detail::is_1body_operator(oper)) {
        throw std::logic_error(
            std::string(caller) + ": SchwarzBounds applies only to two-body operators");
    }
    if (bounds.oper() != oper) {
        throw std::invalid_argument(
            std::string(caller) + ": SchwarzBounds operator does not match Evaluator");
    }
    const int req_d = (required_deriv >= 0) ? required_deriv : deriv_order;
    const auto compat = inspect_schwarz_braket(bounds, braket, bra_basis, ket_basis);
    if (!compat.shells_match || (req_d >= 1 && !compat.atoms_match)) {
        throw std::invalid_argument(
            std::string(caller) + ": SchwarzBounds basis does not match Evaluator");
    }
    if (req_d > compat.max_deriv) {
        throw std::invalid_argument(
            std::string(caller) +
            ": SchwarzBounds lacks derivative bounds required for requested derivative order");
    }
    if (!schwarz_kernel_matches_evaluator(detail::impl_of(bounds), *this)) {
        throw std::invalid_argument(
            std::string(caller) +
            ": SchwarzBounds operator parameters or basis convention do not match Evaluator");
    }
}

int Evaluator::Impl::compute_max_valid_schwarz_deriv(const SchwarzBounds& bounds) const noexcept
{
    const auto compat = inspect_schwarz_braket(bounds, braket, bra_basis, ket_basis);
    return (compat.shells_match && compat.atoms_match) ? compat.max_deriv : 0;
}

void Evaluator::Impl::apply_param_slot_impl(
    detail::OperatorParamSlot slot, bool strict_empty_oper, const char* caller)
{
    if (strict_empty_oper) {
        const auto st = detail::validate_operator_params(
            oper, slot, conv.prescale, /*check_values=*/true, caller, /*strict_empty_oper=*/true);
        if (!st && st.kind != detail::ParamErrorKind::missing_charges) {
            st.rethrow();
        }
    }
    detail::BakedOperatorState next_baked;
    next_baked.bake(oper, slot, precision, conv.prescale, caller);
    if (!detail::is_1body_operator(oper)) {
        if (!next_baked.validation_status) next_baked.validation_status.rethrow();
    } else {
        if (!next_baked.validation_status &&
            next_baked.validation_status.kind != detail::ParamErrorKind::missing_charges) {
            next_baked.validation_status.rethrow();
        }
        (void)detail::checked_nshellsets(oper, braket, deriv_order, slot.ncharges());
    }
    params = std::move(slot);
    baked = std::move(next_baked);
    if (held_schwarz_bounds &&
        !schwarz_kernel_matches_evaluator(detail::impl_of(*held_schwarz_bounds), *this)) {
        reset_schwarz_bounds();
    }
}

void Evaluator::set_param_slot(detail::OperatorParamSlot slot)
{
    require_evaluator_impl(impl_).apply_param_slot_impl(
        std::move(slot), /*strict_empty_oper=*/false, "libaoint::Evaluator");
}

void Evaluator::set_param_slot_checked(detail::OperatorParamSlot slot)
{
    require_evaluator_impl(impl_).apply_param_slot_impl(
        std::move(slot), /*strict_empty_oper=*/true, "libaoint::Evaluator::set_params_checked");
}

Evaluator& Evaluator::set_precision(double prec)
{
    auto& ev = require_evaluator_impl(impl_);
    ev.precision = (prec > 0.0 && std::isfinite(prec)) ? prec : 0.0;
    ev.ln_precision = ev.precision > 0.0
                          ? std::log(ev.precision)
                          : std::numeric_limits<double>::lowest();
    ev.baked.base_qconfig.precision = ev.precision;
    return *this;
}

double Evaluator::precision() const noexcept { return impl_ ? impl_->precision : 0.0; }

Evaluator& Evaluator::set(ScreeningMethod method)
{
    auto& ev = require_evaluator_impl(impl_);
    detail::validate_screening_method(method, "libaoint::Evaluator::set");
    ev.screening_method = method;
    return *this;
}

ScreeningMethod Evaluator::screening_method() const noexcept
{
    return impl_ ? impl_->screening_method : ScreeningMethod::Invalid;
}

Evaluator& Evaluator::set_schwarz_bounds(const SchwarzBounds* bounds)
{
    auto& ev = require_evaluator_impl(impl_);
    if (bounds != nullptr) {
        ev.validate_schwarz_bounds(*bounds, "libaoint::Evaluator::set_schwarz_bounds");
        ev.held_schwarz_bounds = *bounds;
        ev.held_schwarz_valid_deriv = ev.compute_max_valid_schwarz_deriv(*bounds);
    } else {
        ev.reset_schwarz_bounds();
    }
    return *this;
}

const SchwarzBounds* Evaluator::schwarz_bounds() const noexcept
{
    return impl_ ? impl_->schwarz_bounds() : nullptr;
}

Evaluator& Evaluator::prescale_by(double scale)
{
    auto& ev = require_evaluator_impl(impl_);
    ev.conv.set_prescale_checked(scale, "libaoint::Evaluator::prescale_by");
    ev.validate_params_and_bake(/*from_ctor=*/false);
    return *this;
}

double Evaluator::prescaled_by() const noexcept
{
    return impl_ ? impl_->conv.prescale : 1.0;
}

Evaluator& Evaluator::set(CartesianShellNormalization norm)
{
    auto& ev = require_evaluator_impl(impl_);
    ev.conv.set_cartesian_normalization(norm, "libaoint::Evaluator::set");
    ev.rebuild_axis_modes();
    if (ev.held_schwarz_bounds &&
        detail::impl_of(*ev.held_schwarz_bounds).cartesian_norm != norm) {
        ev.reset_schwarz_bounds();
    }
    return *this;
}

CartesianShellNormalization Evaluator::cartesian_shell_normalization() const noexcept
{
    return impl_ ? impl_->conv.cartesian_normalization : CartesianShellNormalization::standard;
}

Evaluator& Evaluator::set(SHGShellOrdering sho)
{
    auto& ev = require_evaluator_impl(impl_);
    ev.conv.set_solid_harmonics_ordering(sho, "libaoint::Evaluator::set");
    ev.rebuild_axis_modes();
    if (ev.held_schwarz_bounds &&
        !schwarz_kernel_matches_evaluator(detail::impl_of(*ev.held_schwarz_bounds), ev)) {
        ev.reset_schwarz_bounds();
    }
    return *this;
}

SHGShellOrdering Evaluator::solid_harmonics_ordering() const noexcept
{
    return impl_ ? impl_->conv.solid_harmonics_ordering : SHGShellOrdering_Standard;
}

bool Evaluator::is_zero_operator() const
{
    const auto& ev = require_evaluator_impl(impl_);
    ev.ensure_ready_for_compute();
    if (ev.conv.prescale == 0.0) return true;
    if (!detail::is_1body_operator(ev.oper)) {
        return ev.baked.zero_two_body;
    }
    return false;
}

bool Evaluator::try_get_rsh_params(
    double& full_scale, double& erf_scale, double& omega) const
{
    const auto& ev = require_evaluator_impl(impl_);
    ev.ensure_ready_for_compute();
    if (detail::is_1body_operator(ev.oper) || ev.baked.use_general_two_body_kernel) {
        return false;
    }
    full_scale = ev.baked.base_qconfig.full_scale;
    erf_scale = ev.baked.base_qconfig.erf_scale;
    omega = ev.baked.base_qconfig.omega;
    return true;
}

bool Evaluator::try_get_nuclear_params(
    double& full_scale,
    double& erf_scale,
    double& omega,
    const GaussianCharge*& charges_out,
    std::size_t& ncharges_out) const
{
    const auto& ev = require_evaluator_impl(impl_);
    ev.ensure_ready_for_compute();
    if (!detail::is_nuclear_family(ev.oper) && ev.oper != Operator::opVop) {
        return false;
    }
    double full = ev.baked.base_one_body_params.potential.full;
    double erf = ev.baked.base_one_body_params.potential.erf;
    double w = ev.baked.base_one_body_params.potential.omega;
    detail::normalize_attenuation(full, erf, w);
    full_scale = full;
    erf_scale = erf;
    omega = w;
    const auto& gcs = ev.baked.gaussian_charges();
    ncharges_out = gcs.size();
    charges_out = (ncharges_out > 0) ? gcs.data() : nullptr;
    return true;
}

bool Evaluator::try_get_multipole_origin(std::array<double, 3>& origin) const
{
    const auto& ev = require_evaluator_impl(impl_);
    ev.ensure_ready_for_compute();
    if (ev.oper != Operator::emultipole1 &&
        ev.oper != Operator::emultipole2 &&
        ev.oper != Operator::emultipole3 &&
        ev.oper != Operator::sphemultipole) {
        return false;
    }
    origin = ev.baked.base_one_body_params.origin;
    return true;
}

Operator Evaluator::oper() const noexcept { return impl_ ? impl_->oper : Operator::invalid; }
BraKet Evaluator::braket() const noexcept { return impl_ ? impl_->braket : BraKet::invalid; }
int Evaluator::deriv_order() const noexcept { return impl_ ? impl_->deriv_order : 0; }
const BasisContext& Evaluator::bra_basis() const noexcept
{
    static const BasisContext kEmpty;
    return impl_ ? impl_->bra_basis : kEmpty;
}
const BasisContext& Evaluator::ket_basis() const noexcept
{
    static const BasisContext kEmpty;
    return impl_ ? impl_->ket_basis : kEmpty;
}

std::size_t Evaluator::nshellsets() const
{
    const auto& ev = require_evaluator_impl(impl_);
    return detail::checked_nshellsets(
        ev.oper, ev.braket, ev.deriv_order, ev.params.ncharges());
}

std::size_t Evaluator::ncompact_shellsets() const
{
    const auto& ev = require_evaluator_impl(impl_);
    const bool has_charge_derivs =
        detail::is_nuclear_family(ev.oper) || ev.oper == Operator::opVop;
    if (has_charge_derivs && ev.deriv_order == 2) {
        const std::size_t ncomp =
            static_cast<std::size_t>(detail::operator_components(ev.oper));
        const std::size_t per_comp =
            21 + detail::checked_mul(24, ev.params.ncharges(),
                                     "libaoint::Evaluator::ncompact_shellsets");
        return detail::checked_mul(ncomp, per_comp, "libaoint::Evaluator::ncompact_shellsets");
    }
    return nshellsets();
}

std::size_t Evaluator::shellset_size(int s1, int s2) const
{
    const auto& ev = require_evaluator_impl(impl_);
    if (ev.braket != BraKet::x_x && ev.braket != BraKet::xs_xs) {
        throw std::invalid_argument(
            "libaoint::Evaluator::shellset_size(s1, s2): requires BraKet::x_x or xs_xs");
    }
    return ev.bra_basis.shell_size(s1) * ev.ket_basis.shell_size(s2);
}

std::size_t Evaluator::shellset_size(int s1, int s2, int s3) const
{
    const auto& ev = require_evaluator_impl(impl_);
    if (ev.braket != BraKet::xs_xx && ev.braket != BraKet::xx_xs) {
        throw std::invalid_argument(
            "libaoint::Evaluator::shellset_size(s1, s2, s3): requires BraKet::xs_xx or xx_xs");
    }
    const BasisContext& mid = (ev.braket == BraKet::xs_xx) ? ev.ket_basis : ev.bra_basis;
    return ev.bra_basis.shell_size(s1) * mid.shell_size(s2) * ev.ket_basis.shell_size(s3);
}

std::size_t Evaluator::shellset_size(int s1, int s2, int s3, int s4) const
{
    const auto& ev = require_evaluator_impl(impl_);
    if (ev.braket != BraKet::xx_xx) {
        throw std::invalid_argument(
            "libaoint::Evaluator::shellset_size(s1, s2, s3, s4): requires BraKet::xx_xx");
    }
    return ev.bra_basis.shell_size(s1) * ev.bra_basis.shell_size(s2) *
           ev.ket_basis.shell_size(s3) * ev.ket_basis.shell_size(s4);
}

std::size_t Evaluator::max_shellset_size() const noexcept
{
    if (!impl_) return 0;
    const std::size_t mb = impl_->bra_basis.max_shell_size();
    const std::size_t mk = impl_->ket_basis.max_shell_size();
    switch (impl_->braket) {
    case BraKet::x_x:
    case BraKet::xs_xs:
        return mb * mk;
    case BraKet::xs_xx:
        return mb * mk * mk;
    case BraKet::xx_xs:
        return mb * mb * mk;
    case BraKet::xx_xx:
        return mb * mb * mk * mk;
    default:
        return 0;
    }
}

std::size_t Evaluator::max_buffer_size() const
{
    return detail::checked_mul(nshellsets(), max_shellset_size(),
                               "libaoint::Evaluator::max_buffer_size");
}

void Evaluator::compute1_compact(int i, int j, double* out, Workspace& ws) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (!detail::is_1body_operator(impl_->oper)) {
        throw std::logic_error(
            "libaoint::Evaluator::compute1_compact: evaluator holds a two-body operator");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute1_compact: null output buffer");
    }
    impl_->ensure_ready_for_compute();
    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    if (i < 0 || static_cast<std::size_t>(i) >= b_impl.engine_shells.size() ||
        j < 0 || static_cast<std::size_t>(j) >= k_impl.engine_shells.size()) {
        throw std::out_of_range("libaoint::Evaluator::compute1_compact: shell index out of range");
    }
    const engine::OneBodyParams params = impl_->make_one_body_params({
        impl_->bra_modes[static_cast<std::size_t>(i)],
        impl_->ket_modes[static_cast<std::size_t>(j)],
    });
    detail::evaluate_one_body_pair(
        impl_->baked.one_body_oper,
        impl_->deriv_order,
        b_impl.engine_shells[static_cast<std::size_t>(i)],
        k_impl.engine_shells[static_cast<std::size_t>(j)],
        params,
        out);
}

void Evaluator::compute1(int i, int j, double* out, Workspace& ws) const
{
    (void)require_evaluator_impl(impl_);
    const bool has_charge_derivs =
        detail::is_nuclear_family(impl_->oper) || impl_->oper == Operator::opVop;
    if (!(has_charge_derivs && impl_->deriv_order == 2)) {
        compute1_compact(i, j, out, ws);
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute1: null output buffer");
    }
    const std::size_t compact_sets = ncompact_shellsets();
    const std::size_t full_sets = nshellsets();
    const std::size_t out_size = shellset_size(i, j);
    const std::size_t compact_elems =
        detail::checked_mul(compact_sets, out_size, "libaoint::Evaluator::compute1");
    detail::checked_mul(full_sets, out_size, "libaoint::Evaluator::compute1");

    auto& buf = detail::impl_of(ws).scratch;
    if (buf.size() < compact_elems) buf.resize(compact_elems);
    compute1_compact(i, j, buf.data(), ws);

    const std::size_t ncomp = static_cast<std::size_t>(detail::operator_components(impl_->oper));
    detail::for_each_nuclear_deriv2_slot(
        impl_->params.ncharges(), ncomp,
        [&](std::size_t out_slot, std::size_t compact_slot) {
            double* dst = out + out_slot * out_size;
            if (compact_slot == detail::kVanishingDeriv2Index) {
                std::fill_n(dst, out_size, 0.0);
            } else {
                std::copy_n(buf.data() + compact_slot * out_size, out_size, dst);
            }
        });
}

bool Evaluator::compute2(
    int i, int j, int k, int l,
    double* out, Workspace& ws, double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xx_xx) {
        throw std::logic_error("libaoint::Evaluator::compute2: requires BraKet::xx_xx");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute2: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto view = impl_->resolve_two_body_slots(
        i, j, k, l, ws_impl.unit_shells[0], ws_impl.unit_shells[1],
        "libaoint::Evaluator::compute2");
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff, ws_impl)) return false;

    const engine::QuartetConfig cfg = impl_->make_quartet_config(view.modes);
    detail::evaluate_two_body_full(
        cfg, impl_->deriv_order, impl_->baked.zero_two_body, view.kshells,
        view.center_of_pos, view.real_mask, view.ncenter, nshellsets(), view.out_size, out);
    return true;
}

bool Evaluator::compute3c(
    int s1, int s2, int s3,
    double* out, Workspace& ws, double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    const auto slots = impl_->map_3c_slots(s1, s2, s3, "libaoint::Evaluator::compute3c");
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto view = impl_->resolve_two_body_slots(
        slots[0], slots[1], slots[2], slots[3],
        ws_impl.unit_shells[0], ws_impl.unit_shells[1],
        "libaoint::Evaluator::compute3c");
    if (!impl_->pass_2body_screening(slots[0], slots[1], slots[2], slots[3], cutoff, ws_impl)) {
        return false;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config(view.modes);
    detail::evaluate_two_body_full(
        cfg, impl_->deriv_order, impl_->baked.zero_two_body, view.kshells,
        view.center_of_pos, view.real_mask, view.ncenter, nshellsets(), view.out_size, out);
    return true;
}

std::size_t Evaluator::compute3c_batch(
    int aux_begin, int aux_end,
    int s_obs1, int s_obs2,
    double* out,
    Workspace& ws,
    double cutoff,
    std::uint8_t* nonzero_flags) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c_batch: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    impl_->ensure_ready_for_compute();

    const bool p_on_bra = (impl_->braket == BraKet::xs_xx);
    const auto& aux_impl =
        p_on_bra ? detail::impl_of(impl_->bra_basis) : detail::impl_of(impl_->ket_basis);
    const auto& obs_impl =
        p_on_bra ? detail::impl_of(impl_->ket_basis) : detail::impl_of(impl_->bra_basis);
    const auto& aux_modes = p_on_bra ? impl_->bra_modes : impl_->ket_modes;
    const auto& obs_modes = p_on_bra ? impl_->ket_modes : impl_->bra_modes;

    const auto n_aux_total = aux_impl.engine_shells.size();
    const auto n_obs_total = obs_impl.engine_shells.size();
    if (aux_begin < 0 || aux_end < aux_begin ||
        static_cast<std::size_t>(aux_end) > n_aux_total ||
        s_obs1 < 0 || static_cast<std::size_t>(s_obs1) >= n_obs_total ||
        s_obs2 < 0 || static_cast<std::size_t>(s_obs2) >= n_obs_total) {
        throw std::out_of_range("libaoint::Evaluator::compute3c_batch: shell index out of range");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c_batch: cutoff must be finite");
    }
    const int count = aux_end - aux_begin;
    if (count == 0) return 0u;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c_batch: null output buffer");
    }

    const auto i_obs1 = static_cast<std::size_t>(s_obs1);
    const auto i_obs2 = static_cast<std::size_t>(s_obs2);
    const std::size_t obs_pair_sz =
        obs_impl.shell_sizes[i_obs1] * obs_impl.shell_sizes[i_obs2];
    const std::size_t nsets = nshellsets();
    const std::size_t obs_set_stride =
        detail::checked_mul(nsets, obs_pair_sz, "libaoint::Evaluator::compute3c_batch");

    constexpr int kStackCap = 128;
    std::array<std::uint8_t, kStackCap> stack_pass{};
    std::array<std::size_t, kStackCap + 1> stack_offs{};
    std::vector<std::uint8_t> heap_pass;
    std::vector<std::size_t> heap_offs;
    std::uint8_t* pass_flags = stack_pass.data();
    std::size_t* out_offs = stack_offs.data();
    if (count > kStackCap) {
        heap_pass.resize(static_cast<std::size_t>(count));
        heap_offs.resize(static_cast<std::size_t>(count) + 1u);
        pass_flags = heap_pass.data();
        out_offs = heap_offs.data();
    }

    out_offs[0] = 0u;
    for (int p = 0; p < count; ++p) {
        const auto iP = static_cast<std::size_t>(aux_begin + p);
        const std::size_t sh_elems =
            detail::checked_mul(aux_impl.shell_sizes[iP], obs_set_stride,
                                "libaoint::Evaluator::compute3c_batch");
        if (out_offs[p] > std::numeric_limits<std::size_t>::max() - sh_elems) {
            throw std::overflow_error("libaoint::Evaluator::compute3c_batch: buffer size overflow");
        }
        out_offs[p + 1] = out_offs[p] + sh_elems;
    }
    const std::size_t total_elems = out_offs[count];

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : impl_->precision;
    if (!(eff_cutoff > 0.0)) {
        std::fill_n(pass_flags, count, static_cast<std::uint8_t>(1u));
    } else if (const SchwarzBounds* sb = impl_->schwarz_bounds(); sb != nullptr) {
        const double abs_ps = std::abs(impl_->conv.prescale);
        for (int p = 0; p < count; ++p) {
            const int sP = aux_begin + p;
            const bool ok = p_on_bra
                ? detail::check_schwarz_cutoff_2body(
                      sb, BraKet::xs_xx, impl_->deriv_order, sP, -1, s_obs1, s_obs2,
                      eff_cutoff, abs_ps)
                : detail::check_schwarz_cutoff_2body(
                      sb, BraKet::xx_xs, impl_->deriv_order, s_obs1, s_obs2, sP, -1,
                      eff_cutoff, abs_ps);
            pass_flags[p] = ok ? 1u : 0u;
        }
    } else if (impl_->screening_method == ScreeningMethod::Invalid) {
        std::fill_n(pass_flags, count, static_cast<std::uint8_t>(1u));
    } else {
        const double ln_cut = (cutoff >= 0.0) ? std::log(eff_cutoff) : impl_->ln_precision;
        auto& pair_scr_cache = ws_impl.pair_scr_cache;
        const double obs_est = detail::estimate_pair_screening_uid(
            obs_impl.shells[i_obs1],
            obs_impl.shells[i_obs2],
            false, false,
            impl_->screening_method,
            obs_impl.engine_shells[i_obs1].id,
            obs_impl.engine_shells[i_obs2].id,
            pair_scr_cache);
        if (obs_est < ln_cut) {
            std::fill_n(out, total_elems, 0.0);
            if (nonzero_flags != nullptr) {
                std::fill_n(nonzero_flags, count, static_cast<std::uint8_t>(0u));
            }
            return 0u;
        }
        for (int p = 0; p < count; ++p) {
            const auto iP = static_cast<std::size_t>(aux_begin + p);
            const double aux_est = detail::estimate_pair_screening_uid(
                aux_impl.shells[iP],
                Shell::unit(),
                false, true,
                impl_->screening_method,
                aux_impl.engine_shells[iP].id,
                engine::ShellId{},
                pair_scr_cache);
            pass_flags[p] =
                detail::pass_pair_ln_screening(aux_est, obs_est, ln_cut) ? 1u : 0u;
        }
    }

    const engine::QuartetConfig base_cfg = impl_->make_quartet_config({
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        obs_modes[i_obs1],
        obs_modes[i_obs2],
    });
    auto& unit_scratch = ws_impl.unit_shells[p_on_bra ? 0 : 1];
    return detail::evaluate_two_body_3c_batch(
        base_cfg,
        impl_->deriv_order,
        impl_->baked.zero_two_body,
        aux_impl.engine_shells.data() + aux_begin,
        aux_modes.data() + aux_begin,
        aux_impl.shell_sizes.data() + aux_begin,
        count,
        pass_flags,
        out_offs,
        obs_impl.engine_shells[i_obs1],
        obs_modes[i_obs1],
        obs_impl.engine_shells[i_obs2],
        obs_modes[i_obs2],
        obs_pair_sz,
        nsets,
        p_on_bra,
        unit_scratch,
        out,
        nonzero_flags);
}

bool Evaluator::compute2c(
    int p, int q,
    double* out, Workspace& ws, double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    const auto slots = impl_->map_2c_slots(p, q, "libaoint::Evaluator::compute2c");
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute2c: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto view = impl_->resolve_two_body_slots(
        slots[0], slots[1], slots[2], slots[3],
        ws_impl.unit_shells[0], ws_impl.unit_shells[1],
        "libaoint::Evaluator::compute2c");
    if (!impl_->pass_2body_screening(slots[0], slots[1], slots[2], slots[3], cutoff, ws_impl)) {
        return false;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config(view.modes);
    detail::evaluate_df_2center_full(
        cfg, impl_->deriv_order, impl_->baked.zero_two_body,
        *view.kshells[0], *view.kshells[2],
        nshellsets(), view.out_size, out);
    return true;
}

}  // namespace libaoint
