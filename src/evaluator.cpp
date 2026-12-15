// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Workspace` and `libaoint::Evaluator` lifecycle, configuration,
// and single-shellset 1-body / 2-body / 3c / 2c evaluation methods.

#include "evaluator_internal.hpp"

#include "schwarz_internal.hpp"
#include "shell_screening_cache.hpp"

#include "engine/rys_direct.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace libaoint {

Workspace::Workspace() : impl_(std::make_unique<Impl>()) {}

Workspace::Workspace(std::size_t reserve_doubles) : impl_(std::make_unique<Impl>())
{
    if (reserve_doubles > 0) impl_->scratch.reserve(reserve_doubles);
}

Workspace::Workspace(const Workspace& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>())
{
}

Workspace::Workspace(Workspace&&) noexcept = default;

Workspace& Workspace::operator=(const Workspace& other)
{
    if (this != &other) {
        if (!impl_) impl_ = std::make_unique<Impl>();
        if (other.impl_) {
            *impl_ = *other.impl_;
        } else {
            impl_->scratch.clear();
            impl_->engine_scratch.release();
        }
    }
    return *this;
}

Workspace& Workspace::operator=(Workspace&&) noexcept = default;
Workspace::~Workspace() = default;

Workspace::Impl& Workspace::impl()
{
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

void Evaluator::Impl::rebuild_axis_modes()
{
    const detail::ShellConvention conv{
        cartesian_norm == CartesianShellNormalization::uniform,
        shg_ordering != SHGShellOrdering_Standard};
    const auto& b_impl = bra_basis.impl();
    bra_modes.resize(b_impl.shells.size());
    for (std::size_t i = 0; i < b_impl.shells.size(); ++i) {
        const auto& c = b_impl.shells[i].contr[0];
        bra_modes[i] = detail::to_shell_axis_mode(c.l, c.pure, conv);
    }
    const auto& k_impl = ket_basis.impl();
    ket_modes.resize(k_impl.shells.size());
    for (std::size_t i = 0; i < k_impl.shells.size(); ++i) {
        const auto& c = k_impl.shells[i].contr[0];
        ket_modes[i] = detail::to_shell_axis_mode(c.l, c.pure, conv);
    }
}

void Evaluator::Impl::validate_params_and_bake(bool from_ctor)
{
    validation_status = detail::validate_operator_params(
        oper, params, prescale, /*check_values=*/true, "libaoint::Evaluator");
    if (!validation_status) {
        if (from_ctor &&
            validation_status.kind != detail::ParamErrorKind::missing_charges) {
            validation_status.rethrow();
        }
        return;
    }

    if (detail::is_1body_operator(oper)) {
        base_one_body_params = engine::OneBodyParams{};
        base_one_body_params.prescale = prescale;
        one_body_oper = detail::populate_one_body_operator(
            oper, params, engine_charges, base_one_body_params);
        base_one_body_params.charges = nullptr;
    } else {
        base_qconfig = engine::QuartetConfig{};
        base_qconfig.precision = precision;
        base_qconfig.prescale = prescale;
        zero_two_body = detail::populate_two_body_operator(
            oper, params, two_body_kernel, base_qconfig);
        use_general_two_body_kernel = (base_qconfig.kernel != nullptr);
        base_qconfig.kernel = nullptr;
    }
}

bool Evaluator::Impl::pass_2body_screening(
    int s0, int s1, int s2, int s3,
    double cutoff) const
{
    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : precision;
    if (!(eff_cutoff > 0.0)) return true;

    const SchwarzBounds* sb = schwarz_bounds();
    if (sb != nullptr) {
        return detail::check_schwarz_cutoff_2body(
            sb, braket, deriv_order, s0, s1, s2, s3, eff_cutoff, std::abs(prescale));
    }
    if (screening_method == ScreeningMethod::Invalid) {
        return true;
    }

    const double ln_cut = (cutoff >= 0.0) ? std::log(eff_cutoff) : ln_precision;
    const auto& b_impl = bra_basis.impl();
    const auto& k_impl = ket_basis.impl();
    detail::EngineThreadCache& cache = detail::engine_thread_cache();

    double bra_est = 0.0;
    const auto i0 = static_cast<std::size_t>(s0);
    if (braket == BraKet::xx_xx || braket == BraKet::xx_xs) {
        const auto i1 = static_cast<std::size_t>(s1);
        bra_est = cache.estimate_pair_screening(
            b_impl.shells[i0],
            b_impl.shells[i1],
            false, false,
            screening_method,
            b_impl.engine_shells[i0].uid,
            b_impl.engine_shells[i1].uid);
    } else {
        bra_est = cache.estimate_pair_screening(
            b_impl.shells[i0],
            Shell::unit(),
            false, true,
            screening_method,
            b_impl.engine_shells[i0].uid,
            0ULL);
    }
    if (bra_est < ln_cut) return false;

    double ket_est = 0.0;
    const auto i2 = static_cast<std::size_t>(s2);
    if (braket == BraKet::xx_xx || braket == BraKet::xs_xx) {
        const auto i3 = static_cast<std::size_t>(s3);
        ket_est = cache.estimate_pair_screening(
            k_impl.shells[i2],
            k_impl.shells[i3],
            false, false,
            screening_method,
            k_impl.engine_shells[i2].uid,
            k_impl.engine_shells[i3].uid);
    } else {
        ket_est = cache.estimate_pair_screening(
            k_impl.shells[i2],
            Shell::unit(),
            false, true,
            screening_method,
            k_impl.engine_shells[i2].uid,
            0ULL);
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

    impl_ = std::make_unique<Impl>();
    impl_->bra_basis = bra_basis;
    impl_->ket_basis = ket_basis;
    impl_->oper = oper;
    impl_->braket = eff_braket;
    impl_->deriv_order = deriv_order;
    impl_->shg_ordering = ::libaoint::solid_harmonics_ordering();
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

bool basis_context_matches(const BasisContext& a, const BasisContext& b) noexcept
{
    if (&a.impl() == &b.impl()) return true;
    return a.impl().shells == b.impl().shells;
}

bool schwarz_kernel_matches_evaluator(
    const SchwarzBounds::Impl& sb,
    const Evaluator::Impl& ev) noexcept
{
    if (sb.cartesian_norm != ev.cartesian_norm || sb.shg_ordering != ev.shg_ordering) {
        return false;
    }
    if (sb.zero_op != ev.zero_two_body) return false;
    if (sb.zero_op) return true;
    if (!ev.use_general_two_body_kernel) {
        return sb.kernel_terms.empty() &&
               sb.full_scale == ev.base_qconfig.full_scale &&
               sb.erf_scale == ev.base_qconfig.erf_scale &&
               sb.omega == ev.base_qconfig.omega;
    }
    const auto& ev_terms = ev.two_body_kernel.terms;
    if (sb.kernel_terms.size() != ev_terms.size()) return false;
    for (std::size_t idx = 0; idx < ev_terms.size(); ++idx) {
        if (sb.kernel_terms[idx].kind != ev_terms[idx].kind ||
            sb.kernel_terms[idx].coef != ev_terms[idx].coef ||
            sb.kernel_terms[idx].param != ev_terms[idx].param) {
            return false;
        }
    }
    return true;
}

}  // namespace

void Evaluator::set_param_slot(detail::OperatorParamSlot slot)
{
    auto& ev = require_evaluator_impl(impl_);
    if (!detail::is_1body_operator(ev.oper)) {
        const auto status = detail::validate_operator_params(
            ev.oper, slot, ev.prescale, /*check_values=*/true, "libaoint::Evaluator");
        if (!status) status.rethrow();
    } else {
        const auto status = detail::validate_operator_params(
            ev.oper, slot, ev.prescale, /*check_values=*/true, "libaoint::Evaluator");
        if (!status && status.kind != detail::ParamErrorKind::missing_charges) {
            status.rethrow();
        }
        (void)detail::checked_nshellsets(
            ev.oper, ev.braket, ev.deriv_order, slot.point_charges().size());
    }
    ev.params = std::move(slot);
    ev.validate_params_and_bake(/*from_ctor=*/true);
    if (ev.held_schwarz_bounds &&
        !schwarz_kernel_matches_evaluator(ev.held_schwarz_bounds->impl(), ev)) {
        ev.held_schwarz_bounds.reset();
    }
}

Evaluator& Evaluator::set_precision(double prec)
{
    auto& ev = require_evaluator_impl(impl_);
    ev.precision = (prec > 0.0 && std::isfinite(prec)) ? prec : 0.0;
    ev.ln_precision = ev.precision > 0.0
                          ? std::log(ev.precision)
                          : std::numeric_limits<double>::lowest();
    ev.base_qconfig.precision = ev.precision;
    return *this;
}

double Evaluator::precision() const noexcept { return impl_ ? impl_->precision : 0.0; }

Evaluator& Evaluator::set(ScreeningMethod method)
{
    auto& ev = require_evaluator_impl(impl_);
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
        if (detail::is_1body_operator(ev.oper)) {
            throw std::logic_error(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds applies only to two-body operators");
        }
        if (bounds->oper() != ev.oper) {
            throw std::invalid_argument(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds operator does not match Evaluator");
        }
        bool match = false;
        switch (ev.braket) {
        case BraKet::xx_xx:
            match = basis_context_matches(bounds->basis(), ev.bra_basis) &&
                    basis_context_matches(bounds->basis(), ev.ket_basis);
            break;
        case BraKet::xs_xx:
            match = bounds->has_aux() &&
                    basis_context_matches(bounds->aux_basis(), ev.bra_basis) &&
                    basis_context_matches(bounds->basis(), ev.ket_basis);
            break;
        case BraKet::xx_xs:
            match = bounds->has_aux() &&
                    basis_context_matches(bounds->basis(), ev.bra_basis) &&
                    basis_context_matches(bounds->aux_basis(), ev.ket_basis);
            break;
        case BraKet::xs_xs:
            match = bounds->has_aux() &&
                    basis_context_matches(bounds->aux_basis(), ev.bra_basis) &&
                    basis_context_matches(bounds->aux_basis(), ev.ket_basis);
            break;
        default:
            break;
        }
        if (!match) {
            throw std::invalid_argument(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds basis does not match Evaluator");
        }
        if (!schwarz_kernel_matches_evaluator(bounds->impl(), ev)) {
            throw std::invalid_argument(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds operator parameters or basis convention do not match Evaluator");
        }
        ev.held_schwarz_bounds = *bounds;
    } else {
        ev.held_schwarz_bounds.reset();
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
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("libaoint::Evaluator::prescale_by: prescale must be finite");
    }
    ev.prescale = scale;
    ev.validate_params_and_bake(/*from_ctor=*/false);
    return *this;
}

double Evaluator::prescaled_by() const noexcept { return impl_ ? impl_->prescale : 1.0; }

Evaluator& Evaluator::set(CartesianShellNormalization norm)
{
    auto& ev = require_evaluator_impl(impl_);
    if (norm != CartesianShellNormalization::standard &&
        norm != CartesianShellNormalization::uniform) {
        throw std::invalid_argument(
            "libaoint::Evaluator::set: invalid Cartesian shell normalization");
    }
    ev.cartesian_norm = norm;
    ev.rebuild_axis_modes();
    if (ev.held_schwarz_bounds &&
        ev.held_schwarz_bounds->impl().cartesian_norm != norm) {
        ev.held_schwarz_bounds.reset();
    }
    return *this;
}

CartesianShellNormalization Evaluator::cartesian_shell_normalization() const noexcept
{
    return impl_ ? impl_->cartesian_norm : CartesianShellNormalization::standard;
}

SHGShellOrdering Evaluator::solid_harmonics_ordering() const noexcept
{
    return impl_ ? impl_->shg_ordering : SHGShellOrdering_Standard;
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
        ev.oper, ev.braket, ev.deriv_order,
        ev.params.point_charges().size());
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
            21 + detail::checked_mul(24, ev.params.point_charges().size(),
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
    if (ev.braket == BraKet::xs_xx) {
        return ev.bra_basis.shell_size(s1) *
               ev.ket_basis.shell_size(s2) *
               ev.ket_basis.shell_size(s3);
    }
    if (ev.braket == BraKet::xx_xs) {
        return ev.bra_basis.shell_size(s1) *
               ev.bra_basis.shell_size(s2) *
               ev.ket_basis.shell_size(s3);
    }
    throw std::invalid_argument(
        "libaoint::Evaluator::shellset_size(s1, s2, s3): requires BraKet::xs_xx or xx_xs");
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
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (!detail::is_1body_operator(impl_->oper)) {
        throw std::logic_error(
            "libaoint::Evaluator::compute1_compact: evaluator holds a two-body operator");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute1_compact: null output buffer");
    }
    impl_->ensure_ready_for_compute();
    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    if (i < 0 || static_cast<std::size_t>(i) >= b_impl.engine_shells.size() ||
        j < 0 || static_cast<std::size_t>(j) >= k_impl.engine_shells.size()) {
        throw std::out_of_range("libaoint::Evaluator::compute1_compact: shell index out of range");
    }
    const engine::OneBodyParams params = impl_->make_one_body_params({
        impl_->bra_modes[static_cast<std::size_t>(i)],
        impl_->ket_modes[static_cast<std::size_t>(j)],
    });
    engine::compute_one_body_pair(
        impl_->one_body_oper,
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

    auto& buf = ws.impl().scratch;
    if (buf.size() < compact_elems) buf.resize(compact_elems);
    compute1_compact(i, j, buf.data(), ws);

    const std::size_t ncomp = static_cast<std::size_t>(detail::operator_components(impl_->oper));
    detail::for_each_nuclear_deriv2_slot(
        impl_->params.point_charges().size(), ncomp,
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
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx) {
        throw std::logic_error("libaoint::Evaluator::compute2: requires BraKet::xx_xx");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute2: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range("libaoint::Evaluator::compute2: shell index out of range");
    }
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff)) return false;

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);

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
    const std::size_t out_size =
        b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
        k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];
    detail::evaluate_two_body_full(
        cfg, impl_->deriv_order, impl_->zero_two_body, kshells,
        {0, 1, 2, 3}, 0xFu, 4, nshellsets(), out_size, out);
    return true;
}

bool Evaluator::compute3c(
    int s1, int s2, int s3,
    double* out, Workspace& ws, double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();

    std::array<engine::ShellAxisMode, 4> axis_modes{};
    std::array<const engine::md_eri::Shell*, 4> kshells{};
    std::array<int, 4> center_of_pos{-1, -1, -1, -1};
    unsigned center_mask = 0;
    std::size_t out_size = 1;

    if (impl_->braket == BraKet::xs_xx) {
        if (s1 < 0 || static_cast<std::size_t>(s1) >= nb ||
            s2 < 0 || static_cast<std::size_t>(s2) >= nk ||
            s3 < 0 || static_cast<std::size_t>(s3) >= nk) {
            throw std::out_of_range("libaoint::Evaluator::compute3c: shell index out of range");
        }
        if (!impl_->pass_2body_screening(s1, -1, s2, s3, cutoff)) return false;

        const auto i0 = static_cast<std::size_t>(s1);
        const auto i2 = static_cast<std::size_t>(s2);
        const auto i3 = static_cast<std::size_t>(s3);
        auto& u = ws.impl().unit_shells[0];
        u.center = b_impl.engine_shells[i0].center;
        kshells = {&b_impl.engine_shells[i0], &u, &k_impl.engine_shells[i2],
                   &k_impl.engine_shells[i3]};
        axis_modes = {
            impl_->bra_modes[i0],
            engine::ShellAxisMode::uniform_cartesian,
            impl_->ket_modes[i2],
            impl_->ket_modes[i3],
        };
        center_of_pos = {0, -1, 1, 2};
        center_mask = 0b1101u;
        out_size = b_impl.shell_sizes[i0] * k_impl.shell_sizes[i2] * k_impl.shell_sizes[i3];
    } else {
        if (s1 < 0 || static_cast<std::size_t>(s1) >= nb ||
            s2 < 0 || static_cast<std::size_t>(s2) >= nb ||
            s3 < 0 || static_cast<std::size_t>(s3) >= nk) {
            throw std::out_of_range("libaoint::Evaluator::compute3c: shell index out of range");
        }
        if (!impl_->pass_2body_screening(s1, s2, s3, -1, cutoff)) return false;

        const auto i0 = static_cast<std::size_t>(s1);
        const auto i1 = static_cast<std::size_t>(s2);
        const auto i2 = static_cast<std::size_t>(s3);
        auto& u = ws.impl().unit_shells[1];
        u.center = k_impl.engine_shells[i2].center;
        kshells = {&b_impl.engine_shells[i0], &b_impl.engine_shells[i1],
                   &k_impl.engine_shells[i2], &u};
        axis_modes = {
            impl_->bra_modes[i0],
            impl_->bra_modes[i1],
            impl_->ket_modes[i2],
            engine::ShellAxisMode::uniform_cartesian,
        };
        center_of_pos = {0, 1, 2, -1};
        center_mask = 0b0111u;
        out_size = b_impl.shell_sizes[i0] * b_impl.shell_sizes[i1] * k_impl.shell_sizes[i2];
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config(axis_modes);
    detail::evaluate_two_body_full(
        cfg, impl_->deriv_order, impl_->zero_two_body, kshells,
        center_of_pos, center_mask, 3, nshellsets(), out_size, out);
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
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c_batch: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    impl_->ensure_ready_for_compute();

    const bool p_on_bra = (impl_->braket == BraKet::xs_xx);
    const auto& aux_impl = p_on_bra ? impl_->bra_basis.impl() : impl_->ket_basis.impl();
    const auto& obs_impl = p_on_bra ? impl_->ket_basis.impl() : impl_->bra_basis.impl();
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
        const double abs_ps = std::abs(impl_->prescale);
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
        detail::EngineThreadCache& cache = detail::engine_thread_cache();
        const double obs_est = cache.estimate_pair_screening(
            obs_impl.shells[i_obs1],
            obs_impl.shells[i_obs2],
            false, false,
            impl_->screening_method,
            obs_impl.engine_shells[i_obs1].uid,
            obs_impl.engine_shells[i_obs2].uid);
        if (obs_est < ln_cut) {
            std::fill_n(out, total_elems, 0.0);
            if (nonzero_flags != nullptr) {
                std::fill_n(nonzero_flags, count, static_cast<std::uint8_t>(0u));
            }
            return 0u;
        }
        for (int p = 0; p < count; ++p) {
            const auto iP = static_cast<std::size_t>(aux_begin + p);
            const double aux_est = cache.estimate_pair_screening(
                aux_impl.shells[iP],
                Shell::unit(),
                false, true,
                impl_->screening_method,
                aux_impl.engine_shells[iP].uid,
                0ULL);
            pass_flags[p] =
                detail::pass_pair_ln_screening(aux_est, obs_est, ln_cut) ? 1u : 0u;
        }
    }

    const bool can_simd_batch =
        (impl_->deriv_order == 0 &&
         !impl_->zero_two_body &&
         !impl_->use_general_two_body_kernel &&
         nsets == 1u);

    std::size_t n_evaluated = 0u;
    for (int p = 0; p < count; ) {
        const auto iP = static_cast<std::size_t>(aux_begin + p);
        double* cur_out = out + out_offs[p];
        const std::size_t cur_elems = out_offs[p + 1] - out_offs[p];

        if (!pass_flags[p]) {
            std::fill_n(cur_out, cur_elems, 0.0);
            if (nonzero_flags != nullptr) nonzero_flags[p] = 0u;
            ++p;
            continue;
        }

        const auto& sh0 = aux_impl.engine_shells[iP];
        const engine::ShellAxisMode mode0 = aux_modes[iP];

        if (can_simd_batch && sh0.primitives.size() == 1u) {
            std::array<const engine::md_eri::Shell*, 4> batch_shells{
                &sh0, nullptr, nullptr, nullptr};
            std::array<double*, 4> batch_outs{cur_out, nullptr, nullptr, nullptr};
            int n_batch = 1;
            int scan = p + 1;
            while (scan < count && n_batch < 4) {
                const auto i_scan = static_cast<std::size_t>(aux_begin + scan);
                const auto& sh_s = aux_impl.engine_shells[i_scan];
                if (sh_s.l != sh0.l ||
                    aux_modes[i_scan] != mode0 ||
                    sh_s.primitives.size() != 1u ||
                    sh_s.center != sh0.center) {
                    break;
                }
                if (!pass_flags[scan]) {
                    std::fill_n(out + out_offs[scan], out_offs[scan + 1] - out_offs[scan], 0.0);
                    if (nonzero_flags != nullptr) nonzero_flags[scan] = 0u;
                    ++scan;
                    continue;
                }
                batch_shells[static_cast<std::size_t>(n_batch)] = &sh_s;
                batch_outs[static_cast<std::size_t>(n_batch)] = out + out_offs[scan];
                ++n_batch;
                ++scan;
            }
            if (n_batch >= 2) {
                const engine::QuartetConfig cfg = impl_->make_quartet_config({
                    engine::ShellAxisMode::uniform_cartesian,
                    mode0,
                    obs_modes[i_obs1],
                    obs_modes[i_obs2],
                });
                if (engine::compute_df_3center_aux_batch_d0(
                        cfg, batch_shells.data(), n_batch, mode0,
                        obs_impl.engine_shells[i_obs1], obs_modes[i_obs1],
                        obs_impl.engine_shells[i_obs2], obs_modes[i_obs2],
                        p_on_bra, batch_outs.data())) {
                    if (nonzero_flags != nullptr) {
                        nonzero_flags[p] = 1u;
                        for (int r = p + 1; r < scan; ++r) {
                            if (pass_flags[r]) nonzero_flags[r] = 1u;
                        }
                    }
                    n_evaluated += static_cast<std::size_t>(n_batch);
                    p = scan;
                    continue;
                }
            }
        }

        if (nonzero_flags != nullptr) nonzero_flags[p] = 1u;
        ++n_evaluated;

        std::array<engine::ShellAxisMode, 4> axis_modes{};
        std::array<const engine::md_eri::Shell*, 4> kshells{};
        std::array<int, 4> center_of_pos{-1, -1, -1, -1};
        unsigned center_mask = 0u;
        const std::size_t out_size = aux_impl.shell_sizes[iP] * obs_pair_sz;

        if (p_on_bra) {
            auto& u = ws.impl().unit_shells[0];
            u.center = sh0.center;
            kshells = {&sh0, &u, &obs_impl.engine_shells[i_obs1], &obs_impl.engine_shells[i_obs2]};
            axis_modes = {
                mode0,
                engine::ShellAxisMode::uniform_cartesian,
                obs_modes[i_obs1],
                obs_modes[i_obs2],
            };
            center_of_pos = {0, -1, 1, 2};
            center_mask = 0b1101u;
        } else {
            auto& u = ws.impl().unit_shells[1];
            u.center = sh0.center;
            kshells = {&obs_impl.engine_shells[i_obs1], &obs_impl.engine_shells[i_obs2], &sh0, &u};
            axis_modes = {
                obs_modes[i_obs1],
                obs_modes[i_obs2],
                mode0,
                engine::ShellAxisMode::uniform_cartesian,
            };
            center_of_pos = {0, 1, 2, -1};
            center_mask = 0b0111u;
        }

        const engine::QuartetConfig cfg = impl_->make_quartet_config(axis_modes);
        detail::evaluate_two_body_full(
            cfg, impl_->deriv_order, impl_->zero_two_body, kshells,
            center_of_pos, center_mask, 3, nsets, out_size, cur_out);
        ++p;
    }
    return n_evaluated;
}

bool Evaluator::compute2c(
    int p, int q,
    double* out, Workspace& ws, double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xs_xs) {
        throw std::logic_error("libaoint::Evaluator::compute2c: requires BraKet::xs_xs");
    }
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute2c: null output buffer");
    }
    impl_->ensure_ready_for_compute();

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    if (p < 0 || static_cast<std::size_t>(p) >= b_impl.engine_shells.size() ||
        q < 0 || static_cast<std::size_t>(q) >= k_impl.engine_shells.size()) {
        throw std::out_of_range("libaoint::Evaluator::compute2c: shell index out of range");
    }
    if (!impl_->pass_2body_screening(p, -1, q, -1, cutoff)) return false;

    const auto ip = static_cast<std::size_t>(p);
    const auto iq = static_cast<std::size_t>(q);
    const std::size_t out_size = b_impl.shell_sizes[ip] * k_impl.shell_sizes[iq];

    const engine::QuartetConfig cfg = impl_->make_quartet_config({
        impl_->bra_modes[ip],
        engine::ShellAxisMode::uniform_cartesian,
        impl_->ket_modes[iq],
        engine::ShellAxisMode::uniform_cartesian,
    });
    detail::evaluate_df_2center_full(
        cfg, impl_->deriv_order, impl_->zero_two_body,
        b_impl.engine_shells[ip], k_impl.engine_shells[iq],
        nshellsets(), out_size, out);
    return true;
}

}  // namespace libaoint
