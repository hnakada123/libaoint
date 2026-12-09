// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Workspace` and `libaoint::Evaluator` lifecycle, configuration,
// and single-shellset 1-body / 2-body / 3c / 2c evaluation methods.

#include "evaluator_internal.hpp"

#include "schwarz_internal.hpp"
#include "shell_screening_cache.hpp"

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
    : impl_(std::make_unique<Impl>(*other.impl_))
{
}

Workspace::Workspace(Workspace&&) noexcept = default;

Workspace& Workspace::operator=(const Workspace& other)
{
    if (this != &other) {
        *impl_ = *other.impl_;
    }
    return *this;
}

Workspace& Workspace::operator=(Workspace&&) noexcept = default;
Workspace::~Workspace() = default;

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
        base_qconfig.basis_lmax = std::min(basis_lmax, engine::kEngineMaxL);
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

    if (schwarz_bounds != nullptr) {
        return detail::check_schwarz_cutoff_2body(
            schwarz_bounds, braket, deriv_order, s0, s1, s2, s3, eff_cutoff);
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
    impl_->basis_lmax = std::max(bra_l, ket_l);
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
    : impl_(std::make_unique<Impl>(*other.impl_))
{
}

Evaluator::Evaluator(Evaluator&&) noexcept = default;

Evaluator& Evaluator::operator=(const Evaluator& other)
{
    if (this != &other) {
        *impl_ = *other.impl_;
    }
    return *this;
}

Evaluator& Evaluator::operator=(Evaluator&&) noexcept = default;
Evaluator::~Evaluator() = default;

void Evaluator::set_param_slot(detail::OperatorParamSlot slot)
{
    impl_->params = std::move(slot);
    impl_->validate_params_and_bake(/*from_ctor=*/false);
}

Evaluator& Evaluator::set_precision(double prec)
{
    impl_->precision = (prec > 0.0 && std::isfinite(prec)) ? prec : 0.0;
    impl_->ln_precision = impl_->precision > 0.0
                              ? std::log(impl_->precision)
                              : std::numeric_limits<double>::lowest();
    impl_->base_qconfig.precision = impl_->precision;
    return *this;
}

double Evaluator::precision() const noexcept { return impl_->precision; }

Evaluator& Evaluator::set(ScreeningMethod method)
{
    impl_->screening_method = method;
    return *this;
}

ScreeningMethod Evaluator::screening_method() const noexcept { return impl_->screening_method; }

Evaluator& Evaluator::set_schwarz_bounds(const SchwarzBounds* bounds)
{
    if (bounds != nullptr) {
        if (detail::is_1body_operator(impl_->oper)) {
            throw std::logic_error(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds applies only to two-body operators");
        }
        if (bounds->oper() != impl_->oper) {
            throw std::invalid_argument(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds operator does not match Evaluator");
        }
        const int nbra = impl_->bra_basis.nshells();
        const int nket = impl_->ket_basis.nshells();
        bool match = false;
        switch (impl_->braket) {
        case BraKet::xx_xx:
            match = (bounds->nshells() == nbra && bounds->nshells() == nket);
            break;
        case BraKet::xs_xx:
            match = (bounds->has_aux() && bounds->aux_nshells() == nbra &&
                     bounds->nshells() == nket);
            break;
        case BraKet::xx_xs:
            match = (bounds->has_aux() && bounds->nshells() == nbra &&
                     bounds->aux_nshells() == nket);
            break;
        case BraKet::xs_xs:
            match = (bounds->has_aux() && bounds->aux_nshells() == nbra &&
                     bounds->aux_nshells() == nket);
            break;
        default:
            break;
        }
        if (!match) {
            throw std::invalid_argument(
                "libaoint::Evaluator::set_schwarz_bounds: SchwarzBounds basis dimensions do not match Evaluator");
        }
    }
    impl_->schwarz_bounds = bounds;
    return *this;
}

const SchwarzBounds* Evaluator::schwarz_bounds() const noexcept { return impl_->schwarz_bounds; }

Evaluator& Evaluator::prescale_by(double scale)
{
    impl_->prescale = scale;
    impl_->validate_params_and_bake(/*from_ctor=*/false);
    return *this;
}

double Evaluator::prescaled_by() const noexcept { return impl_->prescale; }

Evaluator& Evaluator::set(CartesianShellNormalization norm)
{
    impl_->cartesian_norm = norm;
    impl_->rebuild_axis_modes();
    return *this;
}

CartesianShellNormalization Evaluator::cartesian_shell_normalization() const noexcept
{
    return impl_->cartesian_norm;
}

SHGShellOrdering Evaluator::solid_harmonics_ordering() const noexcept
{
    return impl_->shg_ordering;
}

Operator Evaluator::oper() const noexcept { return impl_->oper; }
BraKet Evaluator::braket() const noexcept { return impl_->braket; }
int Evaluator::deriv_order() const noexcept { return impl_->deriv_order; }
const BasisContext& Evaluator::bra_basis() const noexcept { return impl_->bra_basis; }
const BasisContext& Evaluator::ket_basis() const noexcept { return impl_->ket_basis; }

std::size_t Evaluator::nshellsets() const
{
    return detail::checked_nshellsets(
        impl_->oper, impl_->braket, impl_->deriv_order,
        impl_->params.point_charges().size());
}

std::size_t Evaluator::ncompact_shellsets() const
{
    const bool has_charge_derivs =
        detail::is_nuclear_family(impl_->oper) || impl_->oper == Operator::opVop;
    if (has_charge_derivs && impl_->deriv_order == 2) {
        const std::size_t ncomp =
            static_cast<std::size_t>(detail::operator_components(impl_->oper));
        const std::size_t per_comp =
            21 + detail::checked_mul(24, impl_->params.point_charges().size(),
                                     "libaoint::Evaluator::ncompact_shellsets");
        return detail::checked_mul(ncomp, per_comp, "libaoint::Evaluator::ncompact_shellsets");
    }
    return nshellsets();
}

std::size_t Evaluator::shellset_size(int s1, int s2) const
{
    if (impl_->braket != BraKet::x_x && impl_->braket != BraKet::xs_xs) {
        throw std::invalid_argument(
            "libaoint::Evaluator::shellset_size(s1, s2): requires BraKet::x_x or xs_xs");
    }
    return impl_->bra_basis.shell_size(s1) * impl_->ket_basis.shell_size(s2);
}

std::size_t Evaluator::shellset_size(int s1, int s2, int s3) const
{
    if (impl_->braket == BraKet::xs_xx) {
        return impl_->bra_basis.shell_size(s1) *
               impl_->ket_basis.shell_size(s2) *
               impl_->ket_basis.shell_size(s3);
    }
    if (impl_->braket == BraKet::xx_xs) {
        return impl_->bra_basis.shell_size(s1) *
               impl_->bra_basis.shell_size(s2) *
               impl_->ket_basis.shell_size(s3);
    }
    throw std::invalid_argument(
        "libaoint::Evaluator::shellset_size(s1, s2, s3): requires BraKet::xs_xx or xx_xs");
}

std::size_t Evaluator::shellset_size(int s1, int s2, int s3, int s4) const
{
    if (impl_->braket != BraKet::xx_xx) {
        throw std::invalid_argument(
            "libaoint::Evaluator::shellset_size(s1, s2, s3, s4): requires BraKet::xx_xx");
    }
    return impl_->bra_basis.shell_size(s1) * impl_->bra_basis.shell_size(s2) *
           impl_->ket_basis.shell_size(s3) * impl_->ket_basis.shell_size(s4);
}

std::size_t Evaluator::max_shellset_size() const noexcept
{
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

bool Evaluator::compute2c(
    int p, int q,
    double* out, Workspace& ws, double cutoff) const
{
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
