// SPDX-License-Identifier: Apache-2.0

#include "libaoint/evaluator.h"

#include "context_internal.hpp"
#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include "engine/df_2center.hpp"
#include "engine/engine_scratch.hpp"
#include "engine/eri_dispatch.hpp"
#include "engine/eri_quartet.hpp"
#include "engine/math_tables.hpp"
#include "engine/one_electron.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

namespace libaoint {

struct Workspace::Impl {
    std::vector<double> scratch;
    std::array<engine::md_eri::Shell, 2> unit_shells;
    engine::EngineScratch engine_scratch;

    Impl() { init_unit_shells(); }

    Impl(const Impl& other)
    {
        scratch.reserve(other.scratch.capacity());
        init_unit_shells();
    }

    Impl& operator=(const Impl& other)
    {
        if (this != &other) {
            scratch.clear();
            scratch.reserve(other.scratch.capacity());
            engine_scratch.release();
            init_unit_shells();
        }
        return *this;
    }

    Impl(Impl&&) noexcept = default;
    Impl& operator=(Impl&&) noexcept = default;

    void init_unit_shells()
    {
        for (auto& u : unit_shells) {
            u.l = 0;
            u.center = {0.0, 0.0, 0.0};
            u.uid = 0;
            u.uid_shift_depth = 0;
            u.single_prim_inv_exp = 0.0;
            u.shifted_up = nullptr;
            u.shifted_dn = nullptr;
            u.primitives.resize(1);
            u.primitives[0].exponent = 0.0;
            u.primitives[0].coefficient = 1.0;
        }
    }
};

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

struct Evaluator::Impl {
    BasisContext bra_basis;
    BasisContext ket_basis;
    Operator oper = Operator::invalid;
    BraKet braket = BraKet::invalid;
    int deriv_order = 0;
    int basis_lmax = 0;

    double precision = 0.0;
    double ln_precision = std::numeric_limits<double>::lowest();
    double prescale = 1.0;
    ScreeningMethod screening_method = ScreeningMethod::Invalid;
    const SchwarzBounds* schwarz_bounds = nullptr;

    CartesianShellNormalization cartesian_norm = CartesianShellNormalization::standard;
    SHGShellOrdering shg_ordering = SHGShellOrdering_Standard;

    detail::OperatorParamSlot params;
    detail::ParamValidationStatus validation_status;

    std::vector<engine::ShellAxisMode> bra_modes;
    std::vector<engine::ShellAxisMode> ket_modes;

    // Pre-baked value-type internal descriptors (zero self-referential raw pointers)
    engine::TwoBodyKernel two_body_kernel;
    engine::QuartetConfig base_qconfig;
    bool use_general_two_body_kernel = false;
    bool zero_two_body = false;

    engine::OneBodyOperator one_body_oper = engine::OneBodyOperator::overlap;
    std::vector<engine::PointCharge> engine_charges;
    engine::OneBodyParams base_one_body_params;

    engine::QuartetConfig make_quartet_config(
        const std::array<engine::ShellAxisMode, 4>& modes) const noexcept
    {
        engine::QuartetConfig cfg = base_qconfig;
        cfg.axis_modes = modes;
        cfg.kernel = use_general_two_body_kernel ? &two_body_kernel : nullptr;
        return cfg;
    }

    engine::OneBodyParams make_one_body_params(
        const std::array<engine::ShellAxisMode, 2>& modes) const noexcept
    {
        engine::OneBodyParams p = base_one_body_params;
        p.axis_modes = modes;
        p.charges = engine_charges.empty() ? nullptr : engine_charges.data();
        return p;
    }

    void rebuild_axis_modes()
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

    void validate_params_and_bake(bool from_ctor)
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

    void ensure_ready_for_compute() const
    {
        if (validation_status) [[likely]] return;
        validation_status.rethrow();
    }

    bool pass_2body_screening(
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
        return ket_est >= ln_cut && (bra_est + ket_est > ln_cut);
    }
};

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
    const std::size_t ncoord = 6 + 3 * impl_->params.point_charges().size();
    std::size_t t = 0;
    for (std::size_t P = 0; P < ncoord; ++P) {
        for (std::size_t Q = P; Q < ncoord; ++Q, ++t) {
            const std::size_t d_eng = detail::nuclear_deriv2_compact_index(P, Q);
            for (std::size_t m = 0; m < ncomp; ++m) {
                double* dst = out + (t * ncomp + m) * out_size;
                if (d_eng == std::numeric_limits<std::size_t>::max()) {
                    std::fill_n(dst, out_size, 0.0);
                } else {
                    const double* src = buf.data() + (d_eng * ncomp + m) * out_size;
                    std::copy_n(src, out_size, dst);
                }
            }
        }
    }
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

    if (impl_->zero_two_body) {
        std::fill_n(out, nshellsets() * out_size, 0.0);
        return true;
    }

    const engine::QuartetConfig cfg = impl_->make_quartet_config({
        impl_->bra_modes[ip],
        engine::ShellAxisMode::uniform_cartesian,
        impl_->ket_modes[iq],
        engine::ShellAxisMode::uniform_cartesian,
    });
    const auto& shP = b_impl.engine_shells[ip];
    const auto& shQ = k_impl.engine_shells[iq];

    if (impl_->deriv_order == 0) {
        const engine::Df2cShiftBlock blk{0, 0, 0, cfg.prescale, out};
        engine::compute_df_2center_blocks(cfg, shP, shQ, 0, &blk, 1);
    } else if (impl_->deriv_order == 1) {
        const engine::Df2cShiftBlock blks[3] = {
            {1, 0, 0, cfg.prescale, out},
            {0, 1, 0, cfg.prescale, out + out_size},
            {0, 0, 1, cfg.prescale, out + 2 * out_size},
        };
        engine::compute_df_2center_blocks(cfg, shP, shQ, 1, blks, 3);
        const double* __restrict__ src_p = out;
        double* __restrict__ dst_q = out + 3 * out_size;
        const std::size_t n3 = 3 * out_size;
        for (std::size_t k = 0; k < n3; ++k) dst_q[k] = -src_p[k];
    } else {
        // Upper triangle over (P_x, P_y, P_z, Q_x, Q_y, Q_z) (21 shell sets):
        //   PP upper triangle sits at set indices {0, 1, 2, 6, 7, 11}.
        //   PQ 3x3 block sits at {3, 4, 5}, {8, 9, 10}, {12, 13, 14} (= -H_PP).
        //   QQ upper triangle sits at {15, 16, 17, 18, 19, 20} (= +H_PP).
        const engine::Df2cShiftBlock blks[6] = {
            {2, 0, 0, cfg.prescale, out + 0 * out_size},
            {1, 1, 0, cfg.prescale, out + 1 * out_size},
            {1, 0, 1, cfg.prescale, out + 2 * out_size},
            {0, 2, 0, cfg.prescale, out + 6 * out_size},
            {0, 1, 1, cfg.prescale, out + 7 * out_size},
            {0, 0, 2, cfg.prescale, out + 11 * out_size},
        };
        engine::compute_df_2center_blocks(cfg, shP, shQ, 2, blks, 6);

        auto copy_neg = [out_size](double* __restrict__ dst, const double* __restrict__ src) {
            for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
        };
        auto copy_pos = [out_size](double* __restrict__ dst, const double* __restrict__ src) {
            std::memcpy(dst, src, out_size * sizeof(double));
        };

        const double* const h_xx = out + 0 * out_size;
        const double* const h_xy = out + 1 * out_size;
        const double* const h_xz = out + 2 * out_size;
        const double* const h_yy = out + 6 * out_size;
        const double* const h_yz = out + 7 * out_size;
        const double* const h_zz = out + 11 * out_size;

        copy_neg(out + 3 * out_size, h_xx);
        copy_neg(out + 4 * out_size, h_xy);
        copy_neg(out + 5 * out_size, h_xz);

        copy_neg(out + 8 * out_size, h_xy);
        copy_neg(out + 9 * out_size, h_yy);
        copy_neg(out + 10 * out_size, h_yz);

        copy_neg(out + 12 * out_size, h_xz);
        copy_neg(out + 13 * out_size, h_yz);
        copy_neg(out + 14 * out_size, h_zz);

        copy_pos(out + 15 * out_size, h_xx);
        copy_pos(out + 16 * out_size, h_xy);
        copy_pos(out + 17 * out_size, h_xz);
        copy_pos(out + 18 * out_size, h_yy);
        copy_pos(out + 19 * out_size, h_yz);
        copy_pos(out + 20 * out_size, h_zz);
    }
    return true;
}

QuartetAtomPlan Evaluator::plan_deriv1_atoms(
    int i, int j, int k, int l,
    std::uint8_t initial_axis_mask,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    if (impl_->braket != BraKet::xx_xx) {
        throw std::logic_error(
            "libaoint::Evaluator::plan_deriv1_atoms: requires BraKet::xx_xx");
    }
    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range(
            "libaoint::Evaluator::plan_deriv1_atoms: shell index out of range");
    }

    const auto groups = detail::group_quartet_atoms({
        b_impl.shell2atom[static_cast<std::size_t>(i)],
        b_impl.shell2atom[static_cast<std::size_t>(j)],
        k_impl.shell2atom[static_cast<std::size_t>(k)],
        k_impl.shell2atom[static_cast<std::size_t>(l)],
    });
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
    plan.skipped_group = engine::choose_derivative_dropped_atom_group(
        cfg, kshells, 1, plan.group_count, plan.center_mask_of_group);

    for (int g = 0; g < plan.group_count; ++g) {
        plan.axis_mask_of_group[static_cast<std::size_t>(g)] =
            (g == plan.skipped_group) ? 0u : ax_init;
    }
    plan.active_axes = ax_init;

    const SchwarzBounds* eff_bounds = (bounds != nullptr) ? bounds : impl_->schwarz_bounds;
    if (eff_bounds != nullptr && threshold > 0.0) {
        detail::apply_deriv1_bound_screening(
            *eff_bounds, i, j, k, l, threshold, density_factor, plan);
    }
    return plan;
}

bool Evaluator::compute_deriv1_masked(
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    const std::array<double*, 12>& slot_out,
    Workspace& ws,
    double cutoff) const
{
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 1) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv1_masked: requires BraKet::xx_xx and deriv_order == 1");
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
        throw std::out_of_range(
            "libaoint::Evaluator::compute_deriv1_masked: shell index out of range");
    }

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
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff)) return false;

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

    if (impl_->zero_two_body) {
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

    // If all 4 centres are requested on a subset of axes (uniform across centres),
    // omit one centre via the engine cost model and recover active axes by
    // translational invariance.
    if (eff_mask == 0xFu) {
        bool uniform_axes = true;
        std::uint8_t ax_mask = 0;
        for (int ax = 0; ax < 3; ++ax) {
            int non_null = 0;
            for (int c = 0; c < 4; ++c) {
                if (active_out[static_cast<std::size_t>(3 * c + ax)] != nullptr) ++non_null;
            }
            if (non_null == 4) {
                ax_mask |= static_cast<std::uint8_t>(1u << ax);
            } else if (non_null != 0) {
                uniform_axes = false;
            }
        }
        if (uniform_axes && ax_mask != 0 && ax_mask != 0x07u) {
            const int dropped =
                engine::choose_derivative_dropped_center(cfg, kshells, 1, 0xFu);
            if (dropped >= 0) {
                engine::compute_quartet_deriv1(
                    cfg, kshells, 0xFu & ~(1u << dropped), active_out);
                int act_c[3]{};
                int nact_c = 0;
                for (int c = 0; c < 4; ++c) {
                    if (c != dropped) act_c[nact_c++] = c;
                }
                for (int ax = 0; ax < 3; ++ax) {
                    if ((ax_mask & (1u << ax)) == 0) continue;
                    double* __restrict__ dst = active_out[static_cast<std::size_t>(3 * dropped + ax)];
                    const double* __restrict__ s0 =
                        active_out[static_cast<std::size_t>(3 * act_c[0] + ax)];
                    const double* __restrict__ s1 =
                        active_out[static_cast<std::size_t>(3 * act_c[1] + ax)];
                    const double* __restrict__ s2 =
                        active_out[static_cast<std::size_t>(3 * act_c[2] + ax)];
                    for (std::size_t m = 0; m < out_size; ++m) {
                        dst[m] = -(s0[m] + s1[m] + s2[m]);
                    }
                }
                return true;
            }
        }
    }

    engine::compute_quartet_deriv1(cfg, kshells, eff_mask, active_out);
    return true;
}

bool Evaluator::compute_deriv1_atoms(
    int i, int j, int k, int l,
    const QuartetAtomPlan& plan,
    double* const* group_out,
    Workspace& ws,
    double cutoff) const
{
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 1) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv1_atoms: requires BraKet::xx_xx and deriv_order == 1");
    }
    if (plan.group_count <= 1 || plan.active_axes == 0) return false;
    if (group_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::Evaluator::compute_deriv1_atoms: null group_out pointer array");
    }

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range(
            "libaoint::Evaluator::compute_deriv1_atoms: shell index out of range");
    }

    const std::size_t out_size =
        b_impl.shell_sizes[static_cast<std::size_t>(i)] *
        b_impl.shell_sizes[static_cast<std::size_t>(j)] *
        k_impl.shell_sizes[static_cast<std::size_t>(k)] *
        k_impl.shell_sizes[static_cast<std::size_t>(l)];

    struct ExtraAdd {
        double* dst;
        std::size_t scratch_block;
    };
    std::array<ExtraAdd, 9> extra_adds{};
    std::size_t nextra = 0;

    unsigned eval_center_mask = 0;
    std::array<int, 4> primary_slot_of_group{-1, -1, -1, -1};
    std::array<std::uint8_t, 4> eff_group_axes{0, 0, 0, 0};

    for (int g = 0; g < plan.group_count && g < 4; ++g) {
        if (g == plan.skipped_group) continue;
        const std::uint8_t cmask =
            static_cast<std::uint8_t>(plan.center_mask_of_group[static_cast<std::size_t>(g)] & 0x0Fu);
        const std::uint8_t amask =
            static_cast<std::uint8_t>(plan.axis_mask_of_group[static_cast<std::size_t>(g)] & 0x07u);
        if (cmask == 0 || amask == 0) continue;

        std::uint8_t g_axes = 0;
        for (int ax = 0; ax < 3; ++ax) {
            if ((amask & (1u << ax)) != 0 &&
                group_out[static_cast<std::size_t>(3 * g + ax)] != nullptr) {
                g_axes |= static_cast<std::uint8_t>(1u << ax);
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

    auto& scratch = ws.impl().scratch;
    const std::size_t scratch_needed =
        detail::checked_mul(nextra, out_size, "libaoint::Evaluator::compute_deriv1_atoms");
    if (scratch.size() < scratch_needed) scratch.resize(scratch_needed);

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
            static_cast<unsigned>(plan.center_mask_of_group[static_cast<std::size_t>(g)] & 0x0Fu) &
            ~(1u << first_slot);
        while (rest != 0u) {
            const int slot = std::countr_zero(rest);
            rest &= (rest - 1u);
            for (int ax = 0; ax < 3; ++ax) {
                if ((g_axes & (1u << ax)) == 0) continue;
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

    if (!compute_deriv1_masked(i, j, k, l, eval_center_mask, slot_ptrs, ws, cutoff)) {
        return false;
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

bool Evaluator::compute_deriv2_masked(
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    const std::array<double*, 144>& slot_out,
    Workspace& ws,
    double cutoff) const
{
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 2) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv2_masked: requires BraKet::xx_xx and deriv_order == 2");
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
        throw std::out_of_range(
            "libaoint::Evaluator::compute_deriv2_masked: shell index out of range");
    }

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
    if (!impl_->pass_2body_screening(i, j, k, l, cutoff)) return false;

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::size_t out_size =
        b_impl.shell_sizes[si] * b_impl.shell_sizes[sj] *
        k_impl.shell_sizes[sk] * k_impl.shell_sizes[sl];

    if (impl_->zero_two_body) {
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
    engine::compute_quartet_deriv2(cfg, kshells, cmask, active_out);
    return true;
}

QuartetAtomHessianPlan Evaluator::plan_deriv2_atoms(
    int i, int j, int k, int l,
    const SchwarzBounds* bounds,
    double threshold,
    double density_factor) const
{
    if (impl_->braket != BraKet::xx_xx) {
        throw std::logic_error(
            "libaoint::Evaluator::plan_deriv2_atoms: requires BraKet::xx_xx");
    }
    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range(
            "libaoint::Evaluator::plan_deriv2_atoms: shell index out of range");
    }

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
    plan.skipped_group = engine::choose_derivative_dropped_atom_group(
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

    const SchwarzBounds* eff_bounds = (bounds != nullptr) ? bounds : impl_->schwarz_bounds;
    if (eff_bounds != nullptr && threshold > 0.0) {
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
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 2) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_deriv2_atoms: requires BraKet::xx_xx and deriv_order == 2");
    }
    if (plan.group_count <= 1 || !plan.any_active) return false;

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const auto nb = b_impl.engine_shells.size();
    const auto nk = k_impl.engine_shells.size();
    if (i < 0 || static_cast<std::size_t>(i) >= nb ||
        j < 0 || static_cast<std::size_t>(j) >= nb ||
        k < 0 || static_cast<std::size_t>(k) >= nk ||
        l < 0 || static_cast<std::size_t>(l) >= nk) {
        throw std::out_of_range(
            "libaoint::Evaluator::compute_deriv2_atoms: shell index out of range");
    }

    const std::size_t out_size =
        b_impl.shell_sizes[static_cast<std::size_t>(i)] *
        b_impl.shell_sizes[static_cast<std::size_t>(j)] *
        k_impl.shell_sizes[static_cast<std::size_t>(k)] *
        k_impl.shell_sizes[static_cast<std::size_t>(l)];

    struct ExtraHessianAdd {
        double* dst;
        std::size_t scratch_block;
        double weight;
    };
    std::array<ExtraHessianAdd, 78> extra_adds{};
    std::size_t nextra = 0;

    struct PendingExtra {
        int slot_idx;
        double* dst;
        double weight;
    };
    std::array<PendingExtra, 78> pending{};

    std::array<double*, 144> slot_ptrs{};
    unsigned eval_center_mask = 0u;
    bool any_target = false;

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

    auto& scratch = ws.impl().scratch;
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

    if (!compute_deriv2_masked(i, j, k, l, eval_center_mask, slot_ptrs, ws, cutoff)) {
        return false;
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

void Evaluator::compute_matrix(double* out, Workspace& ws) const
{
    compute_matrix_block(
        0, impl_->bra_basis.nshells(),
        0, impl_->ket_basis.nshells(),
        out, ws, -1.0);
}

void Evaluator::compute_matrix_block(
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff) const
{
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->deriv_order != 0) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (impl_->braket != BraKet::x_x && impl_->braket != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    impl_->ensure_ready_for_compute();

    const std::size_t nbf_sub_bra =
        impl_->bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket =
        impl_->ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t ncomp = nshellsets();
    const std::size_t mat_elems =
        detail::checked_mul(nbf_sub_bra, nbf_sub_ket, "libaoint::Evaluator::compute_matrix_block");
    const std::size_t total_elems =
        detail::checked_mul(ncomp, mat_elems, "libaoint::Evaluator::compute_matrix_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute_matrix_block: null output buffer");
    }

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const bool same_ctx = (&b_impl == &k_impl) && (impl_->oper != Operator::opVop);
    const bool is_1body = (impl_->braket == BraKet::x_x);

    const int ov_begin = std::max(bra_sh_begin, ket_sh_begin);
    const int ov_end = std::min(bra_sh_end, ket_sh_end);
    const std::size_t bf_bra_base =
        b_impl.shell2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base =
        k_impl.shell2bf[static_cast<std::size_t>(ket_sh_begin)];

    auto& tile = ws.impl().scratch;
    const std::size_t max_tile =
        detail::checked_mul(ncomp, max_shellset_size(), "libaoint::Evaluator::compute_matrix_block");
    if (tile.size() < max_tile) tile.resize(max_tile);

    for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const std::size_t ni = b_impl.shell_sizes[si];
        const std::size_t off_i = b_impl.shell2bf[si] - bf_bra_base;
        const bool i_in_ov = same_ctx && (i >= ov_begin && i < ov_end);

        for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
            const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
            if (both_in_ov && j > i) continue;

            const auto sj = static_cast<std::size_t>(j);
            const std::size_t nj = k_impl.shell_sizes[sj];
            const std::size_t off_j = k_impl.shell2bf[sj] - bf_ket_base;
            const std::size_t block_sz = ni * nj;

            bool nonzero = true;
            if (is_1body) {
                compute1_compact(i, j, tile.data(), ws);
            } else {
                nonzero = compute2c(i, j, tile.data(), ws, cutoff);
            }

            const std::size_t mirror_off_r =
                both_in_ov ? (b_impl.shell2bf[sj] - bf_bra_base) : 0;
            const std::size_t mirror_off_c =
                both_in_ov ? (k_impl.shell2bf[si] - bf_ket_base) : 0;

            for (std::size_t m = 0; m < ncomp; ++m) {
                double* mat = out + m * mat_elems;
                const double* src = tile.data() + m * block_sz;
                if (nonzero) {
                    for (std::size_t a = 0; a < ni; ++a) {
                        double* row = mat + (off_i + a) * nbf_sub_ket + off_j;
                        std::copy_n(src + a * nj, nj, row);
                    }
                    if (both_in_ov && i != j) {
                        for (std::size_t a = 0; a < ni; ++a) {
                            for (std::size_t b = 0; b < nj; ++b) {
                                mat[(mirror_off_r + b) * nbf_sub_ket + (mirror_off_c + a)] =
                                    src[a * nj + b];
                            }
                        }
                    }
                } else {
                    for (std::size_t a = 0; a < ni; ++a) {
                        std::fill_n(mat + (off_i + a) * nbf_sub_ket + off_j, nj, 0.0);
                    }
                    if (both_in_ov && i != j) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            std::fill_n(mat + (mirror_off_r + b) * nbf_sub_ket + mirror_off_c,
                                        ni, 0.0);
                        }
                    }
                }
            }
        }
    }
}

void Evaluator::compute3c_block(
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    Workspace& ws,
    double cutoff) const
{
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c_block: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    impl_->ensure_ready_for_compute();

    const bool is_xs_xx = (impl_->braket == BraKet::xs_xx);
    const BasisContext& ctx1 = impl_->bra_basis;
    const BasisContext& ctx2 = is_xs_xx ? impl_->ket_basis : impl_->bra_basis;
    const BasisContext& ctx3 = impl_->ket_basis;

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);
    const std::size_t nsets = nshellsets();

    const std::size_t n23 =
        detail::checked_mul(n2, n3, "libaoint::Evaluator::compute3c_block");
    const std::size_t vol =
        detail::checked_mul(n1, n23, "libaoint::Evaluator::compute3c_block");
    const std::size_t total_elems =
        detail::checked_mul(nsets, vol, "libaoint::Evaluator::compute3c_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c_block: null output buffer");
    }

    const auto& impl1 = ctx1.impl();
    const auto& impl2 = ctx2.impl();
    const auto& impl3 = ctx3.impl();
    const std::size_t bf1_base = impl1.shell2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = impl2.shell2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = impl3.shell2bf[static_cast<std::size_t>(s3_begin)];

    auto& tile = ws.impl().scratch;
    const std::size_t max_tile = max_buffer_size();
    if (tile.size() < max_tile) tile.resize(max_tile);

    const bool use_pair_sym = (impl_->deriv_order == 0);
    const int ov23_begin = std::max(s2_begin, s3_begin);
    const int ov23_end = std::min(s2_end, s3_end);
    const int ov12_begin = std::max(s1_begin, s2_begin);
    const int ov12_end = std::min(s1_end, s2_end);

    for (int s1 = s1_begin; s1 < s1_end; ++s1) {
        const auto i1 = static_cast<std::size_t>(s1);
        const std::size_t sz1 = impl1.shell_sizes[i1];
        const std::size_t r1 = impl1.shell2bf[i1] - bf1_base;
        const bool s1_in_ov12 =
            use_pair_sym && !is_xs_xx && (s1 >= ov12_begin && s1 < ov12_end);

        for (int s2 = s2_begin; s2 < s2_end; ++s2) {
            const bool both_in_ov12 =
                s1_in_ov12 && (s2 >= ov12_begin && s2 < ov12_end);
            if (both_in_ov12 && s2 > s1) continue;

            const auto i2 = static_cast<std::size_t>(s2);
            const std::size_t sz2 = impl2.shell_sizes[i2];
            const std::size_t r2 = impl2.shell2bf[i2] - bf2_base;
            const bool s2_in_ov23 =
                use_pair_sym && is_xs_xx && (s2 >= ov23_begin && s2 < ov23_end);

            const std::size_t mirror12_r1 =
                both_in_ov12 ? (impl1.shell2bf[i2] - bf1_base) : 0;
            const std::size_t mirror12_r2 =
                both_in_ov12 ? (impl2.shell2bf[i1] - bf2_base) : 0;

            for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                const bool both_in_ov23 =
                    s2_in_ov23 && (s3 >= ov23_begin && s3 < ov23_end);
                if (both_in_ov23 && s3 > s2) continue;

                const auto i3 = static_cast<std::size_t>(s3);
                const std::size_t sz3 = impl3.shell_sizes[i3];
                const std::size_t r3 = impl3.shell2bf[i3] - bf3_base;
                const std::size_t block_sz = sz1 * sz2 * sz3;

                const bool nonzero = compute3c(s1, s2, s3, tile.data(), ws, cutoff);

                const std::size_t mirror23_r2 =
                    both_in_ov23 ? (impl2.shell2bf[i3] - bf2_base) : 0;
                const std::size_t mirror23_r3 =
                    both_in_ov23 ? (impl3.shell2bf[i2] - bf3_base) : 0;

                for (std::size_t set = 0; set < nsets; ++set) {
                    double* dst = out + set * vol;
                    const double* src = tile.data() + set * block_sz;
                    if (nonzero) {
                        for (std::size_t a = 0; a < sz1; ++a) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                std::copy_n(
                                    src + (a * sz2 + b) * sz3,
                                    sz3,
                                    dst + ((r1 + a) * n2 + (r2 + b)) * n3 + r3);
                            }
                        }
                        if (both_in_ov23 && s2 != s3) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    const double* srow = src + (a * sz2 + b) * sz3;
                                    for (std::size_t c = 0; c < sz3; ++c) {
                                        dst[((r1 + a) * n2 + (mirror23_r2 + c)) * n3 +
                                            (mirror23_r3 + b)] = srow[c];
                                    }
                                }
                            }
                        } else if (both_in_ov12 && s1 != s2) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    std::copy_n(
                                        src + (a * sz2 + b) * sz3,
                                        sz3,
                                        dst + ((mirror12_r1 + b) * n2 + (mirror12_r2 + a)) * n3 + r3);
                                }
                            }
                        }
                    } else {
                        for (std::size_t a = 0; a < sz1; ++a) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                std::fill_n(
                                    dst + ((r1 + a) * n2 + (r2 + b)) * n3 + r3,
                                    sz3, 0.0);
                            }
                        }
                        if (both_in_ov23 && s2 != s3) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t c = 0; c < sz3; ++c) {
                                    std::fill_n(
                                        dst + ((r1 + a) * n2 + (mirror23_r2 + c)) * n3 + mirror23_r3,
                                        sz2, 0.0);
                                }
                            }
                        } else if (both_in_ov12 && s1 != s2) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                for (std::size_t a = 0; a < sz1; ++a) {
                                    std::fill_n(
                                        dst + ((mirror12_r1 + b) * n2 + (mirror12_r2 + a)) * n3 + r3,
                                        sz3, 0.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint
