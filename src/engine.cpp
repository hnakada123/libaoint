// SPDX-License-Identifier: Apache-2.0
//
// libaoint::Engine lifecycle, configuration, and compute facade over the
// internal integral engines (`src/engine_bridge.hpp`).

#include "libaoint/engine.h"

#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "initialize_internal.hpp"
#include "shell_screening_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint {

namespace km = engine::md_eri;

namespace {

// Throws unless `s` is an ordinary shell or the unit shell; true for the latter.
bool validate_shell_or_unit(const Shell& s)
{
    const bool unit = detail::is_unit_shell(s);
    detail::validate_public_shell(
        s, /*require_positive_exponents=*/!unit, /*require_nonempty=*/true, "libaoint::Engine");
    return unit;
}

[[noreturn]] void throw_two_unit_shells()
{
    throw std::invalid_argument(
        "libaoint::Engine: only one of the two functions of a shell pair can be the unit shell");
}

}  // namespace

Engine::Engine() = default;
Engine::~Engine() = default;

Engine::Engine(const Engine& other)
    : oper_(other.oper_),
      braket_(other.braket_),
      params_(other.params_),
      baked_(other.baked_),
      deriv_order_(other.deriv_order_),
      max_l_(other.max_l_),
      max_nprim_(other.max_nprim_),
      screening_method_(other.screening_method_),
      precision_(other.precision_),
      log_precision_(other.log_precision_),
      prescale_(other.prescale_),
      cartesian_normalization_(other.cartesian_normalization_),
      solid_harmonics_ordering_(other.solid_harmonics_ordering_),
      targets_(other.targets_.size(), nullptr)
{
}

Engine::Engine(Engine&& other) noexcept
    : oper_(std::exchange(other.oper_, Operator::invalid)),
      braket_(std::exchange(other.braket_, BraKet::invalid)),
      params_(std::move(other.params_)),
      baked_(std::move(other.baked_)),
      deriv_order_(std::exchange(other.deriv_order_, 0)),
      max_l_(std::exchange(other.max_l_, 0)),
      max_nprim_(std::exchange(other.max_nprim_, 0)),
      screening_method_(std::exchange(other.screening_method_, ScreeningMethod::Original)),
      precision_(other.precision_),
      log_precision_(other.log_precision_),
      prescale_(other.prescale_),
      cartesian_normalization_(other.cartesian_normalization_),
      solid_harmonics_ordering_(other.solid_harmonics_ordering_),
      storage_(std::move(other.storage_)),
      targets_(std::move(other.targets_))
{
    other.storage_.clear();
    other.targets_.clear();
}

Engine& Engine::operator=(const Engine& other)
{
    if (this != &other) {
        oper_ = other.oper_;
        braket_ = other.braket_;
        deriv_order_ = other.deriv_order_;
        max_nprim_ = other.max_nprim_;
        max_l_ = other.max_l_;
        precision_ = other.precision_;
        log_precision_ = other.log_precision_;
        prescale_ = other.prescale_;
        screening_method_ = other.screening_method_;
        cartesian_normalization_ = other.cartesian_normalization_;
        solid_harmonics_ordering_ = other.solid_harmonics_ordering_;
        params_ = other.params_;
        baked_ = other.baked_;
        storage_.clear();
        targets_.assign(other.targets_.size(), nullptr);
    }
    return *this;
}

Engine& Engine::operator=(Engine&& other) noexcept
{
    if (this != &other) {
        oper_ = std::exchange(other.oper_, Operator::invalid);
        braket_ = std::exchange(other.braket_, BraKet::invalid);
        params_ = std::move(other.params_);
        baked_ = std::move(other.baked_);
        deriv_order_ = std::exchange(other.deriv_order_, 0);
        max_l_ = std::exchange(other.max_l_, 0);
        max_nprim_ = std::exchange(other.max_nprim_, 0);
        screening_method_ = std::exchange(other.screening_method_, ScreeningMethod::Original);
        precision_ = other.precision_;
        log_precision_ = other.log_precision_;
        prescale_ = other.prescale_;
        cartesian_normalization_ = other.cartesian_normalization_;
        solid_harmonics_ordering_ = other.solid_harmonics_ordering_;
        storage_ = std::move(other.storage_);
        targets_ = std::move(other.targets_);
        other.storage_.clear();
        other.targets_.clear();
    }
    return *this;
}

void Engine::validate(Operator oper, BraKet braket, int deriv_order, int max_l)
{
    if (oper < Operator::first_oper || oper > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const bool one_body = detail::is_1body_operator(oper);
    if (one_body) {
        if (braket != BraKet::x_x) {
            throw std::invalid_argument(
                "libaoint::Engine: invalid braket for a one-body operator");
        }
    } else if (!detail::is_2body_braket(braket)) {
        throw std::invalid_argument("libaoint::Engine: invalid braket for a two-body operator");
    }
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument("libaoint::Engine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument("libaoint::Engine: max_l must be non-negative");
    }
    const int limit = detail::largest_l(oper, braket, deriv_order);
    if (max_l > limit) {
        detail::throw_lmax_exceeded(oper, braket, deriv_order, static_cast<std::size_t>(limit),
                                    static_cast<std::size_t>(max_l));
    }
}

void Engine::rebake()
{
    if (oper_ == Operator::invalid) {
        baked_.reset();
        return;
    }
    auto next_baked = std::make_shared<detail::BakedOperatorState>();
    next_baked->bake(oper_, params_, precision_, prescale_, "libaoint::Engine");
    baked_ = std::move(next_baked);
}

void Engine::finish_construction(bool default_params)
{
    if (oper_ < Operator::first_oper || oper_ > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const BraKet braket =
        braket_ != BraKet::invalid ? braket_
        : detail::is_1body_operator(oper_) ? BraKet::x_x
                                           : BraKet::xx_xx;
    validate(oper_, braket, deriv_order_, max_l_);
    braket_ = braket;
    solid_harmonics_ordering_ = ::libaoint::solid_harmonics_ordering();
    if (default_params) params_.apply_defaults_if_empty(oper_);
    check_params(false);
    rebake();
    targets_.assign(nshellsets(), nullptr);
}

void Engine::apply_param_slot(detail::OperatorParamSlot next)
{
    if (oper_ != Operator::invalid &&
        (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop)) {
        const std::size_t n = detail::checked_nshellsets(
            oper_, braket_, deriv_order_, next.ncharges());
        if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error(
                "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
        }
        targets_.assign(n, nullptr);
        params_ = std::move(next);
        rebake();
        return;
    }
    params_ = std::move(next);
    if (oper_ != Operator::invalid) {
        rebake();
        targets_.assign(nshellsets(), nullptr);
    }
}

void Engine::apply_param_slot_checked(detail::OperatorParamSlot next)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    const auto status = detail::validate_operator_params(
        oper_, next, prescale_, /*check_values=*/true, "libaoint::Engine::set_params_checked",
        /*strict_empty_oper=*/true);
    if (!status && status.kind != detail::ParamErrorKind::missing_charges) {
        status.rethrow();
    }
    apply_param_slot(std::move(next));
}

void Engine::check_params(bool for_compute) const
{
    const auto status = detail::validate_operator_params(
        oper_, params_, prescale_, for_compute, "libaoint::Engine");
    if (!status) status.rethrow();
}

unsigned int Engine::nopers() const
{
    return detail::operator_components(oper_);
}

unsigned int Engine::num_parameter_sets() const
{
    if (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop) {
        const std::size_t n = params_.ncharges();
        if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error(
                "libaoint::Engine::num_parameter_sets: point-charge count exceeds unsigned int "
                "limit");
        }
        return static_cast<unsigned int>(n);
    }
    return 1;
}

unsigned int Engine::nshellsets() const
{
    const std::size_t n = detail::checked_nshellsets(
        oper_, braket_, deriv_order_, params_.ncharges());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    return static_cast<unsigned int>(n);
}

Engine& Engine::set(Operator new_oper)
{
    if (new_oper == oper_) return *this;
    if (new_oper < Operator::first_oper || new_oper > Operator::last_oper) {
        throw std::invalid_argument("libaoint::Engine: invalid operator");
    }
    const BraKet braket = detail::is_1body_operator(new_oper) ? BraKet::x_x : BraKet::xx_xx;
    validate(new_oper, braket, deriv_order_, max_l_);
    const std::size_t n = detail::checked_nshellsets(
        new_oper, braket, deriv_order_, params_.ncharges());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    oper_ = new_oper;
    braket_ = braket;
    rebake();
    targets_.assign(n, nullptr);
    return *this;
}

Engine& Engine::set(BraKet new_braket)
{
    if (new_braket == braket_) return *this;
    validate(oper_, new_braket, deriv_order_, max_l_);
    const std::size_t n = detail::checked_nshellsets(
        oper_, new_braket, deriv_order_, params_.ncharges());
    if (n > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "libaoint::Engine::nshellsets: shell-set count exceeds unsigned int limit");
    }
    braket_ = new_braket;
    targets_.assign(n, nullptr);
    return *this;
}

Engine& Engine::set(ScreeningMethod screening_method)
{
    detail::validate_screening_method(screening_method, "libaoint::Engine::set");
    screening_method_ = screening_method;
    return *this;
}

Engine& Engine::set(CartesianShellNormalization norm)
{
    detail::validate_cartesian_normalization(norm, "libaoint::Engine::set");
    cartesian_normalization_ = norm;
    return *this;
}

Engine& Engine::set(SHGShellOrdering sho)
{
    detail::validate_shg_ordering(sho, "libaoint::Engine::set");
    solid_harmonics_ordering_ = sho;
    return *this;
}

Engine& Engine::set_precision(scalar_type prec)
{
    precision_ = (prec > 0 && std::isfinite(prec)) ? prec : 0;
    log_precision_ = precision_ > 0 ? std::log(precision_)
                                    : std::numeric_limits<scalar_type>::lowest();
    return *this;
}

Engine& Engine::prescale_by(scalar_type sc)
{
    prescale_ = sc;
    rebake();
    return *this;
}

Engine& Engine::set_max_nprim(std::size_t n)
{
    if (n > max_nprim_) max_nprim_ = n;
    return *this;
}

Engine& Engine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit =
            static_cast<std::size_t>(detail::largest_l(oper_, braket_, deriv_order_));
        if (L > limit) detail::throw_lmax_exceeded(oper_, braket_, deriv_order_, limit, L);
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

const std::vector<Engine::compute2_ptr_type>& Engine::compute2_ptrs() const
{
    static const std::vector<compute2_ptr_type> table = [] {
        std::vector<compute2_ptr_type> t(nopers_2body * nbrakets_2body * nderivorders_2body,
                                         nullptr);
        for (std::size_t o = 0; o < nopers_2body; ++o) {
            for (std::size_t k = 0; k < nbrakets_2body * nderivorders_2body; ++k) {
                t[o * nbrakets_2body * nderivorders_2body + k] = &Engine::compute2_impl;
            }
        }
        return t;
    }();
    return table;
}

const Engine::target_ptr_vec& Engine::compute1(const Shell& s1, const Shell& s2)
{
    if (oper_ == Operator::invalid || !baked_) throw using_default_initialized();
    if (!detail::is_1body_operator(oper_)) {
        throw std::logic_error(
            "libaoint::Engine::compute1: the engine holds a two-body operator");
    }
    baked_->ensure_ready();
    const bool is_ovlp_or_kin =
        (oper_ == Operator::overlap || oper_ == Operator::kinetic);
    const bool has_charge_derivs =
        !is_ovlp_or_kin && (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop);

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    cache.maybe_reset_uid_caches();
    const detail::ShellConvention convention =
        detail::to_shell_convention(cartesian_normalization_, solid_harmonics_ordering_);
    const std::array<const Shell*, 2> in{&s1, &s2};
    std::array<const km::Shell*, 2> kshells{};
    std::array<engine::ShellAxisMode, 2> axis_modes{};
    std::size_t out_size = 1;
    std::array<bool, 2> unit{false, false};
    for (std::size_t p = 0; p < 2; ++p) {
        const Shell& s = *in[p];
        const std::uint32_t suid = cache.get_or_assign_uid(s);
        if (suid == 0) [[unlikely]] {
            unit[p] = validate_shell_or_unit(s);
            if (unit[p]) {
                if (unit[0] && unit[1]) throw_two_unit_shells();
                kshells[p] = &cache.get_unit_shell(in[1 - p]->O, p);
                axis_modes[p] = engine::ShellAxisMode::uniform_cartesian;
                continue;
            }
        }
        const int l = s.contr[0].l;
        if (l > max_l_) {
            detail::throw_lmax_exceeded(oper_, braket_, deriv_order_,
                                        static_cast<std::size_t>(max_l_),
                                        static_cast<std::size_t>(l));
        }
        kshells[p] = &cache.get_engine_shell(s, suid, 0, p);
        axis_modes[p] = detail::to_shell_axis_mode(l, s.contr[0].pure, convention);
        out_size *= static_cast<std::size_t>(engine::axis_output_dim(l, axis_modes[p]));
    }

    const engine::OneBodyOperator oper = baked_->one_body_oper;
    const engine::OneBodyParams params = baked_->make_one_body_params(axis_modes);

    const std::size_t nsets = is_ovlp_or_kin
                                  ? (deriv_order_ == 0 ? 1u : (deriv_order_ == 1 ? 6u : 21u))
                                  : static_cast<std::size_t>(nshellsets());
    const std::size_t nengine_sets =
        is_ovlp_or_kin ? nsets : detail::one_body_compact_set_count(oper, deriv_order_, params);
    if (targets_.size() != nsets) targets_.resize(nsets);

    if (!(has_charge_derivs && deriv_order_ == 2)) {
        if (nsets != nengine_sets) {
            throw std::overflow_error(
                "libaoint::Engine::compute1: shell-set count mismatch or overflow");
        }
        const std::size_t needed =
            detail::checked_mul(nsets, out_size, "libaoint::Engine::compute1");
        if (storage_.size() < needed) storage_.resize(needed);
        detail::evaluate_one_body_pair(oper, deriv_order_, *kshells[0], *kshells[1],
                                       params, storage_.data());
        for (std::size_t t = 0; t < nsets; ++t) {
            targets_[t] = storage_.data() + t * out_size;
        }
        return targets_;
    }

    if (nengine_sets == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("libaoint::Engine::compute1: shell-set count overflow");
    }
    const std::size_t needed =
        detail::checked_mul(1 + nengine_sets, out_size, "libaoint::Engine::compute1");
    if (storage_.size() < needed) storage_.resize(needed);
    std::fill_n(storage_.data(), out_size, 0.0);
    detail::evaluate_one_body_pair(oper, deriv_order_, *kshells[0], *kshells[1],
                                   params, storage_.data() + out_size);

    const double* const zero = storage_.data();
    const std::size_t ncomp = static_cast<std::size_t>(detail::operator_components(oper_));
    detail::for_each_nuclear_deriv2_slot(
        params_.ncharges(), ncomp,
        [&](std::size_t out_slot, std::size_t compact_slot) {
            targets_[out_slot] =
                (compact_slot == detail::kVanishingDeriv2Index)
                    ? zero
                    : (storage_.data() + (1 + compact_slot) * out_size);
        });
    return targets_;
}

const Engine::target_ptr_vec& Engine::compute_n(std::size_t nargs, const Shell* const* shells)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (detail::is_1body_operator(oper_)) {
        if (nargs == 2) return compute1(*shells[0], *shells[1]);
        throw std::invalid_argument(
            "libaoint::Engine::compute: one-body operators take 2 shells");
    }
    const Shell& unit = Shell::unit();
    if (nargs == 4) {
        return compute2_impl(*shells[0], *shells[1], *shells[2], *shells[3], nullptr, nullptr);
    }
    if (nargs == 3) {
        if (braket_ == BraKet::xs_xx) {
            return compute2_impl(*shells[0], unit, *shells[1], *shells[2], nullptr, nullptr);
        }
        if (braket_ == BraKet::xx_xs) {
            return compute2_impl(*shells[0], *shells[1], *shells[2], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "libaoint::Engine::compute: 3 shells require BraKet::xs_xx or BraKet::xx_xs");
    }
    if (nargs == 2) {
        if (braket_ == BraKet::xs_xs) {
            return compute2_impl(*shells[0], unit, *shells[1], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "libaoint::Engine::compute: 2 shells require BraKet::xs_xs "
            "(or a one-body operator)");
    }
    throw std::invalid_argument("libaoint::Engine::compute: wrong number of shells");
}

const Engine::target_ptr_vec& Engine::compute2_impl(const Shell& bra1, const Shell& bra2,
                                                    const Shell& ket1, const Shell& ket2,
                                                    const ShellPair* spbra,
                                                    const ShellPair* spket)
{
    if (oper_ == Operator::invalid || !baked_) throw using_default_initialized();
    if (detail::is_1body_operator(oper_)) {
        throw std::logic_error(
            "libaoint::Engine::compute2: the engine holds a one-body operator");
    }
    baked_->ensure_ready();

    std::array<const Shell*, 4> in{&bra1, &bra2, &ket1, &ket2};
    auto unit = detail::unit_positions(braket_);
    const unsigned nsets = nshellsets();

    if ((spbra != nullptr && spbra->primpairs.empty()) ||
        (spket != nullptr && spket->primpairs.empty())) {
        targets_.assign(nsets, nullptr);
        return targets_;
    }

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    cache.maybe_reset_uid_caches();

    std::array<std::uint32_t, 4> in_uid{0, 0, 0, 0};
    std::array<bool, 4> uid_ready{false, false, false, false};
    auto get_uid = [&](std::size_t p) -> std::uint32_t {
        if (!uid_ready[p]) {
            uid_ready[p] = true;
            if (!unit[p]) in_uid[p] = cache.get_or_assign_uid(*in[p]);
        }
        return in_uid[p];
    };

    // The centres of the derivatives follow from the braket: a unit shell given
    // in the place of an ordinary one counts, and its derivatives are zero.
    std::array<int, 4> center_of_pos{-1, -1, -1, -1};
    int ncenter = 0;
    bool unit_argument = false;
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) continue;
        center_of_pos[p] = ncenter++;
        const Shell& s = *in[p];
        if (get_uid(p) == 0) [[unlikely]] {
            if (validate_shell_or_unit(s)) {
                unit[p] = true;
                unit_argument = true;
                continue;
            }
        }
        const int l = s.contr[0].l;
        const int limit = detail::is_fitting_position(braket_, pos)
                              ? max_l_
                              : std::min(max_l_, max_am(deriv_order_));
        if (l > limit) {
            detail::throw_lmax_exceeded(oper_, braket_, deriv_order_,
                                        static_cast<std::size_t>(limit),
                                        static_cast<std::size_t>(l));
        }
    }

    if (unit_argument) [[unlikely]] {
        // The kernels take the unit shell as the second function of a pair.
        // It has one component, so the order of the results does not change.
        for (const std::size_t p : {std::size_t{0}, std::size_t{2}}) {
            if (!unit[p]) continue;
            if (unit[p + 1]) throw_two_unit_shells();
            std::swap(in[p], in[p + 1]);
            std::swap(in_uid[p], in_uid[p + 1]);
            std::swap(uid_ready[p], uid_ready[p + 1]);
            std::swap(unit[p], unit[p + 1]);
            std::swap(center_of_pos[p], center_of_pos[p + 1]);
        }
    }

    if (precision_ > 0 &&
        (screening_method_ != ScreeningMethod::Invalid || spbra != nullptr || spket != nullptr)) {
        const double ln_precision = log_precision_;
        const auto pair_est = [&](std::size_t p1, std::size_t p2) {
            if (screening_method_ == ScreeningMethod::Invalid) {
                return std::numeric_limits<double>::infinity();
            }
            const Shell& s1 = *in[p1];
            const Shell& s2 = *in[p2];
            const bool want_uid1 =
                !unit[p1] &&
                (screening_method_ != ScreeningMethod::Original ||
                 (s1.alpha.size() * s2.alpha.size() >= 4 && s1.O != s2.O));
            const bool want_uid2 =
                !unit[p2] &&
                (screening_method_ != ScreeningMethod::Original ||
                 (s1.alpha.size() * s2.alpha.size() >= 4 && s1.O != s2.O));
            return cache.estimate_pair_screening(
                s1, s2, unit[p1], unit[p2], screening_method_,
                want_uid1 ? engine::ShellId::thread_local_id(get_uid(p1)) : engine::ShellId{},
                want_uid2 ? engine::ShellId::thread_local_id(get_uid(p2)) : engine::ShellId{});
        };
        const double bra = spbra != nullptr
                               ? detail::largest_pair_estimate(*spbra)
                               : pair_est(0, 1);
        if (bra < ln_precision) {
            targets_.assign(nsets, nullptr);
            return targets_;
        }
        const double ket = spket != nullptr
                               ? detail::largest_pair_estimate(*spket)
                               : pair_est(2, 3);
        if (!detail::pass_pair_ln_screening(bra, ket, ln_precision)) {
            targets_.assign(nsets, nullptr);
            return targets_;
        }
    }

    const detail::ShellConvention convention =
        detail::to_shell_convention(cartesian_normalization_, solid_harmonics_ordering_);
    std::array<const km::Shell*, 4> kshells{};
    std::array<engine::ShellAxisMode, 4> axis_modes{
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
    };
    unsigned center_mask = 0;
    std::size_t out_size = 1;
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) {
            const std::size_t partner = (pos == 1) ? 0 : 2;
            kshells[p] = &cache.get_unit_shell(in[partner]->O, p);
            continue;
        }
        const Shell& s = *in[p];
        const int l = s.contr[0].l;
        kshells[p] = &cache.get_engine_shell(s, in_uid[p], deriv_order_, p);
        axis_modes[p] = detail::to_shell_axis_mode(l, s.contr[0].pure, convention);
        center_mask |= 1u << pos;
        out_size *= static_cast<std::size_t>(engine::axis_output_dim(l, axis_modes[p]));
    }

    const engine::QuartetConfig config =
        baked_->make_quartet_config(axis_modes, precision_);
    const bool zero_operator = baked_->zero_two_body;

    const std::size_t needed =
        detail::checked_mul(static_cast<std::size_t>(nsets), out_size, "libaoint::Engine::compute2");
    if (storage_.size() < needed) storage_.resize(needed);
    if (targets_.size() != nsets) targets_.resize(nsets);
    for (unsigned t = 0; t < nsets; ++t) {
        targets_[t] = storage_.data() + static_cast<std::size_t>(t) * out_size;
    }
    if (unit_argument && deriv_order_ > 0) [[unlikely]] {
        // The kernels leave the shell sets of the unit shell's centre untouched.
        std::fill_n(storage_.data(), needed, 0.0);
    }

    detail::evaluate_two_body_full(
        config, deriv_order_, zero_operator, kshells,
        center_of_pos, center_mask, ncenter, nsets, out_size, storage_.data());
    return targets_;
}

}  // namespace libaoint
