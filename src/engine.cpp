// SPDX-License-Identifier: Apache-2.0
//
// libaoint::Engine compute facade over the internal integral engines
// (src/engine/eri_quartet.hpp and src/engine/one_electron.hpp).
//
// Responsibilities of this file:
//   * shell validation and screening (delegating caching/UIDs to
//     shell_screening_cache.{hpp,cpp});
//   * translating public operator/braket settings (delegating metadata and
//     parameter management to engine_params.{hpp,cpp});
//   * mapping internal engine output blocks into libint2's result pointer table.
// Basis transformations (Cartesian / solid harmonics), prescaling, spherical
// multipole projection, and translational invariance recovery are handled
// inside src/engine/.

#include "libaoint/engine.h"

#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include "engine/eri_quartet.hpp"
#include "engine/math_tables.hpp"
#include "engine/one_electron.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libaoint {

namespace km = engine::md_eri;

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
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (!detail::is_1body_operator(oper_)) {
        throw std::logic_error(
            "libaoint::Engine::compute1: the engine holds a two-body operator");
    }
    const bool is_ovlp_or_kin =
        (oper_ == Operator::overlap || oper_ == Operator::kinetic);
    const bool has_charge_derivs =
        !is_ovlp_or_kin && (detail::is_nuclear_family(oper_) || oper_ == Operator::opVop);
    if (is_ovlp_or_kin) {
        if (!std::isfinite(prescale_)) check_params(true);
    } else {
        check_params(true);
    }

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    cache.maybe_reset_uid_caches();
    const detail::ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    const std::array<const Shell*, 2> in{&s1, &s2};
    std::array<const km::Shell*, 2> kshells{};
    std::array<engine::ShellAxisMode, 2> axis_modes{};
    std::size_t out_size = 1;
    for (std::size_t p = 0; p < 2; ++p) {
        const Shell& s = *in[p];
        if (s.contr.size() != 1) {
            throw std::invalid_argument(
                "libaoint::Engine: generally contracted shells are not supported "
                "(split them into one contraction per shell)");
        }
        const int l = s.contr[0].l;
        if (l < 0) {
            throw std::invalid_argument(
                "libaoint::Engine: angular momentum must be non-negative");
        }
        if (l > max_l_) {
            detail::throw_lmax_exceeded(oper_, braket_, deriv_order_,
                                        static_cast<std::size_t>(max_l_),
                                        static_cast<std::size_t>(l));
        }
        const std::uint32_t suid = cache.get_or_assign_uid(s);
        if (suid == 0) [[unlikely]] {
            for (const double exponent : s.alpha) {
                if (!(exponent > 0.0) || !std::isfinite(exponent)) {
                    throw std::invalid_argument(
                        "libaoint::Engine: one-body integrals need shells with positive "
                        "finite exponents (the unit shell is not one)");
                }
            }
        }
        kshells[p] = &cache.get_engine_shell(s, suid, 0, p);
        axis_modes[p] = detail::to_shell_axis_mode(l, s.contr[0].pure, convention);
        out_size *= static_cast<std::size_t>(engine::axis_output_dim(l, axis_modes[p]));
    }

    engine::OneBodyParams params;
    params.axis_modes = axis_modes;
    params.prescale = prescale_;
    const engine::OneBodyOperator oper =
        is_ovlp_or_kin
            ? (oper_ == Operator::overlap ? engine::OneBodyOperator::overlap
                                          : engine::OneBodyOperator::kinetic)
            : detail::populate_one_body_operator(
                  oper_, omega_, triple_, charges_, charge_zetas_, origin(), cache.charges, params);

    const std::size_t nsets = is_ovlp_or_kin
                                  ? (deriv_order_ == 0 ? 1u : (deriv_order_ == 1 ? 6u : 21u))
                                  : static_cast<std::size_t>(nshellsets());
    const std::size_t nengine_sets =
        is_ovlp_or_kin ? nsets : engine::one_body_pair_set_count(oper, deriv_order_, params);
    if (targets_.size() != nsets) targets_.resize(nsets);

    if (!(has_charge_derivs && deriv_order_ == 2)) {
        if (nsets != nengine_sets) {
            throw std::overflow_error(
                "libaoint::Engine::compute1: shell-set count mismatch or overflow");
        }
        const std::size_t needed =
            detail::checked_mul(nsets, out_size, "libaoint::Engine::compute1");
        if (storage_.size() < needed) storage_.resize(needed);
        engine::compute_one_body_pair(oper, deriv_order_, *kshells[0], *kshells[1],
                                      params, storage_.data());
        for (std::size_t t = 0; t < nsets; ++t) {
            targets_[t] = storage_.data() + t * out_size;
        }
        return targets_;
    }

    // Second derivatives of the point-charge operators (nuclear family and
    // opVop): the engine writes the shell block (21 * ncomp sets) and
    // 24 * ncomp sets per charge; libint2's layout is the upper triangle over
    // (bra, ket, charge 0, ...) with ncomp consecutive shell sets per
    // derivative, in which the sets of two different charges vanish
    // identically.  Block 0 holds that shared zero set.
    if (nengine_sets == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("libaoint::Engine::compute1: shell-set count overflow");
    }
    const std::size_t needed =
        detail::checked_mul(1 + nengine_sets, out_size, "libaoint::Engine::compute1");
    if (storage_.size() < needed) storage_.resize(needed);
    std::fill_n(storage_.data(), out_size, 0.0);
    engine::compute_one_body_pair(oper, deriv_order_, *kshells[0], *kshells[1],
                                  params, storage_.data() + out_size);

    const double* const zero = storage_.data();
    const std::size_t ncomp = static_cast<std::size_t>(detail::operator_components(oper_));
    auto engine_set = [&](std::size_t d_eng, std::size_t m) -> const double* {
        return storage_.data() + (1 + d_eng * ncomp + m) * out_size;
    };
    const std::size_t ncharges = charges_.size();
    const std::size_t ncoord = 6 + 3 * ncharges;
    std::size_t t = 0;
    for (std::size_t P = 0; P < ncoord; ++P) {
        for (std::size_t Q = P; Q < ncoord; ++Q, ++t) {
            std::size_t d_eng = std::numeric_limits<std::size_t>::max();
            if (Q < 6) {
                d_eng = static_cast<std::size_t>(
                    engine::tri_index(6, static_cast<int>(P), static_cast<int>(Q)));
            } else {
                const std::size_t cq = (Q - 6) / 3;
                const std::size_t j = (Q - 6) % 3;
                if (P < 6) {
                    // d2/dA_i dC_j at 3*i + j, d2/dB_i dC_j at 9 + 3*i + j
                    d_eng = 21 + 24 * cq + 3 * P + j;
                } else if ((P - 6) / 3 == cq) {
                    const std::size_t i = (P - 6) % 3;
                    d_eng = 21 + 24 * cq + 18 +
                            static_cast<std::size_t>(
                                engine::tri_index(3, static_cast<int>(i), static_cast<int>(j)));
                }
            }
            for (std::size_t m = 0; m < ncomp; ++m) {
                targets_[t * ncomp + m] =
                    (d_eng == std::numeric_limits<std::size_t>::max())
                        ? zero
                        : engine_set(d_eng, m);
            }
        }
    }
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
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (detail::is_1body_operator(oper_)) {
        throw std::logic_error(
            "libaoint::Engine::compute2: the engine holds a one-body operator");
    }
    check_params(true);

    const std::array<const Shell*, 4> in{&bra1, &bra2, &ket1, &ket2};
    const auto unit = detail::unit_positions(braket_);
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

    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) continue;
        const Shell& s = *in[p];
        if (s.contr.size() != 1) {
            throw std::invalid_argument(
                "libaoint::Engine: generally contracted shells are not supported");
        }
        const auto& c = s.contr[0];
        if (c.coeff.size() != s.alpha.size()) {
            throw std::invalid_argument(
                "libaoint::Engine: number of coefficients != number of exponents");
        }
        const int l = c.l;
        if (l < 0) {
            throw std::invalid_argument(
                "libaoint::Engine: angular momentum must be non-negative");
        }
        const int limit = detail::is_fitting_position(braket_, pos)
                              ? max_l_
                              : std::min(max_l_, max_am(deriv_order_));
        if (l > limit) {
            detail::throw_lmax_exceeded(oper_, braket_, deriv_order_,
                                        static_cast<std::size_t>(limit),
                                        static_cast<std::size_t>(l));
        }
        if (get_uid(p) == 0) [[unlikely]] {
            if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
                throw std::invalid_argument(
                    "libaoint::Engine: shell center coordinates must be finite");
            }
            for (std::size_t k = 0; k < s.alpha.size(); ++k) {
                if (!(s.alpha[k] > 0.0) || !std::isfinite(s.alpha[k])) {
                    throw std::invalid_argument(
                        "libaoint::Engine: primitive exponents must be finite and positive");
                }
                if (!std::isfinite(c.coeff[k])) {
                    throw std::invalid_argument(
                        "libaoint::Engine: primitive coefficients must be finite");
                }
            }
        }
    }

    // Screening, as libint2 defines it: checked before copying shells.
    if (precision_ > 0) {
        const double ln_precision = ln_precision_;
        const auto pair_est = [&](std::size_t p1, std::size_t p2) {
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
                want_uid1 ? static_cast<std::uint64_t>(get_uid(p1)) : 0ULL,
                want_uid2 ? static_cast<std::uint64_t>(get_uid(p2)) : 0ULL);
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
        if (ket < ln_precision || !(bra + ket > ln_precision)) {
            targets_.assign(nsets, nullptr);
            return targets_;
        }
    }

    const detail::ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    std::array<const km::Shell*, 4> kshells{};
    std::array<engine::ShellAxisMode, 4> axis_modes{
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
    };
    std::array<int, 4> center_of_pos{-1, -1, -1, -1};
    unsigned center_mask = 0;
    int ncenter = 0;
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
        center_of_pos[p] = ncenter++;
        center_mask |= 1u << pos;
        out_size *= static_cast<std::size_t>(engine::axis_output_dim(l, axis_modes[p]));
    }

    engine::QuartetConfig config;
    config.basis_lmax = std::min(max_l_, engine::kEngineMaxL);
    config.precision = precision_;
    config.prescale = prescale_;
    config.axis_modes = axis_modes;
    const bool zero_operator = detail::populate_two_body_operator(
        oper_, omega_, triple_, geminal_, cache.kernel, config);

    const std::size_t needed =
        detail::checked_mul(static_cast<std::size_t>(nsets), out_size, "libaoint::Engine::compute2");
    if (storage_.size() < needed) storage_.resize(needed);
    if (targets_.size() != nsets) targets_.resize(nsets);
    for (unsigned t = 0; t < nsets; ++t) {
        targets_[t] = storage_.data() + static_cast<std::size_t>(t) * out_size;
    }
    if (zero_operator) {
        std::fill_n(storage_.data(), needed, 0.0);
        return targets_;
    }

    if (deriv_order_ == 0) {
        engine::compute_quartet(
            config, *kshells[0], *kshells[1], *kshells[2], *kshells[3], storage_.data());
    } else if (deriv_order_ == 1) {
        std::array<double*, 12> out_ptrs{};
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const int c = center_of_pos[static_cast<std::size_t>(pos)];
            for (int axis = 0; axis < 3; ++axis) {
                out_ptrs[static_cast<std::size_t>(3 * pos + axis)] =
                    storage_.data() + static_cast<std::size_t>(3 * c + axis) * out_size;
            }
        }
        engine::compute_quartet_deriv1(config, kshells, center_mask, out_ptrs);
    } else {
        const int ncoord = 3 * ncenter;
        std::array<double*, 144> out_ptrs{};
        for (int p = 0; p < 12; ++p) {
            const int pos_p = p / 3;
            if ((center_mask & (1u << pos_p)) == 0) continue;
            const int P = 3 * center_of_pos[static_cast<std::size_t>(pos_p)] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int pos_q = q / 3;
                if ((center_mask & (1u << pos_q)) == 0) continue;
                const int Q = 3 * center_of_pos[static_cast<std::size_t>(pos_q)] + (q % 3);
                const std::size_t idx =
                    static_cast<std::size_t>(engine::tri_index(ncoord, P, Q));
                out_ptrs[static_cast<std::size_t>(p * 12 + q)] = storage_.data() + idx * out_size;
            }
        }
        engine::compute_quartet_deriv2(config, kshells, center_mask, out_ptrs);
    }
    return targets_;
}

}  // namespace libaoint
