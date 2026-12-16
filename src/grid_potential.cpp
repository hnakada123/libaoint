// SPDX-License-Identifier: Apache-2.0

#include "libaoint/grid_potential.h"

#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include "engine/grid_potential_1e.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace libaoint {

GridPotentialEngine::GridPotentialEngine(int max_l, int deriv_order)
    : max_l_(max_l),
      deriv_order_(deriv_order),
      solid_harmonics_ordering_(::libaoint::solid_harmonics_ordering())
{
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument("libaoint::GridPotentialEngine: max_l must be non-negative");
    }
    const int limit = max_am(deriv_order);
    if (max_l > limit) {
        throw Engine::lmax_exceeded("grid_potential", static_cast<std::size_t>(limit + 1),
                                    static_cast<std::size_t>(max_l));
    }
}

GridPotentialEngine& GridPotentialEngine::set_coulomb()
{
    return set_attenuation(1.0, 0.0, 0.0);
}

GridPotentialEngine& GridPotentialEngine::set_erf(double omega)
{
    return set_attenuation(0.0, 1.0, omega);
}

GridPotentialEngine& GridPotentialEngine::set_erfc(double omega)
{
    return set_attenuation(1.0, -1.0, omega);
}

GridPotentialEngine& GridPotentialEngine::set_erfx(double omega, double lambda, double sigma)
{
    return set_attenuation(sigma, lambda - sigma, omega);
}

GridPotentialEngine& GridPotentialEngine::set_attenuation(
    double full_scale, double erf_scale, double omega)
{
    if (!std::isfinite(full_scale) || !std::isfinite(erf_scale) || std::isnan(omega)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: attenuation parameters must be valid numbers");
    }
    detail::normalize_attenuation(full_scale, erf_scale, omega);
    if (!std::isfinite(full_scale) || !std::isfinite(erf_scale)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: combined attenuation scale overflowed");
    }
    full_scale_ = full_scale;
    erf_scale_ = erf_scale;
    omega_ = omega;
    return *this;
}

GridPotentialEngine& GridPotentialEngine::set(CartesianShellNormalization norm)
{
    cartesian_normalization_ = norm;
    return *this;
}

GridPotentialEngine& GridPotentialEngine::prescale_by(double sc)
{
    prescale_ = sc;
    return *this;
}

GridPotentialEngine& GridPotentialEngine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit = static_cast<std::size_t>(max_am(deriv_order_));
        if (L > limit) {
            throw Engine::lmax_exceeded("grid_potential", limit + 1, L);
        }
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

std::size_t GridPotentialEngine::nderiv_sets() const
{
    return engine::grid_potential_deriv_set_count(deriv_order_);
}

void GridPotentialEngine::compute(const Shell& s1, const Shell& s2,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out) const
{
    if (!std::isfinite(prescale_)) {
        throw std::invalid_argument("libaoint::GridPotentialEngine: prescale must be finite");
    }
    if (ngrids > 0 && (grids == nullptr || out == nullptr)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: grids and output pointers must not be null when ngrids > 0");
    }

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    cache.maybe_reset_uid_caches();
    const detail::ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    const std::array<const Shell*, 2> in{&s1, &s2};
    std::array<engine::ShellAxisMode, 2> axis_modes{};
    for (std::size_t p = 0; p < 2; ++p) {
        const Shell& s = *in[p];
        detail::validate_and_convert_shell(
            s, engine::ShellId{},
            /*require_positive_exponents=*/true,
            /*require_nonempty=*/false,
            "libaoint::GridPotentialEngine",
            cache.shells[p]);
        const int l = cache.shells[p].l;
        if (l > max_l_) {
            throw Engine::lmax_exceeded("grid_potential", static_cast<std::size_t>(max_l_ + 1),
                                        static_cast<std::size_t>(l));
        }
        axis_modes[p] = detail::to_shell_axis_mode(l, s.contr[0].pure, convention);
    }

    const std::size_t block =
        detail::checked_mul(s1.size(), s2.size(), "libaoint::GridPotentialEngine::compute");
    const std::size_t sets_x_grids =
        detail::checked_mul(nderiv_sets(), ngrids, "libaoint::GridPotentialEngine::compute");
    (void)detail::checked_mul(sets_x_grids, block, "libaoint::GridPotentialEngine::compute");

    engine::GridPotentialParams params;
    params.potential = {full_scale_, erf_scale_, omega_};
    params.axis_modes = axis_modes;
    params.prescale = prescale_;

    engine::compute_grid_potential_pair(
        deriv_order_, cache.shells[0], cache.shells[1], grids, ngrids, params, out);
}

const std::vector<double>& GridPotentialEngine::compute(
    const Shell& s1, const Shell& s2,
    const std::array<double, 3>* grids, std::size_t ngrids)
{
    if (ngrids > 0 && grids == nullptr) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: grids pointer must not be null when ngrids > 0");
    }
    const std::size_t block =
        detail::checked_mul(s1.size(), s2.size(), "libaoint::GridPotentialEngine::compute");
    const std::size_t sets_x_grids = detail::checked_mul(
        nderiv_sets(), ngrids, "libaoint::GridPotentialEngine::compute");
    const std::size_t needed =
        detail::checked_mul(sets_x_grids, block, "libaoint::GridPotentialEngine::compute");
    storage_.resize(needed);
    compute(s1, s2, grids, ngrids, storage_.data());
    return storage_;
}

}  // namespace libaoint
