// SPDX-License-Identifier: Apache-2.0

#include "libaoint/overlap_3c.h"

#include "engine_params.hpp"
#include "shell_screening_cache.hpp"

#include "engine/overlap_3c.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace libaoint {

ThreeCenterOverlapEngine::ThreeCenterOverlapEngine(int max_l, int deriv_order)
    : max_l_(max_l),
      deriv_order_(deriv_order),
      solid_harmonics_ordering_(::libaoint::solid_harmonics_ordering())
{
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: max_l must be non-negative");
    }
    const int limit = engine::overlap_3c_max_l(deriv_order);
    if (max_l > limit) {
        throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(limit + 1),
                                    static_cast<std::size_t>(max_l));
    }
    targets_.assign(nderiv_sets(), nullptr);
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::set(CartesianShellNormalization norm)
{
    cartesian_normalization_ = norm;
    return *this;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::prescale_by(double sc)
{
    prescale_ = sc;
    return *this;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit = static_cast<std::size_t>(engine::overlap_3c_max_l(deriv_order_));
        if (L > limit) {
            throw Engine::lmax_exceeded("overlap_3c", limit + 1, L);
        }
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

std::size_t ThreeCenterOverlapEngine::nderiv_sets() const
{
    return engine::overlap_3c_set_count(deriv_order_);
}

void ThreeCenterOverlapEngine::compute(const Shell& s1, const Shell& s2, const Shell& s3,
                                       double* out) const
{
    if (!std::isfinite(prescale_)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: prescale must be finite");
    }
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: output pointer must not be null");
    }

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    cache.maybe_reset_uid_caches();
    const detail::ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    const std::array<const Shell*, 3> in{&s1, &s2, &s3};
    std::array<engine::ShellAxisMode, 3> axis_modes{};
    for (std::size_t p = 0; p < 3; ++p) {
        const Shell& s = *in[p];
        detail::to_engine_shell(s, cache.shells[p]);
        const int l = s.contr[0].l;
        if (l < 0) {
            throw std::invalid_argument(
                "libaoint::ThreeCenterOverlapEngine: angular momentum must be non-negative");
        }
        if (l > max_l_) {
            throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(max_l_ + 1),
                                        static_cast<std::size_t>(l));
        }
        for (const double exponent : s.alpha) {
            if (!(exponent > 0.0) || !std::isfinite(exponent)) {
                throw std::invalid_argument(
                    "libaoint::ThreeCenterOverlapEngine: shell exponents must be positive and finite");
            }
        }
        axis_modes[p] = detail::to_shell_axis_mode(l, s.contr[0].pure, convention);
    }

    engine::Overlap3cParams params;
    params.axis_modes = axis_modes;
    params.prescale = prescale_;
    engine::compute_overlap_3c(
        deriv_order_, cache.shells[0], cache.shells[1], cache.shells[2], params, out);
}

const std::vector<const double*>& ThreeCenterOverlapEngine::compute(
    const Shell& s1, const Shell& s2, const Shell& s3)
{
    const std::size_t n12 =
        detail::checked_mul(s1.size(), s2.size(), "libaoint::ThreeCenterOverlapEngine::compute");
    const std::size_t block =
        detail::checked_mul(n12, s3.size(), "libaoint::ThreeCenterOverlapEngine::compute");
    const std::size_t nsets = nderiv_sets();
    const std::size_t needed =
        detail::checked_mul(nsets, block, "libaoint::ThreeCenterOverlapEngine::compute");
    if (storage_.size() < needed) storage_.resize(needed);
    compute(s1, s2, s3, storage_.data());
    targets_.resize(nsets);
    for (std::size_t d = 0; d < nsets; ++d) {
        targets_[d] = storage_.data() + d * block;
    }
    return targets_;
}

}  // namespace libaoint
