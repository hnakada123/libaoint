// SPDX-License-Identifier: Apache-2.0

#include "libaoint/overlap_3c.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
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
        detail::validate_public_shell(
            s,
            /*require_positive_exponents=*/true,
            /*require_nonempty=*/false,
            "libaoint::ThreeCenterOverlapEngine");
        const auto& c = s.contr[0];
        const int l = c.l;
        if (l > max_l_) {
            throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(max_l_ + 1),
                                        static_cast<std::size_t>(l));
        }
        auto& dst_sh = cache.shells[p];
        dst_sh.l = l;
        dst_sh.center = s.O;
        const std::size_t nprim = s.alpha.size();
        dst_sh.primitives.resize(nprim);
        for (std::size_t k = 0; k < nprim; ++k) {
            dst_sh.primitives[k].exponent = s.alpha[k];
            dst_sh.primitives[k].coefficient = c.coeff[k];
        }
        axis_modes[p] = detail::to_shell_axis_mode(l, c.pure, convention);
    }

    engine::Overlap3cParams params;
    params.axis_modes = axis_modes;
    params.prescale = prescale_;
    engine::compute_overlap_3c_validated(
        deriv_order_, cache.shells[0], cache.shells[1], cache.shells[2], params, out);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx, int i, int j, int k, double* out) const
{
    compute(ctx, i, ctx, j, ctx, k, out);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx1, int i,
    const BasisContext& ctx2, int j,
    const BasisContext& ctx3, int k,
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

    const auto& c1 = ctx1.impl();
    const auto& c2 = ctx2.impl();
    const auto& c3 = ctx3.impl();
    if (i < 0 || static_cast<std::size_t>(i) >= c1.engine_shells.size() ||
        j < 0 || static_cast<std::size_t>(j) >= c2.engine_shells.size() ||
        k < 0 || static_cast<std::size_t>(k) >= c3.engine_shells.size()) {
        throw std::out_of_range(
            "libaoint::ThreeCenterOverlapEngine::compute: shell index out of range");
    }

    const auto i1 = static_cast<std::size_t>(i);
    const auto i2 = static_cast<std::size_t>(j);
    const auto i3 = static_cast<std::size_t>(k);
    const auto& sh1 = c1.engine_shells[i1];
    const auto& sh2 = c2.engine_shells[i2];
    const auto& sh3 = c3.engine_shells[i3];
    if (sh1.l > max_l_) {
        throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(max_l_ + 1),
                                    static_cast<std::size_t>(sh1.l));
    }
    if (sh2.l > max_l_) {
        throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(max_l_ + 1),
                                    static_cast<std::size_t>(sh2.l));
    }
    if (sh3.l > max_l_) {
        throw Engine::lmax_exceeded("overlap_3c", static_cast<std::size_t>(max_l_ + 1),
                                    static_cast<std::size_t>(sh3.l));
    }

    const detail::ShellConvention convention{
        cartesian_normalization_ == CartesianShellNormalization::uniform,
        solid_harmonics_ordering_ != SHGShellOrdering_Standard};
    engine::Overlap3cParams params;
    params.axis_modes = {
        detail::to_shell_axis_mode(sh1.l, c1.shells[i1].contr[0].pure, convention),
        detail::to_shell_axis_mode(sh2.l, c2.shells[i2].contr[0].pure, convention),
        detail::to_shell_axis_mode(sh3.l, c3.shells[i3].contr[0].pure, convention),
    };
    params.prescale = prescale_;
    engine::compute_overlap_3c_validated(deriv_order_, sh1, sh2, sh3, params, out);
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
