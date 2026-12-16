// SPDX-License-Identifier: Apache-2.0

#include "libaoint/overlap_3c.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "initialize_internal.hpp"
#include "shell_screening_cache.hpp"
#include "workspace_internal.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace libaoint {

struct ThreeCenterOverlapEngine::Impl {
    int max_l = 0;
    int deriv_order = 0;
    double prescale = 1.0;
    CartesianShellNormalization cartesian_normalization = CartesianShellNormalization::standard;
    SHGShellOrdering solid_harmonics_ordering = SHGShellOrdering_Standard;
    std::vector<double> storage;
    std::vector<const double*> targets;

    Impl() = default;

    Impl(const Impl& other)
        : max_l(other.max_l),
          deriv_order(other.deriv_order),
          prescale(other.prescale),
          cartesian_normalization(other.cartesian_normalization),
          solid_harmonics_ordering(other.solid_harmonics_ordering),
          targets(other.targets.size(), nullptr)
    {
    }

    Impl& operator=(const Impl& other)
    {
        if (this != &other) {
            max_l = other.max_l;
            deriv_order = other.deriv_order;
            prescale = other.prescale;
            cartesian_normalization = other.cartesian_normalization;
            solid_harmonics_ordering = other.solid_harmonics_ordering;
            storage.clear();
            targets.assign(other.targets.size(), nullptr);
        }
        return *this;
    }

    Impl(Impl&&) noexcept = default;
    Impl& operator=(Impl&&) noexcept = default;

    detail::ShellConvention convention() const noexcept
    {
        return {
            cartesian_normalization == CartesianShellNormalization::uniform,
            solid_harmonics_ordering != SHGShellOrdering_Standard,
        };
    }
};

ThreeCenterOverlapEngine::Impl& ThreeCenterOverlapEngine::impl()
{
    if (!impl_) {
        throw std::logic_error(
            "libaoint::ThreeCenterOverlapEngine: operation on moved-from ThreeCenterOverlapEngine");
    }
    return *impl_;
}

const ThreeCenterOverlapEngine::Impl& ThreeCenterOverlapEngine::impl() const
{
    if (!impl_) {
        throw std::logic_error(
            "libaoint::ThreeCenterOverlapEngine: operation on moved-from ThreeCenterOverlapEngine");
    }
    return *impl_;
}

ThreeCenterOverlapEngine::ThreeCenterOverlapEngine(int max_l, int deriv_order)
    : impl_(std::make_unique<Impl>())
{
    if (deriv_order < 0 || deriv_order > LIBAOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: max_l must be non-negative");
    }
    const int limit = detail::overlap_3c_max_am(deriv_order);
    if (max_l > limit) {
        throw lmax_exceeded("overlap_3c", static_cast<std::size_t>(limit + 1),
                            static_cast<std::size_t>(max_l));
    }
    impl_->max_l = max_l;
    impl_->deriv_order = deriv_order;
    impl_->solid_harmonics_ordering = ::libaoint::solid_harmonics_ordering();
    impl_->targets.assign(detail::overlap_3c_set_count(deriv_order), nullptr);
}

ThreeCenterOverlapEngine::ThreeCenterOverlapEngine(const ThreeCenterOverlapEngine& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr)
{
}

ThreeCenterOverlapEngine::ThreeCenterOverlapEngine(ThreeCenterOverlapEngine&&) noexcept = default;

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::operator=(
    const ThreeCenterOverlapEngine& other)
{
    if (this != &other) {
        impl_ = other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr;
    }
    return *this;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::operator=(
    ThreeCenterOverlapEngine&&) noexcept = default;

ThreeCenterOverlapEngine::~ThreeCenterOverlapEngine() = default;

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::set(CartesianShellNormalization norm)
{
    detail::validate_cartesian_normalization(norm, "libaoint::ThreeCenterOverlapEngine::set");
    impl().cartesian_normalization = norm;
    return *this;
}

CartesianShellNormalization
ThreeCenterOverlapEngine::cartesian_shell_normalization() const noexcept
{
    return impl_ ? impl_->cartesian_normalization : CartesianShellNormalization::standard;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::set(SHGShellOrdering sho)
{
    detail::validate_shg_ordering(sho, "libaoint::ThreeCenterOverlapEngine::set");
    impl().solid_harmonics_ordering = sho;
    return *this;
}

SHGShellOrdering ThreeCenterOverlapEngine::solid_harmonics_ordering() const noexcept
{
    return impl_ ? impl_->solid_harmonics_ordering : SHGShellOrdering_Standard;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::prescale_by(double sc)
{
    if (!std::isfinite(sc)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine::prescale_by: scale factor must be finite");
    }
    impl().prescale = sc;
    return *this;
}

double ThreeCenterOverlapEngine::prescaled_by() const noexcept
{
    return impl_ ? impl_->prescale : 1.0;
}

ThreeCenterOverlapEngine& ThreeCenterOverlapEngine::set_max_l(std::size_t L)
{
    auto& st = impl();
    if (L > static_cast<std::size_t>(st.max_l)) {
        const auto limit = static_cast<std::size_t>(detail::overlap_3c_max_am(st.deriv_order));
        if (L > limit) {
            throw lmax_exceeded("overlap_3c", limit + 1, L);
        }
        st.max_l = static_cast<int>(L);
    }
    return *this;
}

std::size_t ThreeCenterOverlapEngine::max_l() const noexcept
{
    return impl_ ? static_cast<std::size_t>(impl_->max_l) : 0u;
}

int ThreeCenterOverlapEngine::deriv_order() const noexcept
{
    return impl_ ? impl_->deriv_order : 0;
}

std::size_t ThreeCenterOverlapEngine::nderiv_sets() const
{
    return detail::overlap_3c_set_count(impl().deriv_order);
}

const std::vector<const double*>& ThreeCenterOverlapEngine::results() const
{
    return impl().targets;
}

void ThreeCenterOverlapEngine::compute(const Shell& s1, const Shell& s2, const Shell& s3,
                                       double* out) const
{
    const auto& st = impl();
    if (!std::isfinite(st.prescale)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: prescale must be finite");
    }
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: output pointer must not be null");
    }

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    const auto axis_modes = detail::convert_extension_shells<3>(
        {&s1, &s2, &s3}, cache.shells.data(), st.max_l, st.convention(),
        "overlap_3c", "libaoint::ThreeCenterOverlapEngine");

    detail::evaluate_overlap_3c_triplet(
        st.deriv_order, cache.shells[0], cache.shells[1], cache.shells[2],
        axis_modes, st.prescale, out);
}

void ThreeCenterOverlapEngine::compute(const Shell& s1, const Shell& s2, const Shell& s3,
                                       double* out, Workspace& ws) const
{
    const auto& st = impl();
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (!std::isfinite(st.prescale)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: prescale must be finite");
    }
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: output pointer must not be null");
    }

    const auto axis_modes = detail::convert_extension_shells<3>(
        {&s1, &s2, &s3}, ws_impl.converted_shells.data(), st.max_l, st.convention(),
        "overlap_3c", "libaoint::ThreeCenterOverlapEngine");

    detail::evaluate_overlap_3c_triplet(
        st.deriv_order,
        ws_impl.converted_shells[0],
        ws_impl.converted_shells[1],
        ws_impl.converted_shells[2],
        axis_modes, st.prescale, out);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx, int i, int j, int k, double* out) const
{
    compute(ctx, i, ctx, j, ctx, k, out);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx, int i, int j, int k, double* out, Workspace& ws) const
{
    compute(ctx, i, ctx, j, ctx, k, out, ws);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx1, int i,
    const BasisContext& ctx2, int j,
    const BasisContext& ctx3, int k,
    double* out) const
{
    const auto& st = impl();
    if (!std::isfinite(st.prescale)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: prescale must be finite");
    }
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: output pointer must not be null");
    }

    const auto& c1 = detail::impl_of(ctx1);
    const auto& c2 = detail::impl_of(ctx2);
    const auto& c3 = detail::impl_of(ctx3);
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
    if (sh1.l > st.max_l) {
        throw lmax_exceeded("overlap_3c", static_cast<std::size_t>(st.max_l + 1),
                            static_cast<std::size_t>(sh1.l));
    }
    if (sh2.l > st.max_l) {
        throw lmax_exceeded("overlap_3c", static_cast<std::size_t>(st.max_l + 1),
                            static_cast<std::size_t>(sh2.l));
    }
    if (sh3.l > st.max_l) {
        throw lmax_exceeded("overlap_3c", static_cast<std::size_t>(st.max_l + 1),
                            static_cast<std::size_t>(sh3.l));
    }

    const detail::ShellConvention conv = st.convention();
    const std::array<engine::ShellAxisMode, 3> axis_modes{
        detail::to_shell_axis_mode(sh1.l, c1.shells[i1].contr[0].pure, conv),
        detail::to_shell_axis_mode(sh2.l, c2.shells[i2].contr[0].pure, conv),
        detail::to_shell_axis_mode(sh3.l, c3.shells[i3].contr[0].pure, conv),
    };
    detail::evaluate_overlap_3c_triplet(
        st.deriv_order, sh1, sh2, sh3, axis_modes, st.prescale, out);
}

void ThreeCenterOverlapEngine::compute(
    const BasisContext& ctx1, int i,
    const BasisContext& ctx2, int j,
    const BasisContext& ctx3, int k,
    double* out,
    Workspace& ws) const
{
    const engine::ScratchScope scratch_scope(detail::impl_of(ws).engine_scratch);
    compute(ctx1, i, ctx2, j, ctx3, k, out);
}

const std::vector<const double*>& ThreeCenterOverlapEngine::compute(
    const Shell& s1, const Shell& s2, const Shell& s3)
{
    auto& st = impl();
    if (!std::isfinite(st.prescale)) {
        throw std::invalid_argument(
            "libaoint::ThreeCenterOverlapEngine: prescale must be finite");
    }
    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    const auto axis_modes = detail::convert_extension_shells<3>(
        {&s1, &s2, &s3}, cache.shells.data(), st.max_l, st.convention(),
        "overlap_3c", "libaoint::ThreeCenterOverlapEngine");

    const std::size_t n12 =
        detail::checked_mul(s1.size(), s2.size(), "libaoint::ThreeCenterOverlapEngine::compute");
    const std::size_t block =
        detail::checked_mul(n12, s3.size(), "libaoint::ThreeCenterOverlapEngine::compute");
    const std::size_t nsets = detail::overlap_3c_set_count(st.deriv_order);
    const std::size_t needed =
        detail::checked_mul(nsets, block, "libaoint::ThreeCenterOverlapEngine::compute");
    if (st.storage.size() < needed) st.storage.resize(needed);
    detail::evaluate_overlap_3c_triplet(
        st.deriv_order, cache.shells[0], cache.shells[1], cache.shells[2],
        axis_modes, st.prescale, st.storage.data());
    st.targets.resize(nsets);
    for (std::size_t d = 0; d < nsets; ++d) {
        st.targets[d] = st.storage.data() + d * block;
    }
    return st.targets;
}

}  // namespace libaoint
