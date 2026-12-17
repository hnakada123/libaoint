// SPDX-License-Identifier: Apache-2.0

#include "libaoint/grid_potential.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "initialize_internal.hpp"
#include "shell_screening_cache.hpp"
#include "workspace_internal.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace libaoint {

struct GridPotentialEngine::Impl {
    int max_l = 0;
    int deriv_order = 0;
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega = 0.0;
    double prescale = 1.0;
    CartesianShellNormalization cartesian_normalization = CartesianShellNormalization::standard;
    SHGShellOrdering solid_harmonics_ordering = SHGShellOrdering_Standard;
    std::vector<double> storage;

    detail::ShellConvention convention() const noexcept
    {
        return {
            cartesian_normalization == CartesianShellNormalization::uniform,
            solid_harmonics_ordering != SHGShellOrdering_Standard,
        };
    }
};

namespace {

void check_grid_args(
    double prescale,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const double* out,
    std::size_t s1_size,
    std::size_t s2_size,
    std::size_t nsets)
{
    if (!std::isfinite(prescale)) {
        throw std::invalid_argument("libaoint::GridPotentialEngine: prescale must be finite");
    }
    if (ngrids > 0 && (grids == nullptr || out == nullptr)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: grids and output pointers must not be null when ngrids > 0");
    }
    const std::size_t block =
        detail::checked_mul(s1_size, s2_size, "libaoint::GridPotentialEngine::compute");
    const std::size_t sets_x_grids =
        detail::checked_mul(nsets, ngrids, "libaoint::GridPotentialEngine::compute");
    (void)detail::checked_mul(sets_x_grids, block, "libaoint::GridPotentialEngine::compute");
}

}  // namespace

GridPotentialEngine::Impl& GridPotentialEngine::impl()
{
    if (!impl_) {
        throw std::logic_error(
            "libaoint::GridPotentialEngine: operation on moved-from GridPotentialEngine");
    }
    return *impl_;
}

const GridPotentialEngine::Impl& GridPotentialEngine::impl() const
{
    if (!impl_) {
        throw std::logic_error(
            "libaoint::GridPotentialEngine: operation on moved-from GridPotentialEngine");
    }
    return *impl_;
}

GridPotentialEngine::GridPotentialEngine(int max_l, int deriv_order)
    : impl_(std::make_unique<Impl>())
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
        throw lmax_exceeded("grid_potential", static_cast<std::size_t>(limit + 1),
                            static_cast<std::size_t>(max_l));
    }
    impl_->max_l = max_l;
    impl_->deriv_order = deriv_order;
    impl_->solid_harmonics_ordering = ::libaoint::solid_harmonics_ordering();
}

GridPotentialEngine::GridPotentialEngine(const GridPotentialEngine& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr)
{
}

GridPotentialEngine::GridPotentialEngine(GridPotentialEngine&&) noexcept = default;

GridPotentialEngine& GridPotentialEngine::operator=(const GridPotentialEngine& other)
{
    if (this != &other) {
        impl_ = other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr;
    }
    return *this;
}

GridPotentialEngine& GridPotentialEngine::operator=(GridPotentialEngine&&) noexcept = default;
GridPotentialEngine::~GridPotentialEngine() = default;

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
    auto& st = impl();
    if (!std::isfinite(full_scale) || !std::isfinite(erf_scale) || std::isnan(omega)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: attenuation parameters must be valid numbers");
    }
    detail::normalize_attenuation(full_scale, erf_scale, omega);
    if (!std::isfinite(full_scale) || !std::isfinite(erf_scale)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: combined attenuation scale overflowed");
    }
    st.full_scale = full_scale;
    st.erf_scale = erf_scale;
    st.omega = omega;
    return *this;
}

double GridPotentialEngine::full_scale() const noexcept
{
    return impl_ ? impl_->full_scale : 1.0;
}

double GridPotentialEngine::erf_scale() const noexcept
{
    return impl_ ? impl_->erf_scale : 0.0;
}

double GridPotentialEngine::omega() const noexcept
{
    return impl_ ? impl_->omega : 0.0;
}

GridPotentialEngine& GridPotentialEngine::set(CartesianShellNormalization norm)
{
    detail::validate_cartesian_normalization(norm, "libaoint::GridPotentialEngine::set");
    impl().cartesian_normalization = norm;
    return *this;
}

CartesianShellNormalization GridPotentialEngine::cartesian_shell_normalization() const noexcept
{
    return impl_ ? impl_->cartesian_normalization : CartesianShellNormalization::standard;
}

GridPotentialEngine& GridPotentialEngine::set(SHGShellOrdering sho)
{
    detail::validate_shg_ordering(sho, "libaoint::GridPotentialEngine::set");
    impl().solid_harmonics_ordering = sho;
    return *this;
}

SHGShellOrdering GridPotentialEngine::solid_harmonics_ordering() const noexcept
{
    return impl_ ? impl_->solid_harmonics_ordering : SHGShellOrdering_Standard;
}

GridPotentialEngine& GridPotentialEngine::prescale_by(double sc)
{
    if (!std::isfinite(sc)) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine::prescale_by: scale factor must be finite");
    }
    impl().prescale = sc;
    return *this;
}

double GridPotentialEngine::prescaled_by() const noexcept
{
    return impl_ ? impl_->prescale : 1.0;
}

GridPotentialEngine& GridPotentialEngine::set_max_l(std::size_t L)
{
    auto& st = impl();
    if (L > static_cast<std::size_t>(st.max_l)) {
        const auto limit = static_cast<std::size_t>(max_am(st.deriv_order));
        if (L > limit) {
            throw lmax_exceeded("grid_potential", limit + 1, L);
        }
        st.max_l = static_cast<int>(L);
    }
    return *this;
}

std::size_t GridPotentialEngine::max_l() const noexcept
{
    return impl_ ? static_cast<std::size_t>(impl_->max_l) : 0u;
}

int GridPotentialEngine::deriv_order() const noexcept
{
    return impl_ ? impl_->deriv_order : 0;
}

std::size_t GridPotentialEngine::nderiv_sets() const
{
    return detail::grid_potential_set_count(impl().deriv_order);
}

void GridPotentialEngine::compute(const Shell& s1, const Shell& s2,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out) const
{
    const auto& st = impl();
    check_grid_args(
        st.prescale, grids, ngrids, out, s1.size(), s2.size(),
        detail::grid_potential_set_count(st.deriv_order));

    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    const auto axis_modes = detail::convert_extension_shells<2>(
        {&s1, &s2}, cache.shells.data(), st.max_l, st.convention(),
        "grid_potential", "libaoint::GridPotentialEngine");

    detail::evaluate_grid_potential_pair(
        st.deriv_order, cache.shells[0], cache.shells[1], grids, ngrids,
        st.full_scale, st.erf_scale, st.omega, axis_modes, st.prescale, out);
}

void GridPotentialEngine::compute(const Shell& s1, const Shell& s2,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out, Workspace& ws) const
{
    const auto& st = impl();
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    check_grid_args(
        st.prescale, grids, ngrids, out, s1.size(), s2.size(),
        detail::grid_potential_set_count(st.deriv_order));

    const auto axis_modes = detail::convert_extension_shells<2>(
        {&s1, &s2}, ws_impl.converted_shells.data(), st.max_l, st.convention(),
        "grid_potential", "libaoint::GridPotentialEngine");

    detail::evaluate_grid_potential_pair(
        st.deriv_order, ws_impl.converted_shells[0], ws_impl.converted_shells[1],
        grids, ngrids, st.full_scale, st.erf_scale, st.omega, axis_modes, st.prescale, out);
}

void GridPotentialEngine::compute(const BasisContext& ctx, int i, int j,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out) const
{
    compute(ctx, i, ctx, j, grids, ngrids, out);
}

void GridPotentialEngine::compute(const BasisContext& ctx, int i, int j,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out, Workspace& ws) const
{
    compute(ctx, i, ctx, j, grids, ngrids, out, ws);
}

void GridPotentialEngine::compute(const BasisContext& bra_ctx, int i,
                                  const BasisContext& ket_ctx, int j,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out) const
{
    const auto& st = impl();
    const auto& c1 = detail::impl_of(bra_ctx);
    const auto& c2 = detail::impl_of(ket_ctx);
    if (i < 0 || static_cast<std::size_t>(i) >= c1.engine_shells.size() ||
        j < 0 || static_cast<std::size_t>(j) >= c2.engine_shells.size()) {
        throw std::out_of_range(
            "libaoint::GridPotentialEngine::compute: shell index out of range");
    }
    const auto i1 = static_cast<std::size_t>(i);
    const auto i2 = static_cast<std::size_t>(j);
    check_grid_args(
        st.prescale, grids, ngrids, out, c1.shell_sizes[i1], c2.shell_sizes[i2],
        detail::grid_potential_set_count(st.deriv_order));

    const auto& sh1 = c1.engine_shells[i1];
    const auto& sh2 = c2.engine_shells[i2];
    if (sh1.l > st.max_l) {
        throw lmax_exceeded("grid_potential", static_cast<std::size_t>(st.max_l + 1),
                            static_cast<std::size_t>(sh1.l));
    }
    if (sh2.l > st.max_l) {
        throw lmax_exceeded("grid_potential", static_cast<std::size_t>(st.max_l + 1),
                            static_cast<std::size_t>(sh2.l));
    }
    const detail::ShellConvention conv = st.convention();
    const std::array<engine::ShellAxisMode, 2> axis_modes{
        detail::to_shell_axis_mode(sh1.l, c1.shells[i1].contr[0].pure, conv),
        detail::to_shell_axis_mode(sh2.l, c2.shells[i2].contr[0].pure, conv),
    };
    detail::evaluate_grid_potential_pair(
        st.deriv_order, sh1, sh2, grids, ngrids,
        st.full_scale, st.erf_scale, st.omega, axis_modes, st.prescale, out);
}

void GridPotentialEngine::compute(const BasisContext& bra_ctx, int i,
                                  const BasisContext& ket_ctx, int j,
                                  const std::array<double, 3>* grids, std::size_t ngrids,
                                  double* out, Workspace& ws) const
{
    const engine::ScratchScope scratch_scope(detail::impl_of(ws).engine_scratch);
    compute(bra_ctx, i, ket_ctx, j, grids, ngrids, out);
}

const std::vector<double>& GridPotentialEngine::compute(
    const Shell& s1, const Shell& s2,
    const std::array<double, 3>* grids, std::size_t ngrids)
{
    auto& st = impl();
    if (!std::isfinite(st.prescale)) {
        throw std::invalid_argument("libaoint::GridPotentialEngine: prescale must be finite");
    }
    if (ngrids > 0 && grids == nullptr) {
        throw std::invalid_argument(
            "libaoint::GridPotentialEngine: grids pointer must not be null when ngrids > 0");
    }
    detail::EngineThreadCache& cache = detail::engine_thread_cache();
    const auto axis_modes = detail::convert_extension_shells<2>(
        {&s1, &s2}, cache.shells.data(), st.max_l, st.convention(),
        "grid_potential", "libaoint::GridPotentialEngine");

    const std::size_t block =
        detail::checked_mul(s1.size(), s2.size(), "libaoint::GridPotentialEngine::compute");
    const std::size_t sets_x_grids = detail::checked_mul(
        detail::grid_potential_set_count(st.deriv_order), ngrids,
        "libaoint::GridPotentialEngine::compute");
    const std::size_t needed =
        detail::checked_mul(sets_x_grids, block, "libaoint::GridPotentialEngine::compute");
    st.storage.resize(needed);
    if (ngrids > 0) {
        detail::evaluate_grid_potential_pair(
            st.deriv_order, cache.shells[0], cache.shells[1], grids, ngrids,
            st.full_scale, st.erf_scale, st.omega, axis_modes, st.prescale, st.storage.data());
    }
    return st.storage;
}

}  // namespace libaoint
