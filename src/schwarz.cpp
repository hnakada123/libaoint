// SPDX-License-Identifier: Apache-2.0

#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"
#include "engine_params.hpp"
#include "initialize_internal.hpp"
#include "schwarz_internal.hpp"

#include "engine/engine_scratch.hpp"
#include "engine/schwarz_diag.hpp"
#include "engine/two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint {

namespace {

using detail::PairDeriv1Norms;
using detail::tri3_index;
using detail::tri6_index;

inline double upper_sqrt(double val) noexcept
{
    if (!(val > 0.0)) return 0.0;
    double s = std::sqrt(val);
    if (s * s < val) {
        s = std::nextafter(s, std::numeric_limits<double>::infinity());
    }
    return s;
}

bool is_psd_two_body_kernel(
    Operator oper,
    const detail::OperatorParamSlot& slot)
{
    switch (oper) {
    case Operator::coulomb:
    case Operator::delta:
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
    case Operator::erfx_coulomb:
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
        break;
    default:
        return false;
    }

    if (!detail::validate_operator_params(
            oper, slot, /*prescale=*/1.0, /*check_values=*/true, "libaoint::SchwarzBounds")) {
        return false;
    }

    if (oper == Operator::erfx_coulomb) {
        const auto tr = slot.triple();
        const double w = tr[0];
        const double lam = tr[1];
        const double sig = tr[2];
        if (w == 0.0 || std::isinf(w)) return true;
        const double full = sig;
        const double erf_s = (w >= 0.0) ? (lam - sig) : (sig - lam);
        const double lim_inf = full;
        const double lim_zero = full + erf_s;
        return (lim_inf >= 0.0 && lim_zero >= 0.0) ||
               (lim_inf <= 0.0 && lim_zero <= 0.0);
    }
    if (oper == Operator::cgtg || oper == Operator::cgtg_x_coulomb) {
        bool has_pos = false, has_neg = false;
        for (const auto& g : slot.geminal()) {
            if (g.second > 0.0) has_pos = true;
            if (g.second < 0.0) has_neg = true;
        }
        return !(has_pos && has_neg);
    }
    return true;
}

}  // namespace

namespace detail {

bool is_psd_two_body_operator_slot(
    Operator oper,
    const OperatorParamSlot& slot)
{
    return is_psd_two_body_kernel(oper, slot);
}

std::unique_ptr<SchwarzBounds> try_make_schwarz_bounds_from_slot(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    Operator oper,
    int max_deriv_order,
    const OperatorParamSlot& slot,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_ordering)
{
    if (max_deriv_order < 0 || max_deriv_order > 2) return nullptr;
    if (!is_psd_two_body_kernel(oper, slot)) return nullptr;
    if (!obs_basis.empty() && obs_basis.max_l() > max_am(max_deriv_order)) {
        return nullptr;
    }
    if (!aux_basis.empty() && aux_basis.max_l() > max_am_fitting(0)) {
        return nullptr;
    }
    return InternalAccess::make_unique_private<SchwarzBounds>(
        obs_basis, aux_basis, oper, max_deriv_order,
        slot, /*apply_defaults=*/false, cart_norm, shg_ordering);
}

}  // namespace detail

bool SchwarzBounds::supports_operator(Operator oper, const any& params)
{
    detail::OperatorParamSlot slot;
    if (params.has_value()) {
        slot.store_any(params);
    }
    slot.apply_defaults_if_empty(oper);
    return is_psd_two_body_kernel(oper, slot);
}

namespace {

void build_orbital_bounds_d0(
    SchwarzImpl& impl,
    const detail::BasisContextImpl& b_impl,
    const engine::QuartetConfig& base_cfg,
    const std::vector<engine::ShellAxisMode>& modes)
{
    const int nsh = impl.basis.nshells();
    std::vector<double> self_buf(
        impl.basis.max_shell_size() * impl.basis.max_shell_size() *
        impl.basis.max_shell_size() * impl.basis.max_shell_size());

    for (int i = 0; i < nsh; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const auto& shi = b_impl.engine_shells[si];
        for (int j = 0; j <= i; ++j) {
            const auto sj = static_cast<std::size_t>(j);
            const auto& shj = b_impl.engine_shells[sj];
            const double max_diag = engine::compute_self_quartet_max_diag(
                base_cfg, shi, modes[si], shj, modes[sj], self_buf);
            if (!std::isfinite(max_diag)) {
                throw std::overflow_error(
                    "libaoint::SchwarzBounds: diagonal self-bound overflowed");
            }
            impl.pairs_sqrt_d0[impl.tri_index(i, j)] = upper_sqrt(max_diag);
            impl.emax = std::max(impl.emax, max_diag);
        }
    }
}

void build_orbital_bounds_d1(
    SchwarzImpl& impl,
    const detail::BasisContextImpl& b_impl,
    const engine::QuartetConfig& base_cfg,
    const std::vector<engine::ShellAxisMode>& modes,
    const std::vector<const engine::ShellDerivBasis*>& deriv_bases)
{
    const int nsh = impl.basis.nshells();
    engine::SinglePairDerivWork dwork;
    for (int i = 0; i < nsh; ++i) {
        const auto si = static_cast<std::size_t>(i);
        for (int j = 0; j <= i; ++j) {
            const auto sj = static_cast<std::size_t>(j);
            const std::size_t ij = impl.tri_index(i, j);
            auto& rec = impl.pairs_sqrt_d1[ij];
            const auto d_first = engine::compute_exact_single_deriv_pair_bounds(
                base_cfg,
                b_impl.engine_shells[si], *deriv_bases[si],
                b_impl.engine_shells[sj], modes[sj],
                dwork);
            const auto d_second =
                (i == j)
                    ? d_first
                    : engine::compute_exact_single_deriv_pair_bounds(
                          base_cfg,
                          b_impl.engine_shells[sj], *deriv_bases[sj],
                          b_impl.engine_shells[si], modes[si],
                          dwork);
            double max_sd1 = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                const auto u = static_cast<std::size_t>(ax);
                if (!std::isfinite(d_first[u]) || !std::isfinite(d_second[u])) {
                    throw std::overflow_error(
                        "libaoint::SchwarzBounds: 1st-derivative diagonal bound overflowed");
                }
                rec.sqrt_d_first[u] = upper_sqrt(d_first[u]);
                rec.sqrt_d_second[u] = upper_sqrt(d_second[u]);
                max_sd1 = std::max({max_sd1, rec.sqrt_d_first[u], rec.sqrt_d_second[u]});
                impl.dmax = std::max({impl.dmax, d_first[u], d_second[u]});
            }
            impl.pair_max_sqrt_d1[ij] = max_sd1;
        }
    }
}

void build_orbital_bounds_d2(
    SchwarzImpl& impl,
    const detail::BasisContextImpl& b_impl,
    const engine::QuartetConfig& base_cfg,
    const std::vector<engine::ShellAxisMode>& modes,
    const std::vector<const engine::ShellDerivBasis*>& deriv_bases)
{
    const int nsh = impl.basis.nshells();
    std::vector<const engine::ShellDeriv2Basis*> deriv2_bases(static_cast<std::size_t>(nsh));
    for (int i = 0; i < nsh; ++i) {
        const auto si = static_cast<std::size_t>(i);
        deriv2_bases[si] =
            &engine::shell_deriv2_basis(b_impl.engine_shells[si].l, modes[si]);
    }

    engine::SameShellDeriv2PairWork swork;
    engine::CrossShellDeriv2PairWork cwork;
    for (int i = 0; i < nsh; ++i) {
        const auto si = static_cast<std::size_t>(i);
        for (int j = 0; j <= i; ++j) {
            const auto sj = static_cast<std::size_t>(j);
            const std::size_t ij = impl.tri_index(i, j);

            const auto aa = engine::compute_exact_same_shell_deriv2_pair_bounds(
                base_cfg,
                b_impl.engine_shells[si], *deriv2_bases[si],
                b_impl.engine_shells[sj], modes[sj],
                swork);
            const auto bb =
                (i == j)
                    ? aa
                    : engine::compute_exact_same_shell_deriv2_pair_bounds(
                          base_cfg,
                          b_impl.engine_shells[sj], *deriv2_bases[sj],
                          b_impl.engine_shells[si], modes[si],
                          swork);
            const auto ab = engine::compute_exact_cross_deriv2_pair_bounds(
                base_cfg,
                b_impl.engine_shells[si], *deriv_bases[si],
                b_impl.engine_shells[sj], *deriv_bases[sj],
                cwork);

            std::array<double, 21> h{};
            auto& sh = impl.pairs_sqrt_d2[ij];
            for (int u = 0; u < 3; ++u) {
                for (int v = u; v < 3; ++v) {
                    const std::size_t t3 = tri3_index(u, v);
                    h[tri6_index(u, v)] = aa[t3];
                    h[tri6_index(3 + u, 3 + v)] = bb[t3];
                }
                for (int v = 0; v < 3; ++v) {
                    h[tri6_index(u, 3 + v)] = ab[static_cast<std::size_t>(u * 3 + v)];
                }
            }

            double max_sd2 = 0.0;
            for (std::size_t t = 0; t < 21; ++t) {
                if (!std::isfinite(h[t])) {
                    throw std::overflow_error(
                        "libaoint::SchwarzBounds: 2nd-derivative diagonal bound overflowed");
                }
                sh[t] = upper_sqrt(h[t]);
                max_sd2 = std::max(max_sd2, sh[t]);
                impl.hmax = std::max(impl.hmax, h[t]);
            }
            impl.pair_max_sqrt_d2[ij] = max_sd2;
        }
    }
}

void build_aux_bounds(
    SchwarzImpl& impl,
    const engine::QuartetConfig& base_cfg,
    const detail::ShellConvention& conv)
{
    const auto& aux_basis = impl.aux_basis;
    const auto& a_impl = detail::impl_of(aux_basis);
    const int naux = aux_basis.nshells();
    const auto unaux = static_cast<std::size_t>(naux);
    impl.aux_sqrt_d0.assign(unaux, 0.0);
    impl.aux_has_deriv1 =
        (impl.max_deriv_order >= 1 && aux_basis.max_l() <= max_am_fitting(1));
    impl.aux_has_deriv2 =
        (impl.max_deriv_order >= 2 && aux_basis.max_l() <= max_am_fitting(2));
    if (impl.aux_has_deriv2) {
        a_impl.ensure_shifted_shells(2);
    } else if (impl.aux_has_deriv1) {
        a_impl.ensure_shifted_shells(1);
    }
    if (impl.aux_has_deriv1) {
        impl.aux_sqrt_d1.assign(unaux, std::array<double, 3>{{0.0, 0.0, 0.0}});
        impl.aux_max_sqrt_d1.assign(unaux, 0.0);
    }
    if (impl.aux_has_deriv2) {
        impl.aux_sqrt_d2.assign(unaux, std::array<double, 6>{});
        impl.aux_max_sqrt_d2.assign(unaux, 0.0);
    }
    if (impl.baked.zero_two_body) return;

    std::vector<double> aux_buf(
        aux_basis.max_shell_size() * aux_basis.max_shell_size());
    engine::md_eri::Shell unit;
    detail::make_unit_shell({0.0, 0.0, 0.0}, unit);

    engine::SinglePairDerivWork aux_d1_work;
    engine::SameShellDeriv2PairWork aux_d2_work;

    for (int p = 0; p < naux; ++p) {
        const auto sp = static_cast<std::size_t>(p);
        const auto& shp = a_impl.engine_shells[sp];
        const auto& c = a_impl.shells[sp].contr[0];
        const auto mode_p = detail::to_shell_axis_mode(c.l, c.pure, conv);
        unit.center = shp.center;

        const double max_diag = engine::compute_self_quartet_max_diag(
            base_cfg, shp, mode_p, unit,
            engine::ShellAxisMode::uniform_cartesian, aux_buf);
        if (!std::isfinite(max_diag)) {
            throw std::overflow_error(
                "libaoint::SchwarzBounds: auxiliary diagonal self-bound overflowed");
        }
        impl.aux_sqrt_d0[sp] = upper_sqrt(max_diag);

        if (impl.aux_has_deriv1) {
            const auto& db1 = engine::shell_deriv_basis(shp.l, mode_p);
            const auto d1 = engine::compute_exact_single_deriv_pair_bounds(
                base_cfg, shp, db1, unit,
                engine::ShellAxisMode::uniform_cartesian, aux_d1_work);
            double m1 = 0.0;
            for (std::size_t u = 0; u < 3; ++u) {
                if (!std::isfinite(d1[u])) {
                    throw std::overflow_error(
                        "libaoint::SchwarzBounds: auxiliary 1st-derivative bound overflowed");
                }
                const double s1 = upper_sqrt(d1[u]);
                impl.aux_sqrt_d1[sp][u] = s1;
                m1 = std::max(m1, s1);
            }
            impl.aux_max_sqrt_d1[sp] = m1;
        }

        if (impl.aux_has_deriv2) {
            const auto& db2 = engine::shell_deriv2_basis(shp.l, mode_p);
            const auto d2 = engine::compute_exact_same_shell_deriv2_pair_bounds(
                base_cfg, shp, db2, unit,
                engine::ShellAxisMode::uniform_cartesian, aux_d2_work);
            double m2 = 0.0;
            for (std::size_t t = 0; t < 6; ++t) {
                if (!std::isfinite(d2[t])) {
                    throw std::overflow_error(
                        "libaoint::SchwarzBounds: auxiliary 2nd-derivative bound overflowed");
                }
                const double s2 = upper_sqrt(d2[t]);
                impl.aux_sqrt_d2[sp][t] = s2;
                m2 = std::max(m2, s2);
            }
            impl.aux_max_sqrt_d2[sp] = m2;
        }
    }
}

}  // namespace

SchwarzBounds::SchwarzBounds(
    const BasisContext& basis,
    const BasisContext& aux_basis,
    Operator oper,
    int max_deriv_order,
    detail::OperatorParamSlot params,
    bool apply_defaults,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_ordering)
{
    if (max_deriv_order < 0 || max_deriv_order > 2) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: max_deriv_order must be 0, 1, or 2");
    }
    detail::validate_cartesian_normalization(cart_norm, "libaoint::SchwarzBounds");
    detail::validate_shg_ordering(shg_ordering, "libaoint::SchwarzBounds");
    if (apply_defaults || params.is_empty()) {
        params.apply_defaults_if_empty(oper);
    }
    if (!is_psd_two_body_kernel(oper, params)) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: operator / parameters do not define a definite "
            "Cauchy-Schwarz kernel");
    }

    if (!basis.empty()) {
        const int limit = max_am(max_deriv_order);
        if (basis.max_l() > limit) {
            detail::throw_lmax_exceeded(oper, BraKet::xx_xx, max_deriv_order,
                                        static_cast<std::size_t>(limit),
                                        static_cast<std::size_t>(basis.max_l()));
        }
    }
    if (!aux_basis.empty()) {
        const int fit_limit = max_am_fitting(0);
        if (aux_basis.max_l() > fit_limit) {
            detail::throw_lmax_exceeded(oper, BraKet::xs_xs, 0,
                                        static_cast<std::size_t>(fit_limit),
                                        static_cast<std::size_t>(aux_basis.max_l()));
        }
    }

    auto impl = std::make_shared<Impl>();
    impl->basis = basis;
    impl->aux_basis = aux_basis;
    impl->oper = oper;
    impl->max_deriv_order = max_deriv_order;
    impl->cartesian_norm = cart_norm;
    impl->shg_ordering = shg_ordering;

    const detail::ShellConvention conv =
        detail::to_shell_convention(cart_norm, shg_ordering);

    impl->baked.bake(oper, params, /*precision=*/0.0, /*prescale=*/1.0, "libaoint::SchwarzBounds");
    impl->baked.ensure_ready();
    const engine::QuartetConfig base_cfg = impl->baked.make_quartet_config(
        {
            engine::ShellAxisMode::uniform_cartesian,
            engine::ShellAxisMode::uniform_cartesian,
            engine::ShellAxisMode::uniform_cartesian,
            engine::ShellAxisMode::uniform_cartesian,
        },
        /*precision_override=*/0.0);

    const auto& b_impl = detail::impl_of(basis);
    b_impl.ensure_shifted_shells(max_deriv_order);
    const int nsh = basis.nshells();
    const std::size_t npair =
        detail::checked_mul(static_cast<std::size_t>(nsh),
                            static_cast<std::size_t>(nsh) + 1u,
                            "libaoint::SchwarzBounds") / 2;
    impl->pairs_sqrt_d0.assign(npair, 0.0);
    if (max_deriv_order >= 1) {
        impl->pairs_sqrt_d1.resize(npair);
        impl->pair_max_sqrt_d1.assign(npair, 0.0);
    }
    if (max_deriv_order >= 2) {
        impl->pairs_sqrt_d2.resize(npair);
        impl->pair_max_sqrt_d2.assign(npair, 0.0);
    }

    std::vector<engine::ShellAxisMode> modes(static_cast<std::size_t>(nsh));
    for (int i = 0; i < nsh; ++i) {
        const auto& c = b_impl.shells[static_cast<std::size_t>(i)].contr[0];
        modes[static_cast<std::size_t>(i)] = detail::to_shell_axis_mode(c.l, c.pure, conv);
    }

    // Isolate temporary pair caches and scratch allocations inside a local
    // `EngineScratch` so `SchwarzBounds` construction leaves zero persistent
    // thread-local memory behind.
    engine::EngineScratch build_scratch;
    const engine::ScratchScope scratch_scope(build_scratch);

    try {
        if (!impl->baked.zero_two_body && nsh > 0) {
            build_orbital_bounds_d0(*impl, b_impl, base_cfg, modes);
            if (max_deriv_order >= 1) {
                std::vector<const engine::ShellDerivBasis*> deriv_bases(
                    static_cast<std::size_t>(nsh));
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    deriv_bases[si] =
                        &engine::shell_deriv_basis(b_impl.engine_shells[si].l, modes[si]);
                }
                build_orbital_bounds_d1(*impl, b_impl, base_cfg, modes, deriv_bases);
                if (max_deriv_order >= 2) {
                    build_orbital_bounds_d2(*impl, b_impl, base_cfg, modes, deriv_bases);
                }
            }
        }
        if (!aux_basis.empty()) {
            build_aux_bounds(*impl, base_cfg, conv);
        }
    } catch (const engine::am_limit_exceeded&) {
        const bool aux_over = !aux_basis.empty() && aux_basis.max_l() > max_am_fitting(0);
        if (aux_over) {
            detail::throw_lmax_exceeded(oper, BraKet::xs_xs, 0,
                                        static_cast<std::size_t>(max_am_fitting(0)),
                                        static_cast<std::size_t>(aux_basis.max_l()));
        }
        detail::throw_lmax_exceeded(oper, BraKet::xx_xx, max_deriv_order,
                                    static_cast<std::size_t>(max_am(max_deriv_order)),
                                    static_cast<std::size_t>(std::max(0, basis.max_l())));
    }

    impl->sqrt_emax = upper_sqrt(impl->emax);
    impl_ = std::move(impl);
}

namespace {

const std::shared_ptr<const SchwarzImpl>& empty_schwarz_impl() noexcept
{
    static const auto kEmpty = std::make_shared<const SchwarzImpl>();
    return kEmpty;
}

}  // namespace

SchwarzBounds::SchwarzBounds(SchwarzBounds&& other) noexcept
    : impl_(std::exchange(other.impl_, empty_schwarz_impl()))
{
}

SchwarzBounds& SchwarzBounds::operator=(SchwarzBounds&& other) noexcept
{
    if (this != &other) {
        impl_ = std::exchange(other.impl_, empty_schwarz_impl());
    }
    return *this;
}

const BasisContext& SchwarzBounds::basis() const noexcept { return impl_->basis; }
const BasisContext& SchwarzBounds::aux_basis() const noexcept { return impl_->aux_basis; }
Operator SchwarzBounds::oper() const noexcept { return impl_->oper; }
int SchwarzBounds::nshells() const noexcept { return impl_->basis.nshells(); }
int SchwarzBounds::aux_nshells() const noexcept { return impl_->aux_basis.nshells(); }
int SchwarzBounds::max_deriv_order() const noexcept { return impl_->max_deriv_order; }
bool SchwarzBounds::has_deriv1() const noexcept { return impl_->max_deriv_order >= 1; }
bool SchwarzBounds::has_deriv2() const noexcept { return impl_->max_deriv_order >= 2; }
bool SchwarzBounds::has_aux() const noexcept { return !impl_->aux_basis.empty(); }
bool SchwarzBounds::has_aux_deriv1() const noexcept { return impl_->aux_has_deriv1; }
bool SchwarzBounds::has_aux_deriv2() const noexcept { return impl_->aux_has_deriv2; }
CartesianShellNormalization SchwarzBounds::cartesian_shell_normalization() const noexcept
{
    return impl_->cartesian_norm;
}
SHGShellOrdering SchwarzBounds::solid_harmonics_ordering() const noexcept
{
    return impl_->shg_ordering;
}

std::size_t SchwarzBounds::memory_bytes() const noexcept
{
    return impl_->pairs_sqrt_d0.capacity() * sizeof(double) +
           impl_->pairs_sqrt_d1.capacity() * sizeof(PairDeriv1Norms) +
           impl_->pair_max_sqrt_d1.capacity() * sizeof(double) +
           impl_->pairs_sqrt_d2.capacity() * sizeof(std::array<double, 21>) +
           impl_->pair_max_sqrt_d2.capacity() * sizeof(double) +
           impl_->aux_sqrt_d0.capacity() * sizeof(double) +
           impl_->aux_sqrt_d1.capacity() * sizeof(std::array<double, 3>) +
           impl_->aux_max_sqrt_d1.capacity() * sizeof(double) +
           impl_->aux_sqrt_d2.capacity() * sizeof(std::array<double, 6>) +
           impl_->aux_max_sqrt_d2.capacity() * sizeof(double);
}

std::size_t SchwarzBounds::pair_index(int i, int j) const
{
    impl_->check_shell(i);
    impl_->check_shell(j);
    return impl_->tri_index(i, j);
}

double SchwarzBounds::eri_bound(int i, int j) const
{
    const double s = schwarz_norm(i, j);
    return s * s;
}

double SchwarzBounds::schwarz_norm(int i, int j) const
{
    return impl_->pairs_sqrt_d0[pair_index(i, j)];
}

double SchwarzBounds::aux_eri_bound(int p_aux) const
{
    const double s = aux_schwarz_norm(p_aux);
    return s * s;
}

double SchwarzBounds::aux_schwarz_norm(int p_aux) const
{
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d0[static_cast<std::size_t>(p_aux)];
}

double SchwarzBounds::aux_deriv1_bound(int p_aux, int axis) const
{
    const double s = aux_deriv1_norm(p_aux, axis);
    return s * s;
}

double SchwarzBounds::aux_deriv1_norm(int p_aux, int axis) const
{
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d1[static_cast<std::size_t>(p_aux)][static_cast<std::size_t>(axis)];
}

double SchwarzBounds::aux_deriv2_bound(int p_aux, int ax1, int ax2) const
{
    const double s = aux_deriv2_norm(p_aux, ax1, ax2);
    return s * s;
}

double SchwarzBounds::aux_deriv2_norm(int p_aux, int ax1, int ax2) const
{
    impl_->check_aux_deriv2_axes(ax1, ax2);
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d2[static_cast<std::size_t>(p_aux)][tri3_index(ax1, ax2)];
}

double SchwarzBounds::quartet_bound_d0(int i, int j, int k, int l) const
{
    return schwarz_norm(i, j) * schwarz_norm(k, l);
}

double SchwarzBounds::triplet_bound_d0(int p_aux, int i, int j) const
{
    return aux_schwarz_norm(p_aux) * schwarz_norm(i, j);
}

double SchwarzBounds::aux_pair_bound_d0(int p_aux, int q_aux) const
{
    return aux_schwarz_norm(p_aux) * aux_schwarz_norm(q_aux);
}

double SchwarzBounds::triplet_deriv1_slot_bound(
    int p_aux, int i, int j, int slot, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    if (slot < 0 || slot >= 3) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::triplet_deriv1_slot_bound: slot must be 0..2");
    }
    return Impl::bilinear_slot_d1(
        impl_->aux_side_unchecked(p_aux), impl_->pair_side_unchecked(i, j), slot, axis);
}

double SchwarzBounds::max_triplet_bound_d1(int p_aux, int i, int j) const
{
    impl_->check_deriv1_axis(0);
    impl_->check_aux_deriv1_axis(0);
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    return Impl::bilinear_max_d1(
        impl_->aux_side_unchecked(p_aux), impl_->pair_side_unchecked(i, j));
}

double SchwarzBounds::triplet_deriv2_block_bound(
    int p_aux, int i, int j, int c1, int c2) const
{
    if (impl_->max_deriv_order < 2 || !impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 3-centre 2nd-derivative bounds were not computed");
    }
    if (c1 < 0 || c1 >= 9 || c2 < 0 || c2 >= 9) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::triplet_deriv2_block_bound: coordinate index must be in 0..8");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    return Impl::bilinear_block_d2(
        impl_->aux_side_unchecked(p_aux), impl_->pair_side_unchecked(i, j), c1, c2);
}

double SchwarzBounds::max_triplet_bound_d2(int p_aux, int i, int j) const
{
    if (impl_->max_deriv_order < 2 || !impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 3-centre 2nd-derivative bounds were not computed");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    return Impl::bilinear_max_d2(
        impl_->aux_side_unchecked(p_aux), impl_->pair_side_unchecked(i, j));
}

double SchwarzBounds::aux_pair_deriv1_slot_bound(
    int p_aux, int q_aux, int slot, int axis) const
{
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    if (slot < 0 || slot >= 2) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::aux_pair_deriv1_slot_bound: slot must be 0..1");
    }
    return Impl::bilinear_slot_d1(
        impl_->aux_side_unchecked(p_aux), impl_->aux_side_unchecked(q_aux), slot, axis);
}

double SchwarzBounds::max_aux_pair_bound_d1(int p_aux, int q_aux) const
{
    impl_->check_aux_deriv1_axis(0);
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    return Impl::bilinear_max_d1(
        impl_->aux_side_unchecked(p_aux), impl_->aux_side_unchecked(q_aux));
}

double SchwarzBounds::aux_pair_deriv2_block_bound(
    int p_aux, int q_aux, int c1, int c2) const
{
    if (!impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: auxiliary 2nd-derivative bounds were not computed");
    }
    if (c1 < 0 || c1 >= 6 || c2 < 0 || c2 >= 6) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::aux_pair_deriv2_block_bound: coordinate index must be in 0..5");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    return Impl::bilinear_block_d2(
        impl_->aux_side_unchecked(p_aux), impl_->aux_side_unchecked(q_aux), c1, c2);
}

double SchwarzBounds::max_aux_pair_bound_d2(int p_aux, int q_aux) const
{
    if (!impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: auxiliary 2nd-derivative bounds were not computed");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    return Impl::bilinear_max_d2(
        impl_->aux_side_unchecked(p_aux), impl_->aux_side_unchecked(q_aux));
}

double SchwarzBounds::deriv1_first_bound(int a, int b, int axis) const
{
    const double s = deriv1_first_norm(a, b, axis);
    return s * s;
}

double SchwarzBounds::deriv1_second_bound(int a, int b, int axis) const
{
    const double s = deriv1_second_norm(a, b, axis);
    return s * s;
}

double SchwarzBounds::deriv1_first_norm(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(a);
    impl_->check_shell(b);
    return impl_->first_norm_unchecked(a, b, axis);
}

double SchwarzBounds::deriv1_second_norm(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(a);
    impl_->check_shell(b);
    return impl_->second_norm_unchecked(a, b, axis);
}

double SchwarzBounds::deriv1_slot_bound(int i, int j, int k, int l, int slot, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    if (slot < 0 || slot >= 4) {
        throw std::out_of_range("libaoint::SchwarzBounds::deriv1_slot_bound: slot must be 0..3");
    }
    return Impl::bilinear_slot_d1(
        impl_->pair_side_unchecked(i, j), impl_->pair_side_unchecked(k, l), slot, axis);
}

double SchwarzBounds::max_quartet_bound_d1(int i, int j, int k, int l) const
{
    impl_->check_deriv1_axis(0);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    return Impl::bilinear_max_d1(
        impl_->pair_side_unchecked(i, j), impl_->pair_side_unchecked(k, l));
}

double SchwarzBounds::deriv2_pair_bound(int a, int b, int p_local, int q_local) const
{
    const double s = deriv2_pair_norm(a, b, p_local, q_local);
    return s * s;
}

double SchwarzBounds::deriv2_pair_norm(int a, int b, int p_local, int q_local) const
{
    impl_->check_deriv2_local(p_local, q_local);
    const std::size_t ij = pair_index(a, b);
    return impl_->pairs_sqrt_d2[ij][impl_->oriented_tri6_index(a, b, p_local, q_local)];
}

double SchwarzBounds::deriv2_block_bound(int i, int j, int k, int l, int p, int q) const
{
    if (impl_->max_deriv_order < 2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
    }
    if (p < 0 || p >= 12 || q < 0 || q >= 12) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::deriv2_block_bound: derivative index must be in 0..11");
    }
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    return Impl::bilinear_block_d2(
        impl_->pair_side_unchecked(i, j), impl_->pair_side_unchecked(k, l), p, q);
}

double SchwarzBounds::max_quartet_bound_d2(int i, int j, int k, int l) const
{
    if (impl_->max_deriv_order < 2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
    }
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    return Impl::bilinear_max_d2(
        impl_->pair_side_unchecked(i, j), impl_->pair_side_unchecked(k, l));
}

double SchwarzBounds::emax() const noexcept { return impl_->emax; }
double SchwarzBounds::dmax() const noexcept { return impl_->dmax; }
double SchwarzBounds::hmax() const noexcept { return impl_->hmax; }

double ShellBlockNorms::canonical_multiplicity(int i, int j, int k, int l) noexcept
{
    const int p1 = std::max(i, j);
    const int q1 = std::min(i, j);
    const int p2 = std::max(k, l);
    const int q2 = std::min(k, l);
    return ((p1 == q1) ? 1.0 : 2.0) *
           ((p2 == q2) ? 1.0 : 2.0) *
           ((p1 == p2 && q1 == q2) ? 1.0 : 2.0);
}

double ShellBlockNorms::fock_quartet_factor(
    int i, int j, int k, int l,
    bool want_j,
    bool want_k) const noexcept
{
    if (i < 0 || i >= nshells || j < 0 || j >= nshells ||
        k < 0 || k >= nshells || l < 0 || l >= nshells) {
        return 0.0;
    }
    const auto n = static_cast<std::size_t>(nshells);
    if (pair_l1.size() < n * n) return 0.0;
    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const double j_fac =
        want_j ? std::max(pair_l1[si * n + sj], pair_l1[sk * n + sl]) : 0.0;
    const double k_fac =
        want_k ? std::max({pair_l1[si * n + sk], pair_l1[si * n + sl],
                           pair_l1[sj * n + sk], pair_l1[sj * n + sl]})
               : 0.0;
    return 4.0 * std::max(j_fac, k_fac);
}

double ShellBlockNorms::fock_bra_bound(
    int i, int j,
    bool want_j,
    bool want_k) const noexcept
{
    if (i < 0 || i >= nshells || j < 0 || j >= nshells) return 0.0;
    const auto n = static_cast<std::size_t>(nshells);
    if (row_l1_max.size() < n) return 0.0;
    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const double j_bnd = want_j ? global_l1_max : 0.0;
    const double k_bnd = want_k ? std::max(row_l1_max[si], row_l1_max[sj]) : 0.0;
    return 4.0 * std::max(j_bnd, k_bnd);
}

namespace {

struct NormChannelView {
    int nshells;
    const std::vector<double>& pair;
    const std::vector<double>& row;
    double global;

    double quartet_factor(
        int i, int j, int k, int l,
        double j_scale,
        double k_scale) const noexcept
    {
        if (i < 0 || i >= nshells || j < 0 || j >= nshells ||
            k < 0 || k >= nshells || l < 0 || l >= nshells) {
            return 0.0;
        }
        const auto n = static_cast<std::size_t>(nshells);
        if (pair.size() < n * n) return 0.0;
        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>(j);
        const auto sk = static_cast<std::size_t>(k);
        const auto sl = static_cast<std::size_t>(l);
        const double mult = ShellBlockNorms::canonical_multiplicity(i, j, k, l);
        return 0.5 * mult *
               (std::abs(j_scale) * pair[si * n + sj] * pair[sk * n + sl] +
                0.5 * std::abs(k_scale) * (pair[si * n + sk] * pair[sj * n + sl] +
                                           pair[si * n + sl] * pair[sj * n + sk]));
    }

    double bra_bound(
        int i, int j,
        double j_scale,
        double k_scale) const noexcept
    {
        if (i < 0 || i >= nshells || j < 0 || j >= nshells) return 0.0;
        const auto n = static_cast<std::size_t>(nshells);
        if (pair.size() < n * n || row.size() < n) return 0.0;
        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>(j);
        return 4.0 * (std::abs(j_scale) * pair[si * n + sj] * global +
                      std::abs(k_scale) * row[si] * row[sj]);
    }

    double global_factor(double j_scale, double k_scale) const noexcept
    {
        return 4.0 * (std::abs(j_scale) + std::abs(k_scale)) * global * global;
    }
};

}  // namespace

double ShellBlockNorms::max_quartet_factor(
    int i, int j, int k, int l,
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_max, row_max, global_max}
        .quartet_factor(i, j, k, l, j_scale, k_scale);
}

double ShellBlockNorms::max_bra_bound(
    int i, int j,
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_max, row_max, global_max}
        .bra_bound(i, j, j_scale, k_scale);
}

double ShellBlockNorms::global_max_quartet_factor(
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_max, row_max, global_max}
        .global_factor(j_scale, k_scale);
}

double ShellBlockNorms::energy_quartet_factor(
    int i, int j, int k, int l,
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_l1, row_l1_max, global_l1_max}
        .quartet_factor(i, j, k, l, j_scale, k_scale);
}

double ShellBlockNorms::energy_bra_bound(
    int i, int j,
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_l1, row_l1_max, global_l1_max}
        .bra_bound(i, j, j_scale, k_scale);
}

double ShellBlockNorms::global_energy_factor(
    double j_scale,
    double k_scale) const noexcept
{
    return NormChannelView{nshells, pair_l1, row_l1_max, global_l1_max}
        .global_factor(j_scale, k_scale);
}

ShellBlockNorms compute_shell_block_norms(const BasisContext& basis, const double* D)
{
    const auto& ctx = detail::impl_of(basis);
    const auto n = ctx.engine_shells.size();
    const std::size_t nbf = ctx.nbf;
    if (nbf > 0 && D == nullptr) {
        throw std::invalid_argument(
            "libaoint::compute_shell_block_norms: null density matrix");
    }

    ShellBlockNorms out;
    out.nshells = static_cast<int>(n);
    out.nbf = nbf;
    out.pair_max.assign(n * n, 0.0);
    out.pair_l1.assign(n * n, 0.0);
    out.row_max.assign(n, 0.0);
    out.row_l1_max.assign(n, 0.0);
    if (n == 0 || nbf == 0) return out;

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t off_i = ctx.shell2bf[i];
        const std::size_t ni = ctx.shell_sizes[i];
        for (std::size_t j = 0; j <= i; ++j) {
            const std::size_t off_j = ctx.shell2bf[j];
            const std::size_t nj = ctx.shell_sizes[j];
            double pmax = 0.0;
            double pl1 = 0.0;
            for (std::size_t a = 0; a < ni; ++a) {
                const std::size_t mu = off_i + a;
                for (std::size_t b = 0; b < nj; ++b) {
                    const std::size_t nu = off_j + b;
                    const double d_mn = D[mu * nbf + nu];
                    const double d_nm = D[nu * nbf + mu];
                    if (!std::isfinite(d_mn) || !std::isfinite(d_nm)) {
                        throw std::invalid_argument(
                            "libaoint::compute_shell_block_norms: density matrix entries must be finite");
                    }
                    const double v = std::max(std::abs(d_mn), std::abs(d_nm));
                    pmax = std::max(pmax, v);
                    pl1 += v;
                }
            }
            if (!std::isfinite(pl1)) {
                throw std::overflow_error(
                    "libaoint::compute_shell_block_norms: shell-block L1 norm overflowed");
            }
            out.pair_max[i * n + j] = pmax;
            out.pair_max[j * n + i] = pmax;
            out.pair_l1[i * n + j] = pl1;
            out.pair_l1[j * n + i] = pl1;
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        double rmax = 0.0;
        double rl1 = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            rmax = std::max(rmax, out.pair_max[i * n + j]);
            rl1 = std::max(rl1, out.pair_l1[i * n + j]);
        }
        out.row_max[i] = rmax;
        out.row_l1_max[i] = rl1;
        out.global_max = std::max(out.global_max, rmax);
        out.global_l1_max = std::max(out.global_l1_max, rl1);
    }
    return out;
}

ShellBlockNorms compute_batch_shell_block_norms(
    const BasisContext& basis,
    std::size_t ndens,
    const double* D_batch)
{
    constexpr const char* kCaller = "libaoint::compute_batch_shell_block_norms";
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul(nbf, nbf, kCaller);
    (void)detail::checked_mul(ndens, mat_elems, kCaller);
    if (ndens > 0 && mat_elems > 0 && D_batch == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null density batch pointer");
    }

    ShellBlockNorms env;
    env.nshells = nsh;
    env.nbf = nbf;
    env.pair_max.assign(n * n, 0.0);
    env.pair_l1.assign(n * n, 0.0);
    env.row_max.assign(n, 0.0);
    env.row_l1_max.assign(n, 0.0);
    env.global_max = 0.0;
    env.global_l1_max = 0.0;
    if (ndens == 0 || n == 0 || mat_elems == 0) return env;

    for (std::size_t m = 0; m < ndens; ++m) {
        const ShellBlockNorms dn_m =
            compute_shell_block_norms(basis, D_batch + m * mat_elems);
        for (std::size_t idx = 0; idx < n * n; ++idx) {
            env.pair_max[idx] = std::max(env.pair_max[idx], dn_m.pair_max[idx]);
            env.pair_l1[idx] = std::max(env.pair_l1[idx], dn_m.pair_l1[idx]);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double rmax = 0.0;
        double rl1 = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            rmax = std::max(rmax, env.pair_max[i * n + j]);
            rl1 = std::max(rl1, env.pair_l1[i * n + j]);
        }
        env.row_max[i] = rmax;
        env.row_l1_max[i] = rl1;
        env.global_max = std::max(env.global_max, rmax);
        env.global_l1_max = std::max(env.global_l1_max, rl1);
    }
    return env;
}

namespace detail {

void validate_shell_block_norms(
    const ShellBlockNorms& dn,
    int expected_nshells,
    std::size_t expected_nbf,
    bool check_nbf,
    bool check_pair_max,
    const char* caller)
{
    const auto n = static_cast<std::size_t>(expected_nshells);
    if (dn.nshells != expected_nshells ||
        (check_nbf && dn.nbf != expected_nbf) ||
        (check_pair_max && (dn.pair_max.size() != n * n || dn.row_max.size() != n)) ||
        dn.pair_l1.size() != n * n ||
        dn.row_l1_max.size() != n) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms dimension mismatch");
    }
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    if (check_pair_max) {
        check_vec(dn.pair_max);
        check_vec(dn.row_max);
    }
    check_vec(dn.pair_l1);
    check_vec(dn.row_l1_max);
}

}  // namespace detail

std::vector<ShellPairBoundEntry> SchwarzBounds::significant_pairs_d0(double threshold) const
{
    if (!std::isfinite(threshold)) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds::significant_pairs_d0: threshold must be finite");
    }
    const int nsh = nshells();
    std::vector<ShellPairBoundEntry> out;
    if (nsh == 0) return out;
    const double eff_thresh = (threshold > 0.0) ? threshold : 0.0;
    const double max_norm = impl_->sqrt_emax;
    if (eff_thresh > 0.0 && !(max_norm > 0.0)) return out;

    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const double sn = impl_->pairs_sqrt_d0[impl_->tri_index(i, j)];
            if (eff_thresh <= 0.0 || sn * max_norm >= eff_thresh) {
                out.push_back({i, j, sn});
            }
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const ShellPairBoundEntry& a, const ShellPairBoundEntry& b) {
                         return a.norm > b.norm;
                     });
    return out;
}

std::vector<ShellPairBoundEntry> SchwarzBounds::significant_pairs_d0(
    double threshold,
    const ShellBlockNorms& dnorms,
    bool want_j,
    bool want_k,
    double prescale) const
{
    const int nsh = nshells();
    if (!std::isfinite(threshold)) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds::significant_pairs_d0: threshold must be finite");
    }
    detail::validate_shell_block_norms(
        dnorms, nsh, 0u, /*check_nbf=*/false, /*check_pair_max=*/false,
        "libaoint::SchwarzBounds::significant_pairs_d0");
    if (!std::isfinite(prescale) || prescale < 0.0) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds::significant_pairs_d0: prescale must be finite and >= 0");
    }

    std::vector<ShellPairBoundEntry> out;
    if (nsh == 0 || (!want_j && !want_k) || !(prescale > 0.0)) return out;
    const double eff_thresh = (threshold > 0.0) ? threshold : 0.0;
    const double max_norm = impl_->sqrt_emax;
    if (eff_thresh > 0.0 && !(max_norm > 0.0)) return out;

    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const double bra_d = dnorms.fock_bra_bound(i, j, want_j, want_k);
            if (!(bra_d > 0.0)) continue;
            const double sn = impl_->pairs_sqrt_d0[impl_->tri_index(i, j)];
            if (eff_thresh <= 0.0 || sn * max_norm * prescale * bra_d >= eff_thresh) {
                out.push_back({i, j, sn});
            }
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const ShellPairBoundEntry& a, const ShellPairBoundEntry& b) {
                         return a.norm > b.norm;
                     });
    return out;
}

}  // namespace libaoint
