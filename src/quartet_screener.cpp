// SPDX-License-Identifier: Apache-2.0
//
// O(N_shell^2)-memory symmetry-unique quartet screeners (`Deriv1Screener` and
// `Deriv2Screener`) built on a shared descending-sorted pair-list intersection
// and epoch-deduplicated cursor engine.

#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "schwarz_internal.hpp"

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

struct SortedPairNode {
    std::size_t pair_idx = 0;
    double key = 0.0;
};

template <class Candidate>
struct ScreenerScratchState {
    std::vector<std::uint32_t> stamp;
    std::uint32_t epoch = 1;
    std::vector<std::size_t> touched_kl;
    std::vector<Candidate> pending_row;
    std::size_t pending_offset = 0;
    const void* bound_owner = nullptr;
    std::size_t expected_cursor = 0;

    void reset() noexcept
    {
        touched_kl.clear();
        pending_row.clear();
        pending_offset = 0;
        bound_owner = nullptr;
        expected_cursor = 0;
    }

    void begin_row_scan(std::size_t npair)
    {
        touched_kl.clear();
        if (stamp.size() < npair) {
            stamp.assign(npair, 0u);
            epoch = 1u;
            return;
        }
        ++epoch;
        if (epoch == 0u) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            epoch = 1u;
        }
    }

    void mark_sorted_above(
        const std::vector<SortedPairNode>& sorted_list,
        double cutoff,
        std::size_t max_pair_idx)
    {
        const std::uint32_t ep = epoch;
        for (const auto& node : sorted_list) {
            if (node.key < cutoff) break;
            if (node.pair_idx > max_pair_idx) continue;
            if (stamp[node.pair_idx] != ep) {
                stamp[node.pair_idx] = ep;
                touched_kl.push_back(node.pair_idx);
            }
        }
    }

    template <class ScanFn>
    std::size_t drain_next_batch(
        const void* owner,
        std::size_t npair,
        std::size_t* inout_bra_pair_cursor,
        Candidate* out,
        std::size_t max_out,
        const char* caller,
        ScanFn&& scan_fn)
    {
        if (inout_bra_pair_cursor == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null cursor");
        }
        if (bound_owner != owner || *inout_bra_pair_cursor != expected_cursor) {
            pending_row.clear();
            pending_offset = 0;
            bound_owner = owner;
        }
        if (max_out == 0) {
            expected_cursor = *inout_bra_pair_cursor;
            return 0;
        }
        if (out == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }

        std::size_t written = 0;
        while (written < max_out) {
            if (pending_offset < pending_row.size()) {
                const std::size_t avail = pending_row.size() - pending_offset;
                const std::size_t take = std::min(avail, max_out - written);
                std::copy_n(pending_row.data() + pending_offset, take, out + written);
                pending_offset += take;
                written += take;
                if (pending_offset == pending_row.size()) {
                    pending_row.clear();
                    pending_offset = 0;
                }
                continue;
            }
            if (*inout_bra_pair_cursor >= npair) break;
            const std::size_t ij = (*inout_bra_pair_cursor)++;
            scan_fn(ij, pending_row);
            pending_offset = 0;
        }
        expected_cursor = *inout_bra_pair_cursor;
        return written;
    }
};

struct ScreenerPairGeometry {
    SchwarzBounds bounds;
    double threshold = 0.0;
    double max_density_factor = 1.0;

    int nshells = 0;
    std::size_t npair = 0;
    std::vector<int> first_shell;
    std::vector<int> second_shell;
    std::vector<int> shell_atom;

    ScreenerPairGeometry() = default;

    ScreenerPairGeometry(
        SchwarzBounds b,
        double thresh,
        double max_dens,
        const char* caller)
        : bounds(std::move(b)),
          threshold(thresh),
          max_density_factor(max_dens)
    {
        if (!(threshold > 0.0) || !std::isfinite(threshold)) {
            throw std::invalid_argument(
                std::string(caller) + ": threshold must be finite and > 0");
        }
        if (!(max_density_factor >= 0.0) || !std::isfinite(max_density_factor)) {
            throw std::invalid_argument(
                std::string(caller) + ": max_density_factor must be finite and >= 0");
        }

        nshells = bounds.nshells();
        npair = static_cast<std::size_t>(nshells) *
                (static_cast<std::size_t>(nshells) + 1u) / 2u;
        first_shell.resize(npair);
        second_shell.resize(npair);
        shell_atom = bounds.basis().shell2atom();

        for (int i = 0; i < nshells; ++i) {
            for (int j = 0; j <= i; ++j) {
                const std::size_t ij =
                    static_cast<std::size_t>(i) * (static_cast<std::size_t>(i) + 1u) / 2u +
                    static_cast<std::size_t>(j);
                first_shell[ij] = i;
                second_shell[ij] = j;
            }
        }
    }

    template <class Getter>
    std::vector<SortedPairNode> build_sorted_pair_list(double min_val, Getter&& getter) const
    {
        std::vector<SortedPairNode> list;
        for (std::size_t ij = 0; ij < npair; ++ij) {
            const double v = getter(ij);
            if (v >= min_val) list.push_back({ij, v});
        }
        std::sort(list.begin(), list.end(),
                  [](const SortedPairNode& a, const SortedPairNode& b) {
                      if (a.key != b.key) return a.key > b.key;
                      return a.pair_idx < b.pair_idx;
                  });
        return list;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// `Deriv1ScreenerScratch` & `Deriv1Screener`
// ---------------------------------------------------------------------------

struct Deriv1ScreenerScratch::Impl : ScreenerScratchState<Deriv1QuartetCandidate> {};

Deriv1ScreenerScratch::Deriv1ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv1ScreenerScratch::~Deriv1ScreenerScratch() = default;
Deriv1ScreenerScratch::Deriv1ScreenerScratch(const Deriv1ScreenerScratch& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>())
{
}
Deriv1ScreenerScratch::Deriv1ScreenerScratch(Deriv1ScreenerScratch&&) noexcept = default;
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(const Deriv1ScreenerScratch& other)
{
    if (this != &other) {
        if (!impl_) impl_ = std::make_unique<Impl>();
        if (other.impl_) {
            *impl_ = *other.impl_;
        } else {
            impl_->reset();
        }
    }
    return *this;
}
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(Deriv1ScreenerScratch&&) noexcept = default;

void Deriv1ScreenerScratch::reset() noexcept
{
    if (impl_) impl_->reset();
}

Deriv1ScreenerScratch::Impl& Deriv1ScreenerScratch::impl()
{
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

struct Deriv1Screener::Impl : ScreenerPairGeometry {
    Impl() = default;
    Impl(const SchwarzBounds& b, double thresh, double max_dens)
        : ScreenerPairGeometry(b, thresh, max_dens, "libaoint::Deriv1Screener")
    {
    }

    std::vector<double> pair_e_norm;
    std::vector<double> pair_d_sum_max;
    std::vector<SortedPairNode> sorted_by_e;
    std::vector<SortedPairNode> sorted_by_d;
    double max_e_norm = 0.0;
    double max_d_sum = 0.0;

    std::uint8_t eval_bilinear_quartet_axes(std::size_t ij, std::size_t kl) const noexcept
    {
        const int i = first_shell[ij], j = second_shell[ij];
        const int k = first_shell[kl], l = second_shell[kl];
        const auto groups = detail::group_quartet_atoms({
            shell_atom[static_cast<std::size_t>(i)],
            shell_atom[static_cast<std::size_t>(j)],
            shell_atom[static_cast<std::size_t>(k)],
            shell_atom[static_cast<std::size_t>(l)],
        });
        if (groups.group_count <= 1) return 0u;

        const auto& b_impl = bounds.impl();
        const auto& rec_ij = b_impl.pairs_sqrt_d1[ij];
        const auto& rec_kl = b_impl.pairs_sqrt_d1[kl];
        const double s_ij = b_impl.pairs_sqrt_d0[ij];
        const double s_kl = b_impl.pairs_sqrt_d0[kl];

        std::uint8_t mask = 0u;
        for (int ax = 0; ax < 3; ++ax) {
            const auto u = static_cast<std::size_t>(ax);
            const std::array<double, 4> sb{{
                rec_ij.sqrt_d_first[u] * s_kl,
                rec_ij.sqrt_d_second[u] * s_kl,
                s_ij * rec_kl.sqrt_d_first[u],
                s_ij * rec_kl.sqrt_d_second[u],
            }};
            std::array<double, 4> gb{{0.0, 0.0, 0.0, 0.0}};
            double tot = 0.0;
            for (int g = 0; g < groups.group_count; ++g) {
                const std::uint8_t cm = groups.center_mask_of_group[static_cast<std::size_t>(g)];
                double s = 0.0;
                for (int pos = 0; pos < 4; ++pos) {
                    if (cm & (1u << pos)) s += sb[static_cast<std::size_t>(pos)];
                }
                gb[static_cast<std::size_t>(g)] = s;
                tot += s;
            }
            double best = 0.0;
            for (int g = 0; g < groups.group_count; ++g) {
                const double v = gb[static_cast<std::size_t>(g)];
                best = std::max(best, std::min(v, tot - v));
            }
            if (best * max_density_factor >= threshold) {
                mask |= static_cast<std::uint8_t>(1u << ax);
            }
        }
        return mask;
    }
};

Deriv1Screener::Deriv1Screener(
    const SchwarzBounds& bounds,
    double threshold,
    double max_density_factor)
{
    if (!bounds.has_deriv1()) {
        throw std::invalid_argument(
            "libaoint::Deriv1Screener: SchwarzBounds must be built with max_deriv_order >= 1");
    }

    auto impl = std::make_shared<Impl>(bounds, threshold, max_density_factor);
    const auto& b_impl = bounds.impl();
    impl->pair_e_norm.resize(impl->npair, 0.0);
    impl->pair_d_sum_max.resize(impl->npair, 0.0);
    for (std::size_t ij = 0; ij < impl->npair; ++ij) {
        const double s0 = b_impl.pairs_sqrt_d0[ij];
        const auto& rec = b_impl.pairs_sqrt_d1[ij];
        impl->pair_e_norm[ij] = s0;
        double dsum = 0.0;
        for (std::size_t u = 0; u < 3; ++u) {
            dsum = std::max(dsum, rec.sqrt_d_first[u] + rec.sqrt_d_second[u]);
        }
        impl->pair_d_sum_max[ij] = dsum;
        impl->max_e_norm = std::max(impl->max_e_norm, s0);
        impl->max_d_sum = std::max(impl->max_d_sum, dsum);
    }

    if (impl->max_density_factor > 0.0 && impl->max_e_norm > 0.0 && impl->max_d_sum > 0.0) {
        const double half_tau_over_p = 0.5 * threshold / impl->max_density_factor;
        impl->sorted_by_e = impl->build_sorted_pair_list(
            half_tau_over_p / impl->max_d_sum,
            [&](std::size_t ij) noexcept { return impl->pair_e_norm[ij]; });
        impl->sorted_by_d = impl->build_sorted_pair_list(
            half_tau_over_p / impl->max_e_norm,
            [&](std::size_t ij) noexcept { return impl->pair_d_sum_max[ij]; });
    }

    impl_ = std::move(impl);
}

Deriv1Screener::Deriv1Screener(Deriv1Screener&& other) noexcept = default;
Deriv1Screener& Deriv1Screener::operator=(Deriv1Screener&& other) noexcept = default;

double Deriv1Screener::threshold() const noexcept { return impl_ ? impl_->threshold : 0.0; }
double Deriv1Screener::max_density_factor() const noexcept
{
    return impl_ ? impl_->max_density_factor : 0.0;
}
std::size_t Deriv1Screener::num_bra_pairs() const noexcept { return impl_ ? impl_->npair : 0; }

void Deriv1Screener::scan_bra_pair(
    std::size_t bra_pair_idx,
    Deriv1ScreenerScratch& scratch,
    std::vector<Deriv1QuartetCandidate>& out_row) const
{
    out_row.clear();
    if (!impl_ || bra_pair_idx >= impl_->npair) {
        throw std::out_of_range("libaoint::Deriv1Screener::scan_bra_pair: pair index out of range");
    }
    if (!(impl_->max_density_factor > 0.0)) return;

    auto& scr = scratch.impl();
    const int i = impl_->first_shell[bra_pair_idx];
    const int j = impl_->second_shell[bra_pair_idx];
    const double half_tau_over_p = 0.5 * impl_->threshold / impl_->max_density_factor;
    const double d_bra = impl_->pair_d_sum_max[bra_pair_idx];
    const double e_bra = impl_->pair_e_norm[bra_pair_idx];

    scr.begin_row_scan(impl_->npair);
    if (d_bra > 0.0) scr.mark_sorted_above(impl_->sorted_by_e, half_tau_over_p / d_bra, bra_pair_idx);
    if (e_bra > 0.0) scr.mark_sorted_above(impl_->sorted_by_d, half_tau_over_p / e_bra, bra_pair_idx);

    std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
    for (const std::size_t kl : scr.touched_kl) {
        const std::uint8_t amask = impl_->eval_bilinear_quartet_axes(bra_pair_idx, kl);
        if (amask != 0u) {
            out_row.push_back({
                i, j,
                impl_->first_shell[kl],
                impl_->second_shell[kl],
                amask,
            });
        }
    }
}

std::size_t Deriv1Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv1ScreenerScratch& scratch,
    Deriv1QuartetCandidate* out,
    std::size_t max_out) const
{
    return scratch.impl().drain_next_batch(
        impl_.get(), impl_ ? impl_->npair : 0, inout_bra_pair_cursor, out, max_out,
        "libaoint::Deriv1Screener::next_batch",
        [&](std::size_t ij, std::vector<Deriv1QuartetCandidate>& row) {
            scan_bra_pair(ij, scratch, row);
        });
}

// ---------------------------------------------------------------------------
// `Deriv2ScreenerScratch` & `Deriv2Screener`
// ---------------------------------------------------------------------------

struct Deriv2ScreenerScratch::Impl : ScreenerScratchState<Deriv2QuartetCandidate> {};

Deriv2ScreenerScratch::Deriv2ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv2ScreenerScratch::~Deriv2ScreenerScratch() = default;
Deriv2ScreenerScratch::Deriv2ScreenerScratch(const Deriv2ScreenerScratch& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>())
{
}
Deriv2ScreenerScratch::Deriv2ScreenerScratch(Deriv2ScreenerScratch&&) noexcept = default;
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(const Deriv2ScreenerScratch& other)
{
    if (this != &other) {
        if (!impl_) impl_ = std::make_unique<Impl>();
        if (other.impl_) {
            *impl_ = *other.impl_;
        } else {
            impl_->reset();
        }
    }
    return *this;
}
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(Deriv2ScreenerScratch&&) noexcept = default;

void Deriv2ScreenerScratch::reset() noexcept
{
    if (impl_) impl_->reset();
}

Deriv2ScreenerScratch::Impl& Deriv2ScreenerScratch::impl()
{
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

struct Deriv2Screener::Impl : ScreenerPairGeometry {
    Impl() = default;
    Impl(const SchwarzBounds& b, double thresh, double max_dens, bool skip_same)
        : ScreenerPairGeometry(b, thresh, max_dens, "libaoint::Deriv2Screener"),
          skip_same_atom(skip_same)
    {
    }

    bool skip_same_atom = false;
    std::vector<SortedPairNode> sorted_by_s0;
    std::vector<SortedPairNode> sorted_by_s1;
    std::vector<SortedPairNode> sorted_by_s2;
};

Deriv2Screener::Deriv2Screener(
    const SchwarzBounds& bounds,
    double threshold,
    double max_density_factor,
    bool skip_same_atom_quartets)
{
    if (!bounds.has_deriv2()) {
        throw std::invalid_argument(
            "libaoint::Deriv2Screener: SchwarzBounds must be built with max_deriv_order >= 2");
    }

    auto impl = std::make_shared<Impl>(
        bounds, threshold, max_density_factor, skip_same_atom_quartets);

    const auto& b_impl = bounds.impl();
    double max_s0 = 0.0, max_s1 = 0.0, max_s2 = 0.0;
    for (std::size_t ij = 0; ij < impl->npair; ++ij) {
        max_s0 = std::max(max_s0, b_impl.pairs_sqrt_d0[ij]);
        max_s1 = std::max(max_s1, b_impl.pair_max_sqrt_d1[ij]);
        max_s2 = std::max(max_s2, b_impl.pair_max_sqrt_d2[ij]);
    }

    if (max_density_factor > 0.0) {
        const double tau_over_p = threshold / max_density_factor;
        const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

        if (max_s2 > 0.0) {
            impl->sorted_by_s0 = impl->build_sorted_pair_list(
                (tau_over_p / max_s2) * guard,
                [&](std::size_t ij) noexcept { return b_impl.pairs_sqrt_d0[ij]; });
        }
        if (max_s1 > 0.0) {
            impl->sorted_by_s1 = impl->build_sorted_pair_list(
                (tau_over_p / max_s1) * guard,
                [&](std::size_t ij) noexcept { return b_impl.pair_max_sqrt_d1[ij]; });
        }
        if (max_s0 > 0.0) {
            impl->sorted_by_s2 = impl->build_sorted_pair_list(
                (tau_over_p / max_s0) * guard,
                [&](std::size_t ij) noexcept { return b_impl.pair_max_sqrt_d2[ij]; });
        }
    }

    impl_ = std::move(impl);
}

Deriv2Screener::Deriv2Screener(Deriv2Screener&& other) noexcept = default;
Deriv2Screener& Deriv2Screener::operator=(Deriv2Screener&& other) noexcept = default;

double Deriv2Screener::threshold() const noexcept { return impl_ ? impl_->threshold : 0.0; }
double Deriv2Screener::max_density_factor() const noexcept
{
    return impl_ ? impl_->max_density_factor : 0.0;
}
bool Deriv2Screener::skip_same_atom_quartets() const noexcept
{
    return impl_ ? impl_->skip_same_atom : false;
}
std::size_t Deriv2Screener::num_bra_pairs() const noexcept { return impl_ ? impl_->npair : 0; }

void Deriv2Screener::scan_bra_pair(
    std::size_t bra_pair_idx,
    Deriv2ScreenerScratch& scratch,
    std::vector<Deriv2QuartetCandidate>& out_row) const
{
    out_row.clear();
    if (!impl_ || bra_pair_idx >= impl_->npair) {
        throw std::out_of_range("libaoint::Deriv2Screener::scan_bra_pair: pair index out of range");
    }
    if (!(impl_->max_density_factor > 0.0)) return;

    auto& scr = scratch.impl();
    const auto& b_impl = impl_->bounds.impl();
    const int i = impl_->first_shell[bra_pair_idx];
    const int j = impl_->second_shell[bra_pair_idx];
    const int ai = impl_->shell_atom[static_cast<std::size_t>(i)];
    const int aj = impl_->shell_atom[static_cast<std::size_t>(j)];
    const bool bra_same_atom = (ai >= 0 && ai == aj);

    const double s0_bra = b_impl.pairs_sqrt_d0[bra_pair_idx];
    const double s1_bra = b_impl.pair_max_sqrt_d1[bra_pair_idx];
    const double s2_bra = b_impl.pair_max_sqrt_d2[bra_pair_idx];
    const double tau_over_p = impl_->threshold / impl_->max_density_factor;
    const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

    scr.begin_row_scan(impl_->npair);
    if (s2_bra > 0.0) scr.mark_sorted_above(impl_->sorted_by_s0, (tau_over_p / s2_bra) * guard, bra_pair_idx);
    if (s1_bra > 0.0) scr.mark_sorted_above(impl_->sorted_by_s1, (tau_over_p / s1_bra) * guard, bra_pair_idx);
    if (s0_bra > 0.0) scr.mark_sorted_above(impl_->sorted_by_s2, (tau_over_p / s0_bra) * guard, bra_pair_idx);

    std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
    out_row.reserve(scr.touched_kl.size());
    for (const std::size_t kl : scr.touched_kl) {
        const int k = impl_->first_shell[kl];
        const int l = impl_->second_shell[kl];
        if (impl_->skip_same_atom && bra_same_atom) {
            const int ak = impl_->shell_atom[static_cast<std::size_t>(k)];
            const int al = impl_->shell_atom[static_cast<std::size_t>(l)];
            if (ak == ai && al == ai) continue;
        }
        const double bnd = std::max({
            s2_bra * b_impl.pairs_sqrt_d0[kl],
            s1_bra * b_impl.pair_max_sqrt_d1[kl],
            s0_bra * b_impl.pair_max_sqrt_d2[kl],
        });
        if (bnd * impl_->max_density_factor >= impl_->threshold) {
            out_row.push_back({i, j, k, l, bnd});
        }
    }
}

std::size_t Deriv2Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv2ScreenerScratch& scratch,
    Deriv2QuartetCandidate* out,
    std::size_t max_out) const
{
    return scratch.impl().drain_next_batch(
        impl_.get(), impl_ ? impl_->npair : 0, inout_bra_pair_cursor, out, max_out,
        "libaoint::Deriv2Screener::next_batch",
        [&](std::size_t ij, std::vector<Deriv2QuartetCandidate>& row) {
            scan_bra_pair(ij, scratch, row);
        });
}

}  // namespace libaoint
