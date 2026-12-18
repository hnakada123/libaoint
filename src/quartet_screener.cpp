// SPDX-License-Identifier: Apache-2.0
//
// O(N_shell^2)-memory symmetry-unique quartet screeners (`Deriv1Screener` and
// `Deriv2Screener`) built on a shared `QuartetScreenerCore<Policy>` template
// with zero-copy `std::shared_ptr<const ShellBlockNorms>` sharing.

#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "schwarz_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint {

#if defined(__GNUC__) || defined(__clang__)
#define LIBAOINT_HIDDEN_IMPL __attribute__((visibility("hidden")))
#else
#define LIBAOINT_HIDDEN_IMPL
#endif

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

void validate_dnorms_for_screener(
    const SchwarzBounds& bounds,
    const std::shared_ptr<const ShellBlockNorms>& dnorms_ptr,
    double j_scale,
    double k_scale,
    double prescale,
    const char* caller)
{
    if (!dnorms_ptr) {
        throw std::invalid_argument(std::string(caller) + ": null ShellBlockNorms");
    }
    const ShellBlockNorms& dnorms = *dnorms_ptr;
    const int nsh = bounds.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    if (dnorms.nshells != nsh ||
        dnorms.pair_max.size() != n * n ||
        dnorms.pair_l1.size() != n * n ||
        dnorms.row_max.size() != n ||
        dnorms.row_l1_max.size() != n) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms dimension mismatch");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            std::string(caller) + ": j_scale and k_scale must be finite");
    }
    if (!std::isfinite(prescale) || prescale < 0.0) {
        throw std::invalid_argument(
            std::string(caller) + ": prescale must be finite and >= 0");
    }
    auto ok_val = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok_val(dnorms.global_max) || !ok_val(dnorms.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok_val(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dnorms.pair_max);
    check_vec(dnorms.pair_l1);
    check_vec(dnorms.row_max);
    check_vec(dnorms.row_l1_max);
}

template <class Policy>
struct QuartetScreenerCore {
    using Candidate = typename Policy::Candidate;

    SchwarzBounds bounds;
    double threshold = 0.0;
    double max_density_factor = 1.0;

    int nshells = 0;
    std::size_t npair = 0;
    std::vector<int> first_shell;
    std::vector<int> second_shell;
    std::vector<int> shell_atom;

    std::shared_ptr<const ShellBlockNorms> dnorms_ptr;
    bool use_l1_norms = true;
    double j_scale = 1.0;
    double k_scale = 0.5;
    double prescale = 1.0;
    std::vector<double> bra_p_bound;

    Policy policy;

    QuartetScreenerCore(
        SchwarzBounds b,
        double thresh,
        double max_dens,
        Policy pol = Policy{})
        : bounds(std::move(b)),
          threshold(thresh),
          max_density_factor(max_dens),
          policy(std::move(pol))
    {
        if (!Policy::has_required_deriv(bounds)) {
            throw std::invalid_argument(Policy::kMissingDerivMsg);
        }
        if (!(threshold > 0.0) || !std::isfinite(threshold)) {
            throw std::invalid_argument(
                std::string(Policy::kName) + ": threshold must be finite and > 0");
        }
        if (!(max_density_factor >= 0.0) || !std::isfinite(max_density_factor)) {
            throw std::invalid_argument(
                std::string(Policy::kName) + ": max_density_factor must be finite and >= 0");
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

    void attach_density_norms(
        std::shared_ptr<const ShellBlockNorms> dn,
        double js,
        double ks,
        bool l1,
        double ps)
    {
        validate_dnorms_for_screener(bounds, dn, js, ks, ps, Policy::kName);
        dnorms_ptr = std::move(dn);
        use_l1_norms = l1;
        j_scale = js;
        k_scale = ks;
        prescale = ps;
        bra_p_bound.resize(npair, 0.0);

        const ShellBlockNorms& dnorms = *dnorms_ptr;
        double max_p = 0.0;
        for (std::size_t ij = 0; ij < npair; ++ij) {
            const int i = first_shell[ij];
            const int j = second_shell[ij];
            const double pb = prescale * (use_l1_norms
                                              ? dnorms.energy_bra_bound(i, j, j_scale, k_scale)
                                              : dnorms.max_bra_bound(i, j, j_scale, k_scale));
            bra_p_bound[ij] = pb;
            max_p = std::max(max_p, pb);
        }
        if (!std::isfinite(max_p)) {
            throw std::overflow_error(
                std::string(Policy::kName) + ": density-weighted bound overflowed");
        }
        max_density_factor = max_p;
    }

    bool has_dnorms() const noexcept { return static_cast<bool>(dnorms_ptr); }

    double bra_density_bound(std::size_t ij) const noexcept
    {
        return dnorms_ptr ? bra_p_bound[ij] : max_density_factor;
    }

    double quartet_density_factor(int i, int j, int k, int l) const noexcept
    {
        if (!dnorms_ptr) return max_density_factor;
        return prescale * (use_l1_norms
                               ? dnorms_ptr->energy_quartet_factor(i, j, k, l, j_scale, k_scale)
                               : dnorms_ptr->max_quartet_factor(i, j, k, l, j_scale, k_scale));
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

    void finalize_pair_lists()
    {
        policy.init_pair_lists(*this);
    }

    void scan_bra_pair(
        std::size_t bra_pair_idx,
        ScreenerScratchState<Candidate>& scr,
        std::vector<Candidate>& out_row) const
    {
        out_row.clear();
        if (bra_pair_idx >= npair) {
            throw std::out_of_range(
                std::string(Policy::kName) + "::scan_bra_pair: pair index out of range");
        }
        const double p_bra = bra_density_bound(bra_pair_idx);
        if (!(p_bra > 0.0)) return;

        scr.begin_row_scan(npair);
        policy.mark_candidate_kets(*this, bra_pair_idx, p_bra, scr);
        std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
        policy.emit_surviving_kets(*this, bra_pair_idx, scr.touched_kl, out_row);
    }
};

struct Deriv1ScreenerPolicy {
    using Candidate = Deriv1QuartetCandidate;
    static constexpr const char* kName = "libaoint::Deriv1Screener";
    static constexpr const char* kMissingDerivMsg =
        "libaoint::Deriv1Screener: SchwarzBounds must be built with max_deriv_order >= 1";

    std::vector<double> pair_e_norm;
    std::vector<double> pair_d_sum_max;
    std::vector<SortedPairNode> sorted_by_e;
    std::vector<SortedPairNode> sorted_by_d;
    double max_e_norm = 0.0;
    double max_d_sum = 0.0;

    static bool has_required_deriv(const SchwarzBounds& b) noexcept { return b.has_deriv1(); }

    void init_pair_lists(const QuartetScreenerCore<Deriv1ScreenerPolicy>& core)
    {
        const auto& b_impl = detail::impl_of(core.bounds);
        pair_e_norm.resize(core.npair, 0.0);
        pair_d_sum_max.resize(core.npair, 0.0);
        for (std::size_t ij = 0; ij < core.npair; ++ij) {
            const double s0 = b_impl.pairs_sqrt_d0[ij];
            const auto& rec = b_impl.pairs_sqrt_d1[ij];
            pair_e_norm[ij] = s0;
            double dsum = 0.0;
            for (std::size_t u = 0; u < 3; ++u) {
                dsum = std::max(dsum, rec.sqrt_d_first[u] + rec.sqrt_d_second[u]);
            }
            pair_d_sum_max[ij] = dsum;
            max_e_norm = std::max(max_e_norm, s0);
            max_d_sum = std::max(max_d_sum, dsum);
        }

        if (!(core.max_density_factor > 0.0) || !(max_e_norm > 0.0) || !(max_d_sum > 0.0)) return;
        const double half_tau_over_p = 0.5 * core.threshold / core.max_density_factor;
        const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

        auto pair_alive = [&](std::size_t ij) noexcept -> bool {
            if (!core.has_dnorms()) return true;
            const double p_ij = core.bra_p_bound[ij];
            if (!(p_ij > 0.0)) return false;
            const double max_best =
                0.5 * (max_d_sum * pair_e_norm[ij] + max_e_norm * pair_d_sum_max[ij]);
            return max_best * p_ij >= core.threshold * guard;
        };

        sorted_by_e = core.build_sorted_pair_list(
            half_tau_over_p / max_d_sum,
            [&](std::size_t ij) noexcept { return pair_alive(ij) ? pair_e_norm[ij] : -1.0; });
        sorted_by_d = core.build_sorted_pair_list(
            half_tau_over_p / max_e_norm,
            [&](std::size_t ij) noexcept { return pair_alive(ij) ? pair_d_sum_max[ij] : -1.0; });
    }

    void mark_candidate_kets(
        const QuartetScreenerCore<Deriv1ScreenerPolicy>& core,
        std::size_t bra_pair_idx,
        double p_bra,
        ScreenerScratchState<Candidate>& scr) const
    {
        const double half_tau_over_p = 0.5 * core.threshold / p_bra;
        const double d_bra = pair_d_sum_max[bra_pair_idx];
        const double e_bra = pair_e_norm[bra_pair_idx];
        if (d_bra > 0.0) scr.mark_sorted_above(sorted_by_e, half_tau_over_p / d_bra, bra_pair_idx);
        if (e_bra > 0.0) scr.mark_sorted_above(sorted_by_d, half_tau_over_p / e_bra, bra_pair_idx);
    }

    std::uint8_t eval_bilinear_quartet_axes(
        const QuartetScreenerCore<Deriv1ScreenerPolicy>& core,
        std::size_t ij,
        std::size_t kl) const noexcept
    {
        const int i = core.first_shell[ij], j = core.second_shell[ij];
        const int k = core.first_shell[kl], l = core.second_shell[kl];
        const double p_quartet = core.quartet_density_factor(i, j, k, l);
        if (!(p_quartet > 0.0)) return 0u;

        const auto groups = detail::group_quartet_atoms({
            core.shell_atom[static_cast<std::size_t>(i)],
            core.shell_atom[static_cast<std::size_t>(j)],
            core.shell_atom[static_cast<std::size_t>(k)],
            core.shell_atom[static_cast<std::size_t>(l)],
        });
        if (groups.group_count <= 1) return 0u;

        const auto& b_impl = detail::impl_of(core.bounds);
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
            if (best * p_quartet >= core.threshold) {
                mask |= static_cast<std::uint8_t>(1u << ax);
            }
        }
        return mask;
    }

    void emit_surviving_kets(
        const QuartetScreenerCore<Deriv1ScreenerPolicy>& core,
        std::size_t bra_pair_idx,
        const std::vector<std::size_t>& touched_kl,
        std::vector<Candidate>& out_row) const
    {
        const int i = core.first_shell[bra_pair_idx];
        const int j = core.second_shell[bra_pair_idx];
        for (const std::size_t kl : touched_kl) {
            const std::uint8_t amask = eval_bilinear_quartet_axes(core, bra_pair_idx, kl);
            if (amask != 0u) {
                out_row.push_back({
                    i, j,
                    core.first_shell[kl],
                    core.second_shell[kl],
                    amask,
                });
            }
        }
    }
};

struct Deriv2ScreenerPolicy {
    using Candidate = Deriv2QuartetCandidate;
    static constexpr const char* kName = "libaoint::Deriv2Screener";
    static constexpr const char* kMissingDerivMsg =
        "libaoint::Deriv2Screener: SchwarzBounds must be built with max_deriv_order >= 2";

    bool skip_same_atom = false;
    std::vector<SortedPairNode> sorted_by_s0;
    std::vector<SortedPairNode> sorted_by_s1;
    std::vector<SortedPairNode> sorted_by_s2;

    static bool has_required_deriv(const SchwarzBounds& b) noexcept { return b.has_deriv2(); }

    void init_pair_lists(const QuartetScreenerCore<Deriv2ScreenerPolicy>& core)
    {
        const auto& b_impl = detail::impl_of(core.bounds);
        double max_s0 = 0.0, max_s1 = 0.0, max_s2 = 0.0;
        for (std::size_t ij = 0; ij < core.npair; ++ij) {
            max_s0 = std::max(max_s0, b_impl.pairs_sqrt_d0[ij]);
            max_s1 = std::max(max_s1, b_impl.pair_max_sqrt_d1[ij]);
            max_s2 = std::max(max_s2, b_impl.pair_max_sqrt_d2[ij]);
        }

        if (!(core.max_density_factor > 0.0)) return;
        const double tau_over_p = core.threshold / core.max_density_factor;
        const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

        auto pair_alive = [&](std::size_t ij) noexcept -> bool {
            if (!core.has_dnorms()) return true;
            const double p_ij = core.bra_p_bound[ij];
            if (!(p_ij > 0.0)) return false;
            const double max_bnd = std::max({
                max_s2 * b_impl.pairs_sqrt_d0[ij],
                max_s1 * b_impl.pair_max_sqrt_d1[ij],
                max_s0 * b_impl.pair_max_sqrt_d2[ij],
            });
            return max_bnd * p_ij >= core.threshold * guard;
        };

        if (max_s2 > 0.0) {
            sorted_by_s0 = core.build_sorted_pair_list(
                (tau_over_p / max_s2) * guard,
                [&](std::size_t ij) noexcept {
                    return pair_alive(ij) ? b_impl.pairs_sqrt_d0[ij] : -1.0;
                });
        }
        if (max_s1 > 0.0) {
            sorted_by_s1 = core.build_sorted_pair_list(
                (tau_over_p / max_s1) * guard,
                [&](std::size_t ij) noexcept {
                    return pair_alive(ij) ? b_impl.pair_max_sqrt_d1[ij] : -1.0;
                });
        }
        if (max_s0 > 0.0) {
            sorted_by_s2 = core.build_sorted_pair_list(
                (tau_over_p / max_s0) * guard,
                [&](std::size_t ij) noexcept {
                    return pair_alive(ij) ? b_impl.pair_max_sqrt_d2[ij] : -1.0;
                });
        }
    }

    void mark_candidate_kets(
        const QuartetScreenerCore<Deriv2ScreenerPolicy>& core,
        std::size_t bra_pair_idx,
        double p_bra,
        ScreenerScratchState<Candidate>& scr) const
    {
        const auto& b_impl = detail::impl_of(core.bounds);
        const double s0_bra = b_impl.pairs_sqrt_d0[bra_pair_idx];
        const double s1_bra = b_impl.pair_max_sqrt_d1[bra_pair_idx];
        const double s2_bra = b_impl.pair_max_sqrt_d2[bra_pair_idx];
        const double tau_over_p = core.threshold / p_bra;
        const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

        if (s2_bra > 0.0) scr.mark_sorted_above(sorted_by_s0, (tau_over_p / s2_bra) * guard, bra_pair_idx);
        if (s1_bra > 0.0) scr.mark_sorted_above(sorted_by_s1, (tau_over_p / s1_bra) * guard, bra_pair_idx);
        if (s0_bra > 0.0) scr.mark_sorted_above(sorted_by_s2, (tau_over_p / s0_bra) * guard, bra_pair_idx);
    }

    void emit_surviving_kets(
        const QuartetScreenerCore<Deriv2ScreenerPolicy>& core,
        std::size_t bra_pair_idx,
        const std::vector<std::size_t>& touched_kl,
        std::vector<Candidate>& out_row) const
    {
        const auto& b_impl = detail::impl_of(core.bounds);
        const int i = core.first_shell[bra_pair_idx];
        const int j = core.second_shell[bra_pair_idx];
        const int ai = core.shell_atom[static_cast<std::size_t>(i)];
        const int aj = core.shell_atom[static_cast<std::size_t>(j)];
        const bool bra_same_atom = (ai >= 0 && ai == aj);

        const double s0_bra = b_impl.pairs_sqrt_d0[bra_pair_idx];
        const double s1_bra = b_impl.pair_max_sqrt_d1[bra_pair_idx];
        const double s2_bra = b_impl.pair_max_sqrt_d2[bra_pair_idx];

        out_row.reserve(touched_kl.size());
        for (const std::size_t kl : touched_kl) {
            const int k = core.first_shell[kl];
            const int l = core.second_shell[kl];
            if (skip_same_atom && bra_same_atom) {
                const int ak = core.shell_atom[static_cast<std::size_t>(k)];
                const int al = core.shell_atom[static_cast<std::size_t>(l)];
                if (ak == ai && al == ai) continue;
            }
            const double p_quartet = core.quartet_density_factor(i, j, k, l);
            if (!(p_quartet > 0.0)) continue;
            const double bnd = std::max({
                s2_bra * b_impl.pairs_sqrt_d0[kl],
                s1_bra * b_impl.pair_max_sqrt_d1[kl],
                s0_bra * b_impl.pair_max_sqrt_d2[kl],
            });
            if (bnd * p_quartet >= core.threshold) {
                out_row.push_back({i, j, k, l, bnd});
            }
        }
    }
};

template <class ImplT>
std::unique_ptr<ImplT> clone_scratch_impl(const std::unique_ptr<ImplT>& src)
{
    return src ? std::make_unique<ImplT>(*src) : std::make_unique<ImplT>();
}

template <class ImplT>
void assign_scratch_impl(std::unique_ptr<ImplT>& dst, const std::unique_ptr<ImplT>& src)
{
    if (!dst) dst = std::make_unique<ImplT>();
    if (src) {
        *dst = *src;
    } else {
        dst->reset();
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// `Deriv1ScreenerScratch` & `Deriv1Screener`
// ---------------------------------------------------------------------------

struct LIBAOINT_HIDDEN_IMPL Deriv1ScreenerScratch::Impl
    : ScreenerScratchState<Deriv1QuartetCandidate> {};

Deriv1ScreenerScratch::Deriv1ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv1ScreenerScratch::~Deriv1ScreenerScratch() = default;
Deriv1ScreenerScratch::Deriv1ScreenerScratch(const Deriv1ScreenerScratch& other)
    : impl_(clone_scratch_impl(other.impl_))
{
}
Deriv1ScreenerScratch::Deriv1ScreenerScratch(Deriv1ScreenerScratch&&) noexcept = default;
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(const Deriv1ScreenerScratch& other)
{
    if (this != &other) assign_scratch_impl(impl_, other.impl_);
    return *this;
}
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(Deriv1ScreenerScratch&&) noexcept = default;
void Deriv1ScreenerScratch::reset() noexcept { if (impl_) impl_->reset(); }
Deriv1ScreenerScratch::Impl& Deriv1ScreenerScratch::impl()
{
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

struct LIBAOINT_HIDDEN_IMPL Deriv1Screener::Impl
    : QuartetScreenerCore<Deriv1ScreenerPolicy> {
    using QuartetScreenerCore<Deriv1ScreenerPolicy>::QuartetScreenerCore;
};

Deriv1Screener::Deriv1Screener(
    const SchwarzBounds& bounds,
    double threshold,
    double max_density_factor)
{
    auto impl = std::make_shared<Impl>(bounds, threshold, max_density_factor);
    impl->finalize_pair_lists();
    impl_ = std::move(impl);
}

Deriv1Screener::Deriv1Screener(
    const SchwarzBounds& bounds,
    double threshold,
    const ShellBlockNorms& dnorms,
    double j_scale,
    double k_scale,
    bool use_l1_norms,
    double prescale)
    : Deriv1Screener(
          bounds,
          threshold,
          std::make_shared<const ShellBlockNorms>(dnorms),
          j_scale,
          k_scale,
          use_l1_norms,
          prescale)
{
}

Deriv1Screener::Deriv1Screener(
    const SchwarzBounds& bounds,
    double threshold,
    std::shared_ptr<const ShellBlockNorms> dnorms,
    double j_scale,
    double k_scale,
    bool use_l1_norms,
    double prescale)
{
    auto impl = std::make_shared<Impl>(bounds, threshold, 0.0);
    impl->attach_density_norms(std::move(dnorms), j_scale, k_scale, use_l1_norms, prescale);
    impl->finalize_pair_lists();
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
    if (!impl_) {
        throw std::out_of_range("libaoint::Deriv1Screener::scan_bra_pair: pair index out of range");
    }
    impl_->scan_bra_pair(bra_pair_idx, detail::impl_of(scratch), out_row);
}

std::size_t Deriv1Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv1ScreenerScratch& scratch,
    Deriv1QuartetCandidate* out,
    std::size_t max_out) const
{
    return detail::impl_of(scratch).drain_next_batch(
        impl_.get(), impl_ ? impl_->npair : 0, inout_bra_pair_cursor, out, max_out,
        "libaoint::Deriv1Screener::next_batch",
        [&](std::size_t ij, std::vector<Deriv1QuartetCandidate>& row) {
            scan_bra_pair(ij, scratch, row);
        });
}

// ---------------------------------------------------------------------------
// `Deriv2ScreenerScratch` & `Deriv2Screener`
// ---------------------------------------------------------------------------

struct LIBAOINT_HIDDEN_IMPL Deriv2ScreenerScratch::Impl
    : ScreenerScratchState<Deriv2QuartetCandidate> {};

Deriv2ScreenerScratch::Deriv2ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv2ScreenerScratch::~Deriv2ScreenerScratch() = default;
Deriv2ScreenerScratch::Deriv2ScreenerScratch(const Deriv2ScreenerScratch& other)
    : impl_(clone_scratch_impl(other.impl_))
{
}
Deriv2ScreenerScratch::Deriv2ScreenerScratch(Deriv2ScreenerScratch&&) noexcept = default;
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(const Deriv2ScreenerScratch& other)
{
    if (this != &other) assign_scratch_impl(impl_, other.impl_);
    return *this;
}
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(Deriv2ScreenerScratch&&) noexcept = default;
void Deriv2ScreenerScratch::reset() noexcept { if (impl_) impl_->reset(); }
Deriv2ScreenerScratch::Impl& Deriv2ScreenerScratch::impl()
{
    if (!impl_) impl_ = std::make_unique<Impl>();
    return *impl_;
}

struct LIBAOINT_HIDDEN_IMPL Deriv2Screener::Impl
    : QuartetScreenerCore<Deriv2ScreenerPolicy> {
    using QuartetScreenerCore<Deriv2ScreenerPolicy>::QuartetScreenerCore;
};

Deriv2Screener::Deriv2Screener(
    const SchwarzBounds& bounds,
    double threshold,
    double max_density_factor,
    bool skip_same_atom_quartets)
{
    Deriv2ScreenerPolicy pol;
    pol.skip_same_atom = skip_same_atom_quartets;
    auto impl = std::make_shared<Impl>(bounds, threshold, max_density_factor, std::move(pol));
    impl->finalize_pair_lists();
    impl_ = std::move(impl);
}

Deriv2Screener::Deriv2Screener(
    const SchwarzBounds& bounds,
    double threshold,
    const ShellBlockNorms& dnorms,
    double j_scale,
    double k_scale,
    bool skip_same_atom_quartets,
    bool use_l1_norms,
    double prescale)
    : Deriv2Screener(
          bounds,
          threshold,
          std::make_shared<const ShellBlockNorms>(dnorms),
          j_scale,
          k_scale,
          skip_same_atom_quartets,
          use_l1_norms,
          prescale)
{
}

Deriv2Screener::Deriv2Screener(
    const SchwarzBounds& bounds,
    double threshold,
    std::shared_ptr<const ShellBlockNorms> dnorms,
    double j_scale,
    double k_scale,
    bool skip_same_atom_quartets,
    bool use_l1_norms,
    double prescale)
{
    Deriv2ScreenerPolicy pol;
    pol.skip_same_atom = skip_same_atom_quartets;
    auto impl = std::make_shared<Impl>(bounds, threshold, 0.0, std::move(pol));
    impl->attach_density_norms(std::move(dnorms), j_scale, k_scale, use_l1_norms, prescale);
    impl->finalize_pair_lists();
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
    return impl_ ? impl_->policy.skip_same_atom : false;
}
std::size_t Deriv2Screener::num_bra_pairs() const noexcept { return impl_ ? impl_->npair : 0; }

void Deriv2Screener::scan_bra_pair(
    std::size_t bra_pair_idx,
    Deriv2ScreenerScratch& scratch,
    std::vector<Deriv2QuartetCandidate>& out_row) const
{
    out_row.clear();
    if (!impl_) {
        throw std::out_of_range("libaoint::Deriv2Screener::scan_bra_pair: pair index out of range");
    }
    impl_->scan_bra_pair(bra_pair_idx, detail::impl_of(scratch), out_row);
}

std::size_t Deriv2Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv2ScreenerScratch& scratch,
    Deriv2QuartetCandidate* out,
    std::size_t max_out) const
{
    return detail::impl_of(scratch).drain_next_batch(
        impl_.get(), impl_ ? impl_->npair : 0, inout_bra_pair_cursor, out, max_out,
        "libaoint::Deriv2Screener::next_batch",
        [&](std::size_t ij, std::vector<Deriv2QuartetCandidate>& row) {
            scan_bra_pair(ij, scratch, row);
        });
}

}  // namespace libaoint
