// SPDX-License-Identifier: Apache-2.0
//
// `Evaluator` quartet screening hooks and translational-invariance error-budget
// selection over `SchwarzBounds` (`check_schwarz_cutoff_2body`,
// `apply_deriv1_bound_screening`, `apply_deriv2_bound_screening`).

#include "schwarz_internal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::detail {

bool check_schwarz_cutoff_2body(
    const SchwarzBounds* bounds,
    BraKet braket,
    int deriv_order,
    int s0, int s1, int s2, int s3,
    double cutoff,
    double abs_prescale) noexcept
{
    if (bounds == nullptr || !(cutoff > 0.0)) return true;
    if (!(abs_prescale > 0.0)) return false;
    const auto& b = bounds->impl();
    const int nsh = bounds->nshells();
    const int naux = bounds->aux_nshells();
    auto valid_main = [nsh](int s) noexcept { return s >= 0 && s < nsh; };
    auto valid_aux = [naux](int s) noexcept { return s >= 0 && s < naux; };

    auto eval_4c = [&](int i, int j, int k, int l) noexcept {
        if (!valid_main(i) || !valid_main(j) || !valid_main(k) || !valid_main(l)) return true;
        const std::size_t ij = b.tri_index(i, j);
        const std::size_t kl = b.tri_index(k, l);
        if (deriv_order == 0) {
            return (b.pairs_sqrt_d0[ij] * b.pairs_sqrt_d0[kl]) * abs_prescale >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_deriv1()) {
            const double bnd = std::max(
                b.pair_max_sqrt_d1[ij] * b.pairs_sqrt_d0[kl],
                b.pairs_sqrt_d0[ij] * b.pair_max_sqrt_d1[kl]);
            return bnd * abs_prescale >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_deriv2()) {
            const double bnd = std::max({
                b.pair_max_sqrt_d2[ij] * b.pairs_sqrt_d0[kl],
                b.pair_max_sqrt_d1[ij] * b.pair_max_sqrt_d1[kl],
                b.pairs_sqrt_d0[ij] * b.pair_max_sqrt_d2[kl],
            });
            return bnd * abs_prescale >= cutoff;
        }
        return true;
    };

    auto eval_3c = [&](int p_aux, int i, int j) noexcept {
        if (!bounds->has_aux() || !valid_aux(p_aux) || !valid_main(i) || !valid_main(j)) {
            return true;
        }
        const auto sp = static_cast<std::size_t>(p_aux);
        const std::size_t ij = b.tri_index(i, j);
        if (deriv_order == 0) {
            return (b.aux_sqrt_d0[sp] * b.pairs_sqrt_d0[ij]) * abs_prescale >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_deriv1() && bounds->has_aux_deriv1()) {
            const double bnd = std::max(
                b.aux_max_sqrt_d1[sp] * b.pairs_sqrt_d0[ij],
                b.aux_sqrt_d0[sp] * b.pair_max_sqrt_d1[ij]);
            return bnd * abs_prescale >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_deriv2() && bounds->has_aux_deriv2()) {
            const double bnd = std::max({
                b.aux_max_sqrt_d2[sp] * b.pairs_sqrt_d0[ij],
                b.aux_max_sqrt_d1[sp] * b.pair_max_sqrt_d1[ij],
                b.aux_sqrt_d0[sp] * b.pair_max_sqrt_d2[ij],
            });
            return bnd * abs_prescale >= cutoff;
        }
        return true;
    };

    auto eval_2c = [&](int p_aux, int q_aux) noexcept {
        if (!bounds->has_aux() || !valid_aux(p_aux) || !valid_aux(q_aux)) return true;
        const auto sp = static_cast<std::size_t>(p_aux);
        const auto sq = static_cast<std::size_t>(q_aux);
        if (deriv_order == 0) {
            return (b.aux_sqrt_d0[sp] * b.aux_sqrt_d0[sq]) * abs_prescale >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_aux_deriv1()) {
            const double bnd = std::max(
                b.aux_max_sqrt_d1[sp] * b.aux_sqrt_d0[sq],
                b.aux_sqrt_d0[sp] * b.aux_max_sqrt_d1[sq]);
            return bnd * abs_prescale >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_aux_deriv2()) {
            const double bnd = std::max({
                b.aux_max_sqrt_d2[sp] * b.aux_sqrt_d0[sq],
                b.aux_max_sqrt_d1[sp] * b.aux_max_sqrt_d1[sq],
                b.aux_sqrt_d0[sp] * b.aux_max_sqrt_d2[sq],
            });
            return bnd * abs_prescale >= cutoff;
        }
        return true;
    };

    switch (braket) {
    case BraKet::xx_xx: return eval_4c(s0, s1, s2, s3);
    case BraKet::xs_xx: return eval_3c(s0, s2, s3);
    case BraKet::xx_xs: return eval_3c(s2, s0, s1);
    case BraKet::xs_xs: return eval_2c(s0, s2);
    default:            return true;
    }
}

void apply_deriv1_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomPlan& plan) noexcept
{
    if (!bounds.has_deriv1() || plan.group_count <= 1 || plan.group_count > 4 ||
        plan.active_axes == 0 || !(threshold > 0.0)) {
        return;
    }
    const int nsh = bounds.nshells();
    if (i < 0 || i >= nsh || j < 0 || j >= nsh || k < 0 || k >= nsh || l < 0 || l >= nsh) {
        return;
    }
    if (!(density_factor > 0.0)) {
        for (auto& m : plan.axis_mask_of_group) m = 0u;
        plan.active_axes = 0u;
        return;
    }

    const auto& b_impl = bounds.impl();
    const double s_ij = b_impl.pairs_sqrt_d0[b_impl.tri_index(i, j)];
    const double s_kl = b_impl.pairs_sqrt_d0[b_impl.tri_index(k, l)];

    std::uint8_t new_active = 0u;
    for (int ax = 0; ax < 3; ++ax) {
        const auto axis_bit = static_cast<std::uint8_t>(1u << ax);
        if ((plan.active_axes & axis_bit) == 0u) continue;

        const std::array<double, 4> slot_b{
            b_impl.first_norm_unchecked(i, j, ax) * s_kl,
            b_impl.second_norm_unchecked(i, j, ax) * s_kl,
            s_ij * b_impl.first_norm_unchecked(k, l, ax),
            s_ij * b_impl.second_norm_unchecked(k, l, ax),
        };

        std::array<double, 4> group_b{{0.0, 0.0, 0.0, 0.0}};
        double total_b = 0.0;
        for (int g = 0; g < plan.group_count; ++g) {
            const std::uint8_t cmask = plan.center_mask_of_group[static_cast<std::size_t>(g)];
            double gb = 0.0;
            for (int pos = 0; pos < 4; ++pos) {
                if (cmask & (1u << pos)) gb += slot_b[static_cast<std::size_t>(pos)];
            }
            group_b[static_cast<std::size_t>(g)] = gb;
            total_b += gb;
        }

        double max_tight_b = 0.0;
        for (int g = 0; g < plan.group_count; ++g) {
            const double bg = group_b[static_cast<std::size_t>(g)];
            const double tight = std::min(bg, total_b - bg);
            max_tight_b = std::max(max_tight_b, tight);
        }
        if (max_tight_b * density_factor < threshold) {
            for (int g = 0; g < plan.group_count; ++g) {
                plan.axis_mask_of_group[static_cast<std::size_t>(g)] &=
                    static_cast<std::uint8_t>(~axis_bit);
            }
            continue;
        }

        std::array<int, 4> order{{0, 1, 2, 3}};
        int n_cand = 0;
        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            if ((plan.axis_mask_of_group[static_cast<std::size_t>(g)] & axis_bit) == 0u) continue;
            order[static_cast<std::size_t>(n_cand++)] = g;
        }
        for (int a = 1; a < n_cand; ++a) {
            const int key = order[static_cast<std::size_t>(a)];
            const double key_b = group_b[static_cast<std::size_t>(key)];
            int b = a - 1;
            while (b >= 0 &&
                   group_b[static_cast<std::size_t>(order[static_cast<std::size_t>(b)])] > key_b) {
                order[static_cast<std::size_t>(b + 1)] = order[static_cast<std::size_t>(b)];
                --b;
            }
            order[static_cast<std::size_t>(b + 1)] = key;
        }

        double omitted_sum = 0.0;
        for (int idx = 0; idx < n_cand; ++idx) {
            const int g = order[static_cast<std::size_t>(idx)];
            const double bg = group_b[static_cast<std::size_t>(g)];
            if ((omitted_sum + bg) * density_factor < threshold) {
                omitted_sum += bg;
                plan.axis_mask_of_group[static_cast<std::size_t>(g)] &=
                    static_cast<std::uint8_t>(~axis_bit);
            }
        }

        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            if (plan.axis_mask_of_group[static_cast<std::size_t>(g)] & axis_bit) {
                new_active |= axis_bit;
                break;
            }
        }
    }
    plan.active_axes = new_active;
}

void apply_deriv2_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomHessianPlan& plan) noexcept
{
    if (!bounds.has_deriv2() || plan.group_count <= 1 || plan.group_count > 4 ||
        !plan.any_active || !(threshold > 0.0)) {
        return;
    }
    const int nsh = bounds.nshells();
    if (i < 0 || i >= nsh || j < 0 || j >= nsh || k < 0 || k >= nsh || l < 0 || l >= nsh) {
        return;
    }
    if (!(density_factor > 0.0)) {
        plan.active_row_mask.fill(0u);
        plan.any_active = false;
        return;
    }

    const auto& b_impl = bounds.impl();
    const double s_ij = b_impl.pairs_sqrt_d0[b_impl.tri_index(i, j)];
    const double s_kl = b_impl.pairs_sqrt_d0[b_impl.tri_index(k, l)];
    auto block_bound_unchecked = [&](int P, int Q) noexcept -> double {
        if (P > Q) std::swap(P, Q);
        const bool p_bra = (P < 6);
        const bool q_bra = (Q < 6);
        if (p_bra && q_bra) {
            return b_impl.deriv2_pair_norm_unchecked(i, j, P, Q) * s_kl;
        }
        if (!p_bra && !q_bra) {
            return s_ij * b_impl.deriv2_pair_norm_unchecked(k, l, P - 6, Q - 6);
        }
        return b_impl.deriv1_local_norm_unchecked(i, j, P) *
               b_impl.deriv1_local_norm_unchecked(k, l, Q - 6);
    };

    struct CandBlock {
        int p;
        int q;
        int g1;
        int ax1;
        int g2;
        int ax2;
        double wb;
    };
    std::array<CandBlock, 45> cands{};
    int n_cand = 0;

    const int ncoord = 3 * plan.group_count;
    for (int p = 0; p < ncoord; ++p) {
        const int g1 = p / 3;
        if (g1 == plan.skipped_group) continue;
        const int ax1 = p % 3;
        const std::uint8_t cm1 = plan.center_mask_of_group[static_cast<std::size_t>(g1)];
        for (int q = p; q < ncoord; ++q) {
            const int g2 = q / 3;
            if (g2 == plan.skipped_group) continue;
            if (!plan.is_block_active(p, q)) continue;
            const int ax2 = q % 3;
            const std::uint8_t cm2 = plan.center_mask_of_group[static_cast<std::size_t>(g2)];

            double b_sum = 0.0;
            for (int c1 = 0; c1 < 4; ++c1) {
                if ((cm1 & (1u << c1)) == 0u) continue;
                for (int c2 = 0; c2 < 4; ++c2) {
                    if ((cm2 & (1u << c2)) == 0u) continue;
                    b_sum += block_bound_unchecked(3 * c1 + ax1, 3 * c2 + ax2);
                }
            }
            const double wb = b_sum * density_factor;
            if (wb < threshold) {
                cands[static_cast<std::size_t>(n_cand++)] = {p, q, g1, ax1, g2, ax2, wb};
            }
        }
    }

    if (n_cand == 0) return;

    std::sort(cands.begin(), cands.begin() + n_cand,
              [](const CandBlock& a, const CandBlock& b) { return a.wb < b.wb; });

    const bool has_skipped =
        (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count);
    double row_err[12][3]{};
    double ss_err[3][3]{};

    for (int idx = 0; idx < n_cand; ++idx) {
        const auto& c = cands[static_cast<std::size_t>(idx)];
        if (has_skipped) {
            const int u = std::min(c.ax1, c.ax2);
            const int v = std::max(c.ax1, c.ax2);
            const double ss_add = (c.p < c.q && c.ax1 == c.ax2) ? (2.0 * c.wb) : c.wb;
            if (ss_err[u][v] + ss_add >= threshold) continue;
            if (c.p == c.q) {
                if (row_err[c.p][c.ax1] + c.wb >= threshold) continue;
                row_err[c.p][c.ax1] += c.wb;
            } else {
                if (row_err[c.p][c.ax2] + c.wb >= threshold) continue;
                if (row_err[c.q][c.ax1] + c.wb >= threshold) continue;
                row_err[c.p][c.ax2] += c.wb;
                row_err[c.q][c.ax1] += c.wb;
            }
            ss_err[u][v] += ss_add;
        }
        plan.active_row_mask[static_cast<std::size_t>(c.p)] &=
            static_cast<std::uint16_t>(~(1u << (c.q - c.p)));
    }

    bool any = false;
    for (int p = 0; p < ncoord; ++p) {
        if (plan.active_row_mask[static_cast<std::size_t>(p)] != 0u) {
            any = true;
            break;
        }
    }
    plan.any_active = any;
}

}  // namespace libaoint::detail
