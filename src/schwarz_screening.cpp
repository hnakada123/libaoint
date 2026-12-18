// SPDX-License-Identifier: Apache-2.0
//
// `Evaluator` quartet screening hooks and translational-invariance error-budget
// selection over `SchwarzBounds` (`check_schwarz_cutoff_2body`,
// `apply_deriv1_bound_screening_2body`, `apply_deriv2_bound_screening`).

#include "schwarz_internal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::detail {

namespace {

bool resolve_2body_sides(
    const SchwarzBounds& bounds,
    BraKet braket,
    int s0, int s1, int s2, int s3,
    SchwarzImpl::SideView& bra_out,
    SchwarzImpl::SideView& ket_out) noexcept
{
    const auto& b = detail::impl_of(bounds);
    const int nsh = bounds.nshells();
    const int naux = bounds.aux_nshells();
    const auto valid_main = [nsh](int s) noexcept { return s >= 0 && s < nsh; };
    const auto valid_aux = [naux](int s) noexcept { return s >= 0 && s < naux; };

    switch (braket) {
    case BraKet::xx_xx:
        if (!valid_main(s0) || !valid_main(s1) || !valid_main(s2) || !valid_main(s3)) {
            return false;
        }
        bra_out = b.pair_side_unchecked(s0, s1);
        ket_out = b.pair_side_unchecked(s2, s3);
        return true;
    case BraKet::xs_xx:
        if (!bounds.has_aux() || !valid_aux(s0) || !valid_main(s2) || !valid_main(s3)) {
            return false;
        }
        bra_out = b.aux_side_unchecked(s0);
        ket_out = b.pair_side_unchecked(s2, s3);
        return true;
    case BraKet::xx_xs:
        if (!bounds.has_aux() || !valid_main(s0) || !valid_main(s1) || !valid_aux(s2)) {
            return false;
        }
        bra_out = b.pair_side_unchecked(s0, s1);
        ket_out = b.aux_side_unchecked(s2);
        return true;
    case BraKet::xs_xs:
        if (!bounds.has_aux() || !valid_aux(s0) || !valid_aux(s2)) {
            return false;
        }
        bra_out = b.aux_side_unchecked(s0);
        ket_out = b.aux_side_unchecked(s2);
        return true;
    default:
        return false;
    }
}

}  // namespace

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

    SchwarzImpl::SideView bra, ket;
    if (!resolve_2body_sides(*bounds, braket, s0, s1, s2, s3, bra, ket)) {
        return true;
    }
    if (deriv_order == 0) {
        return SchwarzImpl::bilinear_d0(bra, ket) * abs_prescale >= cutoff;
    }
    if (deriv_order == 1 && bra.has_d1 && ket.has_d1) {
        return SchwarzImpl::bilinear_max_d1(bra, ket) * abs_prescale >= cutoff;
    }
    if (deriv_order == 2 && bra.has_d2 && ket.has_d2) {
        return SchwarzImpl::bilinear_max_d2(bra, ket) * abs_prescale >= cutoff;
    }
    return true;
}

void apply_deriv1_bound_screening_2body(
    const SchwarzBounds& bounds,
    BraKet braket,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomPlan& plan) noexcept
{
    if (plan.group_count <= 1 || plan.group_count > 4 ||
        plan.active_axes == 0 || !(threshold > 0.0)) {
        return;
    }
    SchwarzImpl::SideView bra, ket;
    if (!resolve_2body_sides(bounds, braket, i, j, k, l, bra, ket) ||
        !bra.has_d1 || !ket.has_d1) {
        return;
    }
    if (!(density_factor > 0.0)) {
        for (auto& m : plan.axis_mask_of_group) m = 0u;
        plan.active_axes = 0u;
        return;
    }

    std::uint8_t new_active = 0u;
    for (int ax = 0; ax < 3; ++ax) {
        const auto axis_bit = static_cast<std::uint8_t>(1u << ax);
        if ((plan.active_axes & axis_bit) == 0u) continue;

        std::array<double, 4> slot_b{{0.0, 0.0, 0.0, 0.0}};
        slot_b[0] = bra.s1_local(ax) * ket.s0;
        if (bra.nslots == 2) {
            slot_b[1] = bra.s1_local(3 + ax) * ket.s0;
        }
        slot_b[2] = bra.s0 * ket.s1_local(ax);
        if (ket.nslots == 2) {
            slot_b[3] = bra.s0 * ket.s1_local(3 + ax);
        }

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

void apply_deriv2_bound_screening_2body(
    const SchwarzBounds& bounds,
    BraKet braket,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomHessianPlan& plan) noexcept
{
    if (plan.group_count <= 1 || plan.group_count > 4 ||
        !plan.any_active || !(threshold > 0.0)) {
        return;
    }
    SchwarzImpl::SideView bra, ket;
    if (!resolve_2body_sides(bounds, braket, i, j, k, l, bra, ket) ||
        !bra.has_d2 || !ket.has_d2) {
        return;
    }
    if (!(density_factor > 0.0)) {
        plan.active_row_mask.fill(0u);
        plan.any_active = false;
        return;
    }

    const std::array<int, 4> slot_coord_base{{
        0,
        (bra.nslots == 2) ? 3 : -1,
        bra.ncoords(),
        (ket.nslots == 2) ? (bra.ncoords() + 3) : -1,
    }};

    struct CandBlock {
        int p;
        int q;
        int g1;
        int ax1;
        int g2;
        int ax2;
        double wb;
    };
    std::array<CandBlock, 78> cands{};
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
                const int b1 = slot_coord_base[static_cast<std::size_t>(c1)];
                if (b1 < 0) continue;
                for (int c2 = 0; c2 < 4; ++c2) {
                    if ((cm2 & (1u << c2)) == 0u) continue;
                    const int b2 = slot_coord_base[static_cast<std::size_t>(c2)];
                    if (b2 < 0) continue;
                    b_sum += SchwarzImpl::bilinear_block_d2(
                        bra, ket, b1 + ax1, b2 + ax2);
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
