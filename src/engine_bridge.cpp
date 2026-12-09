// SPDX-License-Identifier: Apache-2.0
//
// Shared public-to-engine shell conversion, derivative-shift attachment,
// derivative output layout mapping, and full 2-body evaluation dispatch.

#include "engine_bridge.hpp"

#include "engine/derivative_shift.hpp"
#include "engine/df_2center.hpp"
#include "engine/eri_quartet.hpp"
#include "engine/math_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace libaoint::detail {

void validate_public_shell(
    const Shell& s,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            std::string(caller) +
            ": generally contracted shells are not supported (split into one contraction per shell)");
    }
    const auto& c = s.contr[0];
    if (c.l < 0 || c.l > max_shell_am) {
        throw std::invalid_argument(
            std::string(caller) + ": angular momentum out of valid range");
    }
    if (require_nonempty && s.alpha.empty()) {
        throw std::invalid_argument(
            std::string(caller) + ": shell has zero primitives");
    }
    if (c.coeff.size() != s.alpha.size()) {
        throw std::invalid_argument(
            std::string(caller) + ": number of coefficients != number of exponents");
    }
    if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
        throw std::invalid_argument(
            std::string(caller) + ": shell center coordinates must be finite");
    }
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        const double a = s.alpha[p];
        if (!std::isfinite(a) || (require_positive_exponents && !(a > 0.0))) {
            throw std::invalid_argument(
                std::string(caller) +
                (require_positive_exponents
                     ? ": primitive exponents must be finite and positive"
                     : ": primitive exponents must be finite"));
        }
        if (!std::isfinite(c.coeff[p])) {
            throw std::invalid_argument(
                std::string(caller) + ": primitive coefficients must be finite");
        }
    }
}

void convert_shell_unchecked(
    const Shell& s,
    std::uint64_t uid,
    engine::md_eri::Shell& out)
{
    const auto& c = s.contr[0];
    out.l = c.l;
    out.center = s.O;
    out.uid = uid;
    out.uid_shift_depth = 0;
    out.shifted_up = nullptr;
    out.shifted_dn = nullptr;
    out.primitives.resize(s.alpha.size());
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        out.primitives[p].exponent = s.alpha[p];
        out.primitives[p].coefficient = c.coeff[p];
    }
    out.single_prim_inv_exp =
        (s.alpha.size() == 1 && s.alpha[0] > 0.0) ? (1.0 / s.alpha[0]) : 0.0;
}

void validate_and_convert_shell(
    const Shell& s,
    std::uint64_t uid,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller,
    engine::md_eri::Shell& out)
{
    validate_public_shell(s, require_positive_exponents, require_nonempty, caller);
    convert_shell_unchecked(s, uid, out);
}

void make_unit_shell(
    const std::array<double, 3>& center,
    engine::md_eri::Shell& out)
{
    out.l = 0;
    out.center = center;
    out.uid = 0;
    out.uid_shift_depth = 0;
    out.single_prim_inv_exp = 0.0;
    out.shifted_up = nullptr;
    out.shifted_dn = nullptr;
    out.primitives.resize(1);
    out.primitives[0].exponent = 0.0;
    out.primitives[0].coefficient = 1.0;
}

void attach_shifted_shells_d1(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1)
{
    if (base.l >= 0 && base.l < engine::kGeneralMaxL) {
        engine::make_derivative_shifted_shell(base, 1, base.l + 1, up1, /*update_uid=*/true);
        base.shifted_up = &up1;
    }
    if (base.l >= 1 && base.l - 1 <= engine::kGeneralMaxL) {
        engine::make_derivative_shifted_shell(base, 1, base.l - 1, dn1, /*update_uid=*/true);
        base.shifted_dn = &dn1;
    }
}

void attach_shifted_shells_d2(
    engine::md_eri::Shell& base,
    engine::md_eri::Shell& up1,
    engine::md_eri::Shell& dn1,
    engine::md_eri::Shell& up2,
    engine::md_eri::Shell& mid2,
    engine::md_eri::Shell& dn2)
{
    bool mid_built = false;
    if (base.shifted_up != nullptr) {
        if (up1.l >= 0 && up1.l < engine::kGeneralMaxL) {
            engine::make_derivative_shifted_shell(up1, 1, up1.l + 1, up2, /*update_uid=*/true);
            up1.shifted_up = &up2;
        }
        engine::make_derivative_shifted_shell(up1, 1, base.l, mid2, /*update_uid=*/true);
        up1.shifted_dn = &mid2;
        mid_built = true;
    }
    if (base.shifted_dn != nullptr) {
        if (!mid_built && base.l <= engine::kGeneralMaxL) {
            engine::make_derivative_shifted_shell(dn1, 1, base.l, mid2, /*update_uid=*/true);
            mid_built = true;
        }
        if (mid_built) {
            dn1.shifted_up = &mid2;
        }
        if (dn1.l >= 1 && dn1.l - 1 <= engine::kGeneralMaxL) {
            engine::make_derivative_shifted_shell(dn1, 1, dn1.l - 1, dn2, /*update_uid=*/true);
            dn1.shifted_dn = &dn2;
        }
    }
}

std::size_t nuclear_deriv2_compact_index(std::size_t P, std::size_t Q) noexcept
{
    if (Q < 6) {
        return static_cast<std::size_t>(
            engine::tri_index(6, static_cast<int>(P), static_cast<int>(Q)));
    }
    const std::size_t cq = (Q - 6) / 3;
    const std::size_t jj = (Q - 6) % 3;
    if (P < 6) {
        return 21 + 24 * cq + 3 * P + jj;
    }
    if ((P - 6) / 3 == cq) {
        const std::size_t ii = (P - 6) % 3;
        return 21 + 24 * cq + 18 +
               static_cast<std::size_t>(
                   engine::tri_index(3, static_cast<int>(ii), static_cast<int>(jj)));
    }
    return kVanishingDeriv2Index;
}

void evaluate_df_2center_full(
    const engine::QuartetConfig& cfg,
    int deriv_order,
    bool zero_operator,
    const engine::md_eri::Shell& shP,
    const engine::md_eri::Shell& shQ,
    std::size_t nsets,
    std::size_t out_size,
    double* out)
{
    if (zero_operator) {
        std::fill_n(out, nsets * out_size, 0.0);
        return;
    }
    if (deriv_order == 0) {
        const engine::Df2cShiftBlock blk{0, 0, 0, cfg.prescale, out};
        engine::compute_df_2center_blocks(cfg, shP, shQ, 0, &blk, 1);
    } else if (deriv_order == 1) {
        const engine::Df2cShiftBlock blks[3] = {
            {1, 0, 0, cfg.prescale, out},
            {0, 1, 0, cfg.prescale, out + out_size},
            {0, 0, 1, cfg.prescale, out + 2 * out_size},
        };
        engine::compute_df_2center_blocks(cfg, shP, shQ, 1, blks, 3);
        const double* __restrict__ src_p = out;
        double* __restrict__ dst_q = out + 3 * out_size;
        const std::size_t n3 = 3 * out_size;
        for (std::size_t k = 0; k < n3; ++k) dst_q[k] = -src_p[k];
    } else {
        // Upper triangle over (P_x, P_y, P_z, Q_x, Q_y, Q_z) (21 shell sets):
        //   PP upper triangle sits at set indices {0, 1, 2, 6, 7, 11}.
        //   PQ 3x3 block sits at {3, 4, 5}, {8, 9, 10}, {12, 13, 14} (= -H_PP).
        //   QQ upper triangle sits at {15, 16, 17, 18, 19, 20} (= +H_PP).
        const engine::Df2cShiftBlock blks[6] = {
            {2, 0, 0, cfg.prescale, out + 0 * out_size},
            {1, 1, 0, cfg.prescale, out + 1 * out_size},
            {1, 0, 1, cfg.prescale, out + 2 * out_size},
            {0, 2, 0, cfg.prescale, out + 6 * out_size},
            {0, 1, 1, cfg.prescale, out + 7 * out_size},
            {0, 0, 2, cfg.prescale, out + 11 * out_size},
        };
        engine::compute_df_2center_blocks(cfg, shP, shQ, 2, blks, 6);

        auto copy_neg = [out_size](double* __restrict__ dst, const double* __restrict__ src) {
            for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
        };
        auto copy_pos = [out_size](double* __restrict__ dst, const double* __restrict__ src) {
            std::memcpy(dst, src, out_size * sizeof(double));
        };

        const double* const h_xx = out + 0 * out_size;
        const double* const h_xy = out + 1 * out_size;
        const double* const h_xz = out + 2 * out_size;
        const double* const h_yy = out + 6 * out_size;
        const double* const h_yz = out + 7 * out_size;
        const double* const h_zz = out + 11 * out_size;

        copy_neg(out + 3 * out_size, h_xx);
        copy_neg(out + 4 * out_size, h_xy);
        copy_neg(out + 5 * out_size, h_xz);

        copy_neg(out + 8 * out_size, h_xy);
        copy_neg(out + 9 * out_size, h_yy);
        copy_neg(out + 10 * out_size, h_yz);

        copy_neg(out + 12 * out_size, h_xz);
        copy_neg(out + 13 * out_size, h_yz);
        copy_neg(out + 14 * out_size, h_zz);

        copy_pos(out + 15 * out_size, h_xx);
        copy_pos(out + 16 * out_size, h_xy);
        copy_pos(out + 17 * out_size, h_xz);
        copy_pos(out + 18 * out_size, h_yy);
        copy_pos(out + 19 * out_size, h_yz);
        copy_pos(out + 20 * out_size, h_zz);
    }
}

void evaluate_two_body_full(
    const engine::QuartetConfig& cfg,
    int deriv_order,
    bool zero_operator,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    const std::array<int, 4>& center_of_pos,
    unsigned center_mask,
    int ncenter,
    std::size_t nsets,
    std::size_t out_size,
    double* out)
{
    if (zero_operator) {
        std::fill_n(out, nsets * out_size, 0.0);
        return;
    }
    if (center_mask == 0b0101u && ncenter == 2) {
        evaluate_df_2center_full(
            cfg, deriv_order, false, *kshells[0], *kshells[2], nsets, out_size, out);
        return;
    }
    if (deriv_order == 0) {
        engine::compute_quartet(cfg, *kshells[0], *kshells[1], *kshells[2], *kshells[3], out);
    } else if (deriv_order == 1) {
        std::array<double*, 12> out_ptrs{};
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const int c = center_of_pos[static_cast<std::size_t>(pos)];
            for (int ax = 0; ax < 3; ++ax) {
                out_ptrs[static_cast<std::size_t>(3 * pos + ax)] =
                    out + static_cast<std::size_t>(3 * c + ax) * out_size;
            }
        }
        engine::compute_quartet_deriv1(cfg, kshells, center_mask, out_ptrs);
    } else {
        const int ncoord = 3 * ncenter;
        std::array<double*, 144> out_ptrs{};
        for (int p = 0; p < 12; ++p) {
            const int pos_p = p / 3;
            if ((center_mask & (1u << pos_p)) == 0) continue;
            const int P = 3 * center_of_pos[static_cast<std::size_t>(pos_p)] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int pos_q = q / 3;
                if ((center_mask & (1u << pos_q)) == 0) continue;
                const int Q = 3 * center_of_pos[static_cast<std::size_t>(pos_q)] + (q % 3);
                const auto idx = static_cast<std::size_t>(engine::tri_index(ncoord, P, Q));
                out_ptrs[static_cast<std::size_t>(p * 12 + q)] = out + idx * out_size;
            }
        }
        engine::compute_quartet_deriv2(cfg, kshells, center_mask, out_ptrs);
    }
}

}  // namespace libaoint::detail
