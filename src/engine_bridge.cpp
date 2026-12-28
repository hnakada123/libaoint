// SPDX-License-Identifier: Apache-2.0
//
// Shared public-to-engine shell conversion, derivative-shift attachment,
// derivative output layout mapping, and full 2-body evaluation dispatch.

#include "engine_bridge.hpp"

#include "libaoint/config.h"
#include "libaoint/operator_params.h"

#include "engine/derivative_shift.hpp"
#include "engine/df_2center.hpp"
#include "engine/df_3center.hpp"
#include "engine/eri_dispatch.hpp"
#include "engine/eri_quartet.hpp"
#include "engine/grid_potential_1e.hpp"
#include "engine/math_tables.hpp"
#include "engine/one_electron.hpp"
#include "engine/overlap_3c.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace libaoint::detail {

namespace {

[[noreturn]] void rethrow_one_body_am_limit(
    engine::OneBodyOperator oper,
    int deriv_order,
    int l1,
    int l2)
{
    int limit = max_am(deriv_order);
    const char* const base = [&]() noexcept {
        switch (oper) {
        case engine::OneBodyOperator::overlap: return "overlap";
        case engine::OneBodyOperator::kinetic: return "kinetic";
        case engine::OneBodyOperator::nuclear: return "elecpot";
        case engine::OneBodyOperator::multipole: return "emultipole";
        case engine::OneBodyOperator::sphemultipole: return "sphemultipole";
        case engine::OneBodyOperator::opVop:
            limit = max_am(deriv_order) - 1;
            return "opVop";
        }
        return "elecpot";
    }();
    std::string task(base);
    if (deriv_order > 0) task += std::to_string(deriv_order);
    const int req = std::max({0, l1, l2});
    throw lmax_exceeded(
        task.c_str(),
        static_cast<std::size_t>(std::max(0, limit + 1)),
        static_cast<std::size_t>(req));
}

[[noreturn]] void rethrow_two_body_am_limit(
    unsigned center_mask,
    int deriv_order,
    const std::array<const engine::md_eri::Shell*, 4>& kshells)
{
    const bool is_2c = (center_mask == 0b0101u);
    const bool is_3c = (center_mask == 0b1101u || center_mask == 0b0111u);
    std::string task = is_2c ? "2eri" : (is_3c ? "3eri" : "eri");
    if (deriv_order > 0) task += std::to_string(deriv_order);
    const int limit = (is_2c || is_3c) ? max_am_fitting(deriv_order) : max_am(deriv_order);
    int req = 0;
    for (int pos = 0; pos < 4; ++pos) {
        if ((center_mask & (1u << pos)) != 0u && kshells[static_cast<std::size_t>(pos)] != nullptr) {
            req = std::max(req, kshells[static_cast<std::size_t>(pos)]->l);
        }
    }
    throw lmax_exceeded(
        task.c_str(),
        static_cast<std::size_t>(std::max(0, limit + 1)),
        static_cast<std::size_t>(req));
}

}  // namespace

bool is_unit_shell(const Shell& s) noexcept
{
    return s.alpha.size() == 1 && s.alpha[0] == 0.0 && s.contr.size() == 1 &&
           s.contr[0].l == 0 && s.contr[0].coeff.size() == 1 && s.contr[0].coeff[0] == 1.0;
}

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
    if (s.alpha.size() > max_shell_nprim) {
        throw std::invalid_argument(
            std::string(caller) + ": shell primitive count exceeds max_shell_nprim");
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
    engine::ShellId id,
    engine::md_eri::Shell& out)
{
    const auto& c = s.contr[0];
    out.l = c.l;
    out.center = s.O;
    out.id = id;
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
    engine::ShellId id,
    bool require_positive_exponents,
    bool require_nonempty,
    const char* caller,
    engine::md_eri::Shell& out)
{
    validate_public_shell(s, require_positive_exponents, require_nonempty, caller);
    convert_shell_unchecked(s, id, out);
}

void make_unit_shell(
    const std::array<double, 3>& center,
    engine::md_eri::Shell& out)
{
    out.l = 0;
    out.center = center;
    out.id = engine::ShellId{};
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

std::size_t one_body_compact_set_count(
    engine::OneBodyOperator oper,
    int deriv_order,
    const engine::OneBodyParams& params)
{
    return engine::one_body_pair_set_count(oper, deriv_order, params);
}

void evaluate_one_body_pair(
    engine::OneBodyOperator oper,
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const engine::OneBodyParams& params,
    double* out)
{
    try {
        engine::compute_one_body_pair(oper, deriv_order, sh1, sh2, params, out);
    } catch (const engine::am_limit_exceeded&) {
        rethrow_one_body_am_limit(oper, deriv_order, sh1.l, sh2.l);
    }
}

std::size_t grid_potential_set_count(int deriv_order)
{
    return engine::grid_potential_deriv_set_count(deriv_order);
}

void evaluate_grid_potential_pair(
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double full_scale,
    double erf_scale,
    double omega,
    const std::array<engine::ShellAxisMode, 2>& axis_modes,
    double prescale,
    double* out)
{
    engine::GridPotentialParams params;
    params.potential = {full_scale, erf_scale, omega};
    params.axis_modes = axis_modes;
    params.prescale = prescale;
    try {
        engine::compute_grid_potential_pair(deriv_order, sh1, sh2, grids, ngrids, params, out);
    } catch (const engine::am_limit_exceeded&) {
        throw lmax_exceeded(
            "grid_potential",
            static_cast<std::size_t>(std::max(0, max_am(deriv_order) + 1)),
            static_cast<std::size_t>(std::max({0, sh1.l, sh2.l})));
    }
}

int overlap_3c_max_am(int deriv_order) noexcept
{
    return engine::overlap_3c_max_l(deriv_order);
}

std::size_t overlap_3c_set_count(int deriv_order)
{
    return engine::overlap_3c_set_count(deriv_order);
}

void evaluate_overlap_3c_triplet(
    int deriv_order,
    const engine::md_eri::Shell& sh1,
    const engine::md_eri::Shell& sh2,
    const engine::md_eri::Shell& sh3,
    const std::array<engine::ShellAxisMode, 3>& axis_modes,
    double prescale,
    double* out)
{
    engine::Overlap3cParams params;
    params.axis_modes = axis_modes;
    params.prescale = prescale;
    try {
        engine::compute_overlap_3c_validated(deriv_order, sh1, sh2, sh3, params, out);
    } catch (const engine::am_limit_exceeded&) {
        throw lmax_exceeded(
            "overlap_3c",
            static_cast<std::size_t>(std::max(0, engine::overlap_3c_max_l(deriv_order) + 1)),
            static_cast<std::size_t>(std::max({0, sh1.l, sh2.l, sh3.l})));
    }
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
    try {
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
    } catch (const engine::am_limit_exceeded&) {
        rethrow_two_body_am_limit(
            0b0101u, deriv_order, {&shP, nullptr, &shQ, nullptr});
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
    try {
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
    } catch (const engine::am_limit_exceeded&) {
        rethrow_two_body_am_limit(center_mask, deriv_order, kshells);
    }
}

std::size_t evaluate_two_body_3c_batch(
    const engine::QuartetConfig& base_cfg,
    int deriv_order,
    bool zero_operator,
    const engine::md_eri::Shell* aux_shells_begin,
    const engine::ShellAxisMode* aux_modes_begin,
    const std::size_t* aux_shell_sizes_begin,
    int count,
    const std::uint8_t* pass_flags,
    const std::size_t* out_offs,
    const engine::md_eri::Shell& s_obs1,
    engine::ShellAxisMode mode_obs1,
    const engine::md_eri::Shell& s_obs2,
    engine::ShellAxisMode mode_obs2,
    std::size_t obs_pair_sz,
    std::size_t nsets,
    bool p_on_bra,
    engine::md_eri::Shell& unit_shell_scratch,
    double* out,
    std::uint8_t* nonzero_flags)
{
    const bool can_simd_batch =
        (deriv_order == 0 && !zero_operator && base_cfg.kernel == nullptr && nsets == 1u);

    std::size_t n_evaluated = 0u;
    for (int p = 0; p < count; ) {
        double* cur_out = out + out_offs[p];
        const std::size_t cur_elems = out_offs[p + 1] - out_offs[p];

        if (!pass_flags[p]) {
            std::fill_n(cur_out, cur_elems, 0.0);
            if (nonzero_flags != nullptr) nonzero_flags[p] = 0u;
            ++p;
            continue;
        }

        if (can_simd_batch) {
            try {
                const auto run = engine::try_compute_df_3center_aux_simd_run_d0(
                    base_cfg, aux_shells_begin, aux_modes_begin, pass_flags, out_offs,
                    p, count, s_obs1, mode_obs1, s_obs2, mode_obs2,
                    p_on_bra, out, nonzero_flags);
                if (run.evaluated_count > 0u) {
                    n_evaluated += run.evaluated_count;
                    p = run.next_offset;
                    continue;
                }
            } catch (const engine::am_limit_exceeded&) {
                const auto& sh0 = aux_shells_begin[p];
                if (p_on_bra) {
                    rethrow_two_body_am_limit(0b1101u, 0, {&sh0, nullptr, &s_obs1, &s_obs2});
                } else {
                    rethrow_two_body_am_limit(0b0111u, 0, {&s_obs1, &s_obs2, &sh0, nullptr});
                }
            }
        }

        if (nonzero_flags != nullptr) nonzero_flags[p] = 1u;
        ++n_evaluated;

        const auto& sh0 = aux_shells_begin[p];
        const engine::ShellAxisMode mode0 = aux_modes_begin[p];
        const std::size_t out_size = aux_shell_sizes_begin[p] * obs_pair_sz;
        unit_shell_scratch.center = sh0.center;

        engine::QuartetConfig cfg = base_cfg;
        std::array<const engine::md_eri::Shell*, 4> kshells{};
        std::array<int, 4> center_of_pos{-1, -1, -1, -1};
        unsigned center_mask = 0u;

        if (p_on_bra) {
            kshells = {&sh0, &unit_shell_scratch, &s_obs1, &s_obs2};
            cfg.axis_modes = {
                mode0,
                engine::ShellAxisMode::uniform_cartesian,
                mode_obs1,
                mode_obs2,
            };
            center_of_pos = {0, -1, 1, 2};
            center_mask = 0b1101u;
        } else {
            kshells = {&s_obs1, &s_obs2, &sh0, &unit_shell_scratch};
            cfg.axis_modes = {
                mode_obs1,
                mode_obs2,
                mode0,
                engine::ShellAxisMode::uniform_cartesian,
            };
            center_of_pos = {0, 1, 2, -1};
            center_mask = 0b0111u;
        }

        evaluate_two_body_full(
            cfg, deriv_order, zero_operator, kshells,
            center_of_pos, center_mask, 3, nsets, out_size, cur_out);
        ++p;
    }
    return n_evaluated;
}

int choose_dropped_center_2body(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    int deriv_order,
    unsigned center_mask) noexcept
{
    return engine::choose_derivative_dropped_center(cfg, kshells, deriv_order, center_mask);
}

int choose_dropped_atom_group_2body(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    int deriv_order,
    int group_count,
    const std::array<std::uint8_t, 4>& center_mask_of_group) noexcept
{
    return engine::choose_derivative_dropped_atom_group(
        cfg, kshells, deriv_order, group_count, center_mask_of_group);
}

void evaluate_two_body_deriv1_masked(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    unsigned eval_center_mask,
    const std::array<double*, 12>& slot_ptrs)
{
    try {
        engine::compute_quartet_deriv1(cfg, kshells, eval_center_mask, slot_ptrs);
    } catch (const engine::am_limit_exceeded&) {
        rethrow_two_body_am_limit(engine::real_shell_mask(kshells), 1, kshells);
    }
}

void evaluate_two_body_deriv2_masked(
    const engine::QuartetConfig& cfg,
    const std::array<const engine::md_eri::Shell*, 4>& kshells,
    unsigned eval_center_mask,
    const std::array<double*, 144>& slot_ptrs)
{
    try {
        engine::compute_quartet_deriv2(cfg, kshells, eval_center_mask, slot_ptrs);
    } catch (const engine::am_limit_exceeded&) {
        rethrow_two_body_am_limit(engine::real_shell_mask(kshells), 2, kshells);
    }
}

}  // namespace libaoint::detail
