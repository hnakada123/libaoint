// SPDX-License-Identifier: Apache-2.0
//
// ERI 1st and 2nd nuclear-coordinate derivative orchestrator:
//   - translational invariance centre omission & recovery
//   - 2-centre DF Hermite fast path
//   - 1-pass SIMD Direct Rys derivative fast path
//   - shift-and-fold contraction over shifted PH+MD / Rys / general quartets

#include "eri_quartet.hpp"
#include "eri_quartet_internal.hpp"

#include "axis_transform.hpp"
#include "derivative_shift.hpp"
#include "df_2center.hpp"
#include "eri_dispatch.hpp"
#include "ph_frame.hpp"
#include "rys_direct.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

struct EriDerivScratch {
    std::array<std::vector<double>, 2> shifted;
    std::vector<double> mixed;
    std::array<std::vector<double>, 3> work_deriv;
    std::array<std::vector<double>, 9> work_blocks;
    std::vector<double> mid_block;
    std::array<md_eri::Shell, 2> shifted_shell;
    std::array<std::array<md_eri::Shell, 2>, 4> first_shell;
    std::array<md_eri::Shell, 2> second_shell;
};

EriDerivScratch& eri_deriv_scratch()
{
    static thread_local EriDerivScratch s;
    return s;
}

unsigned real_center_mask(const std::array<const md_eri::Shell*, 4>& shells) noexcept
{
    unsigned mask = 0;
    for (int c = 0; c < 4; ++c) {
        if (!is_unit_shell(*shells[static_cast<std::size_t>(c)])) {
            mask |= (1u << c);
        }
    }
    return mask;
}

void compute_shifted_quartet(
    const QuartetConfig& config,
    std::array<const md_eri::Shell*, 4> shells,
    std::vector<double>& out)
{
    const auto dims = quartet_output_dims(shells, config.axis_modes);
    out.resize(dims_size(dims));
    compute_quartet(config, *shells[0], *shells[1], *shells[2], *shells[3], out.data());
}

void accumulate_folded_shifted_components(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int center,
    const DerivativeShiftMap& term) noexcept
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const int nsource = derivative_dims[static_cast<std::size_t>(center)];
    std::array<int, 3> other{};
    int k = 0;
    for (int pos = 0; pos < 4; ++pos) {
        if (pos != center) other[static_cast<std::size_t>(k++)] = pos;
    }
    const int n0 = derivative_dims[static_cast<std::size_t>(other[0])];
    const int n1 = derivative_dims[static_cast<std::size_t>(other[1])];
    const int n2 = derivative_dims[static_cast<std::size_t>(other[2])];
    for (int s = 0; s < nsource; ++s) {
        const int t = term.shifted_by_source[static_cast<std::size_t>(s)];
        if (t < 0) continue;
        const double scale = term.scale_by_source[static_cast<std::size_t>(s)];
        double* dst_s = derivative + static_cast<std::size_t>(s) * dst_stride[static_cast<std::size_t>(center)];
        const double* src_t = shifted + static_cast<std::size_t>(t) * src_stride[static_cast<std::size_t>(center)];
        for (int i0 = 0; i0 < n0; ++i0) {
            double* d0 = dst_s + static_cast<std::size_t>(i0) * dst_stride[static_cast<std::size_t>(other[0])];
            const double* s0 = src_t + static_cast<std::size_t>(i0) * src_stride[static_cast<std::size_t>(other[0])];
            for (int i1 = 0; i1 < n1; ++i1) {
                double* d1 = d0 + static_cast<std::size_t>(i1) * dst_stride[static_cast<std::size_t>(other[1])];
                const double* s1 = s0 + static_cast<std::size_t>(i1) * src_stride[static_cast<std::size_t>(other[1])];
                const std::size_t ds2 = dst_stride[static_cast<std::size_t>(other[2])];
                const std::size_t ss2 = src_stride[static_cast<std::size_t>(other[2])];
                if (ds2 == 1u && ss2 == 1u) {
                    for (int i2 = 0; i2 < n2; ++i2) {
                        d1[i2] += scale * s1[i2];
                    }
                } else {
                    for (int i2 = 0; i2 < n2; ++i2) {
                        d1[static_cast<std::size_t>(i2) * ds2] +=
                            scale * s1[static_cast<std::size_t>(i2) * ss2];
                    }
                }
            }
        }
    }
}

void accumulate_second_derivative_term(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int first_center,
    const DerivativeShiftMap& first_term,
    int second_center,
    const DerivativeShiftMap& second_term) noexcept
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const auto X = static_cast<std::size_t>(first_center);
    const auto Y = static_cast<std::size_t>(second_center);

    std::array<std::size_t, 3> rest{};
    int nrest = 0;
    for (std::size_t pos = 0; pos < 4; ++pos) {
        if (pos != X && pos != Y) rest[static_cast<std::size_t>(nrest++)] = pos;
    }
    std::array<int, 3> n{1, 1, 1};
    std::array<std::size_t, 3> ds{0, 0, 0}, ss{0, 0, 0};
    for (int k = 0; k < nrest; ++k) {
        const auto pos = rest[static_cast<std::size_t>(k)];
        n[static_cast<std::size_t>(k)] = derivative_dims[pos];
        ds[static_cast<std::size_t>(k)] = dst_stride[pos];
        ss[static_cast<std::size_t>(k)] = src_stride[pos];
    }
    auto inner = [&](std::size_t dbase, std::size_t sbase, double scale) noexcept {
        if (ds[2] == 1u && ss[2] == 1u) {
            for (int i0 = 0; i0 < n[0]; ++i0) {
                for (int i1 = 0; i1 < n[1]; ++i1) {
                    double* __restrict__ d =
                        derivative + dbase + static_cast<std::size_t>(i0) * ds[0] +
                        static_cast<std::size_t>(i1) * ds[1];
                    const double* __restrict__ sp =
                        shifted + sbase + static_cast<std::size_t>(i0) * ss[0] +
                        static_cast<std::size_t>(i1) * ss[1];
                    for (int i2 = 0; i2 < n[2]; ++i2) {
                        d[i2] += scale * sp[i2];
                    }
                }
            }
            return;
        }
        for (int i0 = 0; i0 < n[0]; ++i0) {
            for (int i1 = 0; i1 < n[1]; ++i1) {
                double* d = derivative + dbase + static_cast<std::size_t>(i0) * ds[0] +
                            static_cast<std::size_t>(i1) * ds[1];
                const double* sp = shifted + sbase + static_cast<std::size_t>(i0) * ss[0] +
                                   static_cast<std::size_t>(i1) * ss[1];
                for (int i2 = 0; i2 < n[2]; ++i2) {
                    d[static_cast<std::size_t>(i2) * ds[2]] +=
                        scale * sp[static_cast<std::size_t>(i2) * ss[2]];
                }
            }
        }
    };

    if (X == Y) {
        for (int a = 0; a < derivative_dims[X]; ++a) {
            const int t1 = first_term.shifted_by_source[static_cast<std::size_t>(a)];
            if (t1 < 0) continue;
            const int t2 = second_term.shifted_by_source[static_cast<std::size_t>(t1)];
            if (t2 < 0) continue;
            const double scale =
                first_term.scale_by_source[static_cast<std::size_t>(a)] *
                second_term.scale_by_source[static_cast<std::size_t>(t1)];
            inner(static_cast<std::size_t>(a) * dst_stride[X],
                  static_cast<std::size_t>(t2) * src_stride[X], scale);
        }
        return;
    }
    for (int a = 0; a < derivative_dims[X]; ++a) {
        const int ta = first_term.shifted_by_source[static_cast<std::size_t>(a)];
        if (ta < 0) continue;
        const double sa = first_term.scale_by_source[static_cast<std::size_t>(a)];
        for (int b = 0; b < derivative_dims[Y]; ++b) {
            const int tb = second_term.shifted_by_source[static_cast<std::size_t>(b)];
            if (tb < 0) continue;
            const double sb = second_term.scale_by_source[static_cast<std::size_t>(b)];
            inner(static_cast<std::size_t>(a) * dst_stride[X] +
                      static_cast<std::size_t>(b) * dst_stride[Y],
                  static_cast<std::size_t>(ta) * src_stride[X] +
                      static_cast<std::size_t>(tb) * src_stride[Y],
                  sa * sb);
        }
    }
}

const DerivativeShiftMap* shift_term(
    const DerivativeShiftSource& source, int variant) noexcept
{
    const DerivativeShiftMap& term = variant == 0 ? source.raised : source.lowered;
    return term.present ? &term : nullptr;
}

inline void make_shifted_shell(const md_eri::Shell& src, int variant, md_eri::Shell& out)
{
    make_derivative_shifted_shell(
        src, 1, src.l + (variant == 0 ? 1 : -1), out, /*update_uid=*/true);
}

void fill_translational_invariance_deriv1(
    unsigned center_mask, int dropped, std::size_t out_size,
    const std::array<double*, 12>& out) noexcept
{
    for (int axis = 0; axis < 3; ++axis) {
        double* dst = out[static_cast<std::size_t>(3 * dropped + axis)];
        std::fill(dst, dst + out_size, 0.0);
        for (int c = 0; c < 4; ++c) {
            if (c == dropped || (center_mask & (1u << c)) == 0) continue;
            const double* src = out[static_cast<std::size_t>(3 * c + axis)];
            for (std::size_t i = 0; i < out_size; ++i) dst[i] -= src[i];
        }
    }
}

void fill_translational_invariance_deriv2(
    unsigned center_mask, int dropped, std::size_t out_size,
    const std::array<double*, 144>& out) noexcept
{
    auto sym_ptr = [&](int p, int q) noexcept -> double* {
        if (p > q) std::swap(p, q);
        return out[static_cast<std::size_t>(p * 12 + q)];
    };
    // H(Xi, Dj) = -sum_{Y != D} H(Xi, Yj)
    for (int cX = 0; cX < 4; ++cX) {
        if (cX == dropped || (center_mask & (1u << cX)) == 0) continue;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double* dst = sym_ptr(3 * cX + i, 3 * dropped + j);
                std::fill(dst, dst + out_size, 0.0);
                for (int cY = 0; cY < 4; ++cY) {
                    if (cY == dropped || (center_mask & (1u << cY)) == 0) continue;
                    const double* src = sym_ptr(3 * cX + i, 3 * cY + j);
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] -= src[k];
                }
            }
        }
    }
    // H(Di, Dj) = -sum_{X != D} H(Xi, Dj)
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* dst = sym_ptr(3 * dropped + i, 3 * dropped + j);
            std::fill(dst, dst + out_size, 0.0);
            for (int cX = 0; cX < 4; ++cX) {
                if (cX == dropped || (center_mask & (1u << cX)) == 0) continue;
                const double* src = sym_ptr(3 * cX + i, 3 * dropped + j);
                for (std::size_t k = 0; k < out_size; ++k) dst[k] -= src[k];
            }
        }
    }
}

void evaluate_quartet_deriv1_mask(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out)
{
    for (int center = 0; center < 4; ++center) {
        if ((eval_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 1 > kGeneralMaxL) {
            throw std::length_error(
                "libaoint: ERI derivative of angular momentum " + std::to_string(shell.l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (eval_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[6]{};
        int nb = 0;
        for (int c : {0, 2}) {
            if ((eval_mask & (1u << c)) == 0) continue;
            const double sgn = (c == 0 ? 1.0 : -1.0) * config.prescale;
            for (int ax = 0; ax < 3; ++ax) {
                double* dst = out[static_cast<std::size_t>(3 * c + ax)];
                if (dst == nullptr) continue;
                blocks[nb++] = {ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0, sgn, dst};
            }
        }
        compute_df_2center_blocks(config, *shells[0], *shells[2], 1, blocks, nb);
        return;
    }

    unsigned remaining_mask = eval_mask;
    if (config.kernel == nullptr && remaining_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        const int base_lsum = base_l[0] + base_l[1] + base_l[2] + base_l[3];
        const std::size_t k4_bound =
            shells[0]->primitives.size() * shells[1]->primitives.size() *
            shells[2]->primitives.size() * shells[3]->primitives.size();
        if (base_lsum >= 7 && k4_bound <= kDirectRysDeriv1HighLNonCoplanarK4Limit &&
            !centers_are_coplanar(shells[0]->center, shells[1]->center,
                                  shells[2]->center, shells[3]->center)) {
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, remaining_mask,
                    kDirectRysDeriv1HighLNonCoplanarK4Limit, out)) {
                return;
            }
        }
        unsigned non_phmd_mask = 0;
        for (int c = 0; c < 4; ++c) {
            if ((remaining_mask & (1u << c)) == 0) continue;
            auto lr = base_l;
            lr[static_cast<std::size_t>(c)] += 1;
            bool ok = (base_l[static_cast<std::size_t>(c)] > 0 && use_phmd_deriv_pair(lr, c));
            if (!ok) {
                ok = use_phmd_quartet(config, lr);
                if (ok && base_l[static_cast<std::size_t>(c)] > 0) {
                    auto ll = base_l;
                    ll[static_cast<std::size_t>(c)] -= 1;
                    ok = use_phmd_quartet(config, ll);
                }
            }
            if (!ok) non_phmd_mask |= (1u << c);
        }
        if (non_phmd_mask != 0) {
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, remaining_mask, kDirectRysDeriv1AllK4Limit, out)) {
                return;
            }
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, non_phmd_mask, kDirectRysDeriv1NonPhmdK4Limit, out)) {
                remaining_mask &= ~non_phmd_mask;
                if (remaining_mask == 0) return;
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    auto& dscr = eri_deriv_scratch();

    for (int center = 0; center < 4; ++center) {
        if ((remaining_mask & (1u << center)) == 0) continue;
        const auto c_idx = static_cast<std::size_t>(center);
        const md_eri::Shell& shell = *shells[c_idx];

        QuartetConfig sub_cfg = config;
        sub_cfg.prescale = 1.0;
        sub_cfg.axis_modes[c_idx] = ShellAxisMode::uniform_cartesian;

        auto work_dims = out_dims;
        work_dims[c_idx] = ncart(shell.l);
        const std::size_t work_size = dims_size(work_dims);
        const ShellAxisMode center_mode = config.axis_modes[c_idx];
        const bool direct_out =
            (center_mode == ShellAxisMode::uniform_cartesian && config.prescale == 1.0);

        std::array<double*, 3> dst_axes{};
        for (int axis = 0; axis < 3; ++axis) {
            double* out_p = out[static_cast<std::size_t>(3 * center + axis)];
            if (out_p == nullptr) continue;
            if (direct_out) {
                dst_axes[static_cast<std::size_t>(axis)] = out_p;
                std::fill(out_p, out_p + work_size, 0.0);
            } else {
                dscr.work_deriv[static_cast<std::size_t>(axis)].assign(work_size, 0.0);
                dst_axes[static_cast<std::size_t>(axis)] =
                    dscr.work_deriv[static_cast<std::size_t>(axis)].data();
            }
        }

        const int nvariant = (shell.l == 0) ? 1 : 2;
        for (int variant = 0; variant < nvariant; ++variant) {
            make_shifted_shell(shell, variant, dscr.shifted_shell[static_cast<std::size_t>(variant)]);
        }
        const bool batched =
            nvariant == 2 &&
            detail::compute_phmd_raised_lowered(
                sub_cfg, shells, center, dscr.shifted_shell[0], dscr.shifted_shell[1],
                dscr.shifted[0], dscr.shifted[1]);
        for (int variant = 0; variant < nvariant; ++variant) {
            const auto v = static_cast<std::size_t>(variant);
            auto shifted_shells = shells;
            shifted_shells[c_idx] = &dscr.shifted_shell[v];
            if (!batched) compute_shifted_quartet(sub_cfg, shifted_shells, dscr.shifted[v]);
            const auto shifted_dims = quartet_output_dims(shifted_shells, sub_cfg.axis_modes);
            for (int axis = 0; axis < 3; ++axis) {
                if (dst_axes[static_cast<std::size_t>(axis)] == nullptr) continue;
                const auto* term = shift_term(derivative_shift_tables(shell.l, axis), variant);
                if (term == nullptr) continue;
                accumulate_folded_shifted_components(
                    dst_axes[static_cast<std::size_t>(axis)], work_dims,
                    dscr.shifted[v].data(), shifted_dims, center, *term);
            }
        }

        if (!direct_out) {
            int outer = 1, inner = 1;
            for (int a = 0; a < center; ++a) outer *= out_dims[static_cast<std::size_t>(a)];
            for (int a = center + 1; a < 4; ++a) inner *= out_dims[static_cast<std::size_t>(a)];
            for (int axis = 0; axis < 3; ++axis) {
                double* out_p = out[static_cast<std::size_t>(3 * center + axis)];
                if (out_p == nullptr) continue;
                transform_uniform_cart_single_axis(
                    dst_axes[static_cast<std::size_t>(axis)], out_p,
                    outer, shell.l, inner, center_mode, config.prescale);
            }
        }
    }
}

void evaluate_quartet_deriv2_mask(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 144>& out)
{
    for (int center = 0; center < 4; ++center) {
        if ((eval_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 2 > kGeneralMaxL) {
            throw std::length_error(
                "libaoint: ERI second derivative of angular momentum " +
                std::to_string(shell.l) + " requires l+2 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (eval_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[21]{};
        int nb = 0;
        for (int X : {0, 2}) {
            if ((eval_mask & (1u << X)) == 0) continue;
            for (int Y : {0, 2}) {
                if (Y < X || (eval_mask & (1u << Y)) == 0) continue;
                const bool same = (X == Y);
                const double sgn = (same ? 1.0 : -1.0) * config.prescale;
                for (int i = 0; i < 3; ++i) {
                    for (int j = same ? i : 0; j < 3; ++j) {
                        double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        if (dst == nullptr) continue;
                        blocks[nb++] = {
                            (i == 0 ? 1 : 0) + (j == 0 ? 1 : 0),
                            (i == 1 ? 1 : 0) + (j == 1 ? 1 : 0),
                            (i == 2 ? 1 : 0) + (j == 2 ? 1 : 0),
                            sgn, dst};
                    }
                }
            }
        }
        compute_df_2center_blocks(config, *shells[0], *shells[2], 2, blocks, nb);
        return;
    }

    if (config.kernel == nullptr && eval_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        bool any_non_phmd = false;
        bool all_non_phmd = true;
        for (int X = 0; X < 4; ++X) {
            if ((eval_mask & (1u << X)) == 0) continue;
            for (int Y = X; Y < 4; ++Y) {
                if ((eval_mask & (1u << Y)) == 0) continue;
                auto lrr = base_l;
                lrr[static_cast<std::size_t>(X)] += 1;
                lrr[static_cast<std::size_t>(Y)] += 1;
                const bool ok =
                    use_phmd_quartet(config, lrr) ||
                    ((X == Y || base_l[static_cast<std::size_t>(Y)] > 0) &&
                     use_phmd_deriv_pair(lrr, Y)) ||
                    (base_l[static_cast<std::size_t>(X)] > 0 &&
                     use_phmd_deriv_pair(lrr, X));
                if (!ok) {
                    any_non_phmd = true;
                } else {
                    all_non_phmd = false;
                }
            }
        }
        if (any_non_phmd) {
            const std::size_t k4_limit =
                all_non_phmd ? kDirectRysDeriv2AllNonPhmdK4Limit : kDirectRysDeriv2MixedK4Limit;
            if (compute_rys_quartet_deriv2_direct(
                    config, shells, eval_mask, k4_limit, out)) {
                return;
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    auto& dscr = eri_deriv_scratch();

    for (int center = 0; center < 4; ++center) {
        if ((eval_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        for (int v = 0; v < 2; ++v) {
            if (v == 1 && shell.l == 0) continue;
            make_shifted_shell(
                shell, v, dscr.first_shell[static_cast<std::size_t>(center)][static_cast<std::size_t>(v)]);
        }
    }

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        const auto Xs = static_cast<std::size_t>(X);
        const int lX = shells[Xs]->l;
        const ShellAxisMode modeX = config.axis_modes[Xs];
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const auto Ys = static_cast<std::size_t>(Y);
            const bool same = (X == Y);
            const int lY_orig = shells[Ys]->l;
            const ShellAxisMode modeY = config.axis_modes[Ys];

            QuartetConfig sub_cfg = config;
            sub_cfg.prescale = 1.0;
            sub_cfg.axis_modes[Xs] = ShellAxisMode::uniform_cartesian;
            sub_cfg.axis_modes[Ys] = ShellAxisMode::uniform_cartesian;

            auto work_dims = out_dims;
            work_dims[Xs] = ncart(lX);
            work_dims[Ys] = ncart(lY_orig);
            const std::size_t work_size = dims_size(work_dims);

            const bool need_X = (modeX != ShellAxisMode::uniform_cartesian);
            const bool need_Y = (!same && modeY != ShellAxisMode::uniform_cartesian);
            const bool direct_out = (!need_X && !need_Y && config.prescale == 1.0);

            std::array<double*, 9> block_dst{};
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    const auto b = static_cast<std::size_t>(i * 3 + j);
                    double* d = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (d == nullptr) continue;
                    if (direct_out) {
                        std::fill(d, d + work_size, 0.0);
                        block_dst[b] = d;
                    } else {
                        dscr.work_blocks[b].assign(work_size, 0.0);
                        block_dst[b] = dscr.work_blocks[b].data();
                    }
                }
            }

            bool mixed_ready = false;
            for (int v1 = 0; v1 < 2; ++v1) {
                if (v1 == 1 && lX == 0) continue;
                const md_eri::Shell& xsh = dscr.first_shell[Xs][static_cast<std::size_t>(v1)];
                auto first_shells = shells;
                first_shells[Xs] = &xsh;
                const int lY = same ? xsh.l : lY_orig;

                std::array<const md_eri::Shell*, 2> ysh{nullptr, nullptr};
                for (int v2 = 0; v2 < 2; ++v2) {
                    if (v2 == 1 && lY == 0) continue;
                    const auto v = static_cast<std::size_t>(v2);
                    if (same) {
                        make_shifted_shell(xsh, v2, dscr.second_shell[v]);
                        ysh[v] = &dscr.second_shell[v];
                    } else {
                        ysh[v] = &dscr.first_shell[Ys][v];
                    }
                }
                std::array<const std::vector<double>*, 2> values{nullptr, nullptr};
                std::array<bool, 2> need{ysh[0] != nullptr, ysh[1] != nullptr};
                if (same && v1 == 1 && mixed_ready && need[0]) {
                    values[0] = &dscr.mixed;
                    need[0] = false;
                }
                if (need[0] && need[1] &&
                    detail::compute_phmd_raised_lowered(
                        sub_cfg, first_shells, Y, *ysh[0], *ysh[1],
                        dscr.shifted[0], dscr.shifted[1])) {
                    values = {&dscr.shifted[0], &dscr.shifted[1]};
                } else {
                    for (std::size_t v = 0; v < 2; ++v) {
                        if (!need[v]) continue;
                        auto final_shells = first_shells;
                        final_shells[Ys] = ysh[v];
                        compute_shifted_quartet(sub_cfg, final_shells, dscr.shifted[v]);
                        values[v] = &dscr.shifted[v];
                    }
                }
                if (same && v1 == 0 && values[1] != nullptr) {
                    dscr.mixed = *values[1];
                    mixed_ready = true;
                }

                for (int v2 = 0; v2 < 2; ++v2) {
                    if (values[static_cast<std::size_t>(v2)] == nullptr) continue;
                    auto final_shells = first_shells;
                    final_shells[Ys] = ysh[static_cast<std::size_t>(v2)];
                    const auto shifted_dims = quartet_output_dims(final_shells, sub_cfg.axis_modes);
                    const std::vector<double>* const vals = values[static_cast<std::size_t>(v2)];

                    for (int i = 0; i < 3; ++i) {
                        const auto* t1 = shift_term(derivative_shift_tables(lX, i), v1);
                        if (t1 == nullptr) continue;
                        for (int j = same ? i : 0; j < 3; ++j) {
                            double* dst_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                            if (dst_b == nullptr) continue;
                            const auto* t2 = shift_term(derivative_shift_tables(lY, j), v2);
                            if (t2 == nullptr) continue;
                            accumulate_second_derivative_term(
                                dst_b, work_dims, vals->data(), shifted_dims,
                                X, *t1, Y, *t2);
                        }
                    }
                }
            }

            if (!direct_out) {
                int outer_X = 1, inner_X = 1;
                for (int a = 0; a < X; ++a) outer_X *= work_dims[static_cast<std::size_t>(a)];
                for (int a = X + 1; a < 4; ++a) inner_X *= work_dims[static_cast<std::size_t>(a)];

                auto mid_dims = work_dims;
                mid_dims[Xs] = out_dims[Xs];
                int outer_Y = 1, inner_Y = 1;
                for (int a = 0; a < Y; ++a) outer_Y *= mid_dims[static_cast<std::size_t>(a)];
                for (int a = Y + 1; a < 4; ++a) inner_Y *= mid_dims[static_cast<std::size_t>(a)];

                if (need_X && need_Y) dscr.mid_block.resize(dims_size(mid_dims));

                for (int i = 0; i < 3; ++i) {
                    for (int j = same ? i : 0; j < 3; ++j) {
                        const double* src_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                        double* final_dst =
                            out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        if (src_b == nullptr || final_dst == nullptr) continue;
                        if (need_X && need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, dscr.mid_block.data(), outer_X, lX, inner_X, modeX, 1.0);
                            transform_uniform_cart_single_axis(
                                dscr.mid_block.data(), final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else if (need_X) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_X, lX, inner_X, modeX, config.prescale);
                        } else if (need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else {
                            for (std::size_t k = 0; k < work_size; ++k) {
                                final_dst[k] = config.prescale * src_b[k];
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

void compute_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out)
{
    int dropped = -1;
    const unsigned rmask = real_center_mask(shells);
    if ((center_mask & rmask) == rmask) {
        dropped = choose_derivative_dropped_center(config, shells, 1, center_mask);
        if (dropped >= 0) {
            for (int c = 0; c < 4 && dropped >= 0; ++c) {
                if ((center_mask & (1u << c)) == 0) continue;
                for (int ax = 0; ax < 3; ++ax) {
                    if (out[static_cast<std::size_t>(3 * c + ax)] == nullptr) {
                        dropped = -1;
                        break;
                    }
                }
            }
        }
    }
    const unsigned eval_mask =
        (dropped >= 0) ? (center_mask & ~(1u << dropped)) : center_mask;
    evaluate_quartet_deriv1_mask(config, shells, eval_mask, out);
    if (dropped >= 0) {
        const std::size_t out_size = dims_size(quartet_output_dims(shells, config.axis_modes));
        fill_translational_invariance_deriv1(center_mask, dropped, out_size, out);
    }
}

void compute_quartet_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 144>& out)
{
    int dropped = -1;
    const unsigned rmask = real_center_mask(shells);
    if ((center_mask & rmask) == rmask) {
        dropped = choose_derivative_dropped_center(config, shells, 2, center_mask);
        if (dropped >= 0) {
            for (int p = 0; p < 12 && dropped >= 0; ++p) {
                if ((center_mask & (1u << (p / 3))) == 0) continue;
                for (int q = p; q < 12; ++q) {
                    if ((center_mask & (1u << (q / 3))) == 0) continue;
                    if (out[static_cast<std::size_t>(p * 12 + q)] == nullptr) {
                        dropped = -1;
                        break;
                    }
                }
            }
        }
    }
    const unsigned eval_mask =
        (dropped >= 0) ? (center_mask & ~(1u << dropped)) : center_mask;
    evaluate_quartet_deriv2_mask(config, shells, eval_mask, out);
    if (dropped >= 0) {
        const std::size_t out_size = dims_size(quartet_output_dims(shells, config.axis_modes));
        fill_translational_invariance_deriv2(center_mask, dropped, out_size, out);
    }
}

}  // namespace libaoint::engine
