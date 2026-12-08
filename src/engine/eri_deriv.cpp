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
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

struct EriDerivScratch {
    std::array<std::vector<double>, 2> shifted;
    std::vector<double> mixed;
    std::vector<double> work_arena;
    std::vector<double> mid_block;
    std::array<md_eri::Shell, 2> shifted_shell;
    std::array<std::array<md_eri::Shell, 2>, 4> first_shell_buf;
    std::array<md_eri::Shell, 2> second_shell_buf;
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
    std::vector<double>& out,
    detail::QuartetPhCache* ph_cache)
{
    const auto dims = quartet_output_dims(shells, config.axis_modes);
    out.resize(dims_size(dims));
    detail::compute_quartet_with_ph_cache(
        config, *shells[0], *shells[1], *shells[2], *shells[3], out.data(), ph_cache);
}

// 1-centre slice fold over a 4D row-major tensor reshaped as
// `[outer, dim_center, inner]` (`outer = prod_{a < center} D_a`,
// `inner = prod_{a > center} D_a`).
inline void accumulate_1center_sparse(
    double* __restrict__ derivative,
    int outer,
    int dim_dst,
    int dim_src,
    int inner,
    const double* __restrict__ shifted,
    int nnz,
    const int* __restrict__ src_idx,
    const int* __restrict__ dst_idx,
    const double* __restrict__ scales) noexcept
{
    if (nnz <= 0) return;
    if (inner == 1) {
        const auto d_step = static_cast<std::size_t>(dim_dst);
        const auto s_step = static_cast<std::size_t>(dim_src);
        for (int k = 0; k < nnz; ++k) {
            double* __restrict__ d = derivative + src_idx[k];
            const double* __restrict__ sp = shifted + dst_idx[k];
            const double sc = scales[k];
            for (int o = 0; o < outer; ++o) {
                d[static_cast<std::size_t>(o) * d_step] +=
                    sc * sp[static_cast<std::size_t>(o) * s_step];
            }
        }
        return;
    }

    const std::size_t d_ostride = static_cast<std::size_t>(dim_dst) * inner;
    const std::size_t s_ostride = static_cast<std::size_t>(dim_src) * inner;
    for (int k = 0; k < nnz; ++k) {
        const std::size_t d_base = static_cast<std::size_t>(src_idx[k]) * inner;
        const std::size_t s_base = static_cast<std::size_t>(dst_idx[k]) * inner;
        const double sc = scales[k];
        for (int o = 0; o < outer; ++o) {
            double* __restrict__ d = derivative + static_cast<std::size_t>(o) * d_ostride + d_base;
            const double* __restrict__ sp =
                shifted + static_cast<std::size_t>(o) * s_ostride + s_base;
            for (int idx = 0; idx < inner; ++idx) {
                d[idx] += sc * sp[idx];
            }
        }
    }
}

// Cross-centre (`X < Y`) 2nd-derivative fold over a 4D row-major tensor
// reshaped as `[outer, dimX, mid, dimY, inner]`.
inline void accumulate_2center_cross_sparse(
    double* __restrict__ derivative,
    int outer,
    int dimX_d,
    int dimX_s,
    int mid,
    int dimY_d,
    int dimY_s,
    int inner,
    const double* __restrict__ shifted,
    const DerivativeShiftMap& t1,
    const DerivativeShiftMap& t2) noexcept
{
    if (t1.nnz <= 0 || t2.nnz <= 0) return;
    const std::size_t stride_mid_d = static_cast<std::size_t>(dimY_d) * inner;
    const std::size_t stride_mid_s = static_cast<std::size_t>(dimY_s) * inner;
    const std::size_t stride_X_d = static_cast<std::size_t>(mid) * stride_mid_d;
    const std::size_t stride_X_s = static_cast<std::size_t>(mid) * stride_mid_s;
    const std::size_t stride_out_d = static_cast<std::size_t>(dimX_d) * stride_X_d;
    const std::size_t stride_out_s = static_cast<std::size_t>(dimX_s) * stride_X_s;

    if (inner == 1) {
        const auto d_ystep = static_cast<std::size_t>(dimY_d);
        const auto s_ystep = static_cast<std::size_t>(dimY_s);
        for (int kx = 0; kx < t1.nnz; ++kx) {
            const auto a = static_cast<std::size_t>(t1.source_idx[static_cast<std::size_t>(kx)]);
            const auto ta = static_cast<std::size_t>(t1.target_idx[static_cast<std::size_t>(kx)]);
            const double sa = t1.nz_scale[static_cast<std::size_t>(kx)];
            for (int ky = 0; ky < t2.nnz; ++ky) {
                const auto b =
                    static_cast<std::size_t>(t2.source_idx[static_cast<std::size_t>(ky)]);
                const auto tb =
                    static_cast<std::size_t>(t2.target_idx[static_cast<std::size_t>(ky)]);
                const double sc = sa * t2.nz_scale[static_cast<std::size_t>(ky)];
                const std::size_t base_d = a * stride_X_d + b;
                const std::size_t base_s = ta * stride_X_s + tb;
                for (int o = 0; o < outer; ++o) {
                    double* __restrict__ d =
                        derivative + base_d + static_cast<std::size_t>(o) * stride_out_d;
                    const double* __restrict__ sp =
                        shifted + base_s + static_cast<std::size_t>(o) * stride_out_s;
                    for (int m = 0; m < mid; ++m) {
                        d[static_cast<std::size_t>(m) * d_ystep] +=
                            sc * sp[static_cast<std::size_t>(m) * s_ystep];
                    }
                }
            }
        }
        return;
    }

    for (int kx = 0; kx < t1.nnz; ++kx) {
        const auto a = static_cast<std::size_t>(t1.source_idx[static_cast<std::size_t>(kx)]);
        const auto ta = static_cast<std::size_t>(t1.target_idx[static_cast<std::size_t>(kx)]);
        const double sa = t1.nz_scale[static_cast<std::size_t>(kx)];
        for (int ky = 0; ky < t2.nnz; ++ky) {
            const auto b = static_cast<std::size_t>(t2.source_idx[static_cast<std::size_t>(ky)]);
            const auto tb = static_cast<std::size_t>(t2.target_idx[static_cast<std::size_t>(ky)]);
            const double sc = sa * t2.nz_scale[static_cast<std::size_t>(ky)];
            const std::size_t base_d = a * stride_X_d + b * static_cast<std::size_t>(inner);
            const std::size_t base_s = ta * stride_X_s + tb * static_cast<std::size_t>(inner);
            for (int o = 0; o < outer; ++o) {
                const std::size_t o_d = base_d + static_cast<std::size_t>(o) * stride_out_d;
                const std::size_t o_s = base_s + static_cast<std::size_t>(o) * stride_out_s;
                for (int m = 0; m < mid; ++m) {
                    double* __restrict__ d =
                        derivative + o_d + static_cast<std::size_t>(m) * stride_mid_d;
                    const double* __restrict__ sp =
                        shifted + o_s + static_cast<std::size_t>(m) * stride_mid_s;
                    for (int idx = 0; idx < inner; ++idx) {
                        d[idx] += sc * sp[idx];
                    }
                }
            }
        }
    }
}

inline const DerivativeShiftMap* shift_term(
    const DerivativeShiftSource& source, int variant) noexcept
{
    const DerivativeShiftMap& term = variant == 0 ? source.raised : source.lowered;
    return term.present ? &term : nullptr;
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

    const std::array<int, 4> base_l{
        shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
    unsigned remaining_mask = eval_mask;
    if (config.kernel == nullptr && remaining_mask != 0) {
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

    const int max_base_l =
        std::max(std::max(base_l[0], base_l[1]), std::max(base_l[2], base_l[3]));
    detail::QuartetPhCache ph_cache;
    ph_cache.hint_max_l = std::min(3, max_base_l + 1);

    for (int center = 0; center < 4; ++center) {
        if ((remaining_mask & (1u << center)) == 0) continue;
        if (out[static_cast<std::size_t>(3 * center + 0)] == nullptr &&
            out[static_cast<std::size_t>(3 * center + 1)] == nullptr &&
            out[static_cast<std::size_t>(3 * center + 2)] == nullptr) {
            continue;
        }
        const auto c_idx = static_cast<std::size_t>(center);
        const md_eri::Shell& shell = *shells[c_idx];

        QuartetConfig sub_cfg = config;
        sub_cfg.prescale = 1.0;
        sub_cfg.axis_modes[c_idx] = ShellAxisMode::uniform_cartesian;

        const int nc_c = ncart(shell.l);
        int outer = 1, inner = 1;
        for (int a = 0; a < center; ++a) outer *= out_dims[static_cast<std::size_t>(a)];
        for (int a = center + 1; a < 4; ++a) inner *= out_dims[static_cast<std::size_t>(a)];
        const std::size_t work_size = static_cast<std::size_t>(outer) * nc_c * inner;

        const ShellAxisMode center_mode = config.axis_modes[c_idx];
        const bool direct_out =
            (center_mode == ShellAxisMode::uniform_cartesian && config.prescale == 1.0);

        if (!direct_out) {
            if (dscr.work_arena.size() < 3 * work_size) dscr.work_arena.resize(3 * work_size);
        }

        std::array<double*, 3> dst_axes{};
        for (int axis = 0; axis < 3; ++axis) {
            double* out_p = out[static_cast<std::size_t>(3 * center + axis)];
            if (out_p == nullptr) continue;
            if (direct_out) {
                dst_axes[static_cast<std::size_t>(axis)] = out_p;
                std::memset(out_p, 0, work_size * sizeof(double));
            } else {
                double* w = dscr.work_arena.data() + static_cast<std::size_t>(axis) * work_size;
                std::memset(w, 0, work_size * sizeof(double));
                dst_axes[static_cast<std::size_t>(axis)] = w;
            }
        }

        const int nvariant = (shell.l == 0) ? 1 : 2;
        const md_eri::Shell* sh_vars[2]{nullptr, nullptr};
        for (int variant = 0; variant < nvariant; ++variant) {
            sh_vars[variant] = &get_or_make_shifted_shell(
                shell, variant, dscr.shifted_shell[static_cast<std::size_t>(variant)]);
        }

        const bool batched =
            nvariant == 2 &&
            detail::compute_phmd_raised_lowered(
                sub_cfg, shells, center, *sh_vars[0], *sh_vars[1],
                dscr.shifted[0], dscr.shifted[1], &ph_cache, /*trusted_same_exponents=*/true);

        for (int variant = 0; variant < nvariant; ++variant) {
            const auto v = static_cast<std::size_t>(variant);
            auto shifted_shells = shells;
            shifted_shells[c_idx] = sh_vars[variant];
            if (!batched) {
                compute_shifted_quartet(sub_cfg, shifted_shells, dscr.shifted[v], &ph_cache);
            }
            const int dim_src = ncart(sh_vars[variant]->l);
            for (int axis = 0; axis < 3; ++axis) {
                double* dst_ax = dst_axes[static_cast<std::size_t>(axis)];
                if (dst_ax == nullptr) continue;
                const auto* term = shift_term(derivative_shift_tables(shell.l, axis), variant);
                if (term == nullptr) continue;
                accumulate_1center_sparse(
                    dst_ax, outer, nc_c, dim_src, inner, dscr.shifted[v].data(),
                    term->nnz, term->source_idx.data(), term->target_idx.data(),
                    term->nz_scale.data());
            }
        }

        if (!direct_out) {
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

    const std::array<int, 4> base_l{
        shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
    if (config.kernel == nullptr && eval_mask != 0) {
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

    const int max_base_l =
        std::max(std::max(base_l[0], base_l[1]), std::max(base_l[2], base_l[3]));
    detail::QuartetPhCache ph_cache;
    ph_cache.hint_max_l = std::min(3, max_base_l + 2);

    const md_eri::Shell* first_shells_ptr[4][2]{};
    for (int center = 0; center < 4; ++center) {
        if ((eval_mask & (1u << center)) == 0) continue;
        const auto c_idx = static_cast<std::size_t>(center);
        const md_eri::Shell& shell = *shells[c_idx];
        first_shells_ptr[center][0] =
            &get_or_make_shifted_shell(shell, 0, dscr.first_shell_buf[c_idx][0]);
        if (shell.l > 0) {
            first_shells_ptr[center][1] =
                &get_or_make_shifted_shell(shell, 1, dscr.first_shell_buf[c_idx][1]);
        }
    }

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        const auto Xs = static_cast<std::size_t>(X);
        const int lX = shells[Xs]->l;
        const int ncX = ncart(lX);
        const ShellAxisMode modeX = config.axis_modes[Xs];

        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const auto Ys = static_cast<std::size_t>(Y);
            const bool same = (X == Y);

            bool any_block = false;
            for (int i = 0; i < 3 && !any_block; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    if (out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))] != nullptr) {
                        any_block = true;
                        break;
                    }
                }
            }
            if (!any_block) continue;

            const int lY_orig = shells[Ys]->l;
            const int ncY_orig = ncart(lY_orig);
            const ShellAxisMode modeY = config.axis_modes[Ys];

            QuartetConfig sub_cfg = config;
            sub_cfg.prescale = 1.0;
            sub_cfg.axis_modes[Xs] = ShellAxisMode::uniform_cartesian;
            sub_cfg.axis_modes[Ys] = ShellAxisMode::uniform_cartesian;

            auto work_dims = out_dims;
            work_dims[Xs] = ncX;
            work_dims[Ys] = ncY_orig;
            const std::size_t work_size = dims_size(work_dims);

            const bool need_X = (modeX != ShellAxisMode::uniform_cartesian);
            const bool need_Y = (!same && modeY != ShellAxisMode::uniform_cartesian);
            const bool direct_out = (!need_X && !need_Y && config.prescale == 1.0);

            if (!direct_out && dscr.work_arena.size() < 9 * work_size) {
                dscr.work_arena.resize(9 * work_size);
            }

            std::array<double*, 9> block_dst{};
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    const auto b = static_cast<std::size_t>(i * 3 + j);
                    double* d = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (d == nullptr) continue;
                    if (direct_out) {
                        std::memset(d, 0, work_size * sizeof(double));
                        block_dst[b] = d;
                    } else {
                        double* w = dscr.work_arena.data() + b * work_size;
                        std::memset(w, 0, work_size * sizeof(double));
                        block_dst[b] = w;
                    }
                }
            }

            int outer_X = 1, inner_X = 1;
            for (int a = 0; a < X; ++a) outer_X *= work_dims[static_cast<std::size_t>(a)];
            for (int a = X + 1; a < 4; ++a) inner_X *= work_dims[static_cast<std::size_t>(a)];

            int cross_mid = 1, cross_inner_Y = 1;
            if (!same) {
                for (int a = X + 1; a < Y; ++a) cross_mid *= work_dims[static_cast<std::size_t>(a)];
                for (int a = Y + 1; a < 4; ++a) cross_inner_Y *= work_dims[static_cast<std::size_t>(a)];
            }

            bool mixed_ready = false;
            for (int v1 = 0; v1 < 2; ++v1) {
                if (v1 == 1 && lX == 0) continue;
                const md_eri::Shell& xsh = *first_shells_ptr[X][v1];
                auto first_shells = shells;
                first_shells[Xs] = &xsh;
                const int lY = same ? xsh.l : lY_orig;

                std::array<const md_eri::Shell*, 2> ysh{nullptr, nullptr};
                for (int v2 = 0; v2 < 2; ++v2) {
                    if (v2 == 1 && lY == 0) continue;
                    const auto v = static_cast<std::size_t>(v2);
                    if (same) {
                        ysh[v] = &get_or_make_shifted_shell(xsh, v2, dscr.second_shell_buf[v]);
                    } else {
                        ysh[v] = first_shells_ptr[Y][v2];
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
                        dscr.shifted[0], dscr.shifted[1], &ph_cache,
                        /*trusted_same_exponents=*/true)) {
                    values = {&dscr.shifted[0], &dscr.shifted[1]};
                } else {
                    for (std::size_t v = 0; v < 2; ++v) {
                        if (!need[v]) continue;
                        auto final_shells = first_shells;
                        final_shells[Ys] = ysh[v];
                        compute_shifted_quartet(sub_cfg, final_shells, dscr.shifted[v], &ph_cache);
                        values[v] = &dscr.shifted[v];
                    }
                }

                for (int v2 = 0; v2 < 2; ++v2) {
                    const std::vector<double>* const vals = values[static_cast<std::size_t>(v2)];
                    if (vals == nullptr) continue;
                    const int dimY_src = ncart(ysh[static_cast<std::size_t>(v2)]->l);

                    if (same) {
                        for (int i = 0; i < 3; ++i) {
                            for (int j = i; j < 3; ++j) {
                                double* dst_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                                if (dst_b == nullptr) continue;
                                const auto& cmap = composed_second_shift_map(lX, v1, v2, i, j);
                                accumulate_1center_sparse(
                                    dst_b, outer_X, ncX, dimY_src, inner_X, vals->data(),
                                    cmap.nnz, cmap.source_idx.data(), cmap.target_idx.data(),
                                    cmap.nz_scale.data());
                            }
                        }
                    } else {
                        const int dimX_src = ncart(xsh.l);
                        for (int i = 0; i < 3; ++i) {
                            const auto* t1 = shift_term(derivative_shift_tables(lX, i), v1);
                            if (t1 == nullptr) continue;
                            for (int j = 0; j < 3; ++j) {
                                double* dst_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                                if (dst_b == nullptr) continue;
                                const auto* t2 = shift_term(derivative_shift_tables(lY, j), v2);
                                if (t2 == nullptr) continue;
                                accumulate_2center_cross_sparse(
                                    dst_b, outer_X, ncX, dimX_src, cross_mid,
                                    ncY_orig, dimY_src, cross_inner_Y,
                                    vals->data(), *t1, *t2);
                            }
                        }
                    }
                }

                if (same && v1 == 0 && values[1] == &dscr.shifted[1]) {
                    std::swap(dscr.shifted[1], dscr.mixed);
                    mixed_ready = true;
                }
            }

            if (!direct_out) {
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
