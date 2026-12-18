// SPDX-License-Identifier: Apache-2.0
//
// Unified SIMD translational-invariance (TI) derivative recovery helpers shared
// across 1-electron (2-center, nuclear/opVop with external charges, grid ESP),
// 3-center overlap, and 4-center two-body ERI derivative engines.

#pragma once

#include "pod_tables.hpp"
#include "simd.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace libaoint::engine::ti {

inline void negate_block(
    double* __restrict__ dst,
    const double* __restrict__ src,
    std::size_t n) noexcept
{
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        (-Vec8d::loadu(src + k)).storeu(dst + k);
    }
    for (; k + 4 <= n; k += 4) {
        (-Vec4d::loadu(src + k)).storeu(dst + k);
    }
    for (; k < n; ++k) {
        dst[k] = -src[k];
    }
}

inline void neg_add_block(
    double* __restrict__ dst,
    const double* __restrict__ s0,
    const double* __restrict__ s1,
    std::size_t n) noexcept
{
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        (-(Vec8d::loadu(s0 + k) + Vec8d::loadu(s1 + k))).storeu(dst + k);
    }
    for (; k + 4 <= n; k += 4) {
        (-(Vec4d::loadu(s0 + k) + Vec4d::loadu(s1 + k))).storeu(dst + k);
    }
    for (; k < n; ++k) {
        dst[k] = -(s0[k] + s1[k]);
    }
}

inline void neg_sum_ptrs(
    double* __restrict__ dst,
    const double* const* srcs,
    int nsrc,
    std::size_t n) noexcept
{
    if (nsrc == 3) {
        const double* __restrict__ s0 = srcs[0];
        const double* __restrict__ s1 = srcs[1];
        const double* __restrict__ s2 = srcs[2];
        std::size_t k = 0;
        for (; k + 8 <= n; k += 8) {
            (-(Vec8d::loadu(s0 + k) + Vec8d::loadu(s1 + k) + Vec8d::loadu(s2 + k)))
                .storeu(dst + k);
        }
        for (; k + 4 <= n; k += 4) {
            (-(Vec4d::loadu(s0 + k) + Vec4d::loadu(s1 + k) + Vec4d::loadu(s2 + k)))
                .storeu(dst + k);
        }
        for (; k < n; ++k) {
            dst[k] = -(s0[k] + s1[k] + s2[k]);
        }
        return;
    }
    if (nsrc == 2) {
        neg_add_block(dst, srcs[0], srcs[1], n);
        return;
    }
    if (nsrc == 1) {
        negate_block(dst, srcs[0], n);
        return;
    }
    if (nsrc <= 0) {
        std::fill_n(dst, n, 0.0);
        return;
    }
    negate_block(dst, srcs[0], n);
    for (int m = 1; m < nsrc; ++m) {
        const double* __restrict__ sm = srcs[m];
        std::size_t k = 0;
        for (; k + 8 <= n; k += 8) {
            (Vec8d::loadu(dst + k) - Vec8d::loadu(sm + k)).storeu(dst + k);
        }
        for (; k + 4 <= n; k += 4) {
            (Vec4d::loadu(dst + k) - Vec4d::loadu(sm + k)).storeu(dst + k);
        }
        for (; k < n; ++k) {
            dst[k] -= sm[k];
        }
    }
}

inline void sub_accumulate_strided(
    double* __restrict__ dst,
    const double* __restrict__ src_base,
    std::size_t count,
    std::size_t stride,
    std::size_t n) noexcept
{
    for (std::size_t c = 0; c < count; ++c) {
        const double* __restrict__ sc = src_base + c * stride;
        std::size_t k = 0;
        for (; k + 8 <= n; k += 8) {
            (Vec8d::loadu(dst + k) - Vec8d::loadu(sc + k)).storeu(dst + k);
        }
        for (; k + 4 <= n; k += 4) {
            (Vec4d::loadu(dst + k) - Vec4d::loadu(sc + k)).storeu(dst + k);
        }
        for (; k < n; ++k) {
            dst[k] -= sc[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 2-center translationally invariant 1e operators (overlap, kinetic).
// ---------------------------------------------------------------------------
inline void recover_2center_1e_d1(int X, std::size_t blk_len, double* out) noexcept
{
    const double* dX = out + static_cast<std::size_t>(3 * X) * blk_len;
    double* dY = out + static_cast<std::size_t>(3 * (1 - X)) * blk_len;
    negate_block(dY, dX, 3 * blk_len);
}

inline void recover_2center_1e_d2_from_aa(std::size_t blk_len, double* out) noexcept
{
    auto shell_set = [&](int p, int q) noexcept -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * blk_len;
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            negate_block(
                shell_set(i, 3 + j),
                shell_set(std::min(i, j), std::max(i, j)),
                blk_len);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            std::copy_n(shell_set(i, j), blk_len, shell_set(3 + i, 3 + j));
        }
    }
}

// ---------------------------------------------------------------------------
// 2-center + N_c external point/Gaussian charges (nuclear attraction, opVop).
// `blk_len` is `na * nb` for nuclear and `4 * na * nb` for 4-component opVop.
// ---------------------------------------------------------------------------
inline void recover_1e_charges_d1(
    int X, std::size_t ncharges, std::size_t blk_len, double* out) noexcept
{
    const int Y = 1 - X;
    const double* dX = out + static_cast<std::size_t>(3 * X) * blk_len;
    double* dY = out + static_cast<std::size_t>(3 * Y) * blk_len;
    for (int ax = 0; ax < 3; ++ax) {
        double* dy_ax = dY + static_cast<std::size_t>(ax) * blk_len;
        negate_block(dy_ax, dX + static_cast<std::size_t>(ax) * blk_len, blk_len);
        sub_accumulate_strided(
            dy_ax,
            out + static_cast<std::size_t>(6 + ax) * blk_len,
            ncharges,
            3 * blk_len,
            blk_len);
    }
}

inline void recover_1e_charges_d2(
    int X, std::size_t ncharges, std::size_t blk_len, double* out) noexcept
{
    const int Y = 1 - X;
    auto shell_set = [&](int p, int q) noexcept -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * blk_len;
    };
    auto charge_set = [&](std::size_t c, int k) noexcept -> double* {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * blk_len;
    };
    auto h_ab_slot = [&](int ix, int jy) noexcept -> double* {
        return (X == 0) ? shell_set(ix, 3 + jy) : shell_set(jy, 3 + ix);
    };

    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                neg_add_block(
                    charge_set(c, 9 * Y + 3 * i + j),
                    charge_set(c, 9 * X + 3 * i + j),
                    charge_set(c, 18 + tri_index(3, std::min(i, j), std::max(i, j))),
                    blk_len);
            }
        }
    }

    const std::size_t charge_stride = 24 * blk_len;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* h_xy = h_ab_slot(i, j);
            negate_block(
                h_xy,
                shell_set(3 * X + std::min(i, j), 3 * X + std::max(i, j)),
                blk_len);
            sub_accumulate_strided(
                h_xy,
                out + static_cast<std::size_t>(21 + 9 * X + 3 * i + j) * blk_len,
                ncharges,
                charge_stride,
                blk_len);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* h_yy = shell_set(3 * Y + i, 3 * Y + j);
            negate_block(h_yy, h_ab_slot(j, i), blk_len);
            sub_accumulate_strided(
                h_yy,
                out + static_cast<std::size_t>(21 + 9 * Y + 3 * i + j) * blk_len,
                ncharges,
                charge_stride,
                blk_len);
        }
    }
}

// ---------------------------------------------------------------------------
// 2-center + batched grid points (`int1e_grids` d1 / d2).
// ---------------------------------------------------------------------------
inline void recover_grid_1e_ti(
    int deriv_order,
    int X,
    std::size_t g0,
    std::size_t chunk_n,
    std::size_t ngrids,
    std::size_t out_size,
    double* out) noexcept
{
    if (deriv_order <= 0) return;
    const int Y = 1 - X;
    const std::size_t len = chunk_n * out_size;
    auto slot = [&](std::size_t d) noexcept -> double* {
        return out + (d * ngrids + g0) * out_size;
    };
    auto hess_idx = [](int P, int Q) noexcept -> std::size_t {
        return static_cast<std::size_t>(tri_index(9, std::min(P, Q), std::max(P, Q)));
    };

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            neg_add_block(
                slot(static_cast<std::size_t>(3 * Y + ax)),
                slot(static_cast<std::size_t>(3 * X + ax)),
                slot(static_cast<std::size_t>(6 + ax)),
                len);
        }
        return;
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double* xg = slot(hess_idx(3 * X + i, 6 + j));
            neg_add_block(
                slot(hess_idx(3 * Y + i, 6 + j)),
                xg,
                slot(hess_idx(6 + i, 6 + j)),
                len);
            neg_add_block(
                slot(hess_idx(3 * X + i, 3 * Y + j)),
                slot(hess_idx(3 * X + i, 3 * X + j)),
                xg,
                len);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            neg_add_block(
                slot(hess_idx(3 * Y + i, 3 * Y + j)),
                slot(hess_idx(3 * X + j, 3 * Y + i)),
                slot(hess_idx(3 * Y + i, 6 + j)),
                len);
        }
    }
}

// ---------------------------------------------------------------------------
// Generic N-center (N <= MaxCenters, e.g. 3c overlap or 4c ERI) TI recovery.
// ---------------------------------------------------------------------------
template <int MaxCenters, class SlotFn>
inline void recover_ncenter_d1(
    unsigned center_mask,
    int dropped,
    std::size_t blk_len,
    SlotFn&& slot_d1) noexcept
{
    static_assert(MaxCenters >= 2 && MaxCenters <= 4);
    int act[MaxCenters - 1]{};
    int nact = 0;
    for (int c = 0; c < MaxCenters; ++c) {
        if (c != dropped && (center_mask & (1u << c)) != 0u) act[nact++] = c;
    }
    for (int ax = 0; ax < 3; ++ax) {
        double* dst = slot_d1(3 * dropped + ax);
        if (dst == nullptr) continue;
        const double* srcs[MaxCenters - 1]{};
        for (int a = 0; a < nact; ++a) {
            srcs[a] = slot_d1(3 * act[a] + ax);
        }
        neg_sum_ptrs(dst, srcs, nact, blk_len);
    }
}

template <int MaxCenters, class SymSlotFn>
inline void recover_ncenter_d2(
    unsigned center_mask,
    int dropped,
    std::size_t blk_len,
    SymSlotFn&& sym_slot_d2) noexcept
{
    static_assert(MaxCenters >= 2 && MaxCenters <= 4);
    int act[MaxCenters - 1]{};
    int nact = 0;
    for (int c = 0; c < MaxCenters; ++c) {
        if (c != dropped && (center_mask & (1u << c)) != 0u) act[nact++] = c;
    }
    for (int ai = 0; ai < nact; ++ai) {
        const int cX = act[ai];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double* dst = sym_slot_d2(3 * cX + i, 3 * dropped + j);
                if (dst == nullptr) continue;
                const double* srcs[MaxCenters - 1]{};
                for (int aj = 0; aj < nact; ++aj) {
                    srcs[aj] = sym_slot_d2(3 * cX + i, 3 * act[aj] + j);
                }
                neg_sum_ptrs(dst, srcs, nact, blk_len);
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* dst = sym_slot_d2(3 * dropped + i, 3 * dropped + j);
            if (dst == nullptr) continue;
            const double* srcs[MaxCenters - 1]{};
            for (int ai = 0; ai < nact; ++ai) {
                srcs[ai] = sym_slot_d2(3 * act[ai] + i, 3 * dropped + j);
            }
            neg_sum_ptrs(dst, srcs, nact, blk_len);
        }
    }
}

}  // namespace libaoint::engine::ti
