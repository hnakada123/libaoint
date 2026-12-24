// SPDX-License-Identifier: Apache-2.0

#pragma once

// Thin interface to the thread-local / Workspace-scoped primitive-pair pool
// caches for the PH+MD (`PrimPairD`) and Rys (`RysPairWork`) backends.
// The `PrimitivePairCache<PairT>` implementation lives out-of-line in
// `pair_cache.cpp` so callers do not pay for its 425-line AVX2/GDSF template
// or pull in generated PH+MD kernel declarations.

#include "engine_types.hpp"
#include "phmd_types.hpp"
#include "rys_quad.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace libaoint::engine {

using RysPairWork = rys::PrimitivePairContraction;

std::uint64_t current_pair_cache_epoch() noexcept;

// Reset active-quartet transient scratch pools before lookups.
void phmd_pool_begin();
void rys_pool_begin();

PrimPairD* phmd_alloc_tiny_pair();
RysPairWork* rys_alloc_tiny_pair();

// Side-effect-free count of surviving PH+MD primitive pairs for dispatch cost
// estimation (probes cache read-only without calling `begin()` or mutating scratch).
int count_phmd_surviving_pairs(
    const md_eri::Shell& s1, const md_eri::Shell& s2, double precision);

std::span<const PrimPairD> phmd_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
    double precision);

std::span<const RysPairWork> rys_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    double precision);

// Inline fast path for 1x1 primitive pairs and DF `(shell, unit_shell)` pairs:
// avoids out-of-line calls, `std::vector` operations, and redundant 1/alpha
// divisions on uncontracted and auxiliary shells.
inline std::span<const PrimPairD> phmd_pool(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
    double precision)
{
    const bool joint = (alt_s1 != nullptr && alt_s2 != nullptr);
    if (s1.primitives.size() == 1u && s2.primitives.size() == 1u &&
        (!joint || (alt_s1->primitives.size() == 1u && alt_s2->primitives.size() == 1u))) {
        const auto& pa = s1.primitives[0];
        const auto& pb = s2.primitives[0];
        const double dx = s1.center[0] - s2.center[0];
        const double dy = s1.center[1] - s2.center[1];
        const double dz = s1.center[2] - s2.center[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        const double c_prod = pa.coefficient * pb.coefficient;
        const double c_alt = joint ? (alt_s1->primitives[0].coefficient *
                                      alt_s2->primitives[0].coefficient)
                                   : 0.0;
        if (!std::isfinite(c_prod) || (joint && !std::isfinite(c_alt))) {
            throw std::invalid_argument(
                "libaoint: primitive coefficient product overflowed");
        }
        const double abs_c =
            joint ? std::max(std::abs(c_prod), std::abs(c_alt))
                  : std::abs(c_prod);
        if (ab2 == 0.0) {
            if (!(abs_c >= precision)) return {};
            const double zeta = pa.exponent + pb.exponent;
            if (!(zeta > 0.0)) return {};
            if (!std::isfinite(zeta)) {
                throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
            }
            double inv_z = 0.0;
            if (pb.exponent == 0.0 && s1.single_prim_inv_exp > 0.0) {
                inv_z = s1.single_prim_inv_exp;
            } else if (pa.exponent == 0.0 && s2.single_prim_inv_exp > 0.0) {
                inv_z = s2.single_prim_inv_exp;
            } else {
                inv_z = 1.0 / zeta;
            }
            PrimPairD* pp = phmd_alloc_tiny_pair();
            pp->zeta = zeta;
            pp->inv_zeta = inv_z;
            pp->exj_over_zeta = pb.exponent * inv_z;
            pp->scale_norm_over_zeta = c_prod * inv_z;
            return {pp, 1u};
        }
        const double zeta = pa.exponent + pb.exponent;
        if (!(zeta > 0.0)) return {};
        if (!std::isfinite(zeta)) {
            throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
        }
        const double inv_z = 1.0 / zeta;
        const double ea = pa.exponent * pb.exponent * inv_z * ab2;
        const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
        if (!(abs_c * exp_ab >= precision)) return {};
        const double scale = c_prod * exp_ab;
        PrimPairD* pp = phmd_alloc_tiny_pair();
        pp->zeta = zeta;
        pp->inv_zeta = inv_z;
        pp->exj_over_zeta = pb.exponent * inv_z;
        pp->scale_norm_over_zeta = scale * inv_z;
        return {pp, 1u};
    }
    return phmd_pool_cached(s1, s2, alt_s1, alt_s2, precision);
}

inline std::span<const RysPairWork> rys_pool(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    double precision)
{
    if (s1.primitives.size() == 1u && s2.primitives.size() == 1u) {
        const auto& pa = s1.primitives[0];
        const auto& pb = s2.primitives[0];
        const double dx = s1.center[0] - s2.center[0];
        const double dy = s1.center[1] - s2.center[1];
        const double dz = s1.center[2] - s2.center[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        const double c_prod = pa.coefficient * pb.coefficient;
        if (!std::isfinite(c_prod)) {
            throw std::invalid_argument("libaoint: primitive coefficient product overflowed");
        }
        const double zeta = pa.exponent + pb.exponent;
        if (!(zeta > 0.0)) return {};
        if (!std::isfinite(zeta)) {
            throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
        }
        if (ab2 == 0.0) {
            if (!(std::abs(c_prod) >= precision)) return {};
            double inv_z = 0.0;
            if (pb.exponent == 0.0 && s1.single_prim_inv_exp > 0.0) {
                inv_z = s1.single_prim_inv_exp;
            } else if (pa.exponent == 0.0 && s2.single_prim_inv_exp > 0.0) {
                inv_z = s2.single_prim_inv_exp;
            } else {
                inv_z = 1.0 / zeta;
            }
            RysPairWork* w = rys_alloc_tiny_pair();
            w->coef = c_prod;
            w->ex1 = pa.exponent;
            w->ex2 = pb.exponent;
            w->pair.zeta = zeta;
            w->pair.inv_zeta = inv_z;
            w->pair.exp_scale = 1.0;
            w->pair.center[0] = s1.center[0];
            w->pair.center[1] = s1.center[1];
            w->pair.center[2] = s1.center[2];
            return {w, 1u};
        }
        const double inv_z = 1.0 / zeta;
        const double ea = pa.exponent * pb.exponent * inv_z * ab2;
        const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
        if (!(std::abs(c_prod) * exp_ab >= precision)) return {};
        RysPairWork* w = rys_alloc_tiny_pair();
        w->coef = c_prod;
        w->ex1 = pa.exponent;
        w->ex2 = pb.exponent;
        w->pair.zeta = zeta;
        w->pair.inv_zeta = inv_z;
        w->pair.exp_scale = exp_ab;
        w->pair.center[0] = (pa.exponent * s1.center[0] + pb.exponent * s2.center[0]) * inv_z;
        w->pair.center[1] = (pa.exponent * s1.center[1] + pb.exponent * s2.center[1]) * inv_z;
        w->pair.center[2] = (pa.exponent * s1.center[2] + pb.exponent * s2.center[2]) * inv_z;
        return {w, 1u};
    }
    return rys_pool_cached(s1, s2, precision);
}

// Shared conservative amplitude heuristic used to rank and prune Direct Rys
// primitive pairs (0th- through 2nd-order derivatives).
inline double conservative_pair_rank(
    double abs_scale_over_zeta, double inv_zeta, int l_sum, double ab_len) noexcept
{
    double b = 5.914967172795613 * abs_scale_over_zeta * std::sqrt(std::sqrt(inv_zeta));
    if (l_sum > 0) {
        const double step = std::max(1.0, ab_len) * std::max(1.0, 6.0 * inv_zeta);
        for (int k = 0; k < l_sum; ++k) b *= step;
    }
    return b;
}

void clear_thread_pair_caches() noexcept;

}  // namespace libaoint::engine
