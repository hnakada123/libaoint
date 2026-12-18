// SPDX-License-Identifier: Apache-2.0

#include "pair_cache.hpp"
#include "engine_scratch.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace libaoint::engine {

namespace {

std::atomic<std::uint64_t> g_pair_cache_epoch{1ULL};

void build_phmd_pool(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
    double precision,
    std::vector<PrimPairD>& pool)
{
    const bool joint = (alt_s1 != nullptr && alt_s2 != nullptr);
    if (joint && (alt_s1->primitives.size() < s1.primitives.size() ||
                  alt_s2->primitives.size() < s2.primitives.size())) {
        throw std::invalid_argument(
            "libaoint::engine::build_phmd_pool: alternate shell primitive count mismatch");
    }
    const double dx = s1.center[0] - s2.center[0];
    const double dy = s1.center[1] - s2.center[1];
    const double dz = s1.center[2] - s2.center[2];
    const double ab2 = dx * dx + dy * dy + dz * dz;
    pool.clear();
    pool.reserve(s1.primitives.size() * s2.primitives.size());
    if (ab2 == 0.0) {
        for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
            const auto& pa = s1.primitives[p];
            const double ca = std::abs(pa.coefficient);
            const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
            for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
                const auto& pb = s2.primitives[q];
                const double cb = std::abs(pb.coefficient);
                const double c_prod = pa.coefficient * pb.coefficient;
                const double c_alt = joint ? (alt_s1->primitives[p].coefficient *
                                              alt_s2->primitives[q].coefficient)
                                           : 0.0;
                const double size =
                    joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                          : (ca * cb);
                if (!std::isfinite(c_prod) || (joint && !std::isfinite(c_alt))) {
                    throw std::invalid_argument(
                        "libaoint: primitive coefficient product overflowed");
                }
                if (!(size >= precision)) continue;
                const double zeta = pa.exponent + pb.exponent;
                if (!(zeta > 0.0)) continue;
                if (!std::isfinite(zeta)) {
                    throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
                }
                const double inv_zeta = 1.0 / zeta;
                const double scale = c_prod;
                PrimPairD pp{};
                pp.zeta = zeta;
                pp.inv_zeta = inv_zeta;
                pp.exj_over_zeta = pb.exponent * inv_zeta;
                pp.scale_norm_over_zeta = scale * inv_zeta;
                pool.push_back(pp);
            }
        }
    } else {
        for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
            const auto& pa = s1.primitives[p];
            const double ca = std::abs(pa.coefficient);
            const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
            for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
                const auto& pb = s2.primitives[q];
                const double zeta = pa.exponent + pb.exponent;
                if (!(zeta > 0.0)) continue;
                if (!std::isfinite(zeta)) {
                    throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
                }
                const double c_prod = pa.coefficient * pb.coefficient;
                const double c_alt = joint ? (alt_s1->primitives[p].coefficient *
                                              alt_s2->primitives[q].coefficient)
                                           : 0.0;
                if (!std::isfinite(c_prod) || (joint && !std::isfinite(c_alt))) {
                    throw std::invalid_argument(
                        "libaoint: primitive coefficient product overflowed");
                }
                const double inv_zeta = 1.0 / zeta;
                const double ea = pa.exponent * pb.exponent * inv_zeta * ab2;
                const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
                const double cb = std::abs(pb.coefficient);
                const double size =
                    (joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                           : (ca * cb)) * exp_ab;
                if (!(size >= precision)) continue;
                const double scale = c_prod * exp_ab;
                PrimPairD pp{};
                pp.zeta = zeta;
                pp.inv_zeta = inv_zeta;
                pp.exj_over_zeta = pb.exponent * inv_zeta;
                pp.scale_norm_over_zeta = scale * inv_zeta;
                pool.push_back(pp);
            }
        }
    }
}

void append_rys_primitive_pair_pool(
    const md_eri::Shell& s1,
    const md_eri::Shell& s2,
    double precision,
    std::vector<rys::PrimitivePairContraction>& pool)
{
    const std::size_t base_off = pool.size();
    const double dx = s1.center[0] - s2.center[0];
    const double dy = s1.center[1] - s2.center[1];
    const double dz = s1.center[2] - s2.center[2];
    const double ab2 = dx * dx + dy * dy + dz * dz;
    const double ab_len = (ab2 == 0.0) ? 0.0 : std::sqrt(ab2);
    const int l_sum = s1.l + s2.l;
    pool.reserve(pool.size() + s1.primitives.size() * s2.primitives.size());
    if (ab2 == 0.0) {
        for (const auto& pa : s1.primitives) {
            const double ca = pa.coefficient;
            for (const auto& pb : s2.primitives) {
                const double cb = pb.coefficient;
                const double c_prod = ca * cb;
                if (!std::isfinite(c_prod)) {
                    throw std::invalid_argument(
                        "libaoint: primitive coefficient product overflowed");
                }
                if (!(std::abs(c_prod) >= precision)) continue;
                const double zeta = pa.exponent + pb.exponent;
                if (!(zeta > 0.0)) continue;
                if (!std::isfinite(zeta)) {
                    throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
                }
                rys::PrimitivePairContraction work{};
                work.coef = c_prod;
                work.ex1 = pa.exponent;
                work.ex2 = pb.exponent;
                work.pair.zeta = zeta;
                work.pair.inv_zeta = 1.0 / zeta;
                work.pair.exp_scale = 1.0;
                for (int k = 0; k < 3; ++k) {
                    work.pair.center[k] = s1.center[k];
                }
                pool.push_back(work);
            }
        }
    } else {
        for (const auto& pa : s1.primitives) {
            const double ca = pa.coefficient;
            for (const auto& pb : s2.primitives) {
                const double zeta = pa.exponent + pb.exponent;
                if (!(zeta > 0.0)) continue;
                if (!std::isfinite(zeta)) {
                    throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
                }
                const double cb = pb.coefficient;
                const double c_prod = ca * cb;
                if (!std::isfinite(c_prod)) {
                    throw std::invalid_argument(
                        "libaoint: primitive coefficient product overflowed");
                }
                const double inv_zeta = 1.0 / zeta;
                const double ea = pa.exponent * pb.exponent * ab2 * inv_zeta;
                const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
                if (!(std::abs(c_prod) * exp_ab >= precision)) continue;

                rys::PrimitivePairContraction work{};
                work.coef = c_prod;
                work.ex1 = pa.exponent;
                work.ex2 = pb.exponent;
                work.pair.zeta = zeta;
                work.pair.inv_zeta = inv_zeta;
                work.pair.exp_scale = exp_ab;
                for (int k = 0; k < 3; ++k) {
                    work.pair.center[k] =
                        (pa.exponent * s1.center[k] + pb.exponent * s2.center[k]) * inv_zeta;
                }
                pool.push_back(work);
            }
        }
    }
    if (precision > 0.0 && pool.size() - base_off >= 2u) {
        std::stable_sort(
            pool.begin() + static_cast<std::ptrdiff_t>(base_off), pool.end(),
            [l_sum, ab_len](const rys::PrimitivePairContraction& a,
                            const rys::PrimitivePairContraction& b) {
                const double ia = a.pair.inv_zeta;
                const double ib = b.pair.inv_zeta;
                const double ra = conservative_pair_rank(
                    std::abs(a.coef * a.pair.exp_scale) * ia, ia, l_sum, ab_len);
                const double rb = conservative_pair_rank(
                    std::abs(b.coef * b.pair.exp_scale) * ib, ib, l_sum, ab_len);
                const bool na = std::isnan(ra);
                const bool nb = std::isnan(rb);
                if (na != nb) return nb;
                return na ? false : (ra > rb);
            });
    }
}

}  // namespace

PrimitivePairCache<PrimPairD>& phmd_pool_cache()
{
    return engine_scratch_slot<ScratchSlot::PhmdPairCache, PrimitivePairCache<PrimPairD>>();
}

std::span<const PrimPairD> phmd_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
    double precision)
{
    return phmd_pool_cache().get(s1, s2, alt_s1, alt_s2, precision,
                                 [&](std::vector<PrimPairD>& pool) {
                                     build_phmd_pool(s1, s2, alt_s1, alt_s2, precision, pool);
                                 });
}

PrimitivePairCache<RysPairWork>& rys_pool_cache()
{
    return engine_scratch_slot<ScratchSlot::RysPairCache, PrimitivePairCache<RysPairWork>>();
}

std::span<const RysPairWork> rys_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    double precision)
{
    return rys_pool_cache().get(s1, s2, nullptr, nullptr, precision,
                                [&](std::vector<RysPairWork>& pool) {
                                    append_rys_primitive_pair_pool(s1, s2, precision, pool);
                                });
}

std::uint64_t current_pair_cache_epoch() noexcept
{
    return g_pair_cache_epoch.load(std::memory_order_acquire);
}

void clear_thread_pair_caches() noexcept
{
    g_pair_cache_epoch.fetch_add(1ULL, std::memory_order_release);
    auto& scr = default_thread_engine_scratch();
    if (auto* p = scr.try_get<ScratchSlot::PhmdPairCache, PrimitivePairCache<PrimPairD>>()) {
        p->clear();
    }
    if (auto* p = scr.try_get<ScratchSlot::RysPairCache, PrimitivePairCache<RysPairWork>>()) {
        p->clear();
    }
}

}  // namespace libaoint::engine
