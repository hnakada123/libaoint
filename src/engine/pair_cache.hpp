// SPDX-License-Identifier: Apache-2.0

#pragma once

// Thread-local primitive-pair pool caches (`PrimitivePairCache<PairT>`) and
// pool builders for the PH+MD (`PrimPairD`) and Rys (`RysPairWork`) backends.

#include "engine_types.hpp"
#include "md_eri_simd.hpp"
#include "rys_quad.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace libaoint::engine {

using RysPairWork = rys::PrimitivePairContraction;

inline std::uint64_t hash_shell(std::uint64_t h, const md_eri::Shell& s) noexcept
{
    h = hash_mix(h, static_cast<std::uint64_t>(s.l));
    for (int k = 0; k < 3; ++k) h = hash_mix(h, double_bits(s.center[static_cast<std::size_t>(k)]));
    h = hash_mix(h, s.primitives.size());
    for (const auto& p : s.primitives) {
        h = hash_mix(h, double_bits(p.exponent));
        h = hash_mix(h, double_bits(p.coefficient));
    }
    return h;
}

inline bool shell_has_uid(const md_eri::Shell& s) noexcept
{
    return s.id.valid();
}

inline bool shell_has_thread_local_uid(const md_eri::Shell& s) noexcept
{
    return s.id.valid() && s.id.domain() == ShellId::Domain::thread_local_reg;
}

std::uint64_t current_pair_cache_epoch() noexcept;

inline std::uint64_t shell_full_uid(const md_eri::Shell& s) noexcept
{
    return s.id.raw();
}

struct PairUidKey {
    std::uint64_t first = 0;
    std::uint64_t second = 0;

    constexpr bool operator==(const PairUidKey& other) const noexcept
    {
        return first == other.first && second == other.second;
    }
};

template <class PairT>
class PrimitivePairCache {
public:
    PrimitivePairCache()
    {
        sets_.assign(kNumSets, Set{});
        entries_.resize(kNumSlots);
        pair_arena_.reserve(kMaxArenaPairs);
        prim_arena_.reserve(kMaxArenaPrims);
    }

    // Returns the pool of the ordered shell pair (s1, s2).  The span stays
    // valid until the next begin() call (active-quartet entries are pinned).
    template <class Build>
    std::span<const PairT> get(const md_eri::Shell& s1, const md_eri::Shell& s2,
                               const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                               double precision, Build&& build)
    {
        sync_epoch();
        const bool has_alt = (alt_s1 != nullptr && alt_s2 != nullptr);
        const std::size_t n1 = s1.primitives.size();
        const std::size_t n2 = s2.primitives.size();
        const bool has_unit = is_unit_shell(s1) || is_unit_shell(s2);
        // Unit-shell pairs (DF 2c/3c), uncontracted 1x1 pairs, and tiny 1x2
        // pairs cost <= 2 exp() calls -- faster than probing a cache table,
        // and keeping them out lets contracted pairs fit in L2 cache.
        if (has_unit || (n1 == 1 && n2 == 1) || (!has_alt && n1 * n2 <= 2)) {
            auto& buf = scratch();
            build(buf);
            return {buf.data(), buf.size()};
        }

        ++access_seq_;
        const bool fast_uid =
            shell_has_uid(s1) && shell_has_uid(s2) &&
            (!has_alt || (shell_has_uid(*alt_s1) && shell_has_uid(*alt_s2)));

        PairUidKey pair_uid{}, alt_uid{};
        std::uint64_t key = 0;
        if (fast_uid) [[likely]] {
            pair_uid = {shell_full_uid(s1), shell_full_uid(s2)};
            const std::uint64_t pair_h = hash_mix(pair_uid.first, pair_uid.second);
            const std::uint64_t pbits = double_bits(precision);
            if (has_alt) {
                alt_uid = {shell_full_uid(*alt_s1), shell_full_uid(*alt_s2)};
                const std::uint64_t alt_h = hash_mix(alt_uid.first, alt_uid.second);
                key = hash_mix(pair_h ^ 0x51ed270b2f3c4a1dULL, hash_mix(alt_h, pbits ^ 1ULL));
            } else {
                key = hash_mix(pair_h ^ 0x51ed270b2f3c4a1dULL, pbits);
            }
        } else {
            key = hash_shell(hash_shell(0x51ed270b2f3c4a1dULL, s1), s2);
            key = hash_mix(key, static_cast<std::uint64_t>(has_alt ? 1u : 0u));
            if (has_alt) key = hash_shell(hash_shell(key, *alt_s1), *alt_s2);
            key = hash_mix(key, double_bits(precision));
        }

        const std::uint32_t tag = static_cast<std::uint32_t>(key >> 32) | 1u;
        const std::size_t set_idx = static_cast<std::size_t>(key) & (kNumSets - 1);
        Set& set = sets_[set_idx];
        const std::size_t base_slot = set_idx * kWays;

        if (fast_uid) [[likely]] {
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
            const __m256i vtag = _mm256_set1_epi32(static_cast<int>(tag));
            const __m256i vslots = _mm256_load_si256(reinterpret_cast<const __m256i*>(set.tags));
            unsigned mask = static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vtag, vslots))));
            while (mask != 0u) {
                const int w = std::countr_zero(mask);
                mask &= (mask - 1u);
                Entry& e = entries_[base_slot + static_cast<std::size_t>(w)];
                if (e.is_uid && e.pair_uid == pair_uid && e.alt_uid == alt_uid &&
                    e.precision == precision) [[likely]] {
                    ++e.freq;
                    e.last_seq = access_seq_;
                    set.prio[w] = set.clock + static_cast<float>(e.freq) * e.cost_over_size;
                    return {pair_arena_.data() + e.pool_off, e.pool_len};
                }
            }
#else
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (set.tags[w] == tag) {
                    Entry& e = entries_[base_slot + static_cast<std::size_t>(w)];
                    if (e.is_uid && e.pair_uid == pair_uid && e.alt_uid == alt_uid &&
                        e.precision == precision) {
                        ++e.freq;
                        e.last_seq = access_seq_;
                        set.prio[w] = set.clock + static_cast<float>(e.freq) * e.cost_over_size;
                        return {pair_arena_.data() + e.pool_off, e.pool_len};
                    }
                }
            }
#endif
        } else {
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (set.tags[w] == tag) {
                    Entry& e = entries_[base_slot + static_cast<std::size_t>(w)];
                    if (!e.is_uid && e.precision == precision &&
                        same_shell(e.s1, s1) && same_shell(e.s2, s2)) {
                        const bool alt_ok =
                            !has_alt ? (e.alt_idx == kEmpty)
                                     : (e.alt_idx != kEmpty &&
                                        same_shell(alt_entries_[e.alt_idx].first, *alt_s1) &&
                                        same_shell(alt_entries_[e.alt_idx].second, *alt_s2));
                        if (alt_ok) {
                            ++e.freq;
                            e.last_seq = access_seq_;
                            set.prio[w] = set.clock + static_cast<float>(e.freq) * e.cost_over_size;
                            return {pair_arena_.data() + e.pool_off, e.pool_len};
                        }
                    }
                }
            }
        }

        auto& buf = scratch();
        build(buf);

        const int cls = size_class(buf.size());
        if (cls < 0) return {buf.data(), buf.size()};

        int target_w = -1;
        for (int w = 0; w < static_cast<int>(kWays); ++w) {
            if (set.tags[w] == 0) {
                target_w = w;
                break;
            }
        }

        std::uint32_t off = kEmpty;
        if (target_w >= 0) {
            off = alloc_slab(cls, set_idx);
        }
        if (target_w < 0 || off == kEmpty) {
            int vmin = -1;
            float pmin = 1.0e30f;
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (set.tags[w] == 0) {
                    vmin = w;
                    pmin = set.clock;
                    break;
                }
                const Entry& cand = entries_[base_slot + static_cast<std::size_t>(w)];
                if (access_seq_ - cand.last_seq < 16) continue;
                if (set.prio[w] < pmin) {
                    pmin = set.prio[w];
                    vmin = w;
                }
            }
            if (vmin < 0) return {buf.data(), buf.size()};
            if (set.tags[vmin] != 0) {
                set.clock = pmin;
                evict_entry(set_idx, vmin);
            }
            target_w = vmin;
            off = alloc_slab(cls, set_idx);
            if (off == kEmpty) return {buf.data(), buf.size()};
        }

        if (!buf.empty()) {
            std::copy(buf.begin(), buf.end(), pair_arena_.data() + off);
        }

        Entry& e = entries_[base_slot + static_cast<std::size_t>(target_w)];
        e = Entry{};
        e.is_uid = fast_uid;
        e.slab_cls = static_cast<std::int8_t>(cls);
        e.precision = precision;
        e.pool_off = off;
        e.pool_len = static_cast<std::uint32_t>(buf.size());
        e.freq = 1;
        e.last_seq = access_seq_;
        e.cost_over_size =
            static_cast<float>(n1 * n2) / static_cast<float>(std::max<std::size_t>(1, buf.size()));

        if (fast_uid) {
            e.pair_uid = pair_uid;
            e.alt_uid = alt_uid;
            e.is_thread_local_uid =
                shell_has_thread_local_uid(s1) || shell_has_thread_local_uid(s2) ||
                (has_alt && (shell_has_thread_local_uid(*alt_s1) ||
                             shell_has_thread_local_uid(*alt_s2)));
            if (e.is_thread_local_uid) has_thread_local_uid_ = true;
        } else {
            const std::size_t needed_prims =
                n1 + n2 + (has_alt ? (alt_s1->primitives.size() + alt_s2->primitives.size()) : 0);
            if (prim_arena_.size() + needed_prims > kMaxArenaPrims) {
                free_slab(cls, off);
                // Schedule safe non-UID arena reset at the next begin() so
                // live spans from the current quartet are never invalidated.
                needs_non_uid_reset_ = true;
                return {buf.data(), buf.size()};
            }
            e.s1 = store_shell(s1);
            e.s2 = store_shell(s2);
            if (has_alt) {
                e.alt_idx = static_cast<std::uint32_t>(alt_entries_.size());
                alt_entries_.push_back({store_shell(*alt_s1), store_shell(*alt_s2)});
            }
        }

        set.tags[target_w] = tag;
        set.prio[target_w] = set.clock + e.cost_over_size;
        return {pair_arena_.data() + e.pool_off, e.pool_len};
    }

    // Call once per quartet before the lookups (recycles the scratch pools and
    // reclaims the non-UID primitive arena if it previously filled).
    void begin() noexcept
    {
        sync_epoch();
        next_scratch_ = 0;
        next_tiny_ = 0;
        if (needs_non_uid_reset_) [[unlikely]] {
            reset_non_uid_entries();
            needs_non_uid_reset_ = false;
        }
    }

    PairT* alloc_tiny_pair() noexcept
    {
        auto& slot = tiny_scratch_[next_tiny_ & 7u];
        ++next_tiny_;
        return slot.data();
    }

    // Drop all cached entries (called when shell UIDs roll over).
    void clear() noexcept
    {
        for (auto& st : sets_) st = Set{};
        for (auto& fl : free_lists_) fl.clear();
        alt_entries_.clear();
        prim_arena_.clear();
        pair_arena_.clear();
        next_scratch_ = 0;
        next_tiny_ = 0;
        access_seq_ = 0;
        needs_non_uid_reset_ = false;
        has_thread_local_uid_ = false;
        seen_epoch_ = current_pair_cache_epoch();
    }

private:
    static constexpr std::size_t kWays = 8;
    static constexpr std::size_t kNumSets = 2048;  // 2048 * 8 = 16,384 slots
    static constexpr std::size_t kNumSlots = kNumSets * kWays;
    static constexpr std::size_t kMaxArenaPrims = 131072;
    static constexpr std::size_t kMaxArenaPairs = 262144;
    static constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;
    static constexpr int kNumClasses = 8;
    static constexpr std::size_t kClassSizes[kNumClasses] = {0, 4, 8, 16, 32, 64, 128, 256};

    struct alignas(64) Set {
        std::uint32_t tags[kWays]{};
        float prio[kWays]{};
        float clock = 0.0f;
    };

    struct ShellRef {
        int l = 0;
        std::uint32_t off = 0;
        std::uint32_t nprim = 0;
        std::array<double, 3> center{};
    };

    struct Entry {
        PairUidKey pair_uid{};
        PairUidKey alt_uid{};
        std::uint64_t last_seq = 0;
        double precision = 0.0;
        std::uint32_t pool_off = 0;
        std::uint32_t pool_len = 0;
        std::uint32_t freq = 0;
        float cost_over_size = 1.0f;
        bool is_uid = false;
        bool is_thread_local_uid = false;
        std::int8_t slab_cls = 0;
        std::uint32_t alt_idx = kEmpty;
        ShellRef s1{};
        ShellRef s2{};
    };

    static int size_class(std::size_t n) noexcept
    {
        if (n == 0) return 0;
        for (int c = 1; c < kNumClasses; ++c) {
            if (n <= kClassSizes[c]) return c;
        }
        return -1;
    }

    void sync_epoch() noexcept
    {
        const std::uint64_t cur = current_pair_cache_epoch();
        if (seen_epoch_ == cur) [[likely]] return;
        seen_epoch_ = cur;
        if (!has_thread_local_uid_) return;
        for (std::size_t s = 0; s < kNumSets; ++s) {
            Set& st = sets_[s];
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (st.tags[w] == 0) continue;
                const Entry& e = entries_[s * kWays + static_cast<std::size_t>(w)];
                if (e.is_thread_local_uid) {
                    evict_entry(s, w);
                }
            }
        }
        has_thread_local_uid_ = false;
    }

    void reset_non_uid_entries() noexcept
    {
        for (std::size_t s = 0; s < kNumSets; ++s) {
            Set& st = sets_[s];
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (st.tags[w] == 0) continue;
                const Entry& e = entries_[s * kWays + static_cast<std::size_t>(w)];
                if (!e.is_uid) {
                    evict_entry(s, w);
                }
            }
        }
        alt_entries_.clear();
        prim_arena_.clear();
    }

    void evict_entry(std::size_t set_idx, int w) noexcept
    {
        Set& st = sets_[set_idx];
        Entry& e = entries_[set_idx * kWays + static_cast<std::size_t>(w)];
        if (st.tags[w] != 0 && e.slab_cls > 0) {
            free_slab(e.slab_cls, e.pool_off);
        }
        st.tags[w] = 0;
        st.prio[w] = 0.0f;
    }

    void free_slab(int cls, std::uint32_t off)
    {
        if (cls > 0) free_lists_[static_cast<std::size_t>(cls)].push_back(off);
    }

    std::uint32_t alloc_slab(int cls, std::size_t cur_set)
    {
        if (cls == 0) return 0;
        auto& fl = free_lists_[static_cast<std::size_t>(cls)];
        if (!fl.empty()) {
            const std::uint32_t off = fl.back();
            fl.pop_back();
            return off;
        }
        const std::size_t cap = kClassSizes[cls];
        if (pair_arena_.size() + cap <= kMaxArenaPairs) {
            const auto off = static_cast<std::uint32_t>(pair_arena_.size());
            pair_arena_.resize(pair_arena_.size() + cap);
            return off;
        }
        for (std::size_t step = 1; step <= 64; ++step) {
            const std::size_t sidx = (cur_set + step * 37) & (kNumSets - 1);
            Set& st = sets_[sidx];
            int best_w = -1;
            float best_p = 1.0e30f;
            for (int w = 0; w < static_cast<int>(kWays); ++w) {
                if (st.tags[w] == 0) continue;
                const Entry& cand = entries_[sidx * kWays + static_cast<std::size_t>(w)];
                if (access_seq_ - cand.last_seq < 16) continue;
                if (cand.slab_cls == cls && st.prio[w] < best_p) {
                    best_p = st.prio[w];
                    best_w = w;
                }
            }
            if (best_w >= 0) {
                st.clock = best_p;
                evict_entry(sidx, best_w);
                const std::uint32_t off = fl.back();
                fl.pop_back();
                return off;
            }
        }
        return kEmpty;
    }

    ShellRef store_shell(const md_eri::Shell& s)
    {
        const auto off = static_cast<std::uint32_t>(prim_arena_.size());
        prim_arena_.insert(prim_arena_.end(), s.primitives.begin(), s.primitives.end());
        return {s.l, off, static_cast<std::uint32_t>(s.primitives.size()), s.center};
    }

    bool same_shell(const ShellRef& a, const md_eri::Shell& b) const noexcept
    {
        if (a.l != b.l || a.nprim != b.primitives.size() || a.center != b.center) {
            return false;
        }
        const md_eri::Primitive* ap = prim_arena_.data() + a.off;
        for (std::size_t p = 0; p < a.nprim; ++p) {
            if (ap[p].exponent != b.primitives[p].exponent ||
                ap[p].coefficient != b.primitives[p].coefficient) {
                return false;
            }
        }
        return true;
    }

    std::vector<PairT>& scratch()
    {
        auto& buf = scratch_[next_scratch_ % scratch_.size()];
        ++next_scratch_;
        buf.clear();
        return buf;
    }

    std::vector<Set> sets_;
    std::vector<Entry> entries_;
    std::array<std::vector<std::uint32_t>, kNumClasses> free_lists_;
    std::vector<std::pair<ShellRef, ShellRef>> alt_entries_;
    std::vector<md_eri::Primitive> prim_arena_;
    std::vector<PairT> pair_arena_;
    std::array<std::vector<PairT>, 8> scratch_;
    std::array<std::array<PairT, 2>, 8> tiny_scratch_{};
    std::size_t next_scratch_ = 0;
    std::size_t next_tiny_ = 0;
    std::uint64_t access_seq_ = 0;
    std::uint64_t seen_epoch_ = current_pair_cache_epoch();
    bool needs_non_uid_reset_ = false;
    bool has_thread_local_uid_ = false;
};

PrimitivePairCache<PrimPairD>& phmd_pool_cache();
std::span<const PrimPairD> phmd_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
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
            PrimPairD* pp = phmd_pool_cache().alloc_tiny_pair();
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
        PrimPairD* pp = phmd_pool_cache().alloc_tiny_pair();
        pp->zeta = zeta;
        pp->inv_zeta = inv_z;
        pp->exj_over_zeta = pb.exponent * inv_z;
        pp->scale_norm_over_zeta = scale * inv_z;
        return {pp, 1u};
    }
    return phmd_pool_cached(s1, s2, alt_s1, alt_s2, precision);
}

PrimitivePairCache<RysPairWork>& rys_pool_cache();
std::span<const RysPairWork> rys_pool_cached(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    double precision);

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
            RysPairWork* w = rys_pool_cache().alloc_tiny_pair();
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
        RysPairWork* w = rys_pool_cache().alloc_tiny_pair();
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
