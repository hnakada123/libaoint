// SPDX-License-Identifier: Apache-2.0
//
// Shell-quartet ERI engine.
//
// Contents:
//   - Cartesian helper tables (cart_comps, quartet_l_index, ...)
//   - Pople-Hehre frame (compute_ph_rotation) and fused rotated->global
//     back-transform / solid-harmonic transform (apply_phmd_rotation_back)
//   - compute_quartet_phmd_d: PH+MD quartet driver over the generated kernels
//   - Rys backend selection (use_full_direct_rys,
//     select_ph_direct_rys_backend, ...) and the "direct" Rys backends
//     (contract_rys_cart_from_pairs_full_direct / _ph_full / _ph_cyl /
//     _hrr) with their plans and SIMD accumulation kernels
//   - append_rys_primitive_pair_pool, compute_quartet_rys,
//     contract_rys_cart_from_quartet: Rys quartet evaluation
//   - use_f_phmd_kernels_for_quartet / use_phmd_quartet: PH+MD vs Rys
//   - shift-and-fold assembly of first and second derivatives
//
// Every heuristic is fixed at compile time (no environment variables), and
// results are written into caller-owned buffers.  The derivative drivers
// evaluate all centres and axes of a quartet in one call.

#include "eri_quartet.hpp"

#include "derivative_shift.hpp"
#include "gtoint/solidharmonics.h"
#include "md_eri.hpp"
#include "md_eri_simd.hpp"
#include "rys_eri.hpp"
#include "rys_quad.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gtoint::engine {

namespace {

using Lxyz = md_eri::AngularIndex;
constexpr Lxyz cart_comps[20] = {
    {0,0,0},                                                               // s (offset 0)
    {1,0,0}, {0,1,0}, {0,0,1},                                             // p (offset 1)
    {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2},                  // d (offset 4)
    {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2},                  // f (offset 10)
    {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}
};
constexpr int cart_offset[4] = {0, 1, 4, 10};

constexpr int kQuartetLBase = md_eri::kMaxAngularMomentum + 1;
constexpr int kQuartetTypeCount =
    kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase;

inline int quartet_l_index(int la, int lb, int lc, int ld)
{
    return ((la * kQuartetLBase + lb) * kQuartetLBase + lc) * kQuartetLBase + ld;
}

}  // namespace

namespace {

inline const Lxyz& cart_component(int l, int idx)
{
    if (l <= 3) {
        return cart_comps[cart_offset[l] + idx];
    }
    return md_eri::cartesian_components(l)[idx];
}

inline std::uint64_t double_bits(double x)
{
    std::uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

inline std::uint64_t hash_mix(std::uint64_t h, std::uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdULL;
    return h ^ (h >> 33);
}

inline std::uint64_t hash_shell(std::uint64_t h, const md_eri::Shell& s)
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
    return s.uid > 0 && s.uid_shift_depth <= 2;
}

inline std::uint32_t shell_full_uid(const md_eri::Shell& s) noexcept
{
    return (s.uid << 2) | static_cast<std::uint32_t>(s.uid_shift_depth);
}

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
        const bool has_alt = (alt_s1 != nullptr && alt_s2 != nullptr);
        const std::size_t n1 = s1.primitives.size();
        const std::size_t n2 = s2.primitives.size();
        const bool has_unit =
            (n1 == 1 && s1.primitives[0].exponent == 0.0) ||
            (n2 == 1 && s2.primitives[0].exponent == 0.0);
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

        std::uint64_t pair_uid = 0, alt_uid = 0, key = 0;
        if (fast_uid) [[likely]] {
            pair_uid = (static_cast<std::uint64_t>(shell_full_uid(s1)) << 32) |
                       shell_full_uid(s2);
            alt_uid = has_alt
                          ? ((static_cast<std::uint64_t>(shell_full_uid(*alt_s1)) << 32) |
                             shell_full_uid(*alt_s2))
                          : 0ULL;
            const std::uint64_t pbits = double_bits(precision);
            key = hash_mix(pair_uid ^ 0x51ed270b2f3c4a1dULL,
                           has_alt ? hash_mix(alt_uid, pbits ^ 1ULL) : pbits);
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
#if defined(__AVX2__)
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
        } else {
            const std::size_t needed_prims =
                n1 + n2 + (has_alt ? (alt_s1->primitives.size() + alt_s2->primitives.size()) : 0);
            if (prim_arena_.size() + needed_prims > kMaxArenaPrims) {
                free_slab(cls, off);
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

    // Call once per quartet before the lookups (recycles the scratch pools).
    void begin() noexcept { next_scratch_ = 0; }

private:
    static constexpr std::size_t kWays = 8;
    static constexpr std::size_t kNumSets = 2048;   // 2048 * 8 = 16,384 slots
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
        std::uint64_t pair_uid = 0;
        std::uint64_t alt_uid = 0;
        std::uint64_t last_seq = 0;
        double precision = 0.0;
        std::uint32_t pool_off = 0;
        std::uint32_t pool_len = 0;
        std::uint32_t freq = 0;
        float cost_over_size = 1.0f;
        bool is_uid = false;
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
    std::size_t next_scratch_ = 0;
    std::uint64_t access_seq_ = 0;
};

// PH+MD primitive-pair pool of compute_quartet_phmd_d.
// Non-null alt_s1 / alt_s2 request joint screening with the companion shells
// of a raised/lowered pair so that both members keep identical primitive pairs.
// Shell primitive coefficients already include the base x^l normalization
// N(alpha; l, 0, 0), so norm_ab_base is 1.0.
void build_phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                     const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                     double precision,
                     std::vector<PrimPairD>& pool)
{
    const bool joint = (alt_s1 != nullptr && alt_s2 != nullptr);
    const double ab2 = (s1.center[0]-s2.center[0])*(s1.center[0]-s2.center[0])
                     + (s1.center[1]-s2.center[1])*(s1.center[1]-s2.center[1])
                     + (s1.center[2]-s2.center[2])*(s1.center[2]-s2.center[2]);
    pool.reserve(s1.primitives.size() * s2.primitives.size());
    if (ab2 == 0.0) {
        for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
            const auto& pa = s1.primitives[p];
            const double ca = std::abs(pa.coefficient);
            const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
            for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
                const auto& pb = s2.primitives[q];
                const double cb = std::abs(pb.coefficient);
                const double size =
                    joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                          : (ca * cb);
                if (size < precision) continue;
                const double zeta = pa.exponent + pb.exponent;
                const double inv_zeta = 1.0 / zeta;
                const double scale = pa.coefficient * pb.coefficient;
                PrimPairD pp{};
                pp.zeta = zeta;
                pp.exi = pa.exponent;
                pp.exj = pb.exponent;
                pp.scale = scale;
                pp.norm_ab_base = 1.0;
                pp.inv_zeta = inv_zeta;
                pp.exj_over_zeta = pp.exj * inv_zeta;
                pp.scale_norm_over_zeta = scale * inv_zeta;
                pool.push_back(pp);
            }
        }
        return;
    }
    for (std::size_t p = 0; p < s1.primitives.size(); ++p) {
        const auto& pa = s1.primitives[p];
        const double ca = std::abs(pa.coefficient);
        const double ca_alt = joint ? std::abs(alt_s1->primitives[p].coefficient) : 0.0;
        for (std::size_t q = 0; q < s2.primitives.size(); ++q) {
            const auto& pb = s2.primitives[q];
            const double zeta = pa.exponent + pb.exponent;
            const double inv_zeta = 1.0 / zeta;
            const double ea = pa.exponent * pb.exponent * inv_zeta * ab2;
            const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
            const double cb = std::abs(pb.coefficient);
            const double size =
                (joint ? std::max(ca * cb, ca_alt * std::abs(alt_s2->primitives[q].coefficient))
                       : (ca * cb)) * exp_ab;
            if (size < precision) continue;
            PrimPairD pp{};
            pp.zeta = zeta;
            pp.exi = pa.exponent;
            pp.exj = pb.exponent;
            pp.scale = pa.coefficient * pb.coefficient * exp_ab;
            pp.norm_ab_base = 1.0;
            pp.inv_zeta = inv_zeta;
            pp.exj_over_zeta = pp.exj * inv_zeta;
            pp.scale_norm_over_zeta = pp.scale * inv_zeta;
            pool.push_back(pp);
        }
    }
}


// Per-Cartesian-component normalization correction:
//   corr(lx,ly,lz) = N(lx,ly,lz) / N(L,0,0)
//                  = sqrt( lx! ly! lz! * (2L)! / ( (2lx)! (2ly)! (2lz)! * L! ) )
// Used when transforming rotated-frame integrals (which the PH+MD kernel
// emits with the per-component base (L,0,0) normalization) into the
// canonical per-component-normalized Cartesian basis.
inline double cart_comp_corr(int lx, int ly, int lz) {
    static constexpr long long kFact[13] = {
        1LL, 1LL, 2LL, 6LL, 24LL, 120LL, 720LL,
        5040LL, 40320LL, 362880LL, 3628800LL,
        39916800LL, 479001600LL
    };
    const int L = lx + ly + lz;
    const double num = static_cast<double>(kFact[lx]) * kFact[ly]
                     * kFact[lz] * kFact[2 * L];
    const double den = static_cast<double>(kFact[2 * lx]) * kFact[2 * ly]
                     * kFact[2 * lz] * kFact[L];
    return std::sqrt(num / den);
}

// ========================================================================
// Phase B: Pople-Hehre (PH) coordinate rotation setup.
//
// For a shell quartet (i,j|k,l) the bra IJ axis is chosen as the rotated
// z-axis, and y is placed perpendicular to both IJ and KL so that KL lies
// in the xz-plane. After rotation:
//   - I at (0,0,0), J at (0,0,rij)  (both on z-axis)
//   - K at xyzik (general; y-component nonzero)
//   - L at xyzik + (xzkl[0], 0, xzkl[1])  (in the same y-plane as K)
// and hence P (midpoint of I,J weighted by exponents) lies on the z-axis,
// so PA_x = PA_y = PB_x = PB_y = 0; QC_y = QD_y = 0 (since K,L share a y).
//
// Independent implementation of the Pople-Hehre (PH) rotation used by the
// PH+MD ERI path.  Derived from the geometric definition of the PH frame:
// align the bra pair axis IJ with the new z axis and place the ket pair
// vector KL in the +xz half-plane, so that KL has no y component in the
// rotated frame.  This is a clean-room implementation from that definition
// (see the clean-room PH+MD notes in docs/clean_room/phmd_paper_notes.md
// and docs/PROVENANCE.md; Ishimura & Nagase, Theor Chem Acc 120:185, 2008).
//
// out.rot is stored as the global->rotated matrix (its rows are the new x,
// y, z axes), so v_rotated[a] = sum_b out.rot[a][b] * v_global[b].
// ========================================================================
template <class T>
inline void compute_ph_rotation(
    const T& xyz_i, const T& xyz_j,
    const T& xyz_k, const T& xyz_l,
    PhRotation& out)
{
    // Pair-axis and I->K vectors in the global frame.
    double ij[3], kl[3], ik[3];
    for (int a = 0; a < 3; ++a) {
        ij[a] = xyz_j[a] - xyz_i[a];
        kl[a] = xyz_l[a] - xyz_k[a];
        ik[a] = xyz_k[a] - xyz_i[a];
    }

    const double len_ij2 = ij[0]*ij[0] + ij[1]*ij[1] + ij[2]*ij[2];
    const double len_kl2 = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2];
    const double len_ik2 = ik[0]*ik[0] + ik[1]*ik[1] + ik[2]*ik[2];

    // Helper: pick unit y perpendicular to z=(zx,zy,zz) with ik lying in xz-plane (ik.y = 0)
    auto align_y_with_ik = [&](double zx, double zy, double zz,
                               double& yx, double& yy, double& yz) {
        yx = zy * ik[2] - zz * ik[1];
        yy = zz * ik[0] - zx * ik[2];
        yz = zx * ik[1] - zy * ik[0];
        const double cross_len2 = yx*yx + yy*yy + yz*yz;
        if (cross_len2 > 1.0e-28 * len_ik2 && cross_len2 > 1.0e-300) {
            const double inv_y = 1.0 / std::sqrt(cross_len2);
            yx *= inv_y;
            yy *= inv_y;
            yz *= inv_y;
        } else if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx * zx);
            yx = 0.0;      yy = zz * inv;   yz = -zy * inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz * zz);
            yx = zy * inv; yy = -zx * inv;  yz = 0.0;
        }
    };

    if (len_ij2 == 0.0 && len_kl2 > 0.0) {
        const double rkl = std::sqrt(len_kl2);
        const double inv_kl = 1.0 / rkl;
        const double zx = kl[0] * inv_kl, zy = kl[1] * inv_kl, zz = kl[2] * inv_kl;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;

        out.xyzik[0] = ik[0] * xx  + ik[1] * xhy + ik[2] * xhz;
        out.xyzik[1] = ik[0] * yx  + ik[1] * yy  + ik[2] * yz;
        out.xyzik[2] = ik[0] * zx  + ik[1] * zy  + ik[2] * zz;
        out.xzkl[0] = 0.0;
        out.xzkl[1] = rkl;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = 0.0;
        out.rkl = rkl;
        return;
    }

    if (len_ij2 > 0.0 && len_kl2 == 0.0) {
        // Concentric ket (e.g. 3-centre DF swapped to ket, xx_xs, or (AB|CC)):
        // KL == 0 so azimuth around z = unit(IJ) is free; align y = unit(z x IK) -> PQy == 0.
        const double rij = std::sqrt(len_ij2);
        const double inv_ij = 1.0 / rij;
        const double zx = ij[0] * inv_ij, zy = ij[1] * inv_ij, zz = ij[2] * inv_ij;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;

        out.xyzik[0] = ik[0] * xx  + ik[1] * xhy + ik[2] * xhz;
        out.xyzik[1] = ik[0] * yx  + ik[1] * yy  + ik[2] * yz;
        out.xyzik[2] = ik[0] * zx  + ik[1] * zy  + ik[2] * zz;
        out.xzkl[0] = 0.0;
        out.xzkl[1] = 0.0;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = rij;
        out.rkl = 0.0;
        return;
    }

    if (len_ij2 == 0.0 && len_kl2 == 0.0) {
        // 1-centre (AA|AA) or 2-centre concentric (AA|CC)
        if (ik[1] == 0.0 || !(len_ik2 > 1.0e-300)) {
            out.xyzik[0] = ik[0]; out.xyzik[1] = ik[1]; out.xyzik[2] = ik[2];
            out.xzkl[0] = 0.0; out.xzkl[1] = 0.0;
            out.rot[0][0] = 1.0; out.rot[0][1] = 0.0; out.rot[0][2] = 0.0;
            out.rot[1][0] = 0.0; out.rot[1][1] = 1.0; out.rot[1][2] = 0.0;
            out.rot[2][0] = 0.0; out.rot[2][1] = 0.0; out.rot[2][2] = 1.0;
            out.rij = 0.0; out.rkl = 0.0;
            return;
        }
        const double rik = std::sqrt(len_ik2);
        const double inv_ik = 1.0 / rik;
        const double zx = ik[0] * inv_ik, zy = ik[1] * inv_ik, zz = ik[2] * inv_ik;
        double yx, yy, yz;
        if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx * zx);
            yx = 0.0;      yy = zz * inv;   yz = -zy * inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz * zz);
            yx = zy * inv; yy = -zx * inv;  yz = 0.0;
        }
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;
        out.xyzik[0] = 0.0;
        out.xyzik[1] = 0.0;
        out.xyzik[2] = rik;
        out.xzkl[0] = 0.0;
        out.xzkl[1] = 0.0;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = 0.0;
        out.rkl = 0.0;
        return;
    }

    const double rij = std::sqrt(len_ij2);
    const double inv_ij = 1.0 / rij;
    const double zx = ij[0]*inv_ij, zy = ij[1]*inv_ij, zz = ij[2]*inv_ij;

    const double rkl = std::sqrt(len_kl2);
    const double inv_kl = 1.0 / rkl;
    const double kx = kl[0]*inv_kl, ky = kl[1]*inv_kl, kz = kl[2]*inv_kl;

    double cosph = zx*kx + zy*ky + zz*kz;
    if (cosph >  1.0) cosph =  1.0;
    if (cosph < -1.0) cosph = -1.0;

    double yx = zy*kz - zz*ky;
    double yy = zz*kx - zx*kz;
    double yz = zx*ky - zy*kx;

    const double cross_len = std::sqrt(yx*yx + yy*yy + yz*yz);
    const bool near_axis = std::fabs(cosph) > 0.9;
    double sinph = near_axis ? cross_len : std::sqrt(1.0 - cosph*cosph);

    if (!near_axis || cross_len >= 1.0e-12) {
        const double inv = 1.0 / sinph;
        yx *= inv; yy *= inv; yz *= inv;
    } else {
        // KL is (anti)parallel to IJ: any two parallel lines in R^3 are coplanar,
        // so align y = unit(z x IK) to place IK in the xz-plane (PQy == 0).
        sinph = 0.0;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
    }

    const double xx  = yy*zz - yz*zy;
    const double xhy = yz*zx - yx*zz;
    const double xhz = yx*zy - yy*zx;

    out.xyzik[0] = ik[0]*xx  + ik[1]*xhy + ik[2]*xhz;
    out.xyzik[1] = ik[0]*yx  + ik[1]*yy  + ik[2]*yz;
    out.xyzik[2] = ik[0]*zx  + ik[1]*zy  + ik[2]*zz;
    out.xzkl[0] = rkl * sinph;
    out.xzkl[1] = rkl * cosph;
    out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
    out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
    out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
    out.rij = rij;
    out.rkl = rkl;
}

inline std::vector<double>& rotation_scratch_a()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& rotation_scratch_b()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline bool ph_rotation_is_identity(const double rot[3][3])
{
    constexpr double eps = 1.0e-14;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            if (std::abs(rot[i][j] - target) > eps) return false;
        }
    }
    return true;
}

// ===========================================================================
// Fused PH rotate-back + solid-harmonic / x^l-Cartesian transformation.
// ===========================================================================

struct PureSparseEntry {
    int row;
    int col;
    double coef;
};

struct FusedTransformTables {
    static constexpr int kMaxL = kGeneralMaxL;
    static constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;  // 45 for l=8
    static constexpr int kMaxCartPadded = (kMaxCart + 3) & ~3;      // 48 for l=8

    // Stepwise recurrence D_raw(l) from D_raw(l-1) for l = 2..kMaxL.
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_idx{};
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_axis{};
    std::array<std::array<std::array<int, 3>, kMaxCart>, kMaxL + 1> shift_col{};

    // Solid harmonic matrices (row-major (2l+1) x ncart(l)) and sparse nonzeros.
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_std;
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std_over_corr;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss_over_corr;
    std::array<std::vector<double>, kMaxL + 1> corr;
    std::array<std::vector<double>, kMaxL + 1> inv_corr;
};

const FusedTransformTables& fused_transform_tables()
{
    static const FusedTransformTables tables = [] {
        FusedTransformTables t;
        auto cca_index = [](int l, int lx, int ly) {
            const int rem = l - lx;
            return rem * (rem + 1) / 2 + (rem - ly);
        };
        for (int l = 0; l <= FusedTransformTables::kMaxL; ++l) {
            const int nc = ncart(l);
            const double* c_ptr = cartesian_component_corrections(l);
            t.corr[static_cast<std::size_t>(l)].assign(c_ptr, c_ptr + nc);
            t.inv_corr[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(nc));
            for (int c = 0; c < nc; ++c) {
                t.inv_corr[static_cast<std::size_t>(l)][static_cast<std::size_t>(c)] =
                    1.0 / c_ptr[c];
            }
            if (l < FusedTransformTables::kMaxL) {
                int j = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++j) {
                        t.shift_col[static_cast<std::size_t>(l)][static_cast<std::size_t>(j)] = {
                            cca_index(l + 1, lx + 1, ly),
                            cca_index(l + 1, lx, ly + 1),
                            cca_index(l + 1, lx, ly),
                        };
                    }
                }
            }
            if (l >= 2) {
                int i = 0;
                for (int lx = l; lx >= 0; --lx) {
                    for (int ly = l - lx; ly >= 0; --ly, ++i) {
                        const int lz = l - lx - ly;
                        if (lx > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 0;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, lx - 1, ly);
                        } else if (ly > 0) {
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 1;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, ly - 1);
                        } else {
                            (void)lz;
                            t.parent_axis[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = 2;
                            t.parent_idx[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] =
                                cca_index(l - 1, 0, 0);
                        }
                    }
                }
            }
            if (l >= 1) {
                const int np = 2 * l + 1;
                const auto& C = ::gtoint::detail::cart2pure(l);
                auto& d_std = t.dense_std[static_cast<std::size_t>(l)];
                auto& d_gau = t.dense_gauss[static_cast<std::size_t>(l)];
                auto& d_std_c = t.dense_std_over_corr[static_cast<std::size_t>(l)];
                auto& d_gau_c = t.dense_gauss_over_corr[static_cast<std::size_t>(l)];
                d_std.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_std_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                d_gau_c.assign(static_cast<std::size_t>(np * nc), 0.0);
                for (int row = 0; row < np; ++row) {
                    const int m = row - l;
                    const int grow = (m == 0) ? 0 : (m > 0 ? 2 * m - 1 : -2 * m);
                    for (int c = 0; c < nc; ++c) {
                        const double v = C[static_cast<std::size_t>(row * nc + c)];
                        if (v == 0.0) continue;
                        const double vc = v / c_ptr[c];
                        d_std[static_cast<std::size_t>(row * nc + c)] = v;
                        d_gau[static_cast<std::size_t>(grow * nc + c)] = v;
                        d_std_c[static_cast<std::size_t>(row * nc + c)] = vc;
                        d_gau_c[static_cast<std::size_t>(grow * nc + c)] = vc;
                        t.sparse_std[static_cast<std::size_t>(l)].push_back({row, c, v});
                        t.sparse_gauss[static_cast<std::size_t>(l)].push_back({grow, c, v});
                    }
                }
            }
        }
        return t;
    }();
    return tables;
}

// Warm thread-local L1D work buffers for PH+MD and 4-axis transformations
// (eliminates 216 KB per-call stack frames and stack-clash page probing).
struct PhmdHotWork {
    alignas(64) double rotated[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double rotated2[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_a[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_b[kPhmdMaxGeneratedQuartetSize];
    alignas(32) double mat_T_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCartPadded];
    double d_raw_hi[FusedTransformTables::kMaxL + 1]
                   [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double mat_buf_hi[4][FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double scaled_op_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
};

inline PhmdHotWork& phmd_hot_work() noexcept
{
    static thread_local PhmdHotWork w;
    return w;
}

// Fast D_raw builder for l <= 3 (max ncart = 10 -> 100 doubles per l, < 2.4 KB on stack).
inline void build_d_raw_matrices_le3(
    const double rot[3][3],
    int max_l,
    bool need_1,
    bool need_2,
    double d_raw[4][100])
{
    if (need_1) {
        for (int g = 0; g < 3; ++g) {
            for (int r = 0; r < 3; ++r) {
                d_raw[1][g * 3 + r] = rot[r][g];
            }
        }
    }
    if (need_2 || max_l >= 3) {
        static constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
        static constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
        for (int i = 0; i < 6; ++i) {
            const int a = axis1[i];
            const int b = axis2[i];
            double* row = d_raw[2] + i * 6;
            row[0] = rot[0][a] * rot[0][b];
            row[1] = rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b];
            row[2] = rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b];
            row[3] = rot[1][a] * rot[1][b];
            row[4] = rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b];
            row[5] = rot[2][a] * rot[2][b];
        }
    }
    if (max_l >= 3) {
        const auto& tab = fused_transform_tables();
        const double* prev = d_raw[2];
        double* cur = d_raw[3];
        std::memset(cur, 0, 100 * sizeof(double));
        const auto& p_idx = tab.parent_idx[3];
        const auto& p_ax = tab.parent_axis[3];
        const auto& scol = tab.shift_col[2];
        for (int i = 0; i < 10; ++i) {
            const int ax = p_ax[static_cast<std::size_t>(i)];
            const double rx = rot[0][ax], ry = rot[1][ax], rz = rot[2][ax];
            const double* srow = prev + p_idx[static_cast<std::size_t>(i)] * 6;
            double* drow = cur + i * 10;
            for (int j = 0; j < 6; ++j) {
                const double v = srow[j];
                const auto& sc = scol[static_cast<std::size_t>(j)];
                drow[sc[0]] += v * rx;
                drow[sc[1]] += v * ry;
                drow[sc[2]] += v * rz;
            }
        }
    }
}

// Build raw geometric Cartesian rotation matrices D_raw[l] (ncart(l) x ncart(l),
// WITHOUT per-component `corr` factors) for 1 <= l <= max_l.
inline void build_d_raw_matrices(
    const double rot[3][3],
    int max_l,
    double d_raw[FusedTransformTables::kMaxL + 1]
                [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart])
{
    if (max_l < 1) return;
    for (int g = 0; g < 3; ++g) {
        for (int r = 0; r < 3; ++r) {
            d_raw[1][g * 3 + r] = rot[r][g];
        }
    }
    if (max_l < 2) return;
    static constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
    static constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
    for (int i = 0; i < 6; ++i) {
        const int a = axis1[i];
        const int b = axis2[i];
        double* row = d_raw[2] + i * 6;
        row[0] = rot[0][a] * rot[0][b];
        row[1] = rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b];
        row[2] = rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b];
        row[3] = rot[1][a] * rot[1][b];
        row[4] = rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b];
        row[5] = rot[2][a] * rot[2][b];
    }
    if (max_l < 3) return;
    const auto& tab = fused_transform_tables();
    for (int l = 3; l <= max_l; ++l) {
        const int n_prev = ncart(l - 1);
        const int n_cur = ncart(l);
        const double* prev = d_raw[l - 1];
        double* cur = d_raw[l];
        std::memset(cur, 0, static_cast<std::size_t>(n_cur * n_cur) * sizeof(double));
        const auto& p_idx = tab.parent_idx[static_cast<std::size_t>(l)];
        const auto& p_ax = tab.parent_axis[static_cast<std::size_t>(l)];
        const auto& scol = tab.shift_col[static_cast<std::size_t>(l - 1)];
        for (int i = 0; i < n_cur; ++i) {
            const int ax = p_ax[static_cast<std::size_t>(i)];
            const double rx = rot[0][ax], ry = rot[1][ax], rz = rot[2][ax];
            const double* srow = prev + p_idx[static_cast<std::size_t>(i)] * n_prev;
            double* drow = cur + i * n_cur;
            for (int j = 0; j < n_prev; ++j) {
                const double v = srow[j];
                const auto& sc = scol[static_cast<std::size_t>(j)];
                drow[sc[0]] += v * rx;
                drow[sc[1]] += v * ry;
                drow[sc[2]] += v * rz;
            }
        }
    }
}

// Fast register-resident 3x3 axis contraction (p shells, spherical & Cartesian).
inline void contract_axis_3x3(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat)
{
    const double m00 = mat[0], m01 = mat[1], m02 = mat[2];
    const double m10 = mat[3], m11 = mat[4], m12 = mat[5];
    const double m20 = mat[6], m21 = mat[7], m22 = mat[8];
    if (inner == 1) {
        for (int o = 0; o < outer; ++o) {
            const double s0 = src[0], s1 = src[1], s2 = src[2];
            dst[0] = m00 * s0 + m01 * s1 + m02 * s2;
            dst[1] = m10 * s0 + m11 * s1 + m12 * s2;
            dst[2] = m20 * s0 + m21 * s1 + m22 * s2;
            src += 3;
            dst += 3;
        }
        return;
    }
    const std::size_t block = static_cast<std::size_t>(3) * inner;
#if defined(__AVX2__)
    const __m256d v00 = _mm256_set1_pd(m00), v01 = _mm256_set1_pd(m01), v02 = _mm256_set1_pd(m02);
    const __m256d v10 = _mm256_set1_pd(m10), v11 = _mm256_set1_pd(m11), v12 = _mm256_set1_pd(m12);
    const __m256d v20 = _mm256_set1_pd(m20), v21 = _mm256_set1_pd(m21), v22 = _mm256_set1_pd(m22);
#endif
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ s0 = src + static_cast<std::size_t>(o) * block;
        const double* __restrict__ s1 = s0 + inner;
        const double* __restrict__ s2 = s1 + inner;
        double* __restrict__ d0 = dst + static_cast<std::size_t>(o) * block;
        double* __restrict__ d1 = d0 + inner;
        double* __restrict__ d2 = d1 + inner;
        int idx = 0;
#if defined(__AVX2__)
        for (; idx + 4 <= inner; idx += 4) {
            const __m256d x0 = _mm256_loadu_pd(s0 + idx);
            const __m256d x1 = _mm256_loadu_pd(s1 + idx);
            const __m256d x2 = _mm256_loadu_pd(s2 + idx);
            _mm256_storeu_pd(d0 + idx, gtoint_mm256_fmadd_pd(v02, x2, gtoint_mm256_fmadd_pd(v01, x1, _mm256_mul_pd(v00, x0))));
            _mm256_storeu_pd(d1 + idx, gtoint_mm256_fmadd_pd(v12, x2, gtoint_mm256_fmadd_pd(v11, x1, _mm256_mul_pd(v10, x0))));
            _mm256_storeu_pd(d2 + idx, gtoint_mm256_fmadd_pd(v22, x2, gtoint_mm256_fmadd_pd(v21, x1, _mm256_mul_pd(v20, x0))));
        }
#endif
        for (; idx < inner; ++idx) {
            const double x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
            d0[idx] = m00 * x0 + m01 * x1 + m02 * x2;
            d1[idx] = m10 * x0 + m11 * x1 + m12 * x2;
            d2[idx] = m20 * x0 + m21 * x1 + m22 * x2;
        }
    }
}

// Compile-time unrolled axis contraction for d/f shells (<6,5>, <6,6>, <10,7>, <10,10>).
template <int DimIn, int DimOut>
inline void contract_axis_fixed(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat)
{
#if defined(__AVX2__)
    constexpr int GStride = (DimOut + 3) & ~3;
    static_assert(GStride == 8 || GStride == 12);
    if (inner == 1) {
        alignas(32) double mat_T[DimIn * GStride];
        for (int r = 0; r < DimIn; ++r) {
            for (int g = 0; g < DimOut; ++g) mat_T[r * GStride + g] = mat[g * DimIn + r];
            for (int g = DimOut; g < GStride; ++g) mat_T[r * GStride + g] = 0.0;
        }
        const int safe_outer = outer - 1;
        if constexpr (GStride == 8) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8 + 4), acc1);
                }
                double* d = dst + static_cast<std::size_t>(o) * DimOut;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
            }
            if (outer > 0) {
                const double* s = src + static_cast<std::size_t>(outer - 1) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8 + 4), acc1);
                }
                alignas(32) double tail[8];
                _mm256_store_pd(tail, acc0);
                _mm256_store_pd(tail + 4, acc1);
                double* d = dst + static_cast<std::size_t>(outer - 1) * DimOut;
                for (int g = 0; g < DimOut; ++g) d[g] = tail[g];
            }
        } else {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d acc2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 4), acc1);
                    acc2 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 8), acc2);
                }
                double* d = dst + static_cast<std::size_t>(o) * DimOut;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
                _mm256_storeu_pd(d + 8, acc2);
            }
            if (outer > 0) {
                const double* s = src + static_cast<std::size_t>(outer - 1) * DimIn;
                __m256d acc0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d acc1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d acc2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 4), acc1);
                    acc2 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 8), acc2);
                }
                alignas(32) double tail[12];
                _mm256_store_pd(tail, acc0);
                _mm256_store_pd(tail + 4, acc1);
                _mm256_store_pd(tail + 8, acc2);
                double* d = dst + static_cast<std::size_t>(outer - 1) * DimOut;
                for (int g = 0; g < DimOut; ++g) d[g] = tail[g];
            }
        }
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= DimOut; g += 4) {
            const double* r0 = mat + (g + 0) * DimIn;
            const double* r1 = mat + (g + 1) * DimIn;
            const double* r2 = mat + (g + 2) * DimIn;
            const double* r3 = mat + (g + 3) * DimIn;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                const __m256d sv0 = _mm256_loadu_pd(sb + idx);
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(r0[0]), sv0);
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(r1[0]), sv0);
                __m256d a2 = _mm256_mul_pd(_mm256_set1_pd(r2[0]), sv0);
                __m256d a3 = _mm256_mul_pd(_mm256_set1_pd(r3[0]), sv0);
                for (int r = 1; r < DimIn; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = r0[0] * sb[idx], s1 = r1[0] * sb[idx];
                double s2 = r2[0] * sb[idx], s3 = r3[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv; s1 += r1[r] * sv;
                    s2 += r2[r] * sv; s3 += r3[r] * sv;
                }
                d0[idx] = s0; d1[idx] = s1; d2[idx] = s2; d3[idx] = s3;
            }
        }
        for (; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(rg[0]), _mm256_loadu_pd(sb + idx));
                for (int r = 1; r < DimIn; ++r) {
                    a0 = gtoint_mm256_fmadd_pd(
                        _mm256_set1_pd(rg[r]),
                        _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx), a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = rg[0] * sb[idx];
                for (int r = 1; r < DimIn; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(DimIn) * inner;
    const std::size_t out_block = static_cast<std::size_t>(DimOut) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < DimOut; ++g) {
            const double* rg = mat + g * DimIn;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < DimIn; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

// Register-resident square (2l+1)x(2l+1) solid-harmonic Wigner-D contraction
// for Dim in {5, 7, 9, 11, 13} (l = 2..6).
template <int Dim>
inline void contract_pure_axis_avx2(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner,
    const double* __restrict__ mat) noexcept
{
#if defined(__AVX2__)
    if (inner == 1) {
        constexpr int GStride = (Dim + 3) & ~3;
        alignas(32) double mat_T[Dim * GStride];
        for (int r = 0; r < Dim; ++r) {
            for (int g = 0; g < Dim; ++g) mat_T[r * GStride + g] = mat[g * Dim + r];
            for (int g = Dim; g < GStride; ++g) mat_T[r * GStride + g] = 0.0;
        }
        const int safe_outer = outer - 1;
        for (int o = 0; o < safe_outer; ++o) {
            const double* s = src + static_cast<std::size_t>(o) * Dim;
            double* d = dst + static_cast<std::size_t>(o) * Dim;
            if constexpr (GStride == 8) {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                for (int r = 1; r < Dim; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    a0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8), a0);
                    a1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 8 + 4), a1);
                }
                _mm256_storeu_pd(d, a0);
                _mm256_storeu_pd(d + 4, a1);
            } else if constexpr (GStride == 12) {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d a2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                for (int r = 1; r < Dim; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    a0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12), a0);
                    a1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 4), a1);
                    a2 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 12 + 8), a2);
                }
                _mm256_storeu_pd(d, a0);
                _mm256_storeu_pd(d + 4, a1);
                _mm256_storeu_pd(d + 8, a2);
            } else {
                __m256d a0 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T));
                __m256d a1 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 4));
                __m256d a2 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 8));
                __m256d a3 = _mm256_mul_pd(_mm256_set1_pd(s[0]), _mm256_load_pd(mat_T + 12));
                for (int r = 1; r < Dim; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    a0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 16), a0);
                    a1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 16 + 4), a1);
                    a2 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 16 + 8), a2);
                    a3 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(mat_T + r * 16 + 12), a3);
                }
                _mm256_storeu_pd(d, a0);
                _mm256_storeu_pd(d + 4, a1);
                _mm256_storeu_pd(d + 8, a2);
                _mm256_storeu_pd(d + 12, a3);
            }
        }
        if (outer > 0) {
            const double* s = src + static_cast<std::size_t>(outer - 1) * Dim;
            alignas(32) double tail[GStride]{};
            for (int gb = 0; gb < GStride; gb += 4) {
                __m256d acc = _mm256_setzero_pd();
                for (int r = 0; r < Dim; ++r) {
                    acc = gtoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                _mm256_load_pd(mat_T + r * GStride + gb), acc);
                }
                _mm256_store_pd(tail + gb, acc);
            }
            double* d = dst + static_cast<std::size_t>(outer - 1) * Dim;
            for (int g = 0; g < Dim; ++g) d[g] = tail[g];
        }
        return;
    }

    const std::size_t block = static_cast<std::size_t>(Dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * block;
        int idx = 0;
        for (; idx + 4 <= inner; idx += 4) {
            __m256d s_reg[Dim];
            for (int r = 0; r < Dim; ++r) {
                s_reg[r] = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
            }
            for (int g = 0; g < Dim; ++g) {
                const double* mrow = mat + g * Dim;
                __m256d acc = _mm256_mul_pd(_mm256_set1_pd(mrow[0]), s_reg[0]);
                for (int r = 1; r < Dim; ++r) {
                    acc = gtoint_mm256_fmadd_pd(_mm256_set1_pd(mrow[r]), s_reg[r], acc);
                }
                _mm256_storeu_pd(db + static_cast<std::size_t>(g) * inner + idx, acc);
            }
        }
        for (; idx < inner; ++idx) {
            double s_sc[Dim];
            for (int r = 0; r < Dim; ++r) s_sc[r] = sb[static_cast<std::size_t>(r) * inner + idx];
            for (int g = 0; g < Dim; ++g) {
                const double* mrow = mat + g * Dim;
                double acc = mrow[0] * s_sc[0];
                for (int r = 1; r < Dim; ++r) acc += mrow[r] * s_sc[r];
                db[static_cast<std::size_t>(g) * inner + idx] = acc;
            }
        }
    }
#else
    const std::size_t block = static_cast<std::size_t>(Dim) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < Dim; ++g) {
            const double* mrow = mat + g * Dim;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < Dim; ++r) {
                    sum += mrow[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

// Rectangular 1-axis contraction:
//   dst[o, g, idx] = sum_{r=0}^{dim_in-1} mat[g * dim_in + r] * src[o, r, idx]
// `src` and `dst` must not alias.
inline void contract_axis_rect(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim_in,
    int dim_out,
    int inner,
    const double* __restrict__ mat)
{
    if (dim_in == dim_out) {
        switch (dim_in) {
        case 3:  contract_axis_3x3(src, dst, outer, inner, mat); return;
        case 5:  contract_pure_axis_avx2<5>(src, dst, outer, inner, mat); return;
        case 7:  contract_pure_axis_avx2<7>(src, dst, outer, inner, mat); return;
        case 9:  contract_pure_axis_avx2<9>(src, dst, outer, inner, mat); return;
        case 11: contract_pure_axis_avx2<11>(src, dst, outer, inner, mat); return;
        case 13: contract_pure_axis_avx2<13>(src, dst, outer, inner, mat); return;
        default: break;
        }
    }
    if (dim_in == 6) {
        if (dim_out == 5) { contract_axis_fixed<6, 5>(src, dst, outer, inner, mat); return; }
        if (dim_out == 6) { contract_axis_fixed<6, 6>(src, dst, outer, inner, mat); return; }
    } else if (dim_in == 10) {
        if (dim_out == 7)  { contract_axis_fixed<10, 7>(src, dst, outer, inner, mat); return; }
        if (dim_out == 10) { contract_axis_fixed<10, 10>(src, dst, outer, inner, mat); return; }
    }
#if defined(__AVX2__)
    if (inner == 1 && dim_out >= 3) {
        const int g_stride = (dim_out + 3) & ~3;
        alignas(32) double mat_T_small[12 * 12];
        double* const mat_T =
            (dim_in <= 12 && g_stride <= 12) ? mat_T_small : phmd_hot_work().mat_T_hi;
        for (int r = 0; r < dim_in; ++r) {
            double* trow = mat_T + r * g_stride;
            for (int g = 0; g < dim_out; ++g) trow[g] = mat[g * dim_in + r];
            for (int g = dim_out; g < g_stride; ++g) trow[g] = 0.0;
        }
        const int safe_outer = outer - 1;
        if (g_stride == 4) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc0 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                 _mm256_load_pd(mat_T + r * 4), acc0);
                }
                _mm256_storeu_pd(dst + static_cast<std::size_t>(o) * dim_out, acc0);
            }
        } else if (g_stride == 8) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    const double* tr = mat_T + r * 8;
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr + 4), acc1);
                }
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
            }
        } else if (g_stride == 12) {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                __m256d acc2 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_set1_pd(s[r]);
                    const double* tr = mat_T + r * 12;
                    acc0 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr), acc0);
                    acc1 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr + 4), acc1);
                    acc2 = gtoint_mm256_fmadd_pd(sv, _mm256_load_pd(tr + 8), acc2);
                }
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                _mm256_storeu_pd(d, acc0);
                _mm256_storeu_pd(d + 4, acc1);
                _mm256_storeu_pd(d + 8, acc2);
            }
        } else {
            for (int o = 0; o < safe_outer; ++o) {
                const double* s = src + static_cast<std::size_t>(o) * dim_in;
                double* d = dst + static_cast<std::size_t>(o) * dim_out;
                for (int gb = 0; gb < g_stride; gb += 4) {
                    __m256d acc = _mm256_setzero_pd();
                    for (int r = 0; r < dim_in; ++r) {
                        acc = gtoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                    _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                    }
                    _mm256_storeu_pd(d + gb, acc);
                }
            }
        }
        if (outer > 0) {
            const int o = outer - 1;
            const double* s = src + static_cast<std::size_t>(o) * dim_in;
            alignas(32) double tail[FusedTransformTables::kMaxCartPadded];
            for (int gb = 0; gb < g_stride; gb += 4) {
                __m256d acc = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    acc = gtoint_mm256_fmadd_pd(_mm256_set1_pd(s[r]),
                                                _mm256_load_pd(mat_T + r * g_stride + gb), acc);
                }
                _mm256_store_pd(tail + gb, acc);
            }
            double* d = dst + static_cast<std::size_t>(o) * dim_out;
            for (int g = 0; g < dim_out; ++g) d[g] = tail[g];
        }
        return;
    }

    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        int g = 0;
        for (; g + 4 <= dim_out; g += 4) {
            const double* r0 = mat + (g + 0) * dim_in;
            const double* r1 = mat + (g + 1) * dim_in;
            const double* r2 = mat + (g + 2) * dim_in;
            const double* r3 = mat + (g + 3) * dim_in;
            double* d0 = db + static_cast<std::size_t>(g + 0) * inner;
            double* d1 = db + static_cast<std::size_t>(g + 1) * inner;
            double* d2 = db + static_cast<std::size_t>(g + 2) * inner;
            double* d3 = db + static_cast<std::size_t>(g + 3) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r0[r]), sv, a0);
                    a1 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r1[r]), sv, a1);
                    a2 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r2[r]), sv, a2);
                    a3 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(r3[r]), sv, a3);
                }
                _mm256_storeu_pd(d0 + idx, a0);
                _mm256_storeu_pd(d1 + idx, a1);
                _mm256_storeu_pd(d2 + idx, a2);
                _mm256_storeu_pd(d3 + idx, a3);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    const double sv = sb[static_cast<std::size_t>(r) * inner + idx];
                    s0 += r0[r] * sv;
                    s1 += r1[r] * sv;
                    s2 += r2[r] * sv;
                    s3 += r3[r] * sv;
                }
                d0[idx] = s0;
                d1[idx] = s1;
                d2[idx] = s2;
                d3[idx] = s3;
            }
        }
        for (; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            int idx = 0;
            for (; idx + 4 <= inner; idx += 4) {
                __m256d a0 = _mm256_setzero_pd();
                for (int r = 0; r < dim_in; ++r) {
                    const __m256d sv = _mm256_loadu_pd(sb + static_cast<std::size_t>(r) * inner + idx);
                    a0 = gtoint_mm256_fmadd_pd(_mm256_set1_pd(rg[r]), sv, a0);
                }
                _mm256_storeu_pd(dg + idx, a0);
            }
            for (; idx < inner; ++idx) {
                double s0 = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    s0 += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = s0;
            }
        }
    }
#else
    const std::size_t in_block = static_cast<std::size_t>(dim_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(dim_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        for (int g = 0; g < dim_out; ++g) {
            const double* rg = mat + g * dim_in;
            double* dg = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) {
                double sum = 0.0;
                for (int r = 0; r < dim_in; ++r) {
                    sum += rg[r] * sb[static_cast<std::size_t>(r) * inner + idx];
                }
                dg[idx] = sum;
            }
        }
    }
#endif
}

inline void scale_axis_diag(
    const double* src,
    double* dst,
    int outer,
    int dim,
    int inner,
    const double* __restrict__ diag)
{
    const std::size_t block = static_cast<std::size_t>(dim) * inner;
    if (src == dst) {
        for (int o = 0; o < outer; ++o) {
            double* b = dst + static_cast<std::size_t>(o) * block;
            for (int g = 0; g < dim; ++g) {
                const double c = diag[g];
                double* row = b + static_cast<std::size_t>(g) * inner;
                for (int idx = 0; idx < inner; ++idx) row[idx] *= c;
            }
        }
        return;
    }
    for (int o = 0; o < outer; ++o) {
        const double* sb = src + static_cast<std::size_t>(o) * block;
        double* db = dst + static_cast<std::size_t>(o) * block;
        for (int g = 0; g < dim; ++g) {
            const double c = diag[g];
            const double* srow = sb + static_cast<std::size_t>(g) * inner;
            double* drow = db + static_cast<std::size_t>(g) * inner;
            for (int idx = 0; idx < inner; ++idx) drow[idx] = c * srow[idx];
        }
    }
}

struct FusedAxisStep {
    enum class Kind : std::uint8_t { identity, diag, matrix };
    Kind kind = Kind::identity;
    int dim_in = 1;
    int dim_out = 1;
    const double* ptr = nullptr;
};

inline void execute_4axis_steps(
    const std::array<FusedAxisStep, 4>& steps_in,
    double prescale,
    const double* src,
    double* dst)
{
    std::array<FusedAxisStep, 4> steps = steps_in;
    int remaining = 0;
    int first_active = -1;
    for (int k = 0; k < 4; ++k) {
        if (steps[static_cast<std::size_t>(k)].kind != FusedAxisStep::Kind::identity) {
            if (first_active < 0) first_active = k;
            ++remaining;
        }
    }

    const std::size_t total_in =
        static_cast<std::size_t>(steps[0].dim_in) * steps[1].dim_in *
        steps[2].dim_in * steps[3].dim_in;
    if (remaining == 0) {
        if (src != dst) {
            if (prescale == 1.0) {
                std::memcpy(dst, src, total_in * sizeof(double));
            } else {
                for (std::size_t i = 0; i < total_in; ++i) dst[i] = prescale * src[i];
            }
        } else if (prescale != 1.0) {
            for (std::size_t i = 0; i < total_in; ++i) dst[i] *= prescale;
        }
        return;
    }

    PhmdHotWork& hw = phmd_hot_work();
    double scaled_op_small[100];
    if (prescale != 1.0) {
        auto& st = steps[static_cast<std::size_t>(first_active)];
        const int count = (st.kind == FusedAxisStep::Kind::diag)
                              ? st.dim_in
                              : (st.dim_out * st.dim_in);
        double* const sop = (count <= 100) ? scaled_op_small : hw.scaled_op_hi;
        for (int i = 0; i < count; ++i) sop[i] = prescale * st.ptr[i];
        st.ptr = sop;
    }

    std::array<int, 4> dims{steps[0].dim_in, steps[1].dim_in, steps[2].dim_in, steps[3].dim_in};
    const bool use_hot = total_in <= static_cast<std::size_t>(kPhmdMaxGeneratedQuartetSize);
    double* buf_a = hw.step_a;
    double* buf_b = hw.step_b;
    if (!use_hot) {
        auto& va = rotation_scratch_a();
        auto& vb = rotation_scratch_b();
        va.resize(total_in);
        vb.resize(total_in);
        buf_a = va.data();
        buf_b = vb.data();
    }

    const double* cur = src;
    for (int axis = 0; axis < 4; ++axis) {
        const auto& st = steps[static_cast<std::size_t>(axis)];
        if (st.kind == FusedAxisStep::Kind::identity) continue;
        --remaining;
        int outer = 1, inner = 1;
        for (int a = 0; a < axis; ++a) outer *= dims[static_cast<std::size_t>(a)];
        for (int a = axis + 1; a < 4; ++a) inner *= dims[static_cast<std::size_t>(a)];

        if (remaining == 0 && st.kind == FusedAxisStep::Kind::diag && cur == dst) {
            scale_axis_diag(dst, dst, outer, st.dim_in, inner, st.ptr);
            return;
        }
        double* target = (remaining == 0) ? dst : ((cur == buf_a) ? buf_b : buf_a);
        bool copy_back = false;
        if (target == cur) {
            target = buf_a;
            copy_back = true;
        }
        if (st.kind == FusedAxisStep::Kind::diag) {
            scale_axis_diag(cur, target, outer, st.dim_in, inner, st.ptr);
        } else {
            contract_axis_rect(cur, target, outer, st.dim_in, st.dim_out, inner, st.ptr);
        }
        dims[static_cast<std::size_t>(axis)] = st.dim_out;
        cur = target;
        if (copy_back) {
            const std::size_t total_out =
                static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
            std::memcpy(dst, target, total_out * sizeof(double));
            return;
        }
    }
}

inline void apply_global_xl_transform_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0 || m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.kind = FusedAxisStep::Kind::identity;
        } else if (m == ShellAxisMode::uniform_cartesian) {
            st.kind = FusedAxisStep::Kind::diag;
            st.ptr = tab.corr[static_cast<std::size_t>(l)].data();
        } else if (m == ShellAxisMode::pure_standard) {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_std[static_cast<std::size_t>(l)].data();
        } else {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_gauss[static_cast<std::size_t>(l)].data();
        }
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

inline void apply_ph_transform_to_modes(
    const PhRotation& ph,
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* rotated,
    double* dst)
{
    if (ph_rotation_is_identity(ph.rot)) {
        apply_global_xl_transform_to_modes(l_arr, modes, prescale, rotated, dst);
        return;
    }

    const int max_l = std::max(std::max(l_arr[0], l_arr[1]), std::max(l_arr[2], l_arr[3]));
    if (max_l <= 0) {
        dst[0] = prescale * rotated[0];
        return;
    }

    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};

    if (max_l <= 3) {
        const bool need_1 = (l_arr[0] == 1 || l_arr[1] == 1 || l_arr[2] == 1 || l_arr[3] == 1);
        const bool need_2 = (l_arr[0] == 2 || l_arr[1] == 2 || l_arr[2] == 2 || l_arr[3] == 2);
        double d_raw3[4][100];
        double mat_buf3[4][100];
        build_d_raw_matrices_le3(ph.rot, max_l, need_1, need_2, d_raw3);

        for (int k = 0; k < 4; ++k) {
            const int l = l_arr[static_cast<std::size_t>(k)];
            const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
            auto& st = steps[static_cast<std::size_t>(k)];
            st.dim_in = ncart(l);
            st.dim_out = axis_output_dim(l, m);
            if (l <= 0) {
                st.kind = FusedAxisStep::Kind::identity;
                continue;
            }
            st.kind = FusedAxisStep::Kind::matrix;
            bool reused = false;
            for (int prev = 0; prev < k; ++prev) {
                if (l_arr[static_cast<std::size_t>(prev)] == l &&
                    modes[static_cast<std::size_t>(prev)] == m) {
                    st.ptr = steps[static_cast<std::size_t>(prev)].ptr;
                    reused = true;
                    break;
                }
            }
            if (reused) continue;

            if (m == ShellAxisMode::xl_cartesian ||
                (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
                st.ptr = d_raw3[l];
                continue;
            }
            double* out_m = mat_buf3[k];
            const double* dr = d_raw3[l];
            if (m == ShellAxisMode::uniform_cartesian) {
                const double* c = tab.corr[static_cast<std::size_t>(l)].data();
                for (int i = 0; i < st.dim_out; ++i) {
                    const double ci = c[i];
                    for (int r = 0; r < st.dim_in; ++r) {
                        out_m[i * st.dim_in + r] = ci * dr[i * st.dim_in + r];
                    }
                }
            } else {
                std::memset(out_m, 0,
                            static_cast<std::size_t>(st.dim_out * st.dim_in) * sizeof(double));
                const auto& sp = (m == ShellAxisMode::pure_standard)
                                     ? tab.sparse_std[static_cast<std::size_t>(l)]
                                     : tab.sparse_gauss[static_cast<std::size_t>(l)];
                for (const auto& e : sp) {
                    double* drow = out_m + e.row * st.dim_in;
                    const double* srow = dr + e.col * st.dim_in;
                    const double v = e.coef;
                    for (int r = 0; r < st.dim_in; ++r) drow[r] += v * srow[r];
                }
            }
            st.ptr = out_m;
        }
        execute_4axis_steps(steps, prescale, rotated, dst);
        return;
    }

    PhmdHotWork& hw = phmd_hot_work();
    auto& d_raw = hw.d_raw_hi;
    auto& mat_buf = hw.mat_buf_hi;
    build_d_raw_matrices(ph.rot, max_l, d_raw);

    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0) {
            st.kind = FusedAxisStep::Kind::identity;
            continue;
        }
        st.kind = FusedAxisStep::Kind::matrix;
        bool reused = false;
        for (int prev = 0; prev < k; ++prev) {
            if (l_arr[static_cast<std::size_t>(prev)] == l &&
                modes[static_cast<std::size_t>(prev)] == m) {
                st.ptr = steps[static_cast<std::size_t>(prev)].ptr;
                reused = true;
                break;
            }
        }
        if (reused) continue;

        if (m == ShellAxisMode::xl_cartesian ||
            (l == 1 && m == ShellAxisMode::uniform_cartesian)) {
            st.ptr = d_raw[l];
            continue;
        }
        double* out_m = mat_buf[k];
        if (m == ShellAxisMode::uniform_cartesian) {
            const double* c = tab.corr[static_cast<std::size_t>(l)].data();
            const double* dr = d_raw[l];
            for (int i = 0; i < st.dim_out; ++i) {
                const double ci = c[i];
                for (int r = 0; r < st.dim_in; ++r) {
                    out_m[i * st.dim_in + r] = ci * dr[i * st.dim_in + r];
                }
            }
        } else {
            std::memset(out_m, 0,
                        static_cast<std::size_t>(st.dim_out * st.dim_in) * sizeof(double));
            const auto& sp = (m == ShellAxisMode::pure_standard)
                                 ? tab.sparse_std[static_cast<std::size_t>(l)]
                                 : tab.sparse_gauss[static_cast<std::size_t>(l)];
            const double* dr = d_raw[l];
            for (const auto& e : sp) {
                double* drow = out_m + e.row * st.dim_in;
                const double* srow = dr + e.col * st.dim_in;
                const double v = e.coef;
                for (int r = 0; r < st.dim_in; ++r) drow[r] += v * srow[r];
            }
        }
        st.ptr = out_m;
    }

    execute_4axis_steps(steps, prescale, rotated, dst);
}

inline void convert_uniform_cart_quartet_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst)
{
    const auto& tab = fused_transform_tables();
    std::array<FusedAxisStep, 4> steps{};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = ncart(l);
        st.dim_out = axis_output_dim(l, m);
        if (l <= 0 || m == ShellAxisMode::uniform_cartesian ||
            (l == 1 && m == ShellAxisMode::xl_cartesian)) {
            st.kind = FusedAxisStep::Kind::identity;
        } else if (m == ShellAxisMode::xl_cartesian) {
            st.kind = FusedAxisStep::Kind::diag;
            st.ptr = tab.inv_corr[static_cast<std::size_t>(l)].data();
        } else if (m == ShellAxisMode::pure_standard) {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_std_over_corr[static_cast<std::size_t>(l)].data();
        } else {
            st.kind = FusedAxisStep::Kind::matrix;
            st.ptr = tab.dense_gauss_over_corr[static_cast<std::size_t>(l)].data();
        }
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

inline void transform_uniform_cart_single_axis(
    const double* src,
    double* dst,
    int outer,
    int l,
    int inner,
    ShellAxisMode mode,
    double prescale)
{
    std::array<FusedAxisStep, 4> steps{};
    steps[0] = {FusedAxisStep::Kind::identity, outer, outer, nullptr};
    steps[2] = {FusedAxisStep::Kind::identity, inner, inner, nullptr};
    steps[3] = {FusedAxisStep::Kind::identity, 1, 1, nullptr};

    const auto& tab = fused_transform_tables();
    auto& st = steps[1];
    st.dim_in = ncart(l);
    st.dim_out = axis_output_dim(l, mode);
    if (l <= 0 || mode == ShellAxisMode::uniform_cartesian ||
        (l == 1 && mode == ShellAxisMode::xl_cartesian)) {
        st.kind = FusedAxisStep::Kind::identity;
    } else if (mode == ShellAxisMode::xl_cartesian) {
        st.kind = FusedAxisStep::Kind::diag;
        st.ptr = tab.inv_corr[static_cast<std::size_t>(l)].data();
    } else if (mode == ShellAxisMode::pure_standard) {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_std_over_corr[static_cast<std::size_t>(l)].data();
    } else {
        st.kind = FusedAxisStep::Kind::matrix;
        st.ptr = tab.dense_gauss_over_corr[static_cast<std::size_t>(l)].data();
    }
    execute_4axis_steps(steps, prescale, src, dst);
}

// PH+MD structs (PrimPairD, PhRotation), dispatch_kernel_d_ph(), and
// generated kernel declarations live in md_eri_simd.hpp.

using RysPairWork = rys::PrimitivePairContraction;

PrimitivePairCache<PrimPairD>& phmd_pool_cache()
{
    static thread_local PrimitivePairCache<PrimPairD> cache;
    return cache;
}

std::span<const PrimPairD> phmd_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                     const md_eri::Shell* alt_s1, const md_eri::Shell* alt_s2,
                                     double precision)
{
    return phmd_pool_cache().get(s1, s2, alt_s1, alt_s2, precision,
                                 [&](std::vector<PrimPairD>& pool) {
                                     build_phmd_pool(s1, s2, alt_s1, alt_s2, precision, pool);
                                 });
}

struct PhmdCoreScope {
    PhmdCoreParams prev;
    explicit PhmdCoreScope(const QuartetConfig& config) noexcept : prev(g_phmd_core_params)
    {
        PhmdCoreParams next{};
        if (config.kernel != nullptr) {
            next.has_custom = true;
            next.kernel = config.kernel;
        } else if (config.erf_scale != 0.0 || config.full_scale != 1.0) {
            next.has_custom = true;
            next.full_scale = config.full_scale;
            next.erf_scale = config.erf_scale;
            next.omega2 = config.omega * config.omega;
        }
        g_phmd_core_params = next;
    }
    ~PhmdCoreScope() { g_phmd_core_params = prev; }
};

// Canonical PH+MD ordering used by compute_quartet_phmd_d:
// la >= lb, lc >= ld, (la+lb) >= (lc+ld), ties broken by la >= lc.
struct PhmdCanon {
    bool swap_ab = false;
    bool swap_cd = false;
    bool swap_bk = false;
    std::array<int, 4> pos{0, 1, 2, 3};  // input position at canonical slot k
    std::array<int, 4> l{};              // canonical angular momenta
};

PhmdCanon canonicalize_phmd(const std::array<int, 4>& l)
{
    PhmdCanon c;
    c.swap_ab = l[0] < l[1];
    c.swap_cd = l[2] < l[3];
    int A = c.swap_ab ? 1 : 0, B = c.swap_ab ? 0 : 1;
    int C = c.swap_cd ? 3 : 2, D = c.swap_cd ? 2 : 3;
    const auto L = [&](int i) { return l[static_cast<std::size_t>(i)]; };
    c.swap_bk = (L(A) + L(B)) < (L(C) + L(D)) ||
                ((L(A) + L(B)) == (L(C) + L(D)) && L(A) < L(C));
    if (c.swap_bk) { std::swap(A, C); std::swap(B, D); }
    c.pos = {A, B, C, D};
    c.l = {L(A), L(B), L(C), L(D)};
    return c;
}

void reorder_from_pos_dims(const std::array<int, 4>& pos,
                           const std::array<int, 4>& dims_in,
                           const std::array<int, 4>& dims_can,
                           const double* __restrict__ can, double* __restrict__ out);

void reorder_from_canonical_dims(bool swap_ab, bool swap_cd, bool swap_bk,
                                 const std::array<int, 4>& dims_in,
                                 const std::array<int, 4>& dims_can,
                                 const double* __restrict__ can, double* __restrict__ out)
{
    int A = swap_ab ? 1 : 0, B = swap_ab ? 0 : 1;
    int C = swap_cd ? 3 : 2, D = swap_cd ? 2 : 3;
    if (swap_bk) { std::swap(A, C); std::swap(B, D); }
    reorder_from_pos_dims({A, B, C, D}, dims_in, dims_can, can, out);
}

void reorder_from_pos_dims(const std::array<int, 4>& pos,
                           const std::array<int, 4>& dims_in,
                           const std::array<int, 4>& dims_can,
                           const double* __restrict__ can, double* __restrict__ out)
{
    const int na = dims_in[0], nb = dims_in[1], nc = dims_in[2], nd = dims_in[3];
    const std::size_t c_strides[4] = {
        static_cast<std::size_t>(dims_can[1]) * dims_can[2] * dims_can[3],
        static_cast<std::size_t>(dims_can[2]) * dims_can[3],
        static_cast<std::size_t>(dims_can[3]),
        1u,
    };
    std::size_t in_stride[4]{};
    for (int k = 0; k < 4; ++k) {
        in_stride[static_cast<std::size_t>(pos[static_cast<std::size_t>(k)])] = c_strides[k];
    }
    const std::size_t sa = in_stride[0], sb = in_stride[1], sc = in_stride[2], sd = in_stride[3];

    const std::size_t ncd = static_cast<std::size_t>(nc) * nd;
    const std::size_t nbcd = static_cast<std::size_t>(nb) * ncd;
    if ((na <= 1 || sa == nbcd) && (nb <= 1 || sb == ncd) &&
        (nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        std::memcpy(out, can, static_cast<std::size_t>(na) * nbcd * sizeof(double));
        return;
    }
    if ((nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        double* __restrict__ dst = out;
        for (int ia = 0; ia < na; ++ia) {
            const std::size_t oa = static_cast<std::size_t>(ia) * sa;
            for (int ib = 0; ib < nb; ++ib) {
                std::memcpy(dst, can + oa + static_cast<std::size_t>(ib) * sb, ncd * sizeof(double));
                dst += ncd;
            }
        }
        return;
    }

    double* __restrict__ dst = out;
    for (int ia = 0; ia < na; ++ia) {
        const std::size_t oa = static_cast<std::size_t>(ia) * sa;
        for (int ib = 0; ib < nb; ++ib) {
            const std::size_t oab = oa + static_cast<std::size_t>(ib) * sb;
            for (int ic = 0; ic < nc; ++ic) {
                const double* __restrict__ src = can + oab + static_cast<std::size_t>(ic) * sc;
                if (sd == 1u) {
                    std::memcpy(dst, src, static_cast<std::size_t>(nd) * sizeof(double));
                } else {
                    for (int id = 0; id < nd; ++id) {
                        dst[id] = src[static_cast<std::size_t>(id) * sd];
                    }
                }
                dst += nd;
            }
        }
    }
}

void compute_quartet_phmd_d(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double* __restrict__ out)
{
    phmd_pool_cache().begin();
    const std::array<const md_eri::Shell*, 4> in{&a, &b, &c, &d};
    const std::array<int, 4> l_in{a.l, b.l, c.l, d.l};
    const std::array<int, 4> out_dims_in{
        axis_output_dim(a.l, config.axis_modes[0]),
        axis_output_dim(b.l, config.axis_modes[1]),
        axis_output_dim(c.l, config.axis_modes[2]),
        axis_output_dim(d.l, config.axis_modes[3]),
    };
    const std::size_t n_out = static_cast<std::size_t>(out_dims_in[0]) * out_dims_in[1] *
                              out_dims_in[2] * out_dims_in[3];

    const PhmdCanon cn = canonicalize_phmd(l_in);
    const md_eri::Shell* A = in[static_cast<std::size_t>(cn.pos[0])];
    const md_eri::Shell* B = in[static_cast<std::size_t>(cn.pos[1])];
    const md_eri::Shell* C = in[static_cast<std::size_t>(cn.pos[2])];
    const md_eri::Shell* D = in[static_cast<std::size_t>(cn.pos[3])];
    std::array<ShellAxisMode, 4> m_can{
        config.axis_modes[static_cast<std::size_t>(cn.pos[0])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[1])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[2])],
        config.axis_modes[static_cast<std::size_t>(cn.pos[3])],
    };
    bool swap_bk = cn.swap_bk;
    std::array<int, 4> l_can = cn.l;

    // Primitive pair pools: compact symmetric types (ket-SIMD active) put the
    // larger pool on ket; larger symmetric types (bra-SIMD active) put it on bra.
    std::span<const PrimPairD> bra_prims = phmd_pool(*A, *B, nullptr, nullptr, config.precision);
    std::span<const PrimPairD> ket_prims = phmd_pool(*C, *D, nullptr, nullptr, config.precision);
    if (l_can[0] == l_can[2] && l_can[1] == l_can[3]) {
        const bool ket_simd_sym = (l_can[1] == 0) || (l_can[0] <= 1);
        const bool do_swap = ket_simd_sym ? (bra_prims.size() > ket_prims.size())
                                          : (bra_prims.size() < ket_prims.size());
        if (do_swap) {
            std::swap(A, C);
            std::swap(B, D);
            std::swap(m_can[0], m_can[2]);
            std::swap(m_can[1], m_can[3]);
            std::swap(bra_prims, ket_prims);
            swap_bk = !swap_bk;
        }
    }

    if (bra_prims.empty() || ket_prims.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    PhRotation ph;
    compute_ph_rotation(A->center, B->center, C->center, D->center, ph);

    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated = hw.rotated;
    {
        PhmdCoreScope core_scope(config);
        dispatch_kernel_d_ph(
            bra_prims.data(), static_cast<int>(bra_prims.size()),
            ket_prims.data(), static_cast<int>(ket_prims.size()),
            l_can[0], l_can[1], l_can[2], l_can[3], ph, rotated);
    }

    if (!cn.swap_ab && !cn.swap_cd && !swap_bk) {
        apply_ph_transform_to_modes(ph, l_can, m_can, config.prescale, rotated, out);
        return;
    }

    double* const unrot = hw.unrot;
    apply_ph_transform_to_modes(ph, l_can, m_can, config.prescale, rotated, unrot);
    const std::array<int, 4> out_dims_can{
        axis_output_dim(l_can[0], m_can[0]),
        axis_output_dim(l_can[1], m_can[1]),
        axis_output_dim(l_can[2], m_can[2]),
        axis_output_dim(l_can[3], m_can[3]),
    };
    reorder_from_canonical_dims(cn.swap_ab, cn.swap_cd, swap_bk, out_dims_in, out_dims_can,
                                unrot, out);
}

inline bool use_ph_direct_rys(int la, int lb, int lc, int ld)
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum && (lmax >= 3 || lsum >= 6);
}

inline int full_direct_rys_lsum_min()
{
    return 3;
}

inline bool use_full_direct_rys(int la, int lb, int lc, int ld)
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    return lmax <= md_eri::kMaxAngularMomentum &&
           (lmax >= 3 || lsum >= 6) &&
           lsum >= full_direct_rys_lsum_min();
}

inline int cyl_class_count(int la, int lb)
{
    return (la + 1) * (lb + 1) * (la + lb + 2) / 2;
}

inline bool same_center3(const double P[3], const double Q[3]) noexcept
{
    return P[0] == Q[0] && P[1] == Q[1] && P[2] == Q[2];
}

constexpr int kMaxPureSo3L = md_eri::kMaxAngularMomentum;

inline bool modes_all_pure_so3(
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[k];
        if (l > kMaxPureSo3L) return false;
        if (l >= 1 &&
            modes[static_cast<std::size_t>(k)] != ShellAxisMode::pure_standard &&
            modes[static_cast<std::size_t>(k)] != ShellAxisMode::pure_gaussian) {
            return false;
        }
    }
    return true;
}

// (K_bra, K_ket) linear cost-envelope model for Direct Rys
// (Global Direct vs Pople-Hehre Cylindrical Direct + SO(3) Wigner-D, noswap vs swap).
struct RysDirectCostChoice {
    bool use_ph_cyl = false;
    bool swap_braket = false;
    double best_cost_ns = 0.0;
};

inline double rys_ket_simd_pairs(int kb, int kk) noexcept
{
    return static_cast<double>(kb) *
           (0.74 * static_cast<double>(kk & ~3) + static_cast<double>(kk & 3));
}

inline RysDirectCostChoice evaluate_rys_direct_cost_envelope(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    int k_bra, int k_ket,
    const std::array<ShellAxisMode, 4>& modes,
    int n_op_passes = 1) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    const int nroots_tot = ((lsum / 2) + 1) * std::max(1, n_op_passes);

    const bool same_ab = same_center3(A, B);
    const bool same_cd = same_center3(C, D);
    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    const int n_cart4 = nAB * nCD;

    // Global Direct Rys collapses concentric pairs (ab_zero / cd_zero) with zero rotation.
    const int rep_ab_glob = same_ab ? ncart(la + lb) : nAB;
    const int rep_cd_glob = same_cd ? ncart(lc + ld) : nCD;
    const int t_glob = rep_ab_glob * rep_cd_glob;

    const double c_glob =
        240.0 + 1.45 * static_cast<double>(n_cart4) +
        (135.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_glob)) *
            rys_ket_simd_pairs(k_bra, k_ket);

    RysDirectCostChoice res{false, false, c_glob};
    if (!use_ph_direct_rys(la, lb, lc, ld)) return res;

    const int rep_ab_no = same_ab ? ncart(la + lb) : cyl_class_count(la, lb);
    const int rep_cd_no = same_cd ? ncart(lc + ld)
                                  : (same_ab ? cyl_class_count(lc, ld) : nCD);
    const int t_ph_no = rep_ab_no * rep_cd_no;

    const int rep_ab_sw = same_cd ? ncart(lc + ld) : cyl_class_count(lc, ld);
    const int rep_cd_sw = same_ab ? ncart(la + lb)
                                  : (same_cd ? cyl_class_count(la, lb) : nAB);
    const int t_ph_sw = rep_ab_sw * rep_cd_sw;

    if (std::min(t_ph_no, t_ph_sw) >= t_glob) return res;

    double rot_no = 0.0;
    double rot_sw = 0.0;
    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        const double n_pure4 = static_cast<double>(2 * la + 1) * (2 * lb + 1) *
                               (2 * lc + 1) * (2 * ld + 1);
        rot_no = 400.0 + 0.35 * static_cast<double>(t_ph_no) + 0.70 * n_pure4;
        rot_sw = 440.0 + 0.35 * static_cast<double>(t_ph_sw) + 0.82 * n_pure4;
    } else {
        const double rot_fixed =
            (lmax <= 3) ? (540.0 + 1.65 * static_cast<double>(n_cart4))
                        : (820.0 + 1.85 * static_cast<double>(n_cart4));
        rot_no = rot_fixed;
        rot_sw = rot_fixed + 40.0 + 0.18 * static_cast<double>(n_cart4);
    }

    const double c_ph_no =
        rot_no +
        (115.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_ph_no)) *
            rys_ket_simd_pairs(k_bra, k_ket);
    const double c_ph_sw =
        rot_sw +
        (115.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_ph_sw)) *
            rys_ket_simd_pairs(k_ket, k_bra);

    if (c_ph_sw < c_ph_no && c_ph_sw < c_glob && t_ph_sw < t_glob) {
        return {true, true, c_ph_sw};
    }
    if (c_ph_no < c_glob && t_ph_no < t_glob) {
        return {true, false, c_ph_no};
    }
    return res;
}

inline int direct_rys_axis_index(int lc, int mmax, int la,
                                 int l, int k, int j, int i)
{
    return (((l * (lc + 1) + k) * (mmax + 1) + j) * (la + 1) + i);
}

// Compact 2D (r_ab, r_cd) plan (~2-4 KB total, 100% L1D-cache resident),
// replacing the legacy 500-700 KB flat `nTerms` indirect index tables.
struct CompactDirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int mmax = 0, nmax = 0;
    int nRepAB = 0;
    int nRepCD = 0;
    std::vector<int> rep_of_ab;            // size nAB -> r_ab in [0, nRepAB)
    std::vector<int> rep_of_cd;            // size nCD -> r_cd in [0, nRepCD)
    std::vector<unsigned short> bra_x;     // global X: cb.lx * (la + 1) + ca.lx
    std::vector<unsigned short> bra_xsum;  // PH X:     ca.lx + cb.lx
    std::vector<unsigned short> bra_y;     // global Y: cb.ly * (la + 1) + ca.ly
    std::vector<unsigned short> bra_ysum;  // PH Y:     ca.ly + cb.ly
    std::vector<unsigned short> bra_z;     // Z:        cb.lz * (la + 1) + ca.lz
    std::vector<unsigned short> ket_x;     // global X: (cd.lx * (lc + 1) + cc.lx) * ab_stride
    std::vector<unsigned short> ket_ph_x;  // PH X:     (cd.lx * (lc + 1) + cc.lx) * (mmax + 1)
    std::vector<unsigned short> ket_y;     // global Y: (cd.ly * (lc + 1) + cc.ly) * ab_stride
    std::vector<unsigned short> ket_ph_y;  // PH Y:     (cc.ly + cd.ly) * (mmax + 1)
    std::vector<unsigned short> ket_z;     // Z:        (cd.lz * (lc + 1) + cc.lz) * ab_stride
};

inline CompactDirectRysPlan build_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    CompactDirectRysPlan plan;
    plan.la = la;
    plan.lb = lb;
    plan.lc = lc;
    plan.ld = ld;
    plan.na = ncart(la);
    plan.nb = ncart(lb);
    plan.nc = ncart(lc);
    plan.nd = ncart(ld);
    plan.nAB = plan.na * plan.nb;
    plan.nCD = plan.nc * plan.nd;
    plan.mmax = la + lb;
    plan.nmax = lc + ld;
    plan.rep_of_ab.resize(static_cast<std::size_t>(plan.nAB));
    plan.rep_of_cd.resize(static_cast<std::size_t>(plan.nCD));

    auto pack_key = [](std::initializer_list<int> vals) {
        unsigned long long key = 0;
        for (int v : vals) key = key * 16ull + static_cast<unsigned long long>(v);
        return key;
    };
    auto find_or_add_rep_idx = [](std::vector<unsigned long long>& keys, unsigned long long key) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return static_cast<int>(i);
        }
        const int idx = static_cast<int>(keys.size());
        keys.push_back(key);
        return idx;
    };

    std::vector<int> rep_ab_list;
    if (ab_reduce_xy || ab_reduce_z) {
        std::vector<unsigned long long> ab_keys;
        ab_keys.reserve(static_cast<std::size_t>(plan.nAB));
        for (int ia = 0; ia < plan.na; ++ia) {
            for (int ib = 0; ib < plan.nb; ++ib) {
                const int ab = ia * plan.nb + ib;
                const auto& ca = cart_component(la, ia);
                const auto& cb = cart_component(lb, ib);
                const int x0 = ab_reduce_xy ? (ca.lx + cb.lx) : ca.lx;
                const int x1 = ab_reduce_xy ? 0 : cb.lx;
                const int y0 = ab_reduce_xy ? (ca.ly + cb.ly) : ca.ly;
                const int y1 = ab_reduce_xy ? 0 : cb.ly;
                const int z0 = ab_reduce_z ? (ca.lz + cb.lz) : ca.lz;
                const int z1 = ab_reduce_z ? 0 : cb.lz;
                const int r_idx = find_or_add_rep_idx(ab_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepAB) {
                    rep_ab_list.push_back(ab);
                    ++plan.nRepAB;
                }
                plan.rep_of_ab[static_cast<std::size_t>(ab)] = r_idx;
            }
        }
    } else {
        plan.nRepAB = plan.nAB;
        rep_ab_list.resize(static_cast<std::size_t>(plan.nAB));
        for (int ab = 0; ab < plan.nAB; ++ab) {
            plan.rep_of_ab[static_cast<std::size_t>(ab)] = ab;
            rep_ab_list[static_cast<std::size_t>(ab)] = ab;
        }
    }

    std::vector<int> rep_cd_list;
    if (cd_reduce_mode != 0 || cd_reduce_z) {
        std::vector<unsigned long long> cd_keys;
        cd_keys.reserve(static_cast<std::size_t>(plan.nCD));
        for (int ic = 0; ic < plan.nc; ++ic) {
            for (int id = 0; id < plan.nd; ++id) {
                const int cd = ic * plan.nd + id;
                const auto& cc = cart_component(lc, ic);
                const auto& cdv = cart_component(ld, id);
                const int x0 = (cd_reduce_mode == 2) ? (cc.lx + cdv.lx) : cc.lx;
                const int x1 = (cd_reduce_mode == 2) ? 0 : cdv.lx;
                const int y0 = (cd_reduce_mode != 0) ? (cc.ly + cdv.ly) : cc.ly;
                const int y1 = (cd_reduce_mode != 0) ? 0 : cdv.ly;
                const int z0 = cd_reduce_z ? (cc.lz + cdv.lz) : cc.lz;
                const int z1 = cd_reduce_z ? 0 : cdv.lz;
                const int r_idx = find_or_add_rep_idx(cd_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepCD) {
                    rep_cd_list.push_back(cd);
                    ++plan.nRepCD;
                }
                plan.rep_of_cd[static_cast<std::size_t>(cd)] = r_idx;
            }
        }
    } else {
        plan.nRepCD = plan.nCD;
        rep_cd_list.resize(static_cast<std::size_t>(plan.nCD));
        for (int cd = 0; cd < plan.nCD; ++cd) {
            plan.rep_of_cd[static_cast<std::size_t>(cd)] = cd;
            rep_cd_list[static_cast<std::size_t>(cd)] = cd;
        }
    }

    const int ab_stride = (plan.mmax + 1) * (la + 1);
    const int ph_stride = (plan.mmax + 1);

    plan.bra_x.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_xsum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_y.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_ysum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_z.resize(static_cast<std::size_t>(plan.nRepAB));
    for (int r = 0; r < plan.nRepAB; ++r) {
        const int ab = rep_ab_list[static_cast<std::size_t>(r)];
        const auto& ca = cart_component(la, ab / plan.nb);
        const auto& cb = cart_component(lb, ab % plan.nb);
        const auto rs = static_cast<std::size_t>(r);
        plan.bra_x[rs] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
        plan.bra_xsum[rs] = static_cast<unsigned short>(ca.lx + cb.lx);
        plan.bra_y[rs] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
        plan.bra_ysum[rs] = static_cast<unsigned short>(ca.ly + cb.ly);
        plan.bra_z[rs] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
    }

    plan.ket_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_z.resize(static_cast<std::size_t>(plan.nRepCD));
    for (int rcd = 0; rcd < plan.nRepCD; ++rcd) {
        const int cd = rep_cd_list[static_cast<std::size_t>(rcd)];
        const auto& cc = cart_component(lc, cd / plan.nd);
        const auto& cdv = cart_component(ld, cd % plan.nd);
        const auto rcds = static_cast<std::size_t>(rcd);
        const int kx = cdv.lx * (lc + 1) + cc.lx;
        const int ky = cdv.ly * (lc + 1) + cc.ly;
        const int kz = cdv.lz * (lc + 1) + cc.lz;
        plan.ket_x[rcds] = static_cast<unsigned short>(kx * ab_stride);
        plan.ket_ph_x[rcds] = static_cast<unsigned short>(kx * ph_stride);
        plan.ket_y[rcds] = static_cast<unsigned short>(ky * ab_stride);
        plan.ket_ph_y[rcds] = static_cast<unsigned short>((cc.ly + cdv.ly) * ph_stride);
        plan.ket_z[rcds] = static_cast<unsigned short>(kz * ab_stride);
    }
    return plan;
}

inline const CompactDirectRysPlan& get_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    constexpr int kVariants = 2 * 3 * 2 * 2;
    static std::array<CompactDirectRysPlan, kVariants * kQuartetTypeCount> cache{};
    static std::array<std::once_flag, kVariants * kQuartetTypeCount> once{};
    if (cd_reduce_mode < 0) cd_reduce_mode = 0;
    if (cd_reduce_mode > 2) cd_reduce_mode = 2;
    const int variant =
        (ab_reduce_xy ? 1 : 0) +
        2 * (cd_reduce_mode + 3 * ((ab_reduce_z ? 1 : 0) + 2 * (cd_reduce_z ? 1 : 0)));
    const std::size_t cache_pos =
        static_cast<std::size_t>(variant * kQuartetTypeCount + quartet_l_index(la, lb, lc, ld));
    std::call_once(once[cache_pos], [&] {
        cache[cache_pos] = build_compact_direct_rys_plan(
            la, lb, lc, ld, ab_reduce_xy, cd_reduce_mode, ab_reduce_z, cd_reduce_z);
    });
    return cache[cache_pos];
}

inline void rotate_point_to_ph(
    const PhRotation& ph,
    const double origin[3],
    const double point[3],
    double out[3])
{
    const double dx = point[0] - origin[0];
    const double dy = point[1] - origin[1];
    const double dz = point[2] - origin[2];
    out[0] = ph.rot[0][0] * dx + ph.rot[0][1] * dy + ph.rot[0][2] * dz;
    out[1] = ph.rot[1][0] * dx + ph.rot[1][1] * dy + ph.rot[1][2] * dz;
    out[2] = ph.rot[2][0] * dx + ph.rot[2][1] * dy + ph.rot[2][2] * dz;
}

template <bool ZeroXYZKL, bool ZeroXYZIJ>
inline void build_direct_rys_axis_simd_seeded_impl(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int l, int k, int j, int i) {
        return direct_rys_axis_index(lc, mmax, la, l, k, j, i);
    };

    const Simd v_xyzkl(ZeroXYZKL ? 0.0 : xyzkl);
    const Simd v_xyzij(ZeroXYZIJ ? 0.0 : xyzij);

    buf[IDX(0, 0, 0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2, 0)] +
                cp00 * buf[IDX(0, 0, j - 1, 0)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = b00 * seed + c00 * buf[IDX(0, 0, 1, 0)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j, 0)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2, 0)] +
                    b00 * buf[IDX(0, 0, j - 1, 0)] +
                    cp00 * buf[IDX(1, 0, j - 1, 0)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j, 0)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1, 0)] +
                c00 * buf[IDX(l - 1, 0, j, 0)];
        }
    }

    for (int j = 0; j <= mmax; ++j) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            if constexpr (ZeroXYZKL) {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = buf[IDX(l + 1, k - 1, j, 0)];
                }
            } else {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] =
                        buf[IDX(l + 1, k - 1, j, 0)] -
                        v_xyzkl * buf[IDX(l, k - 1, j, 0)];
                }
            }
        }
    }

    for (int i = 1; i <= la; ++i) {
        for (int j = 0; j <= mmax - i; ++j) {
            for (int k = 0; k <= lc; ++k) {
                const int lmax = nmax - k;
                if constexpr (ZeroXYZIJ) {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = buf[IDX(l, k, j + 1, i - 1)];
                    }
                } else {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] =
                            buf[IDX(l, k, j + 1, i - 1)] -
                            v_xyzij * buf[IDX(l, k, j, i - 1)];
                    }
                }
            }
        }
    }
}

inline void build_direct_rys_axis_simd_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf)
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<true, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<true, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<false, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<false, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

// PH-frame X axis builder: AB_x == 0 always, so I(l,k,j,i) = I(l,k,j+i,0),
// shrinking the table (la + 1)x and skipping the `i = 1..la` transfer loop.
inline void build_direct_rys_axis_simd_ph_x(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double cd_x,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    const int stride = mmax + 1;
    auto IDX = [&](int l, int k, int j) {
        return (l * (lc + 1) + k) * stride + j;
    };

    buf[IDX(0, 0, 0)] = Simd(1.0);
    if (nmax >= 1) {
        buf[IDX(1, 0, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2)] +
                cp00 * buf[IDX(0, 0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2)] +
                    b00 * buf[IDX(0, 0, j - 1)] +
                    cp00 * buf[IDX(1, 0, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1)] +
                c00 * buf[IDX(l - 1, 0, j)];
        }
    }

    if (cd_x == 0.0) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] = buf[IDX(l + 1, k - 1, j)];
                }
            }
        }
    } else {
        const Simd v_cdx(cd_x);
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] =
                        buf[IDX(l + 1, k - 1, j)] - v_cdx * buf[IDX(l, k - 1, j)];
                }
            }
        }
    }
}

// PH-frame Y axis builder: AB_y == CD_y == 0, absorbing `seed` = v_root_pref.
inline void build_direct_rys_axis_simd_ph_y_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    Simd* __restrict__ buf)
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 * seed + c00 * buf[IDX(0, 1)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double bra_second[3]{};
    double ket_second[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    bool needs_rotate_back = false;
    PhRotation ph{};
};

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3])
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.bra_second[k] = B[k];
        frame.ket_second[k] = D[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
}

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3])
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    frame.needs_rotate_back = true;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
    }
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.bra_second[0] = 0.0;
    frame.bra_second[1] = 0.0;
    frame.bra_second[2] = frame.ph.rij;
    frame.ket_second[0] = frame.ph.xyzik[0] + frame.ph.xzkl[0];
    frame.ket_second[1] = frame.ph.xyzik[1];
    frame.ket_second[2] = frame.ph.xyzik[2] + frame.ph.xzkl[1];
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

inline std::vector<DirectRysPreparedPair>& direct_rys_bra_buffer()
{
    static thread_local std::vector<DirectRysPreparedPair> buf;
    return buf;
}

inline std::vector<DirectRysPreparedPair>& direct_rys_ket_buffer()
{
    static thread_local std::vector<DirectRysPreparedPair> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_x_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_y_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<Simd>& direct_rys_axis_z_buffer()
{
    static thread_local std::vector<Simd> buf;
    return buf;
}

inline std::vector<double>& direct_rys_rep_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline std::vector<double>& direct_rys_rotated_buffer()
{
    static thread_local std::vector<double> buf;
    return buf;
}

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double second[3],
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 / src.pair.zeta;
        dst.pref = src.coef * src.pair.exp_scale / src.pair.zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        for (int k = 0; k < 3; ++k) dst.minus_second[k] = dst.center[k] - second[k];
    }
}

template <bool PhFrame>
inline void accumulate_2d_rys_batches(
    const CompactDirectRysPlan& plan,
    int nbatches,
    const Simd* __restrict__ ax_base, std::size_t ax_stride,
    const Simd* __restrict__ ay_base, std::size_t ay_stride,
    const Simd* __restrict__ az_base, std::size_t az_stride,
    double* __restrict__ rep_acc)
{
    if (nbatches <= 0) return;

    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
    const unsigned short* __restrict__ bx_arr =
        PhFrame ? plan.bra_xsum.data() : plan.bra_x.data();
    const unsigned short* __restrict__ by_arr =
        PhFrame ? plan.bra_ysum.data() : plan.bra_y.data();
    const unsigned short* __restrict__ bz_arr = plan.bra_z.data();
    const unsigned short* __restrict__ kx_arr =
        PhFrame ? plan.ket_ph_x.data() : plan.ket_x.data();
    const unsigned short* __restrict__ ky_arr =
        PhFrame ? plan.ket_ph_y.data() : plan.ket_y.data();
    const unsigned short* __restrict__ kz_arr = plan.ket_z.data();

    constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
    const Simd* ax_b[kMaxBatches];
    const Simd* ay_b[kMaxBatches];
    const Simd* az_b[kMaxBatches];

    for (int rab = 0; rab < nRepAB; ++rab) {
        const std::size_t bx = bx_arr[rab];
        const std::size_t by = by_arr[rab];
        const std::size_t bz = bz_arr[rab];
        for (int b = 0; b < nbatches; ++b) {
            ax_b[b] = ax_base + static_cast<std::size_t>(b) * ax_stride + bx;
            ay_b[b] = ay_base + static_cast<std::size_t>(b) * ay_stride + by;
            az_b[b] = az_base + static_cast<std::size_t>(b) * az_stride + bz;
        }
        double* __restrict__ dst_row =
            rep_acc + static_cast<std::size_t>(rab) * nRepCD;

        int rcd = 0;
#if defined(GTOINT_HAVE_AVX)
        const Simd* ax0 = ax_b[0];
        const Simd* ay0 = ay_b[0];
        const Simd* az0 = az_b[0];
        if (nbatches == 1) {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const Simd s0 = ax0[kx_arr[rcd + 0]] * ay0[ky_arr[rcd + 0]] * az0[kz_arr[rcd + 0]];
                const Simd s1 = ax0[kx_arr[rcd + 1]] * ay0[ky_arr[rcd + 1]] * az0[kz_arr[rcd + 1]];
                const Simd s2 = ax0[kx_arr[rcd + 2]] * ay0[ky_arr[rcd + 2]] * az0[kz_arr[rcd + 2]];
                const Simd s3 = ax0[kx_arr[rcd + 3]] * ay0[ky_arr[rcd + 3]] * az0[kz_arr[rcd + 3]];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else if (nbatches == 2) {
            const Simd* ax1 = ax_b[1];
            const Simd* ay1 = ay_b[1];
            const Simd* az1 = az_b[1];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] + ax1[k0x] * ay1[k0y] * az1[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] + ax1[k1x] * ay1[k1y] * az1[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] + ax1[k2x] * ay1[k2y] * az1[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] + ax1[k3x] * ay1[k3y] * az1[k3z];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else if (nbatches == 3) {
            const Simd* ax1 = ax_b[1]; const Simd* ay1 = ay_b[1]; const Simd* az1 = az_b[1];
            const Simd* ax2 = ax_b[2]; const Simd* ay2 = ay_b[2]; const Simd* az2 = az_b[2];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] +
                                ax1[k0x] * ay1[k0y] * az1[k0z] +
                                ax2[k0x] * ay2[k0y] * az2[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] +
                                ax1[k1x] * ay1[k1y] * az1[k1z] +
                                ax2[k1x] * ay2[k1y] * az2[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] +
                                ax1[k2x] * ay1[k2y] * az1[k2z] +
                                ax2[k2x] * ay2[k2y] * az2[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] +
                                ax1[k3x] * ay1[k3y] * az1[k3z] +
                                ax2[k3x] * ay2[k3y] * az2[k3z];
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        } else {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z];
                Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z];
                Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z];
                Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z];
                for (int b = 1; b < nbatches; ++b) {
                    const Simd* axb = ax_b[b];
                    const Simd* ayb = ay_b[b];
                    const Simd* azb = az_b[b];
                    s0 += axb[k0x] * ayb[k0y] * azb[k0z];
                    s1 += axb[k1x] * ayb[k1y] * azb[k1z];
                    s2 += axb[k2x] * ayb[k2y] * azb[k2z];
                    s3 += axb[k3x] * ayb[k3y] * azb[k3z];
                }
                const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
                const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
                const __m256d sums = _mm256_add_pd(
                    _mm256_permute2f128_pd(ab01, cd23, 0x20),
                    _mm256_permute2f128_pd(ab01, cd23, 0x31));
                _mm256_storeu_pd(dst_row + rcd,
                                 _mm256_add_pd(_mm256_loadu_pd(dst_row + rcd), sums));
            }
        }
#endif
        for (; rcd < nRepCD; ++rcd) {
            const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
            Simd s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
            for (int b = 1; b < nbatches; ++b) {
                s += ax_b[b][kx] * ay_b[b][ky] * az_b[b][kz];
            }
            dst_row[rcd] += hsum(s);
        }
    }
}

template <bool PhFrame>
inline void accumulate_direct_compact_hybrid(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const CompactDirectRysPlan& plan,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ rep_acc)
{
    const bool has_full = (full_scale != 0.0);
    const bool has_lr = (erf_scale != 0.0 && omega > 0.0);
    if (!has_full && !has_lr) return;

    const double omega2 = omega * omega;
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const std::size_t full_axis_size =
        static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1) * (la + 1);
    const std::size_t ax_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t ay_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t az_stride = full_axis_size;

    const int max_ket_batches = (has_full ? nroots : 0) + (has_lr ? nroots : 0);
    const int max_root_batches = (max_ket_batches + 3) / 4;
    const int max_batches = (n_ket_pairs >= kSimdW)
                                ? std::max(max_ket_batches, max_root_batches)
                                : max_root_batches;

    auto& axis_x = direct_rys_axis_x_buffer();
    auto& axis_y = direct_rys_axis_y_buffer();
    auto& axis_z = direct_rys_axis_z_buffer();
    axis_x.resize(static_cast<std::size_t>(max_batches) * ax_stride);
    axis_y.resize(static_cast<std::size_t>(max_batches) * ay_stride);
    axis_z.resize(static_cast<std::size_t>(max_batches) * az_stride);

    const Simd one(1.0);
    const int n_ket_vec = (n_ket_pairs / kSimdW) * kSimdW;

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_vec; ikp0 += kSimdW) {
            const auto& k0 = ket_pairs[ikp0 + 0];
            const auto& k1 = ket_pairs[ikp0 + 1];
            const auto& k2 = ket_pairs[ikp0 + 2];
            const auto& k3 = ket_pairs[ikp0 + 3];

            const Simd v_k_half_inv =
                make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
            const Simd v_k_m2x =
                make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
            const Simd v_k_m2y =
                make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
            const Simd v_k_m2z =
                make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

            alignas(64) double t2_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double prefW_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW], cy_lane[kSimdW], cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW], cpy_lane[kSimdW], cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                int off = 0;
                if (has_full) {
                    rys::roots_weights(nroots, T, t2_lane[lane] + off, prefW_lane[lane] + off);
                    const double fp = full_scale * base_pref;
                    for (int r = 0; r < nroots; ++r) prefW_lane[lane][off + r] *= fp;
                    off += nroots;
                }
                if (has_lr) {
                    const double theta2 = omega2 / (omega2 + rho);
                    rys::roots_weights(nroots, theta2 * T, t2_lane[lane] + off, prefW_lane[lane] + off);
                    const double lp = erf_scale * std::sqrt(theta2) * base_pref;
                    for (int r = 0; r < nroots; ++r) {
                        t2_lane[lane][off + r] *= theta2;
                        prefW_lane[lane][off + r] *= lp;
                    }
                }

                ex41_lane[lane] = ex41;
                b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
                bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
                cx_lane[lane] = bp.zeta * pqx * ex41;
                cy_lane[lane] = bp.zeta * pqy * ex41;
                cz_lane[lane] = bp.zeta * pqz * ex41;
                cpx_lane[lane] = kp.zeta * pqx * ex41;
                cpy_lane[lane] = kp.zeta * pqy * ex41;
                cpz_lane[lane] = kp.zeta * pqz * ex41;
            }

            const Simd v_ex41h = make_simd4(
                0.5 * ex41_lane[0], 0.5 * ex41_lane[1],
                0.5 * ex41_lane[2], 0.5 * ex41_lane[3]);
            const Simd v_b10t = load_simd(b10t_lane);
            const Simd v_bp01t = load_simd(bp01t_lane);
            const Simd v_cx = load_simd(cx_lane);
            const Simd v_cy = load_simd(cy_lane);
            const Simd v_cz = load_simd(cz_lane);
            const Simd v_cpx = load_simd(cpx_lane);
            const Simd v_cpy = load_simd(cpy_lane);
            const Simd v_cpz = load_simd(cpz_lane);

            for (int b = 0; b < max_ket_batches; ++b) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                const Simd v_seed = make_simd4(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, max_ket_batches,
                axis_x.data(), ax_stride,
                axis_y.data(), ay_stride,
                axis_z.data(), az_stride,
                rep_acc);
        }

        for (int ikp = n_ket_vec; ikp < n_ket_pairs; ++ikp) {
            const auto& kp = ket_pairs[ikp];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, nbatches,
                axis_x.data(), ax_stride,
                axis_y.data(), ay_stride,
                axis_z.data(), az_stride,
                rep_acc);
        }
    }
}

inline void expand_compact_rys_representatives(
    const CompactDirectRysPlan& plan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf)
{
    if (plan.nRepAB >= plan.nAB && plan.nRepCD >= plan.nCD) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(plan.nAB) * plan.nCD * sizeof(double));
        }
        return;
    }
    if (plan.nRepCD >= plan.nCD) {
        for (int ab = 0; ab < plan.nAB; ++ab) {
            const int rab = plan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * plan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * plan.nCD,
                static_cast<std::size_t>(plan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < plan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(plan.rep_of_ab[static_cast<std::size_t>(ab)]) * plan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * plan.nCD;
        for (int cd = 0; cd < plan.nCD; ++cd) {
            drow[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
        }
    }
}

inline void finalize_direct_tensor_global(
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double* __restrict__ acc)
{
    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
}

inline void finalize_direct_tensor_ph(
    const DirectRysFrame& frame,
    int la, int lb, int lc, int ld,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rotated,
    double* __restrict__ global_acc)
{
    apply_ph_transform_to_modes(frame.ph, {la, lb, lc, ld}, modes, prescale, rotated, global_acc);
}

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(acc, acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_global(A, B, C, D);
    const bool ab_zero = (frame.AB[0] == 0.0 && frame.AB[1] == 0.0 && frame.AB[2] == 0.0);
    const bool cd_zero = (frame.CD[0] == 0.0 && frame.CD[1] == 0.0 && frame.CD[2] == 0.0);
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, ab_zero, cd_zero ? 2 : 0, ab_zero, cd_zero);

    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, bra_direct);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, ket_direct);

    const bool reduced = (plan.nRepAB < plan.nAB || plan.nRepCD < plan.nCD);
    double* rep_target = acc;
    if (reduced) {
        auto& rep_buf = direct_rys_rep_buffer();
        rep_buf.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
        rep_target = rep_buf.data();
    } else {
        std::fill(acc, acc + n, 0.0);
    }

    accumulate_direct_compact_hybrid<false>(
        la, lb, lc, ld, frame.AB, frame.CD,
        bra_direct.data(), n_bra_pairs,
        ket_direct.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, rep_target);

    if (reduced) {
        expand_compact_rys_representatives(plan, rep_target, acc);
    }
    finalize_direct_tensor_global(la, lb, lc, ld, modes, prescale, acc);
}

// ===========================================================================
// Pinchon-Hoggan SO(3) Real Wigner-D & Sparse Azimuthal CYL Projection
// ===========================================================================

struct PinchonHogganTables {
    static constexpr int kMaxL = kMaxPureSo3L;
    std::array<std::vector<double>, kMaxL + 1> J_dense;
    std::array<std::vector<int>, kMaxL + 1> even_idx;
    std::array<std::vector<int>, kMaxL + 1> odd_idx;
    std::array<std::vector<double>, kMaxL + 1> J_even;
    std::array<std::vector<double>, kMaxL + 1> J_odd;
};

inline double even_dfact_so3(int n) noexcept
{
    if ((n & 1) != 0) return 0.0;
    double r = 1.0;
    for (int k = n - 1; k > 1; k -= 2) r *= static_cast<double>(k);
    return r;
}

inline const PinchonHogganTables& ph_wigner_tables()
{
    static const PinchonHogganTables tab = [] {
        PinchonHogganTables t;
        // A = R_x(pi/2) = [[1,0,0],[0,0,-1],[0,1,0]], rot = A^T
        const double rot_rx[3][3] = {
            {1.0,  0.0, 0.0},
            {0.0,  0.0, 1.0},
            {0.0, -1.0, 0.0},
        };
        double d_raw[FusedTransformTables::kMaxL + 1]
                    [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart]{};
        build_d_raw_matrices(rot_rx, PinchonHogganTables::kMaxL, d_raw);

        const auto& ftab = fused_transform_tables();
        for (int l = 1; l <= PinchonHogganTables::kMaxL; ++l) {
            const int nc = ncart(l);
            const int np = 2 * l + 1;
            const auto& comps = md_eri::cartesian_components(l);
            const double norm_xl = even_dfact_so3(2 * l);

            std::vector<double> G(static_cast<std::size_t>(nc * nc), 0.0);
            for (int j = 0; j < nc; ++j) {
                for (int k = 0; k < nc; ++k) {
                    G[static_cast<std::size_t>(j * nc + k)] =
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].lx +
                                       comps[static_cast<std::size_t>(k)].lx) *
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].ly +
                                       comps[static_cast<std::size_t>(k)].ly) *
                        even_dfact_so3(comps[static_cast<std::size_t>(j)].lz +
                                       comps[static_cast<std::size_t>(k)].lz) / norm_xl;
                }
            }

            const auto& C = ftab.dense_std[static_cast<std::size_t>(l)];
            std::vector<double> DualC(static_cast<std::size_t>(np * nc), 0.0);
            for (int mp = 0; mp < np; ++mp) {
                for (int j = 0; j < nc; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < nc; ++k) {
                        s += G[static_cast<std::size_t>(j * nc + k)] *
                             C[static_cast<std::size_t>(mp * nc + k)];
                    }
                    DualC[static_cast<std::size_t>(mp * nc + j)] = s;
                }
            }

            auto& J = t.J_dense[static_cast<std::size_t>(l)];
            J.assign(static_cast<std::size_t>(np * np), 0.0);
            for (int m = 0; m < np; ++m) {
                for (int mp = 0; mp < np; ++mp) {
                    double sum = 0.0;
                    for (int i = 0; i < nc; ++i) {
                        const double ci = C[static_cast<std::size_t>(m * nc + i)];
                        if (ci == 0.0) continue;
                        double inner = 0.0;
                        for (int j = 0; j < nc; ++j) {
                            inner += d_raw[l][i * nc + j] *
                                     DualC[static_cast<std::size_t>(mp * nc + j)];
                        }
                        sum += ci * inner;
                    }
                    if (std::abs(sum) < 1.0e-15) sum = 0.0;
                    J[static_cast<std::size_t>(m * np + mp)] = sum;
                }
            }

            auto& ev = t.even_idx[static_cast<std::size_t>(l)];
            auto& od = t.odd_idx[static_cast<std::size_t>(l)];
            for (int row = 0; row < np; ++row) {
                const int m = row - l;
                const bool x_odd = (m >= 0) ? ((m & 1) != 0) : (((-m) & 1) == 0);
                if (x_odd) od.push_back(row);
                else ev.push_back(row);
            }
            const int ne = static_cast<int>(ev.size());
            const int no = static_cast<int>(od.size());
            t.J_even[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(ne * ne));
            t.J_odd[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(no * no));
            for (int i = 0; i < ne; ++i) {
                for (int j = 0; j < ne; ++j) {
                    t.J_even[static_cast<std::size_t>(l)][static_cast<std::size_t>(i * ne + j)] =
                        J[static_cast<std::size_t>(ev[static_cast<std::size_t>(i)] * np +
                                                   ev[static_cast<std::size_t>(j)])];
                }
            }
            for (int i = 0; i < no; ++i) {
                for (int j = 0; j < no; ++j) {
                    t.J_odd[static_cast<std::size_t>(l)][static_cast<std::size_t>(i * no + j)] =
                        J[static_cast<std::size_t>(od[static_cast<std::size_t>(i)] * np +
                                                   od[static_cast<std::size_t>(j)])];
                }
            }
        }
        return t;
    }();
    return tab;
}

struct BraCylEntry {
    int rep_ab;
    double coef;
};

struct BraCylTable {
    int np_ab = 0;
    int n_rep_ab = 0;
    std::vector<BraCylEntry> entries;
    std::vector<int> row_ptr;
};

inline const BraCylTable& get_bra_cyl_table(int la, int lb, bool reduce_ab_z)
{
    constexpr int kLBase = kMaxPureSo3L + 1;
    constexpr int kCount = 2 * kLBase * kLBase;
    static std::array<BraCylTable, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const std::size_t idx =
        static_cast<std::size_t>(((reduce_ab_z ? 1 : 0) * kLBase + la) * kLBase + lb);
    std::call_once(once[idx], [&] {
        BraCylTable tbl;
        const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
            la, lb, 0, 0, /*ab_reduce_xy=*/true, /*cd_reduce_mode=*/0, reduce_ab_z, false);
        const int na = ncart(la), nb = ncart(lb);
        const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
        const int np_ab = np_a * np_b;
        const int nRep = plan.nRepAB;
        tbl.np_ab = np_ab;
        tbl.n_rep_ab = nRep;
        tbl.row_ptr.assign(static_cast<std::size_t>(np_ab + 1), 0);

        static const double kOne = 1.0;
        const auto& ftab = fused_transform_tables();
        const double* Ca =
            (la == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(la)].data();
        const double* Cb =
            (lb == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(lb)].data();

        std::vector<double> row_acc(static_cast<std::size_t>(nRep), 0.0);
        for (int ma = 0; ma < np_a; ++ma) {
            for (int mb = 0; mb < np_b; ++mb) {
                const int pab = ma * np_b + mb;
                std::fill(row_acc.begin(), row_acc.end(), 0.0);
                for (int ia = 0; ia < na; ++ia) {
                    const double ca = Ca[static_cast<std::size_t>(ma * na + ia)];
                    if (ca == 0.0) continue;
                    for (int ib = 0; ib < nb; ++ib) {
                        const double cb = Cb[static_cast<std::size_t>(mb * nb + ib)];
                        if (cb == 0.0) continue;
                        const int rep = plan.rep_of_ab[static_cast<std::size_t>(ia * nb + ib)];
                        row_acc[static_cast<std::size_t>(rep)] += ca * cb;
                    }
                }
                for (int r = 0; r < nRep; ++r) {
                    const double v = row_acc[static_cast<std::size_t>(r)];
                    if (std::abs(v) > 1.0e-15) {
                        tbl.entries.push_back({r, v});
                    }
                }
                tbl.row_ptr[static_cast<std::size_t>(pab + 1)] =
                    static_cast<int>(tbl.entries.size());
            }
        }
        cache[idx] = std::move(tbl);
    });
    return cache[idx];
}

struct ZyzTrig {
    double ca, sa;
    double cb, sb;
    double cg, sg;
};

// Trig-free, gimbal-lock-free ZYZ Euler cos/sin extraction for A = rot^T in SO(3).
inline ZyzTrig extract_zyz_from_ph(const double rot[3][3]) noexcept
{
    const double a00 = rot[0][0], a01 = rot[1][0], a02 = rot[2][0];
    const double a10 = rot[0][1], a11 = rot[1][1], a12 = rot[2][1];
    const double a20 = rot[0][2], a21 = rot[1][2], a22 = rot[2][2];

    const double sb_a = std::sqrt(a02 * a02 + a12 * a12);
    const double sb_g = std::sqrt(a20 * a20 + a21 * a21);
    ZyzTrig z{};

    if (sb_a >= 1.0e-6 && sb_g >= 1.0e-6) {
        z.ca = a02 / sb_a;
        z.sa = a12 / sb_a;
        z.cg = -a20 / sb_g;
        z.sg = a21 / sb_g;
        z.sb = 0.5 * (sb_a + sb_g);
        z.cb = (std::abs(a22) <= 0.7)
                   ? a22
                   : std::copysign(std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb)), a22);
        return z;
    }

    if (a22 >= 0.0) {
        const double sum_c = a00 + a11;
        const double sum_s = a10 - a01;
        const double sum_n = std::sqrt(sum_c * sum_c + sum_s * sum_s);
        const double uc = (sum_n > 0.0) ? (sum_c / sum_n) : 1.0;
        const double us = (sum_n > 0.0) ? (sum_s / sum_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            z.cb = std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb));
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = 1.0;
        }
        z.cg = uc * z.ca + us * z.sa;
        z.sg = us * z.ca - uc * z.sa;
    } else {
        const double dif_c = -(a00 - a11);
        const double dif_s = -(a10 + a01);
        const double dif_n = std::sqrt(dif_c * dif_c + dif_s * dif_s);
        const double dc = (dif_n > 0.0) ? (dif_c / dif_n) : 1.0;
        const double ds = (dif_n > 0.0) ? (dif_s / dif_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            z.cb = -std::sqrt(std::max(0.0, 1.0 - z.sb * z.sb));
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = -1.0;
        }
        z.cg = z.ca * dc + z.sa * ds;
        z.sg = z.sa * dc - z.ca * ds;
    }
    return z;
}

inline void apply_rz_left_so3(int l, int cols, double c1, double s1, double* M) noexcept
{
    double cm = c1, sm = s1;
    for (int m = 1; m <= l; ++m) {
        double* rp = M + (l + m) * cols;
        double* rm = M + (l - m) * cols;
        for (int j = 0; j < cols; ++j) {
            const double vp = rp[j];
            const double vm = rm[j];
            rp[j] = cm * vp - sm * vm;
            rm[j] = sm * vp + cm * vm;
        }
        const double next_c = cm * c1 - sm * s1;
        const double next_s = sm * c1 + cm * s1;
        cm = next_c;
        sm = next_s;
    }
}

inline void apply_rz_right_so3(int l, int rows, double c1, double s1, double* M) noexcept
{
    const int np = 2 * l + 1;
    double cm = c1, sm = s1;
    for (int m = 1; m <= l; ++m) {
        const int cp = l + m;
        const int cm_idx = l - m;
        for (int i = 0; i < rows; ++i) {
            double* row = M + i * np;
            const double vp = row[cp];
            const double vm = row[cm_idx];
            row[cp]     =  cm * vp + sm * vm;
            row[cm_idx] = -sm * vp + cm * vm;
        }
        const double next_c = cm * c1 - sm * s1;
        const double next_s = sm * c1 + cm * s1;
        cm = next_c;
        sm = next_s;
    }
}

inline void build_wigner_d_pinchon_hoggan(const ZyzTrig& z, int l, double* D_out) noexcept
{
    if (l <= 0) {
        D_out[0] = 1.0;
        return;
    }
    const int np = 2 * l + 1;
    const auto& tab = ph_wigner_tables();

    double T1[13 * 13];
    std::memcpy(T1, tab.J_dense[static_cast<std::size_t>(l)].data(),
                static_cast<std::size_t>(np * np) * sizeof(double));
    apply_rz_left_so3(l, np, z.cb, z.sb, T1);

    const auto& ev = tab.even_idx[static_cast<std::size_t>(l)];
    const auto& od = tab.odd_idx[static_cast<std::size_t>(l)];
    const int ne = static_cast<int>(ev.size());
    const int no = static_cast<int>(od.size());
    const double* Je = tab.J_even[static_cast<std::size_t>(l)].data();
    const double* Jo = tab.J_odd[static_cast<std::size_t>(l)].data();

    for (int i = 0; i < ne; ++i) {
        double* drow = D_out + ev[static_cast<std::size_t>(i)] * np;
        std::memset(drow, 0, static_cast<std::size_t>(np) * sizeof(double));
        for (int k = 0; k < ne; ++k) {
            const double jval = Je[k * ne + i];
            if (jval == 0.0) continue;
            const double* srow = T1 + ev[static_cast<std::size_t>(k)] * np;
            for (int col = 0; col < np; ++col) drow[col] += jval * srow[col];
        }
    }
    for (int i = 0; i < no; ++i) {
        double* drow = D_out + od[static_cast<std::size_t>(i)] * np;
        std::memset(drow, 0, static_cast<std::size_t>(np) * sizeof(double));
        for (int k = 0; k < no; ++k) {
            const double jval = Jo[k * no + i];
            if (jval == 0.0) continue;
            const double* srow = T1 + od[static_cast<std::size_t>(k)] * np;
            for (int col = 0; col < np; ++col) drow[col] += jval * srow[col];
        }
    }

    apply_rz_left_so3(l, np, z.ca, z.sa, D_out);
    apply_rz_right_so3(l, np, z.cg, z.sg, D_out);
}

inline void project_axis_sparse_cart2pure(
    int l,
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner)
{
    if (l <= 0) {
        const std::size_t total = static_cast<std::size_t>(outer) * inner;
        if (src != dst) std::memcpy(dst, src, total * sizeof(double));
        return;
    }
    const int nc = ncart(l);
    const int np = 2 * l + 1;
    const auto& ftab = fused_transform_tables();
    if (inner == 1) {
        contract_axis_rect(src, dst, outer, nc, np, 1,
                           ftab.dense_std[static_cast<std::size_t>(l)].data());
        return;
    }
    const auto& sp = ftab.sparse_std[static_cast<std::size_t>(l)];
    const std::size_t in_block = static_cast<std::size_t>(nc) * inner;
    const std::size_t out_block = static_cast<std::size_t>(np) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* __restrict__ sb = src + static_cast<std::size_t>(o) * in_block;
        double* __restrict__ db = dst + static_cast<std::size_t>(o) * out_block;
        std::memset(db, 0, out_block * sizeof(double));
        for (const auto& e : sp) {
            const double c = e.coef;
            const double* __restrict__ srow = sb + static_cast<std::size_t>(e.col) * inner;
            double* __restrict__ drow = db + static_cast<std::size_t>(e.row) * inner;
            int idx = 0;
#if defined(__AVX2__)
            const __m256d cv = _mm256_set1_pd(c);
            for (; idx + 4 <= inner; idx += 4) {
                _mm256_storeu_pd(
                    drow + idx,
                    gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(srow + idx),
                                          _mm256_loadu_pd(drow + idx)));
            }
#endif
            for (; idx < inner; ++idx) drow[idx] += c * srow[idx];
        }
    }
}

// Direct CYL rep_buf[nRepAB x nRepCD] -> rotated solid harmonics -> SO(3) Wigner-D
// into global_acc (supports both pure_standard and pure_gaussian per axis).
inline void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const CompactDirectRysPlan& plan,
    bool reduce_ab_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    double* __restrict__ global_acc)
{
    const int la = plan.la, lb = plan.lb, lc = plan.lc, ld = plan.ld;
    const int nc_c = plan.nc;
    const int nCD = plan.nCD;
    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
    const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
    const int np_c = 2 * lc + 1, np_d = 2 * ld + 1;
    const int np_ab = np_a * np_b;
    const int np_cd = np_c * np_d;

    static thread_local std::vector<double> k1, k2, rot_pure;
    rot_pure.resize(static_cast<std::size_t>(np_ab) * np_cd);

    // 1. Project ket representatives -> ket rotated solid harmonics [nRepAB x np_cd]
    const double* ket_ptr = rep_buf;
    if (nRepCD == nCD) {
        if (lc == 0 && ld == 0) {
            ket_ptr = rep_buf;
        } else if (ld == 0) {
            k2.resize(static_cast<std::size_t>(nRepAB) * np_c);
            project_axis_sparse_cart2pure(lc, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else if (lc == 0) {
            k2.resize(static_cast<std::size_t>(nRepAB) * np_d);
            project_axis_sparse_cart2pure(ld, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else {
            k1.resize(static_cast<std::size_t>(nRepAB) * nc_c * np_d);
            k2.resize(static_cast<std::size_t>(nRepAB) * np_cd);
            project_axis_sparse_cart2pure(ld, rep_buf, k1.data(), nRepAB * nc_c, 1);
            project_axis_sparse_cart2pure(lc, k1.data(), k2.data(), nRepAB, np_d);
            ket_ptr = k2.data();
        }
    } else {
        k2.resize(static_cast<std::size_t>(nRepAB) * np_cd);
        double cd_cart[28 * 28];
        double cd_tmp[28 * 13];
        for (int rab = 0; rab < nRepAB; ++rab) {
            const double* srow = rep_buf + static_cast<std::size_t>(rab) * nRepCD;
            for (int cd = 0; cd < nCD; ++cd) {
                cd_cart[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
            }
            double* drow = k2.data() + static_cast<std::size_t>(rab) * np_cd;
            if (lc == 0 && ld == 0) {
                drow[0] = cd_cart[0];
            } else if (ld == 0) {
                project_axis_sparse_cart2pure(lc, cd_cart, drow, 1, 1);
            } else if (lc == 0) {
                project_axis_sparse_cart2pure(ld, cd_cart, drow, 1, 1);
            } else {
                project_axis_sparse_cart2pure(ld, cd_cart, cd_tmp, nc_c, 1);
                project_axis_sparse_cart2pure(lc, cd_tmp, drow, 1, np_d);
            }
        }
        ket_ptr = k2.data();
    }

    // 2. CSR-grouped Bra CYL -> (m_a, m_b) contraction into rot_pure [np_ab x np_cd]
    const BraCylTable& btab = get_bra_cyl_table(la, lb, reduce_ab_z);
    const auto& sp_bra = btab.entries;
    const auto& rptr = btab.row_ptr;
    for (int pab = 0; pab < np_ab; ++pab) {
        double* __restrict__ drow = rot_pure.data() + static_cast<std::size_t>(pab) * np_cd;
        const int b0 = rptr[static_cast<std::size_t>(pab)];
        const int b1 = rptr[static_cast<std::size_t>(pab + 1)];
        if (b0 == b1) {
            std::memset(drow, 0, static_cast<std::size_t>(np_cd) * sizeof(double));
            continue;
        }
        int idx = 0;
#if defined(__AVX2__)
        for (; idx + 16 <= np_cd; idx += 16) {
            const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
            const double* s0 = ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx;
            const __m256d c0 = _mm256_set1_pd(e0.coef);
            __m256d a0 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0));
            __m256d a1 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 4));
            __m256d a2 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 8));
            __m256d a3 = _mm256_mul_pd(c0, _mm256_loadu_pd(s0 + 12));
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                const double* s = ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx;
                const __m256d cv = _mm256_set1_pd(e.coef);
                a0 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s), a0);
                a1 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 4), a1);
                a2 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 8), a2);
                a3 = gtoint_mm256_fmadd_pd(cv, _mm256_loadu_pd(s + 12), a3);
            }
            _mm256_storeu_pd(drow + idx, a0);
            _mm256_storeu_pd(drow + idx + 4, a1);
            _mm256_storeu_pd(drow + idx + 8, a2);
            _mm256_storeu_pd(drow + idx + 12, a3);
        }
        for (; idx + 4 <= np_cd; idx += 4) {
            const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
            __m256d a0 = _mm256_mul_pd(
                _mm256_set1_pd(e0.coef),
                _mm256_loadu_pd(ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx));
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                a0 = gtoint_mm256_fmadd_pd(
                    _mm256_set1_pd(e.coef),
                    _mm256_loadu_pd(ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx),
                    a0);
            }
            _mm256_storeu_pd(drow + idx, a0);
        }
#endif
        for (; idx < np_cd; ++idx) {
            double acc = 0.0;
            for (int b = b0; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                acc += e.coef * ket_ptr[static_cast<std::size_t>(e.rep_ab) * np_cd + idx];
            }
            drow[idx] = acc;
        }
    }

    // 3. Rotate rotated solid harmonics [np_a, np_b, np_c, np_d] in SO(3) via Pinchon-Hoggan Wigner-D
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    const bool is_id = ph_rotation_is_identity(ph.rot);
    const ZyzTrig z = is_id ? ZyzTrig{1.0, 0.0, 1.0, 0.0, 1.0, 0.0}
                            : extract_zyz_from_ph(ph.rot);

    alignas(32) double d_mats[4][13 * 13];
    alignas(32) double d_std_tmp[13 * 13];
    std::array<FusedAxisStep, 4> steps{};

    for (int k = 0; k < 4; ++k) {
        const int l = l_arr[static_cast<std::size_t>(k)];
        const ShellAxisMode m = modes[static_cast<std::size_t>(k)];
        const int np = 2 * l + 1;
        auto& st = steps[static_cast<std::size_t>(k)];
        st.dim_in = np;
        st.dim_out = np;
        if (l <= 0 || (is_id && m == ShellAxisMode::pure_standard)) {
            st.kind = FusedAxisStep::Kind::identity;
            continue;
        }
        st.kind = FusedAxisStep::Kind::matrix;
        bool reused = false;
        for (int prev = 0; prev < k; ++prev) {
            if (l_arr[static_cast<std::size_t>(prev)] == l &&
                modes[static_cast<std::size_t>(prev)] == m) {
                st.ptr = steps[static_cast<std::size_t>(prev)].ptr;
                reused = true;
                break;
            }
        }
        if (reused) continue;

        double* dst_m = d_mats[k];
        if (m == ShellAxisMode::pure_standard) {
            build_wigner_d_pinchon_hoggan(z, l, dst_m);
        } else {
            build_wigner_d_pinchon_hoggan(z, l, d_std_tmp);
            for (int row = 0; row < np; ++row) {
                const int mq = row - l;
                const int grow = (mq == 0) ? 0 : (mq > 0 ? 2 * mq - 1 : -2 * mq);
                std::memcpy(dst_m + grow * np, d_std_tmp + row * np,
                            static_cast<std::size_t>(np) * sizeof(double));
            }
        }
        st.ptr = dst_m;
    }

    execute_4axis_steps(steps, prescale, rot_pure.data(), global_acc);
}

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ global_acc)
{
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(global_acc, global_acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_ab_z = std::abs(frame.AB[2]) <= 1.0e-12;
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, /*ab_reduce_xy=*/true, cd_reduce_mode, reduce_ab_z, reduce_cd_z);

    auto& bra_direct = direct_rys_bra_buffer();
    auto& ket_direct = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, bra_direct);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, ket_direct);

    auto& rep_buf = direct_rys_rep_buffer();
    rep_buf.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
    accumulate_direct_compact_hybrid<true>(
        la, lb, lc, ld, frame.AB, frame.CD,
        bra_direct.data(), n_bra_pairs,
        ket_direct.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, rep_buf.data());

    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, plan, reduce_ab_z, modes, prescale, rep_buf.data(), global_acc);
        return;
    }

    auto& rotated = direct_rys_rotated_buffer();
    rotated.resize(n);
    expand_compact_rys_representatives(plan, rep_buf.data(), rotated.data());
    finalize_direct_tensor_ph(frame, la, lb, lc, ld, modes, prescale, rotated.data(), global_acc);
}

void contract_rys_cart_from_pairs_hrr(
    int la, int lb, int lc, int ld,
    const RysPairWork* bra_pairs, int n_bra_pairs, const double bra_AB[3],
    const RysPairWork* ket_pairs, int n_ket_pairs, const double ket_AB[3],
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double* __restrict__ acc,
    double omega = 0.0)
{
    rys::contracted_eri_pair_hrr(
        la, lb, bra_pairs, n_bra_pairs,
        lc, ld, ket_pairs, n_ket_pairs,
        bra_AB, ket_AB, acc, omega);

    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
}

// ---------------------------------------------------------------------------
// Rys primitive-pair pool.
// ---------------------------------------------------------------------------
void append_rys_primitive_pair_pool(
    const md_eri::Shell& s1,
    const md_eri::Shell& s2,
    double precision,
    std::vector<rys::PrimitivePairContraction>& pool)
{
    const double ab2 = (s1.center[0] - s2.center[0]) * (s1.center[0] - s2.center[0])
                     + (s1.center[1] - s2.center[1]) * (s1.center[1] - s2.center[1])
                     + (s1.center[2] - s2.center[2]) * (s1.center[2] - s2.center[2]);
    pool.reserve(pool.size() + s1.primitives.size() * s2.primitives.size());
    if (ab2 == 0.0) {
        for (const auto& pa : s1.primitives) {
            const double ca = pa.coefficient;
            for (const auto& pb : s2.primitives) {
                const double cb = pb.coefficient;
                if (std::abs(ca * cb) < precision) continue;
                rys::PrimitivePairContraction work{};
                work.coef = ca * cb;
                work.ex1 = pa.exponent;
                work.ex2 = pb.exponent;
                work.pair.zeta = pa.exponent + pb.exponent;
                work.pair.exp_scale = 1.0;
                for (int k = 0; k < 3; ++k) {
                    work.pair.center[k] = s1.center[k];
                    work.pair.shift[k] = 0.0;
                }
                pool.push_back(work);
            }
        }
        return;
    }
    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
        for (const auto& pb : s2.primitives) {
            const double zeta = pa.exponent + pb.exponent;
            const double inv_zeta = 1.0 / zeta;
            const double ea = pa.exponent * pb.exponent * ab2 * inv_zeta;
            const double cb = pb.coefficient;
            const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
            if (std::abs(ca * cb) * exp_ab < precision) continue;

            rys::PrimitivePairContraction work{};
            work.coef = ca * cb;
            work.ex1 = pa.exponent;
            work.ex2 = pb.exponent;
            work.pair.zeta = zeta;
            work.pair.exp_scale = exp_ab;
            for (int k = 0; k < 3; ++k) {
                work.pair.center[k] =
                    (pa.exponent * s1.center[k] + pb.exponent * s2.center[k]) * inv_zeta;
                work.pair.shift[k] = work.pair.center[k] - s1.center[k];
            }
            pool.push_back(work);
        }
    }
}

// ---------------------------------------------------------------------------
// Rys sub-path dispatch.  Returns true when the result was written in
// (cd|ab) order.
// ---------------------------------------------------------------------------
bool contract_rys_cart_from_quartet(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* acc)
{
    const int n_op_passes =
        ((full_scale != 0.0) ? 1 : 0) + ((erf_scale != 0.0 && omega > 0.0) ? 1 : 0);
    const auto ph_sel = evaluate_rys_direct_cost_envelope(
        la, lb, lc, ld, A, B, C, D, n_bra_pairs, n_ket_pairs, modes, std::max(1, n_op_passes));
    if (ph_sel.use_ph_cyl) {
        if (ph_sel.swap_braket) {
            const std::array<ShellAxisMode, 4> swapped_modes{
                modes[2], modes[3], modes[0], modes[1]};
            contract_rys_cart_from_pairs_full_direct_ph_cyl(
                lc, ld, la, lb, C, D, A, B,
                ket_pairs, n_ket_pairs, bra_pairs, n_bra_pairs,
                swapped_modes, prescale, full_scale, erf_scale, omega, acc);
            return true;
        }
        contract_rys_cart_from_pairs_full_direct_ph_cyl(
            la, lb, lc, ld, A, B, C, D,
            bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs,
            modes, prescale, full_scale, erf_scale, omega, acc);
        return false;
    }

    if (use_full_direct_rys(la, lb, lc, ld)) {
        contract_rys_cart_from_pairs_full_direct(
            la, lb, lc, ld, A, B, C, D,
            bra_pairs, n_bra_pairs, ket_pairs, n_ket_pairs,
            modes, prescale, full_scale, erf_scale, omega, acc);
        return false;
    }

    // General Rys + HRR fallback.
    double AB[3], CD[3];
    for (int k = 0; k < 3; ++k) {
        AB[k] = A[k] - B[k];
        CD[k] = C[k] - D[k];
    }
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (erf_scale == 0.0 || omega == 0.0) {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, full_scale * prescale, acc, 0.0);
    } else if (full_scale == 0.0) {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, erf_scale * prescale, acc, omega);
    } else {
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, full_scale * prescale, acc, 0.0);
        static thread_local std::vector<double> lr_buf;
        const std::size_t n_cart =
            static_cast<std::size_t>(ncart(la)) * ncart(lb) * ncart(lc) * ncart(ld);
        lr_buf.assign(n_cart, 0.0);
        contract_rys_cart_from_pairs_hrr(
            la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
            modes, erf_scale * prescale, lr_buf.data(), omega);
        for (std::size_t i = 0; i < n_out; ++i) acc[i] += lr_buf[i];
    }
    return false;
}

PrimitivePairCache<RysPairWork>& rys_pool_cache()
{
    static thread_local PrimitivePairCache<RysPairWork> cache;
    return cache;
}

std::span<const RysPairWork> rys_pool(const md_eri::Shell& s1, const md_eri::Shell& s2,
                                      double precision)
{
    return rys_pool_cache().get(s1, s2, nullptr, nullptr, precision,
                                [&](std::vector<RysPairWork>& pool) {
                                    append_rys_primitive_pair_pool(s1, s2, precision, pool);
                                });
}

inline bool rys_uses_direct_backend(int la, int lb, int lc, int ld, bool rys_hrr_only)
{
    return !rys_hrr_only && use_full_direct_rys(la, lb, lc, ld);
}

void compute_quartet_rys(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    const bool direct =
        rys_uses_direct_backend(a.l, b.l, c.l, d.l, config.rys_hrr_only);
    const bool swap_ab = direct ? a.l > b.l : a.l < b.l;
    const bool swap_cd = direct ? c.l > d.l : c.l < d.l;
    const md_eri::Shell& s1 = swap_ab ? b : a;
    const md_eri::Shell& s2 = swap_ab ? a : b;
    const md_eri::Shell& s3 = swap_cd ? d : c;
    const md_eri::Shell& s4 = swap_cd ? c : d;

    const int l1 = s1.l, l2 = s2.l, l3 = s3.l, l4 = s4.l;
    const std::array<ShellAxisMode, 4> m_ord{
        swap_ab ? config.axis_modes[1] : config.axis_modes[0],
        swap_ab ? config.axis_modes[0] : config.axis_modes[1],
        swap_cd ? config.axis_modes[3] : config.axis_modes[2],
        swap_cd ? config.axis_modes[2] : config.axis_modes[3],
    };
    const int n1_cart = ncart(l1), n2_cart = ncart(l2), n3_cart = ncart(l3), n4_cart = ncart(l4);
    const std::size_t n_cart = static_cast<std::size_t>(n1_cart) * n2_cart * n3_cart * n4_cart;
    const int na_out = axis_output_dim(a.l, config.axis_modes[0]);
    const int nb_out = axis_output_dim(b.l, config.axis_modes[1]);
    const int nc_out = axis_output_dim(c.l, config.axis_modes[2]);
    const int nd_out = axis_output_dim(d.l, config.axis_modes[3]);
    const std::size_t n_out = static_cast<std::size_t>(na_out) * nb_out * nc_out * nd_out;

    rys_pool_cache().begin();
    const std::span<const RysPairWork> bra_pairs = rys_pool(s1, s2, config.precision);
    const std::span<const RysPairWork> ket_pairs = rys_pool(s3, s4, config.precision);
    if (bra_pairs.empty() || ket_pairs.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    static thread_local std::vector<double> acc;
    acc.resize(n_cart);

    bool swap_braket = false;
    if (config.rys_hrr_only) {
        double AB[3], CD[3];
        for (int k = 0; k < 3; ++k) {
            AB[k] = s1.center[k] - s2.center[k];
            CD[k] = s3.center[k] - s4.center[k];
        }
        if (config.erf_scale == 0.0 || config.omega == 0.0) {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.full_scale * config.prescale, acc.data(), 0.0);
        } else if (config.full_scale == 0.0) {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.erf_scale * config.prescale, acc.data(), config.omega);
        } else {
            acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.full_scale * config.prescale, acc.data(), 0.0);
            static thread_local std::vector<double> lr_acc;
            lr_acc.assign(n_cart, 0.0);
            contract_rys_cart_from_pairs_hrr(
                l1, l2, l3, l4,
                bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
                ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
                m_ord, config.erf_scale * config.prescale, lr_acc.data(), config.omega);
            for (std::size_t i = 0; i < n_out; ++i) acc[i] += lr_acc[i];
        }
    } else {
        swap_braket = contract_rys_cart_from_quartet(
            l1, l2, l3, l4,
            s1.center.data(), s2.center.data(), s3.center.data(), s4.center.data(),
            bra_pairs.data(), static_cast<int>(bra_pairs.size()),
            ket_pairs.data(), static_cast<int>(ket_pairs.size()),
            m_ord, config.prescale,
            config.full_scale, config.erf_scale, config.omega,
            acc.data());
    }

    const int n1_out = axis_output_dim(l1, m_ord[0]);
    const int n2_out = axis_output_dim(l2, m_ord[1]);
    const int n3_out = axis_output_dim(l3, m_ord[2]);
    const int n4_out = axis_output_dim(l4, m_ord[3]);
    const std::array<int, 4> dims_in{na_out, nb_out, nc_out, nd_out};
    const std::array<int, 4> dims_can =
        swap_braket ? std::array<int, 4>{n3_out, n4_out, n1_out, n2_out}
                    : std::array<int, 4>{n1_out, n2_out, n3_out, n4_out};
    reorder_from_canonical_dims(swap_ab, swap_cd, swap_braket, dims_in, dims_can, acc.data(), out);
}

// Per-quartet f-shell PH+MD gate: depends on the quartet's own angular
// momentum rather than basis_lmax, so pure-f L=8 quartets in cc-pVQZ/5Z still
// get their generated PH+MD kernels.
bool use_f_phmd_kernels_for_quartet(
    int basis_lmax, int la, int lb, int lc, int ld)
{
    const int ltotal = la + lb + lc + ld;
    const int q_lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (q_lmax > 3) return false;
    const int ltotal_max = (basis_lmax <= 2) ? 9 : 8;
    return ltotal <= ltotal_max;
}

// Choice between the PH+MD kernels and Rys/general.
// PH+MD handles ssss..dddd, selected f-containing quartets, and supports
// plain Coulomb, 1-pass range-separated Coulomb (erf/erfc/erfx), and general
// isotropic two-body kernels via boys_func_maybe_lr.
bool use_phmd_quartet(const QuartetConfig& config, const std::array<int, 4>& l)
{
    if (std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) > kEngineMaxL) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const bool quartet_has_f_sh = std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) >= 3;
    const bool enable_f_phmd_kernels =
        !quartet_has_f_sh ||
        use_f_phmd_kernels_for_quartet(config.basis_lmax, cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
    return enable_f_phmd_kernels && phmd_has_kernel(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
}

inline bool centers_are_coplanar(
    const std::array<double, 3>& A, const std::array<double, 3>& B,
    const std::array<double, 3>& C, const std::array<double, 3>& D) noexcept
{
    const double ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
    const double vx = D[0] - C[0], vy = D[1] - C[1], vz = D[2] - C[2];
    const double wx = C[0] - A[0], wy = C[1] - A[1], wz = C[2] - A[2];
    const double cx = uy * vz - uz * vy;
    const double cy = uz * vx - ux * vz;
    const double cz = ux * vy - uy * vx;
    const double c2 = cx * cx + cy * cy + cz * cz;
    const double u2 = ux * ux + uy * uy + uz * uz;
    const double v2 = vx * vx + vy * vy + vz * vz;
    if (c2 <= 1.0e-24 * u2 * v2) return true;
    const double w2 = wx * wx + wy * wy + wz * wz;
    const double det = cx * wx + cy * wy + cz * wz;
    return (det * det) <= 1.0e-28 * c2 * (u2 + v2 + w2);
}

// Comparative-advantage (K_bra, K_ket) linear cost-envelope gate between
// PH+MD (including coplanar kernels) and Direct Rys (Global / PH-CYL+SO3)
// for Coulomb-family quartets.
inline bool prefer_phmd_quartet_k(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d)
{
    const int qmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    const int lsum = a.l + b.l + c.l + d.l;
    if (qmax <= 2 && lsum <= 6) [[likely]] return true;

    const std::array<int, 4> l{a.l, b.l, c.l, d.l};
    if (config.kernel != nullptr || config.rys_hrr_only) {
        return use_phmd_quartet(config, l);
    }
    if (qmax > 3) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const int la = cn.l[0], lb = cn.l[1], lc = cn.l[2], ld = cn.l[3];
    if (!phmd_has_kernel(la, lb, lc, ld)) return false;

    const bool coplanar = centers_are_coplanar(a.center, b.center, c.center, d.center);
    const int L = lsum;
    if (L <= 5) {
        if (!coplanar && L == 3 && la == 3 &&
            a.primitives.size() == 1 && b.primitives.size() == 1 &&
            c.primitives.size() == 1 && d.primitives.size() == 1) {
            return false;
        }
        return true;
    }
    if (L == 6) {
        if (coplanar) return true;
        const bool check_l6 =
            (la == 3 && ((lb == 0 && lc == 3 && ld == 0) ||
                         (lb == 1 && lc == 2 && ld == 0) ||
                         (lb == 1 && lc == 1 && ld == 1)));
        if (!check_l6) return true;
    }

    const std::array<const md_eri::Shell*, 4> in{&a, &b, &c, &d};
    const md_eri::Shell* sA = in[static_cast<std::size_t>(cn.pos[0])];
    const md_eri::Shell* sB = in[static_cast<std::size_t>(cn.pos[1])];
    const md_eri::Shell* sC = in[static_cast<std::size_t>(cn.pos[2])];
    const md_eri::Shell* sD = in[static_cast<std::size_t>(cn.pos[3])];

    int k_bra = 0, k_ket = 0;
    if (sA->primitives.size() == 1 && sB->primitives.size() == 1 &&
        sC->primitives.size() == 1 && sD->primitives.size() == 1) {
        k_bra = 1;
        k_ket = 1;
    } else {
        phmd_pool_cache().begin();
        k_bra = static_cast<int>(phmd_pool(*sA, *sB, nullptr, nullptr, config.precision).size());
        if (k_bra == 0) return true;
        k_ket = static_cast<int>(phmd_pool(*sC, *sD, nullptr, nullptr, config.precision).size());
        if (k_ket == 0) return true;
    }

    const bool sym = (la == lc && lb == ld);
    const bool ket_simd_sym = sym && (lb == 0 || la <= 1);
    const int kb_eff = sym ? (ket_simd_sym ? std::min(k_bra, k_ket) : std::max(k_bra, k_ket))
                           : k_bra;
    const int kk_eff = sym ? (ket_simd_sym ? std::max(k_bra, k_ket) : std::min(k_bra, k_ket))
                           : k_ket;

    if (L == 6) {
        return !(kb_eff == 1 && kk_eff <= 4);
    }

    const double bra_blocks =
        (kb_eff == 1) ? 1.35 : static_cast<double>((kb_eff + 3) / 4);
    double c_phmd = 0.0;
    if (L == 7) {
        if (lc + ld == 1) {
            c_phmd = 1500.0 + 650.0 * kk_eff + 800.0 * bra_blocks * kk_eff;
        } else if (ld == 0) {
            c_phmd = 800.0 + 2200.0 * kk_eff + 450.0 * bra_blocks * kk_eff;
        } else {
            c_phmd = 1200.0 + 2900.0 * kk_eff + 550.0 * bra_blocks * kk_eff;
        }
    } else if (L == 8) {
        if (ld == 0 || (la == 3 && lb == 3 && lc == 1 && ld == 1)) {
            c_phmd = 2000.0 + 5200.0 * kk_eff + 1100.0 * bra_blocks * kk_eff;
        } else {
            c_phmd = 3000.0 + 7800.0 * kk_eff + 1400.0 * bra_blocks * kk_eff;
        }
    } else {
        c_phmd = 6000.0 + 34000.0 * kk_eff + 3600.0 * bra_blocks * kk_eff;
    }
    if (coplanar) c_phmd *= 0.45;

    const bool sab = a.l > b.l, scd = c.l > d.l;
    const md_eri::Shell& r1 = sab ? b : a;
    const md_eri::Shell& r2 = sab ? a : b;
    const md_eri::Shell& r3 = scd ? d : c;
    const md_eri::Shell& r4 = scd ? c : d;
    const std::array<ShellAxisMode, 4> m_ord{
        sab ? config.axis_modes[1] : config.axis_modes[0],
        sab ? config.axis_modes[0] : config.axis_modes[1],
        scd ? config.axis_modes[3] : config.axis_modes[2],
        scd ? config.axis_modes[2] : config.axis_modes[3],
    };
    const int k_ab = cn.swap_bk ? k_ket : k_bra;
    const int k_cd = cn.swap_bk ? k_bra : k_ket;
    const int n_op =
        ((config.full_scale != 0.0) ? 1 : 0) +
        ((config.erf_scale != 0.0 && config.omega > 0.0) ? 1 : 0);
    const auto rys_choice = evaluate_rys_direct_cost_envelope(
        r1.l, r2.l, r3.l, r4.l,
        r1.center.data(), r2.center.data(), r3.center.data(), r4.center.data(),
        k_ab, k_cd, m_ord, std::max(1, n_op));

    return c_phmd <= rys_choice.best_cost_ns;
}

// Batched raised/lowered PH+MD evaluation using symmetry-deduplicated pair
// kernels (all 60 deduplicated canonical pairs with L_raised <= 8).
// Canonicalizes ONLY `raised` (`c = canonicalize_phmd(lr)`), maps equal-l
// symmetry slots onto the unique deduplicated slot, and evaluates `lowered`
// in `c.pos`'s exact frame so every (pp|*), (dd|*), (*|pp), (*|dd), etc.
// derivative shares one Boys + PH pass.
bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered)
{
    if (raised.center != lowered.center ||
        raised.primitives.size() != lowered.primitives.size()) {
        return false;
    }
    for (std::size_t p = 0; p < raised.primitives.size(); ++p) {
        if (raised.primitives[p].exponent != lowered.primitives[p].exponent) {
            return false;
        }
    }
    auto sr = base;
    auto sl = base;
    sr[static_cast<std::size_t>(pos)] = &raised;
    sl[static_cast<std::size_t>(pos)] = &lowered;
    const std::array<int, 4> lr{sr[0]->l, sr[1]->l, sr[2]->l, sr[3]->l};
    const std::array<int, 4> ll{sl[0]->l, sl[1]->l, sl[2]->l, sl[3]->l};
    if (!use_phmd_quartet(config, lr)) return false;

    PhmdCanon c = canonicalize_phmd(lr);
    int slot = 0;
    while (c.pos[static_cast<std::size_t>(slot)] != pos) ++slot;

    if (slot >= 2 && c.l[0] == c.l[2] && c.l[1] == c.l[3]) {
        std::swap(c.pos[0], c.pos[2]);
        std::swap(c.pos[1], c.pos[3]);
        slot -= 2;
    }
    if (slot == 1 && c.l[0] == c.l[1]) {
        std::swap(c.pos[0], c.pos[1]);
        slot = 0;
    } else if (slot == 3 && c.l[2] == c.l[3]) {
        std::swap(c.pos[2], c.pos[3]);
        slot = 2;
    }
    if (!phmd_has_pair_kernel(c.l[0], c.l[1], c.l[2], c.l[3], slot)) {
        return false;
    }
    std::array<int, 4> l_low_can = c.l;
    l_low_can[static_cast<std::size_t>(slot)] -= 2;

    phmd_pool_cache().begin();
    const bool on_bra = (slot < 2);
    const int s0 = on_bra ? 0 : 2;
    const int o0 = on_bra ? 2 : 0;
    const auto at = [&](int k) { return static_cast<std::size_t>(c.pos[static_cast<std::size_t>(k)]); };
    const auto pool_r = phmd_pool(*sr[at(s0)], *sr[at(s0 + 1)],
                                  sl[at(s0)], sl[at(s0 + 1)],
                                  config.precision);
    const auto pool_l = phmd_pool(*sl[at(s0)], *sl[at(s0 + 1)],
                                  sr[at(s0)], sr[at(s0 + 1)],
                                  config.precision);
    const auto pool_o = phmd_pool(*base[at(o0)], *base[at(o0 + 1)], nullptr, nullptr,
                                  config.precision);
    if (pool_r.size() != pool_l.size()) return false;
    if (pool_r.empty() || pool_o.empty()) {
        std::size_t sz_r = 1, sz_l = 1;
        for (std::size_t k = 0; k < 4; ++k) {
            sz_r *= static_cast<std::size_t>(axis_output_dim(lr[k], config.axis_modes[k]));
            sz_l *= static_cast<std::size_t>(axis_output_dim(ll[k], config.axis_modes[k]));
        }
        out_raised.assign(sz_r, 0.0);
        out_lowered.assign(sz_l, 0.0);
        return true;
    }

    PhRotation ph;
    compute_ph_rotation(sr[at(0)]->center, sr[at(1)]->center,
                        sr[at(2)]->center, sr[at(3)]->center, ph);
    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated_r = hw.rotated;
    double* const rotated_l = hw.rotated2;
    double* const unrot = hw.unrot;
    {
        PhmdCoreScope core_scope(config);
        dispatch_kernel_d_ph_pair(
            pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
            pool_o.data(), static_cast<int>(pool_o.size()),
            c.l[0], c.l[1], c.l[2], c.l[3], slot, ph, rotated_r, rotated_l);
    }
    const std::array<ShellAxisMode, 4> m_can{
        config.axis_modes[at(0)],
        config.axis_modes[at(1)],
        config.axis_modes[at(2)],
        config.axis_modes[at(3)],
    };
    const bool id_order =
        (c.pos[0] == 0 && c.pos[1] == 1 && c.pos[2] == 2 && c.pos[3] == 3);
    const auto finish = [&](const std::array<int, 4>& l_can_cur,
                            const std::array<int, 4>& l_in_cur,
                            const double* rotated, std::vector<double>& out) {
        const std::array<int, 4> dims_in{
            axis_output_dim(l_in_cur[0], config.axis_modes[0]),
            axis_output_dim(l_in_cur[1], config.axis_modes[1]),
            axis_output_dim(l_in_cur[2], config.axis_modes[2]),
            axis_output_dim(l_in_cur[3], config.axis_modes[3]),
        };
        out.resize(static_cast<std::size_t>(dims_in[0]) * dims_in[1] * dims_in[2] * dims_in[3]);
        if (id_order) {
            apply_ph_transform_to_modes(ph, l_can_cur, m_can, config.prescale, rotated, out.data());
            return;
        }
        apply_ph_transform_to_modes(ph, l_can_cur, m_can, config.prescale, rotated, unrot);
        const std::array<int, 4> dims_can{
            axis_output_dim(l_can_cur[0], m_can[0]),
            axis_output_dim(l_can_cur[1], m_can[1]),
            axis_output_dim(l_can_cur[2], m_can[2]),
            axis_output_dim(l_can_cur[3], m_can[3]),
        };
        reorder_from_pos_dims(c.pos, dims_in, dims_can, unrot, out.data());
    };
    finish(c.l, lr, rotated_r, out_raised);
    finish(l_low_can, ll, rotated_l, out_lowered);
    return true;
}

// ===========================================================================
// Dedicated 1-pass McMurchie-Davidson Hermite evaluator for 2-centre DF
// integrals (P, unit | Q, unit) (BraKet::xs_xs) at deriv_order = 0, 1, 2.
//
// Because each side is a single Gaussian shell (`PA == 0`, `QC == 0`),
// solid-harmonic functions S_lm have pure degree-l Hermite expansions
// (all t+u+v < l terms cancel identically by harmonicity nabla^2 S_lm = 0),
// and nuclear derivatives wrt P or Q act ONLY on R_{t,u,v}(rho, P - Q) as
// +R_{(t,u,v)+delta} (no l+-1 or l+-2 shell shifting!).
// ===========================================================================

inline bool is_unit_shell(const md_eri::Shell& s) noexcept
{
    return s.l == 0 && s.primitives.size() == 1 &&
           s.primitives[0].exponent == 0.0 && s.primitives[0].coefficient == 1.0;
}

struct SingleCenterHermiteShell {
    int dim_out = 1;
    // Unique (t, u, v) slots for two-stage contraction
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sigma_pow;
    };
    std::vector<TuvSlot> tuv_slots;
    // Per-(slot, row) sparse list
    struct RowWeight {
        unsigned short slot;
        unsigned char row;
        double coef;
    };
    std::vector<RowWeight> bra_weights;
    std::vector<RowWeight> ket_weights;
};

const SingleCenterHermiteShell& single_center_hermite_shell(int l, ShellAxisMode mode)
{
    static const auto all_tables = [] {
        std::array<std::array<SingleCenterHermiteShell, 4>, kGeneralMaxL + 1> tbl{};
        double e1d[kGeneralMaxL + 1][kGeneralMaxL + 1]{};
        e1d[0][0] = 1.0;
        for (int i = 0; i < kGeneralMaxL; ++i) {
            for (int t = 0; t <= i + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += e1d[i][t - 1];
                if (t + 1 <= i) val += static_cast<double>(t + 1) * e1d[i][t + 1];
                e1d[i + 1][t] = val;
            }
        }

        const auto& ftab = fused_transform_tables();
        const ShellAxisMode modes[4] = {
            ShellAxisMode::uniform_cartesian,
            ShellAxisMode::xl_cartesian,
            ShellAxisMode::pure_standard,
            ShellAxisMode::pure_gaussian,
        };
        for (int am = 0; am <= kGeneralMaxL; ++am) {
            const int nc = ncart(am);
            std::vector<std::array<int, 3>> comps;
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    comps.push_back({lx, ly, am - lx - ly});
                }
            }
            for (int mi = 0; mi < 4; ++mi) {
                const ShellAxisMode m = modes[mi];
                auto& sh = tbl[static_cast<std::size_t>(am)][static_cast<std::size_t>(mi)];
                sh.dim_out = axis_output_dim(am, m);

                int slot_of_tuv[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
                for (int a = 0; a <= am; ++a)
                    for (int b = 0; b <= am; ++b)
                        for (int c = 0; c <= am; ++c) slot_of_tuv[a][b][c] = -1;

                for (int row = 0; row < sh.dim_out; ++row) {
                    double acc[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1]{};
                    for (int c = 0; c < nc; ++c) {
                        double w = 0.0;
                        if (m == ShellAxisMode::xl_cartesian) {
                            w = (row == c) ? 1.0 : 0.0;
                        } else if (m == ShellAxisMode::uniform_cartesian) {
                            w = (row == c) ? ftab.corr[static_cast<std::size_t>(am)][static_cast<std::size_t>(c)] : 0.0;
                        } else if (m == ShellAxisMode::pure_standard) {
                            w = (am == 0) ? 1.0 : ftab.dense_std[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        } else {
                            w = (am == 0) ? 1.0 : ftab.dense_gauss[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        }
                        if (w == 0.0) continue;
                        const int lx = comps[static_cast<std::size_t>(c)][0];
                        const int ly = comps[static_cast<std::size_t>(c)][1];
                        const int lz = comps[static_cast<std::size_t>(c)][2];
                        for (int t = lx & 1; t <= lx; t += 2) {
                            const double wt = w * e1d[lx][t];
                            for (int u = ly & 1; u <= ly; u += 2) {
                                const double wtu = wt * e1d[ly][u];
                                for (int v = lz & 1; v <= lz; v += 2) {
                                    acc[t][u][v] += wtu * e1d[lz][v];
                                }
                            }
                        }
                    }
                    for (int t = 0; t <= am; ++t) {
                        for (int u = 0; t + u <= am; ++u) {
                            for (int v = 0; t + u + v <= am; ++v) {
                                const double val = acc[t][u][v];
                                if (std::abs(val) < 1.0e-15) continue;
                                const auto sp = static_cast<unsigned char>((am + t + u + v) / 2);
                                int sl = slot_of_tuv[t][u][v];
                                if (sl < 0) {
                                    sl = static_cast<int>(sh.tuv_slots.size());
                                    slot_of_tuv[t][u][v] = sl;
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp});
                                }
                                const double ksign = (((t + u + v) & 1) != 0) ? -1.0 : 1.0;
                                sh.bra_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    val});
                                sh.ket_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    ksign * val});
                            }
                        }
                    }
                }
            }
        }
        return tbl;
    }();
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
}

struct Df2cShiftBlock {
    int dt, du, dv;
    double scale;
    double* dst;
};

void compute_df_2center_blocks(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks)
{
    if (nblocks <= 0) return;
    if (P.l < 0 || P.l > kGeneralMaxL || Q.l < 0 || Q.l > kGeneralMaxL || deriv_order < 0) {
        throw std::length_error(
            "gtoint: 2-center ERI angular momentum out of supported range");
    }
    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;

    for (int b = 0; b < nblocks; ++b) {
        std::fill(blocks[b].dst, blocks[b].dst + out_size, 0.0);
    }

    // Screen primitives individually (matching build_phmd_pool(P, unit)).
    struct Prim1c {
        double exp;
        double inv_exp;
        double half_inv;
        double coef_over_exp;
    };
    Prim1c primP[64], primQ[64];
    std::vector<Prim1c> primP_vec, primQ_vec;
    Prim1c* p_list = primP;
    Prim1c* q_list = primQ;
    int nP = 0, nQ = 0;
    if (P.primitives.size() > 64) { primP_vec.resize(P.primitives.size()); p_list = primP_vec.data(); }
    if (Q.primitives.size() > 64) { primQ_vec.resize(Q.primitives.size()); q_list = primQ_vec.data(); }
    for (const auto& pr : P.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        p_list[nP++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    for (const auto& pr : Q.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        q_list[nQ++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    if (nP == 0 || nQ == 0) return;

    const bool has_kernel = (config.kernel != nullptr);
    const bool has_full = (!has_kernel && config.full_scale != 0.0);
    const bool has_lr = (!has_kernel && config.erf_scale != 0.0 && config.omega > 0.0);
    if (!has_kernel && !has_full && !has_lr) return;

    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double PQ2 = PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2];
    const double omega2 = config.omega * config.omega;

    const int L = P.l + Q.l + deriv_order;
    const int S = L + 1;
    const std::size_t r_size = static_cast<std::size_t>(S) * S * S;
    struct Df2cScratch {
        std::vector<double> r_buf;
        std::vector<double> r_nxt;
        std::vector<double> ket_slot_val;
        std::vector<double> mid_q;
    };
    static thread_local Df2cScratch df_scr;
    if (df_scr.r_buf.size() < r_size) {
        df_scr.r_buf.resize(r_size);
        df_scr.r_nxt.resize(r_size);
    }
    auto r_at = [S](int t, int u, int v) {
        return (t * S + u) * S + v;
    };

    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    if (df_scr.ket_slot_val.size() < static_cast<std::size_t>(nSlotQ)) {
        df_scr.ket_slot_val.resize(static_cast<std::size_t>(nSlotQ));
    }
    if (df_scr.mid_q.size() < static_cast<std::size_t>(nSlotP * dimQ)) {
        df_scr.mid_q.resize(static_cast<std::size_t>(nSlotP * dimQ));
    }
    double* const ket_slot_val = df_scr.ket_slot_val.data();
    double* const mid_ptr = df_scr.mid_q.data();

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        double sigP_pow[kGeneralMaxL + 1];
        sigP_pow[0] = 1.0;
        for (int k = 1; k <= P.l; ++k) sigP_pow[k] = sigP_pow[k - 1] * pp.half_inv;

        for (int iq = 0; iq < nQ; ++iq) {
            const auto& pq = q_list[iq];
            double sigQ_pow[kGeneralMaxL + 1];
            sigQ_pow[0] = 1.0;
            for (int k = 1; k <= Q.l; ++k) sigQ_pow[k] = sigQ_pow[k - 1] * pq.half_inv;

            const double inv_ze = 1.0 / (pp.exp + pq.exp);
            const double rho = pp.exp * pq.exp * inv_ze;
            const double T = rho * PQ2;
            const double base_pref =
                kTwoPi52 * pp.coef_over_exp * pq.coef_over_exp * std::sqrt(inv_ze);

            constexpr int kStackDfL = 24;
            static_assert(2 * kGeneralMaxL + 2 < kStackDfL);
            double G_stack[kStackDfL]{};
            double F_stack[kStackDfL];
            std::vector<double> G_heap, F_heap;
            double* G = G_stack;
            double* F_tmp = F_stack;
            if (L >= kStackDfL) [[unlikely]] {
                G_heap.assign(static_cast<std::size_t>(L + 1), 0.0);
                F_heap.resize(static_cast<std::size_t>(L + 1));
                G = G_heap.data();
                F_tmp = F_heap.data();
            }
            if (has_kernel) {
                kernel_core_integrals(*config.kernel, rho, T, L, G);
            } else {
                if (has_full) {
                    boys_core_integrals(T, L, F_tmp);
                    for (int m = 0; m <= L; ++m) G[m] += config.full_scale * F_tmp[m];
                }
                if (has_lr) {
                    const double theta2 = omega2 / (omega2 + rho);
                    boys_core_integrals(theta2 * T, L, F_tmp);
                    double s = config.erf_scale * std::sqrt(theta2);
                    for (int m = 0; m <= L; ++m) {
                        G[m] += s * F_tmp[m];
                        s *= theta2;
                    }
                }
            }
            double fac = base_pref;
            const double neg2r = -2.0 * rho;
            for (int m = 0; m <= L; ++m) {
                G[m] *= fac;
                fac *= neg2r;
            }

            // Build 3D Hermite R(t, u, v) for t + u + v <= L.
            double* cur = df_scr.r_buf.data();
            double* nxt = df_scr.r_nxt.data();
            cur[0] = G[L];
            for (int n = L - 1; n >= 0; --n) {
                const int ord = L - n;
                nxt[0] = G[n];
                for (int v = 0; v < ord; ++v) {
                    nxt[r_at(0, 0, v + 1)] =
                        PQ[2] * cur[r_at(0, 0, v)] + (v > 0 ? v * cur[r_at(0, 0, v - 1)] : 0.0);
                }
                for (int u = 0; u < ord; ++u) {
                    for (int v = 0; u + v < ord; ++v) {
                        nxt[r_at(0, u + 1, v)] =
                            PQ[1] * cur[r_at(0, u, v)] + (u > 0 ? u * cur[r_at(0, u - 1, v)] : 0.0);
                    }
                }
                for (int t = 0; t < ord; ++t) {
                    for (int u = 0; t + u < ord; ++u) {
                        for (int v = 0; t + u + v < ord; ++v) {
                            nxt[r_at(t + 1, u, v)] =
                                PQ[0] * cur[r_at(t, u, v)] + (t > 0 ? t * cur[r_at(t - 1, u, v)] : 0.0);
                        }
                    }
                }
                std::swap(cur, nxt);
            }

            // Two-stage contraction per shift block:
            //   1) ket_slot -> row_Q for each bra slot sp
            //   2) bra_slot -> (row_P, row_Q)
            for (int b = 0; b < nblocks; ++b) {
                const auto& blk = blocks[b];
                std::memset(mid_ptr, 0, static_cast<std::size_t>(nSlotP * dimQ) * sizeof(double));
                for (int sp = 0; sp < nSlotP; ++sp) {
                    const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                    const double wp = sigP_pow[tp.sigma_pow] * blk.scale;
                    const int bt = tp.t + blk.dt;
                    const int bu = tp.u + blk.du;
                    const int bv = tp.v + blk.dv;
                    for (int sq = 0; sq < nSlotQ; ++sq) {
                        const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                        ket_slot_val[sq] =
                            wp * sigQ_pow[tq.sigma_pow] * cur[r_at(bt + tq.t, bu + tq.u, bv + tq.v)];
                    }
                    double* mrow = mid_ptr + sp * dimQ;
                    for (const auto& kw : shQ.ket_weights) {
                        mrow[kw.row] += kw.coef * ket_slot_val[kw.slot];
                    }
                }
                double* dst = blk.dst;
                for (const auto& bw : shP.bra_weights) {
                    const double c = bw.coef;
                    const double* mrow = mid_ptr + bw.slot * dimQ;
                    double* drow = dst + static_cast<std::size_t>(bw.row) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) {
                        drow[rq] += c * mrow[rq];
                    }
                }
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public (library-internal) entry points.
// ---------------------------------------------------------------------------

PhmdTnScratch& phmd_tn_scratch() noexcept
{
    static thread_local PhmdTnScratch scratch;
    return scratch;
}

void compute_cartesian_quartet(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    if (is_unit_shell(b) && is_unit_shell(d) && !is_unit_shell(a) && !is_unit_shell(c)) {
        const Df2cShiftBlock blk{0, 0, 0, config.prescale, out};
        compute_df_2center_blocks(config, a, c, 0, &blk, 1);
        return;
    }
    const std::array<int, 4> l_arr{a.l, b.l, c.l, d.l};
    if (prefer_phmd_quartet_k(config, a, b, c, d)) {
        compute_quartet_phmd_d(config, a, b, c, d, out);
        return;
    }
    const std::size_t n_cart =
        static_cast<std::size_t>(ncart(a.l)) * ncart(b.l) * ncart(c.l) * ncart(d.l);
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(a.l, config.axis_modes[0])) *
        axis_output_dim(b.l, config.axis_modes[1]) *
        axis_output_dim(c.l, config.axis_modes[2]) *
        axis_output_dim(d.l, config.axis_modes[3]);
    const bool all_uniform =
        config.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[2] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[3] == ShellAxisMode::uniform_cartesian;

    if (config.kernel != nullptr) {
        if (all_uniform && config.prescale == 1.0) {
            compute_quartet_general(*config.kernel, config.precision, a, b, c, d, out);
            return;
        }
        static thread_local std::vector<double> gen_buf;
        gen_buf.resize(n_cart);
        compute_quartet_general(*config.kernel, config.precision, a, b, c, d, gen_buf.data());
        convert_uniform_cart_quartet_to_modes(
            l_arr, config.axis_modes, config.prescale, gen_buf.data(), out);
        return;
    }
    if (std::max(std::max(a.l, b.l), std::max(c.l, d.l)) > kEngineMaxL) {
        // beyond the optimized kernels: the same operator on the general path
        static thread_local TwoBodyKernel coulomb_kernel;
        coulomb_kernel.terms.clear();
        if (config.full_scale != 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::coulomb, config.full_scale, 0.0});
        }
        if (config.erf_scale != 0.0 && config.omega != 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::erf_coulomb, config.erf_scale, config.omega});
        }
        if (all_uniform && config.prescale == 1.0) {
            compute_quartet_general(coulomb_kernel, config.precision, a, b, c, d, out);
            return;
        }
        static thread_local std::vector<double> gen_buf;
        gen_buf.resize(n_cart);
        compute_quartet_general(coulomb_kernel, config.precision, a, b, c, d, gen_buf.data());
        convert_uniform_cart_quartet_to_modes(
            l_arr, config.axis_modes, config.prescale, gen_buf.data(), out);
        return;
    }
    (void)n_out;
    compute_quartet_rys(config, a, b, c, d, out);
}

const double* cartesian_component_corrections(int l)
{
    static const auto table = [] {
        std::array<std::array<double, md_eri::kMaxShellCartesian>, kGeneralMaxL + 1> t{};
        // (2n - 1)!!
        const auto odd_factorial = [](int n) {
            double f = 1.0;
            for (int k = 2 * n - 1; k > 1; k -= 2) f *= k;
            return f;
        };
        for (int ll = 0; ll < static_cast<int>(t.size()); ++ll) {
            std::size_t idx = 0;
            for (int lx = ll; lx >= 0; --lx) {
                for (int ly = ll - lx; ly >= 0; --ly) {
                    const int lz = ll - lx - ly;
                    double corr = 1.0;
                    if (ll > md_eri::kMaxAngularMomentum) {
                        // beyond cart_comp_corr's factorial table: the same
                        // ratio from double factorials
                        corr = std::sqrt(odd_factorial(ll) / (odd_factorial(lx) * odd_factorial(ly) *
                                                              odd_factorial(lz)));
                    } else if (ll >= 2) {
                        corr = cart_comp_corr(lx, ly, lz);
                    }
                    t[static_cast<std::size_t>(ll)][idx++] = corr;
                }
            }
        }
        return t;
    }();
    if (l < 0 || l > kGeneralMaxL) {
        throw std::out_of_range("gtoint: Cartesian corrections requested for unsupported l");
    }
    return table[static_cast<std::size_t>(l)].data();
}

// ---------------------------------------------------------------------------
// Shift-and-fold derivatives.
// ---------------------------------------------------------------------------

namespace {

std::array<int, 4> quartet_output_dims(
    const std::array<const md_eri::Shell*, 4>& shells,
    const std::array<ShellAxisMode, 4>& modes)
{
    return {
        axis_output_dim(shells[0]->l, modes[0]),
        axis_output_dim(shells[1]->l, modes[1]),
        axis_output_dim(shells[2]->l, modes[2]),
        axis_output_dim(shells[3]->l, modes[3]),
    };
}

std::size_t dims_size(const std::array<int, 4>& dims)
{
    return static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
}

// Strides of a row-major (a,b,c,d) tensor.
std::array<std::size_t, 4> dims_strides(const std::array<int, 4>& dims)
{
    return {static_cast<std::size_t>(dims[1]) * dims[2] * dims[3],
            static_cast<std::size_t>(dims[2]) * dims[3],
            static_cast<std::size_t>(dims[3]),
            1};
}

// Evaluate the ordinary (non-derivative) quartet over `shells` into `out`.
void compute_shifted_quartet(
    const QuartetConfig& config,
    std::array<const md_eri::Shell*, 4> shells,
    std::vector<double>& out)
{
    const auto dims = quartet_output_dims(shells, config.axis_modes);
    out.resize(dims_size(dims));
    compute_cartesian_quartet(
        config, *shells[0], *shells[1], *shells[2], *shells[3], out.data());
}

// accumulate_folded_shifted_components: add
//   scale(src) * shifted[..., shifted_component(src), ...]
// to every element of `derivative` whose component at `center` is src.
void accumulate_folded_shifted_components(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int center,
    const DerivativeShiftMap& term)
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const int nsource = derivative_dims[static_cast<std::size_t>(center)];
    // Outer index space: all positions except `center`.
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

// accumulate_second_derivative_term: fold a doubly shifted quartet into
// d^2/(dX_i dY_j).  The component maps of X and Y are resolved once and the
// remaining positions are traversed with fixed strides.
void accumulate_second_derivative_term(
    double* __restrict__ derivative,
    const std::array<int, 4>& derivative_dims,
    const double* __restrict__ shifted,
    const std::array<int, 4>& shifted_dims,
    int first_center,
    const DerivativeShiftMap& first_term,
    int second_center,
    const DerivativeShiftMap& second_term)
{
    const auto dst_stride = dims_strides(derivative_dims);
    const auto src_stride = dims_strides(shifted_dims);
    const auto X = static_cast<std::size_t>(first_center);
    const auto Y = static_cast<std::size_t>(second_center);

    // positions not involved in the derivative
    std::array<std::size_t, 3> rest{};
    int nrest = 0;
    for (std::size_t pos = 0; pos < 4; ++pos) {
        if (pos != X && pos != Y) rest[static_cast<std::size_t>(nrest++)] = pos;
    }
    // inner traversal over the remaining positions (padded to 3 with size 1)
    std::array<int, 3> n{1, 1, 1};
    std::array<std::size_t, 3> ds{0, 0, 0}, ss{0, 0, 0};
    for (int k = 0; k < nrest; ++k) {
        const auto pos = rest[static_cast<std::size_t>(k)];
        n[static_cast<std::size_t>(k)] = derivative_dims[pos];
        ds[static_cast<std::size_t>(k)] = dst_stride[pos];
        ss[static_cast<std::size_t>(k)] = src_stride[pos];
    }
    auto inner = [&](std::size_t dbase, std::size_t sbase, double scale) {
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
        // composite map: source -> first shift -> second shift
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
    const DerivativeShiftSource& source, int variant)
{
    const DerivativeShiftMap& term = variant == 0 ? source.raised : source.lowered;
    return term.present ? &term : nullptr;
}

inline void make_shifted_shell(const md_eri::Shell& src, int variant, md_eri::Shell& out)
{
    make_derivative_shifted_shell(
        src, 1, src.l + (variant == 0 ? 1 : -1), out, /*update_uid=*/true);
}

inline void hadd4_simd_add_to_dst(
    const Simd& s0, const Simd& s1, const Simd& s2, const Simd& s3,
    double* __restrict__ dst) noexcept
{
#if defined(GTOINT_HAVE_AVX)
    const __m256d ab01 = _mm256_hadd_pd(m256d_from_simd(s0), m256d_from_simd(s1));
    const __m256d cd23 = _mm256_hadd_pd(m256d_from_simd(s2), m256d_from_simd(s3));
    const __m256d sums = _mm256_add_pd(
        _mm256_permute2f128_pd(ab01, cd23, 0x20),
        _mm256_permute2f128_pd(ab01, cd23, 0x31));
    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), sums));
#else
    dst[0] += hsum(s0);
    dst[1] += hsum(s1);
    dst[2] += hsum(s2);
    dst[3] += hsum(s3);
#endif
}

// 1-pass 4-root SIMD Direct Rys first-derivative evaluator: shares Rys
// roots/weights and 1D recurrences across all active centres and (x, y, z)
// axes, directly contracting at the unshifted (la, lb, lc, ld) xl_cartesian
// dimension before fused spherical/Cartesian transformation.
bool compute_rys_quartet_deriv1_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 1;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int ai = 0; ai < nact; ++ai) {
            const int c = act_centers[ai];
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
        }
        return true;
    }

    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const int nAB = na * nb, nCD = nc * nd;
    const std::size_t n_cart = static_cast<std::size_t>(nAB) * nCD;

    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;
    const std::size_t ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    const int ext_step[4] = {
        1,
        la_e + 1,
        (mmax_e + 1) * (la_e + 1),
        (lc_e + 1) * (mmax_e + 1) * (la_e + 1),
    };

    const int ab_stride = (lb + 1) * (la + 1);
    const int n1d = (ld + 1) * (lc + 1) * ab_stride;
    constexpr int kRysDim = rys::L_MAX + 1;
    constexpr int kMax1D = kRysDim * kRysDim * kRysDim * kRysDim;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
                    ext_of_base[idx] =
                        p3 * ext_step[3] + p2 * ext_step[2] + p1 * ext_step[1] + p0;
                    pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    constexpr int kMaxPairCart = rys::ncart(rys::L_MAX) * rys::ncart(rys::L_MAX);
    unsigned short ab_x[kMaxPairCart], ab_y[kMaxPairCart], ab_z[kMaxPairCart];
    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * nb + ib;
            ab_x[ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            ab_y[ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            ab_z[ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    unsigned short cd_x[kMaxPairCart], cd_y[kMaxPairCart], cd_z[kMaxPairCart];
    for (int ic = 0; ic < nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * nd + id;
            cd_x[cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            cd_y[cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            cd_z[cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
    }

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& bra_prep = direct_rys_bra_buffer();
    auto& ket_prep = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, bra_prep);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, ket_prep);

    auto& ext_x = direct_rys_axis_x_buffer();
    auto& ext_y = direct_rys_axis_y_buffer();
    auto& ext_z = direct_rys_axis_z_buffer();
    ext_x.resize(ext_axis_size);
    ext_y.resize(ext_axis_size);
    ext_z.resize(ext_axis_size);

    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(3 + 3 * nact) * n1d);
    Simd* B_slice[3] = {
        slice_buf.data() + 0 * n1d,
        slice_buf.data() + 1 * n1d,
        slice_buf.data() + 2 * n1d,
    };
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] =
                slice_buf.data() + static_cast<std::size_t>(3 + 3 * ai + ax) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(3 * nact) * n_cart, 0.0);

    const int nroots = (lsum + 1) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const Simd zero(0.0);
    const int n_bra = static_cast<int>(bra_prep.size());
    const int n_ket = static_cast<int>(ket_prep.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = bra_prep[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = ket_prep[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = config.full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = config.erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], ext_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], ext_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], ext_z.data());

                const Simd* ext_ptrs[3] = {ext_x.data(), ext_y.data(), ext_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = ext_step[c];
                        const double two_a = 2.0 * alpha[c];
                        const unsigned char* __restrict__ pw = pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up - static_cast<double>(p) * ie[e - step]) : up;
                        }
                    }
                    (void)zero;
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int bx_off = ab_x[ab];
                    const int by_off = ab_y[ab];
                    const int bz_off = ab_z[ab];
                    const Simd* __restrict__ bx_p = B_slice[0] + bx_off;
                    const Simd* __restrict__ by_p = B_slice[1] + by_off;
                    const Simd* __restrict__ bz_p = B_slice[2] + bz_off;
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        const auto kx0 = cd_x[cd + 0], ky0 = cd_y[cd + 0], kz0 = cd_z[cd + 0];
                        const auto kx1 = cd_x[cd + 1], ky1 = cd_y[cd + 1], kz1 = cd_z[cd + 1];
                        const auto kx2 = cd_x[cd + 2], ky2 = cd_y[cd + 2], kz2 = cd_z[cd + 2];
                        const auto kx3 = cd_x[cd + 3], ky3 = cd_y[cd + 3], kz3 = cd_z[cd + 3];

                        const Simd yz0 = by_p[ky0] * bz_p[kz0];
                        const Simd yz1 = by_p[ky1] * bz_p[kz1];
                        const Simd yz2 = by_p[ky2] * bz_p[kz2];
                        const Simd yz3 = by_p[ky3] * bz_p[kz3];

                        const Simd xz0 = bx_p[kx0] * bz_p[kz0];
                        const Simd xz1 = bx_p[kx1] * bz_p[kz1];
                        const Simd xz2 = bx_p[kx2] * bz_p[kz2];
                        const Simd xz3 = bx_p[kx3] * bz_p[kz3];

                        const Simd xy0 = bx_p[kx0] * by_p[ky0];
                        const Simd xy1 = bx_p[kx1] * by_p[ky1];
                        const Simd xy2 = bx_p[kx2] * by_p[ky2];
                        const Simd xy3 = bx_p[kx3] * by_p[ky3];

                        for (int ai = 0; ai < nact; ++ai) {
                            const Simd* __restrict__ d1x = D1_slice[ai][0] + bx_off;
                            const Simd* __restrict__ d1y = D1_slice[ai][1] + by_off;
                            const Simd* __restrict__ d1z = D1_slice[ai][2] + bz_off;
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            hadd4_simd_add_to_dst(
                                d1x[kx0] * yz0, d1x[kx1] * yz1, d1x[kx2] * yz2, d1x[kx3] * yz3,
                                dst_base);
                            hadd4_simd_add_to_dst(
                                d1y[ky0] * xz0, d1y[ky1] * xz1, d1y[ky2] * xz2, d1y[ky3] * xz3,
                                dst_base + n_cart);
                            hadd4_simd_add_to_dst(
                                d1z[kz0] * xy0, d1z[kz1] * xy1, d1z[kz2] * xy2, d1z[kz3] * xy3,
                                dst_base + 2 * n_cart);
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const auto kx = cd_x[cd], ky = cd_y[cd], kz = cd_z[cd];
                        const Simd yz = by_p[ky] * bz_p[kz];
                        const Simd xz = bx_p[kx] * bz_p[kz];
                        const Simd xy = bx_p[kx] * by_p[ky];
                        for (int ai = 0; ai < nact; ++ai) {
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            dst_base[0] += hsum(D1_slice[ai][0][bx_off + kx] * yz);
                            dst_base[n_cart] += hsum(D1_slice[ai][1][by_off + ky] * xz);
                            dst_base[2 * n_cart] += hsum(D1_slice[ai][2][bz_off + kz] * xy);
                        }
                    }
                }
            }
        }
    }

    for (int ai = 0; ai < nact; ++ai) {
        const int c = act_centers[ai];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * c + ax)];
            if (dst == nullptr) continue;
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                cart_acc.data() + static_cast<std::size_t>(3 * ai + ax) * n_cart, dst);
        }
    }
    return true;
}

// 1-pass 4-root SIMD Direct Rys second-derivative (Hessian) evaluator.
bool compute_rys_quartet_deriv2_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int ai_of_center[4] = {-1, -1, -1, -1};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            ai_of_center[c] = nact;
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 2;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 2 > rys::LSUM_MAX) return false;

    struct BlockSpec {
        int ai;
        int ax_i;
        int aj;
        int ax_j;
        int pair_slot;
        double* out_ptr;
    };
    int pair_slot_table[4][4]{};
    int npair = 0;
    for (int a = 0; a < nact; ++a) {
        for (int b = a + 1; b < nact; ++b) {
            pair_slot_table[a][b] = npair++;
        }
    }
    BlockSpec blocks[78]{};
    int nblocks = 0;
    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            const int ai = ai_of_center[X];
            const int aj = ai_of_center[Y];
            const int ps = same ? -1 : pair_slot_table[ai][aj];
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* p = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (p == nullptr) continue;
                    blocks[nblocks++] = {ai, i, aj, j, ps, p};
                }
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(blocks[b].out_ptr, blocks[b].out_ptr + out_size, 0.0);
        }
        return true;
    }

    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const int nAB = na * nb, nCD = nc * nd;
    const std::size_t n_cart = static_cast<std::size_t>(nAB) * nCD;

    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;
    const std::size_t ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    const int ext_step[4] = {
        1,
        la_e + 1,
        (mmax_e + 1) * (la_e + 1),
        (lc_e + 1) * (mmax_e + 1) * (la_e + 1),
    };

    const int ab_stride = (lb + 1) * (la + 1);
    const int n1d = (ld + 1) * (lc + 1) * ab_stride;
    constexpr int kRysDim = rys::L_MAX + 1;
    constexpr int kMax1D = kRysDim * kRysDim * kRysDim * kRysDim;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
                    ext_of_base[idx] =
                        p3 * ext_step[3] + p2 * ext_step[2] + p1 * ext_step[1] + p0;
                    pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    constexpr int kMaxPairCart = rys::ncart(rys::L_MAX) * rys::ncart(rys::L_MAX);
    unsigned short ab_ax[3][kMaxPairCart];
    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * nb + ib;
            ab_ax[0][ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            ab_ax[1][ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            ab_ax[2][ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    unsigned short cd_ax[3][kMaxPairCart];
    for (int ic = 0; ic < nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * nd + id;
            cd_ax[0][cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            cd_ax[1][cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            cd_ax[2][cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
    }

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& bra_prep = direct_rys_bra_buffer();
    auto& ket_prep = direct_rys_ket_buffer();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, bra_prep);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, ket_prep);

    auto& ext_x = direct_rys_axis_x_buffer();
    auto& ext_y = direct_rys_axis_y_buffer();
    auto& ext_z = direct_rys_axis_z_buffer();
    ext_x.resize(ext_axis_size);
    ext_y.resize(ext_axis_size);
    ext_z.resize(ext_axis_size);

    const int n_slices = 3 + 3 * nact + 3 * nact + 3 * npair;
    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(n_slices) * n1d);
    int sl_cur = 0;
    Simd* B_slice[3]{};
    for (int ax = 0; ax < 3; ++ax) B_slice[ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_same_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_same_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_pair_slice[6][3]{};
    for (int ps = 0; ps < npair; ++ps) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_pair_slice[ps][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(nblocks) * n_cart, 0.0);

    const int nroots = (lsum + 2) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(bra_prep.size());
    const int n_ket = static_cast<int>(ket_prep.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = bra_prep[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = ket_prep[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            int total_roots = 0;
            if (has_full) {
                rys::roots_weights(nroots, T, all_t2 + total_roots, all_prefW + total_roots);
                const double fp = config.full_scale * base_pref;
                for (int r = 0; r < nroots; ++r) all_prefW[total_roots + r] *= fp;
                total_roots += nroots;
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                rys::roots_weights(nroots, theta2 * T, all_t2 + total_roots, all_prefW + total_roots);
                const double lp = config.erf_scale * std::sqrt(theta2) * base_pref;
                for (int r = 0; r < nroots; ++r) {
                    all_t2[total_roots + r] *= theta2;
                    all_prefW[total_roots + r] *= lp;
                }
                total_roots += nroots;
            }
            const int nbatches = (total_roots + 3) / 4;
            for (int r = total_roots; r < nbatches * 4; ++r) {
                all_t2[r] = 0.0;
                all_prefW[r] = 0.0;
            }

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], ext_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], ext_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], ext_z.data());

                const Simd* ext_ptrs[3] = {ext_x.data(), ext_y.data(), ext_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = ext_step[c];
                        const double a_c = alpha[c];
                        const double two_a = 2.0 * a_c;
                        const double four_a2 = 4.0 * a_c * a_c;
                        const unsigned char* __restrict__ pw = pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        Simd* __restrict__ d2 = D2_same_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up1 = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up1 - static_cast<double>(p) * ie[e - step]) : up1;
                            Simd v2 = four_a2 * ie[e + 2 * step] -
                                      (two_a * static_cast<double>(2 * p + 1)) * ie[e];
                            if (p >= 2) {
                                v2 += static_cast<double>(p * (p - 1)) * ie[e - 2 * step];
                            }
                            d2[idx] = v2;
                        }
                    }
                    int ps = 0;
                    for (int ai = 0; ai < nact; ++ai) {
                        for (int aj = ai + 1; aj < nact; ++aj, ++ps) {
                            const int cX = act_centers[ai];
                            const int cY = act_centers[aj];
                            const int sX = ext_step[cX];
                            const int sY = ext_step[cY];
                            const double two_aX = 2.0 * alpha[cX];
                            const double two_aY = 2.0 * alpha[cY];
                            const double four_aXY = two_aX * two_aY;
                            const unsigned char* __restrict__ pwX = pow_of_base[cX];
                            const unsigned char* __restrict__ pwY = pow_of_base[cY];
                            Simd* __restrict__ d2p = D2_pair_slice[ps][ax];
                            for (int idx = 0; idx < n1d; ++idx) {
                                const int e = ext_of_base[idx];
                                const int pX = pwX[idx];
                                const int pY = pwY[idx];
                                Simd v = four_aXY * ie[e + sX + sY];
                                if (pY > 0) v -= (two_aX * static_cast<double>(pY)) * ie[e + sX - sY];
                                if (pX > 0) v -= (two_aY * static_cast<double>(pX)) * ie[e - sX + sY];
                                if (pX > 0 && pY > 0) {
                                    v += static_cast<double>(pX * pY) * ie[e - sX - sY];
                                }
                                d2p[idx] = v;
                            }
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int b_off[3] = {ab_ax[0][ab], ab_ax[1][ab], ab_ax[2][ab]};
                    const Simd* __restrict__ bx_p = B_slice[0] + b_off[0];
                    const Simd* __restrict__ by_p = B_slice[1] + b_off[1];
                    const Simd* __restrict__ bz_p = B_slice[2] + b_off[2];
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        unsigned short k_off[3][4];
                        for (int ax = 0; ax < 3; ++ax) {
                            for (int u = 0; u < 4; ++u) k_off[ax][u] = cd_ax[ax][cd + u];
                        }
                        const Simd bv[3][4] = {
                            {bx_p[k_off[0][0]], bx_p[k_off[0][1]], bx_p[k_off[0][2]], bx_p[k_off[0][3]]},
                            {by_p[k_off[1][0]], by_p[k_off[1][1]], by_p[k_off[1][2]], by_p[k_off[1][3]]},
                            {bz_p[k_off[2][0]], bz_p[k_off[2][1]], bz_p[k_off[2][2]], bz_p[k_off[2][3]]},
                        };
                        const Simd pair_b[3][4] = {
                            {bv[1][0] * bv[2][0], bv[1][1] * bv[2][1], bv[1][2] * bv[2][2], bv[1][3] * bv[2][3]},
                            {bv[0][0] * bv[2][0], bv[0][1] * bv[2][1], bv[0][2] * bv[2][2], bv[0][3] * bv[2][3]},
                            {bv[0][0] * bv[1][0], bv[0][1] * bv[1][1], bv[0][2] * bv[1][2], bv[0][3] * bv[1][3]},
                        };

                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                hadd4_simd_add_to_dst(
                                    d2[k_off[mu][0]] * pair_b[mu][0],
                                    d2[k_off[mu][1]] * pair_b[mu][1],
                                    d2[k_off[mu][2]] * pair_b[mu][2],
                                    d2[k_off[mu][3]] * pair_b[mu][3], dst);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                const Simd* __restrict__ d1i = D1_slice[sp.ai][ax_i] + b_off[ax_i];
                                const Simd* __restrict__ d1j = D1_slice[sp.aj][ax_j] + b_off[ax_j];
                                hadd4_simd_add_to_dst(
                                    (d1i[k_off[ax_i][0]] * d1j[k_off[ax_j][0]]) * bv[ax_o][0],
                                    (d1i[k_off[ax_i][1]] * d1j[k_off[ax_j][1]]) * bv[ax_o][1],
                                    (d1i[k_off[ax_i][2]] * d1j[k_off[ax_j][2]]) * bv[ax_o][2],
                                    (d1i[k_off[ax_i][3]] * d1j[k_off[ax_j][3]]) * bv[ax_o][3], dst);
                            }
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const unsigned short k_off[3] = {cd_ax[0][cd], cd_ax[1][cd], cd_ax[2][cd]};
                        const Simd bv[3] = {bx_p[k_off[0]], by_p[k_off[1]], bz_p[k_off[2]]};
                        const Simd pair_b[3] = {bv[1] * bv[2], bv[0] * bv[2], bv[0] * bv[1]};
                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                *dst += hsum(d2[k_off[mu]] * pair_b[mu]);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                *dst += hsum(
                                    (D1_slice[sp.ai][ax_i][b_off[ax_i] + k_off[ax_i]] *
                                     D1_slice[sp.aj][ax_j][b_off[ax_j] + k_off[ax_j]]) * bv[ax_o]);
                            }
                        }
                    }
                }
            }
        }
    }

    for (int blk = 0; blk < nblocks; ++blk) {
        apply_global_xl_transform_to_modes(
            l_arr, config.axis_modes, config.prescale,
            cart_acc.data() + static_cast<std::size_t>(blk) * n_cart,
            blocks[blk].out_ptr);
    }
    return true;
}

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 1 : 0);
    }
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv1_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(12 * out_size);
    std::array<double*, 12> ord_out{};
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            if (out[static_cast<std::size_t>(3 * p + ax)] != nullptr) {
                ord_out[static_cast<std::size_t>(3 * k + ax)] =
                    ord_buf.data() + static_cast<std::size_t>(3 * k + ax) * out_size;
            }
        }
    }
    if (!compute_rys_quartet_deriv1_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * p + ax)];
            const double* src = ord_out[static_cast<std::size_t>(3 * k + ax)];
            if (dst != nullptr && src != nullptr) {
                reorder_from_pos_dims(pos, out_dims, ord_dims, src, dst);
            }
        }
    }
    return true;
}

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 2 : 0);
    }
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv2_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    int slot_of_in[4]{};
    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        slot_of_in[p] = k;
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    struct MapPair {
        const double* src;
        double* dst;
    };
    MapPair maps[78]{};
    int nmaps = 0;
    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(78 * out_size);
    std::array<double*, 144> ord_out{};

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (dst == nullptr) continue;
                    int po = 3 * slot_of_in[X] + i;
                    int qo = 3 * slot_of_in[Y] + j;
                    if (po > qo) std::swap(po, qo);
                    double* buf = ord_buf.data() + static_cast<std::size_t>(nmaps) * out_size;
                    ord_out[static_cast<std::size_t>(po * 12 + qo)] = buf;
                    maps[nmaps++] = {buf, dst};
                }
            }
        }
    }
    if (!compute_rys_quartet_deriv2_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int m = 0; m < nmaps; ++m) {
        reorder_from_pos_dims(pos, out_dims, ord_dims, maps[m].src, maps[m].dst);
    }
    return true;
}

}  // namespace

void compute_cartesian_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out)
{
    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 1 > kGeneralMaxL) {
            throw std::length_error(
                "gtoint: ERI derivative of angular momentum " + std::to_string(shell.l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (center_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[6]{};
        int nb = 0;
        for (int c : {0, 2}) {
            if ((center_mask & (1u << c)) == 0) continue;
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

    unsigned remaining_mask = center_mask;
    if (!config.rys_hrr_only && config.kernel == nullptr && remaining_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        const int base_lsum = base_l[0] + base_l[1] + base_l[2] + base_l[3];
        const std::size_t k4_bound =
            shells[0]->primitives.size() * shells[1]->primitives.size() *
            shells[2]->primitives.size() * shells[3]->primitives.size();
        if (base_lsum >= 7 && k4_bound <= 4u &&
            !centers_are_coplanar(shells[0]->center, shells[1]->center,
                                  shells[2]->center, shells[3]->center)) {
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, remaining_mask, 4u, out)) {
                return;
            }
        }
        unsigned non_phmd_mask = 0;
        for (int c = 0; c < 4; ++c) {
            if ((remaining_mask & (1u << c)) == 0) continue;
            auto lr = base_l;
            lr[static_cast<std::size_t>(c)] += 1;
            bool ok = use_phmd_quartet(config, lr);
            if (ok && base_l[static_cast<std::size_t>(c)] > 0) {
                auto ll = base_l;
                ll[static_cast<std::size_t>(c)] -= 1;
                ok = use_phmd_quartet(config, ll);
            }
            if (!ok) non_phmd_mask |= (1u << c);
        }
        if (non_phmd_mask != 0) {
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, remaining_mask, 16u, out)) {
                return;
            }
            if (compute_rys_quartet_deriv1_direct(
                    config, shells, non_phmd_mask, 1024u, out)) {
                remaining_mask &= ~non_phmd_mask;
                if (remaining_mask == 0) return;
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::array<md_eri::Shell, 2> shifted_shell;
    static thread_local std::array<std::vector<double>, 3> work_deriv;

    // The raised / lowered shells are axis independent, so each of them is
    // evaluated once (with the 3 undifferentiated axes already transformed to
    // their final `axis_modes`) and folded into x, y and z.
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
            if (direct_out) {
                dst_axes[static_cast<std::size_t>(axis)] =
                    out[static_cast<std::size_t>(3 * center + axis)];
                std::fill(dst_axes[static_cast<std::size_t>(axis)],
                          dst_axes[static_cast<std::size_t>(axis)] + work_size, 0.0);
            } else {
                work_deriv[static_cast<std::size_t>(axis)].assign(work_size, 0.0);
                dst_axes[static_cast<std::size_t>(axis)] =
                    work_deriv[static_cast<std::size_t>(axis)].data();
            }
        }

        const int nvariant = (shell.l == 0) ? 1 : 2;  // no lowered s shell
        for (int variant = 0; variant < nvariant; ++variant) {
            make_shifted_shell(shell, variant, shifted_shell[static_cast<std::size_t>(variant)]);
        }
        const bool batched =
            nvariant == 2 &&
            compute_phmd_raised_lowered(sub_cfg, shells, center, shifted_shell[0],
                                        shifted_shell[1], shifted[0], shifted[1]);
        for (int variant = 0; variant < nvariant; ++variant) {
            const auto v = static_cast<std::size_t>(variant);
            auto shifted_shells = shells;
            shifted_shells[c_idx] = &shifted_shell[v];
            if (!batched) compute_shifted_quartet(sub_cfg, shifted_shells, shifted[v]);
            const auto shifted_dims = quartet_output_dims(shifted_shells, sub_cfg.axis_modes);
            for (int axis = 0; axis < 3; ++axis) {
                const auto* term = shift_term(derivative_shift_tables(shell.l, axis), variant);
                if (term == nullptr) continue;
                accumulate_folded_shifted_components(
                    dst_axes[static_cast<std::size_t>(axis)], work_dims,
                    shifted[v].data(), shifted_dims, center, *term);
            }
        }

        if (!direct_out) {
            int outer = 1, inner = 1;
            for (int a = 0; a < center; ++a) outer *= out_dims[static_cast<std::size_t>(a)];
            for (int a = center + 1; a < 4; ++a) inner *= out_dims[static_cast<std::size_t>(a)];
            for (int axis = 0; axis < 3; ++axis) {
                transform_uniform_cart_single_axis(
                    dst_axes[static_cast<std::size_t>(axis)],
                    out[static_cast<std::size_t>(3 * center + axis)],
                    outer, shell.l, inner, center_mode, config.prescale);
            }
        }
    }
}

void compute_cartesian_quartet_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 144>& out)
{
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    static thread_local std::array<std::vector<double>, 2> shifted;
    static thread_local std::vector<double> mixed;
    static thread_local std::array<std::vector<double>, 9> work_blocks;
    static thread_local std::vector<double> mid_block;
    // first_shell[c][v]: shell c raised (v = 0) / lowered (v = 1)
    static thread_local std::array<std::array<md_eri::Shell, 2>, 4> first_shell;
    // second shift (raised / lowered) of a first-shifted shell, same centre
    static thread_local std::array<md_eri::Shell, 2> second_shell;

    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        if (shell.l + 2 > kGeneralMaxL) {
            throw std::length_error(
                "gtoint: ERI second derivative of angular momentum " +
                std::to_string(shell.l) + " requires l+2 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    if (is_unit_shell(*shells[1]) && is_unit_shell(*shells[3]) &&
        !is_unit_shell(*shells[0]) && !is_unit_shell(*shells[2]) &&
        (center_mask & 0b1010u) == 0u) {
        Df2cShiftBlock blocks[21]{};
        int nb = 0;
        for (int X : {0, 2}) {
            if ((center_mask & (1u << X)) == 0) continue;
            for (int Y : {0, 2}) {
                if (Y < X || (center_mask & (1u << Y)) == 0) continue;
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

    if (!config.rys_hrr_only && config.kernel == nullptr && center_mask != 0) {
        const std::array<int, 4> base_l{
            shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        bool any_non_phmd = false;
        bool all_non_phmd = true;
        for (int X = 0; X < 4; ++X) {
            if ((center_mask & (1u << X)) == 0) continue;
            for (int Y = X; Y < 4; ++Y) {
                if ((center_mask & (1u << Y)) == 0) continue;
                auto lrr = base_l;
                lrr[static_cast<std::size_t>(X)] += 1;
                lrr[static_cast<std::size_t>(Y)] += 1;
                if (!use_phmd_quartet(config, lrr)) {
                    any_non_phmd = true;
                } else {
                    all_non_phmd = false;
                }
            }
        }
        if (any_non_phmd) {
            const std::size_t k4_limit = all_non_phmd ? 64u : 16u;
            if (compute_rys_quartet_deriv2_direct(
                    config, shells, center_mask, k4_limit, out)) {
                return;
            }
        }
    }

    for (int center = 0; center < 4; ++center) {
        if ((center_mask & (1u << center)) == 0) continue;
        const md_eri::Shell& shell = *shells[static_cast<std::size_t>(center)];
        for (int v = 0; v < 2; ++v) {
            if (v == 1 && shell.l == 0) continue;
            make_shifted_shell(shell, v, first_shell[static_cast<std::size_t>(center)][static_cast<std::size_t>(v)]);
        }
    }

    // First shift at X (axis i), then shift the resulting quartet at Y
    // (axis j).  Undifferentiated axes are transformed directly to `axis_modes`
    // inside the shifted quartet evaluations, and only X (and Y when Y != X)
    // are converted after folding.
    for (int X = 0; X < 4; ++X) {
        if ((center_mask & (1u << X)) == 0) continue;
        const auto Xs = static_cast<std::size_t>(X);
        const int lX = shells[Xs]->l;
        const ShellAxisMode modeX = config.axis_modes[Xs];
        for (int Y = X; Y < 4; ++Y) {
            if ((center_mask & (1u << Y)) == 0) continue;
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
                    if (direct_out) {
                        double* d = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        std::fill(d, d + work_size, 0.0);
                        block_dst[b] = d;
                    } else {
                        work_blocks[b].assign(work_size, 0.0);
                        block_dst[b] = work_blocks[b].data();
                    }
                }
            }

            bool mixed_ready = false;
            for (int v1 = 0; v1 < 2; ++v1) {
                if (v1 == 1 && lX == 0) continue;
                const md_eri::Shell& xsh =
                    first_shell[Xs][static_cast<std::size_t>(v1)];
                auto first_shells = shells;
                first_shells[Xs] = &xsh;
                const int lY = same ? xsh.l : lY_orig;

                std::array<const md_eri::Shell*, 2> ysh{nullptr, nullptr};
                for (int v2 = 0; v2 < 2; ++v2) {
                    if (v2 == 1 && lY == 0) continue;
                    const auto v = static_cast<std::size_t>(v2);
                    if (same) {
                        make_shifted_shell(xsh, v2, second_shell[v]);
                        ysh[v] = &second_shell[v];
                    } else {
                        ysh[v] = &first_shell[Ys][v];
                    }
                }
                std::array<const std::vector<double>*, 2> values{nullptr, nullptr};
                std::array<bool, 2> need{ysh[0] != nullptr, ysh[1] != nullptr};
                if (same && v1 == 1 && mixed_ready && need[0]) {
                    values[0] = &mixed;
                    need[0] = false;
                }
                if (need[0] && need[1] &&
                    compute_phmd_raised_lowered(sub_cfg, first_shells, Y, *ysh[0], *ysh[1],
                                                shifted[0], shifted[1])) {
                    values = {&shifted[0], &shifted[1]};
                } else {
                    for (std::size_t v = 0; v < 2; ++v) {
                        if (!need[v]) continue;
                        auto final_shells = first_shells;
                        final_shells[Ys] = ysh[v];
                        compute_shifted_quartet(sub_cfg, final_shells, shifted[v]);
                        values[v] = &shifted[v];
                    }
                }
                if (same && v1 == 0 && values[1] != nullptr) {
                    mixed = *values[1];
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
                            const auto* t2 = shift_term(derivative_shift_tables(lY, j), v2);
                            if (t2 == nullptr) continue;
                            accumulate_second_derivative_term(
                                block_dst[static_cast<std::size_t>(i * 3 + j)], work_dims,
                                vals->data(), shifted_dims,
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

                if (need_X && need_Y) mid_block.resize(dims_size(mid_dims));

                for (int i = 0; i < 3; ++i) {
                    for (int j = same ? i : 0; j < 3; ++j) {
                        const double* src_b = block_dst[static_cast<std::size_t>(i * 3 + j)];
                        double* final_dst =
                            out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                        if (need_X && need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, mid_block.data(), outer_X, lX, inner_X, modeX, 1.0);
                            transform_uniform_cart_single_axis(
                                mid_block.data(), final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else if (need_X) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_X, lX, inner_X, modeX, config.prescale);
                        } else if (need_Y) {
                            transform_uniform_cart_single_axis(
                                src_b, final_dst, outer_Y, lY_orig, inner_Y, modeY,
                                config.prescale);
                        } else {
                            // Only prescale != 1.0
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

}  // namespace gtoint::engine
