// SPDX-License-Identifier: Apache-2.0
//
// Per-thread Shell UID registry, shell-pair screening estimate caches, and
// engine shell conversion helpers.

#include "shell_screening_cache.hpp"

#include "engine_bridge.hpp"

#include "engine/math_tables.hpp"
#include "engine/pair_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace libaoint::detail {

namespace {

// Compute the libint2 ScreeningMethod::Original max primitive-pair estimate:
//   max_{p1, p2} ( -a1*a2/(a1+a2) * |O1 - O2|^2 + max_ln_coeff1[p1] + max_ln_coeff2[p2] ).
double compute_original_pair_estimate_ab2(const Shell& s1, const Shell& s2, double AB2) noexcept
{
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    const std::size_t nln1 = s1.max_ln_coeff.size();
    const std::size_t nln2 = s2.max_ln_coeff.size();
    double best = std::numeric_limits<double>::lowest();
    for (std::size_t p1 = 0; p1 < n1; ++p1) {
        const double c1 = p1 < nln1 ? s1.max_ln_coeff[p1] : 0.0;
        const double a1 = s1.alpha[p1];
        for (std::size_t p2 = 0; p2 < n2; ++p2) {
            const double c2 = p2 < nln2 ? s2.max_ln_coeff[p2] : 0.0;
            const double a2 = s2.alpha[p2];
            best = std::max(best, -a1 * a2 / (a1 + a2) * AB2 + c1 + c2);
        }
    }
    return best;
}

// Compute the libint2 ScreeningMethod::Conservative max primitive-pair estimate
// without allocating a `ShellPair` / `std::vector<PrimPairData>`.
double compute_conservative_pair_estimate_ab2(const Shell& s1, const Shell& s2, double AB2) noexcept
{
    constexpr double kPrefactor = 5.9149671727956128778234784350536;  // sqrt(2) pi^(5/4)
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return std::numeric_limits<double>::lowest();

    int l1 = 0, l2 = 0;
    for (const auto& c : s1.contr) l1 = std::max(l1, c.l);
    for (const auto& c : s2.contr) l2 = std::max(l2, c.l);
    double factorials = 1.0;
    for (int k = 2; k <= l1; ++k) factorials *= static_cast<double>(k);
    for (int k = 2; k <= l2; ++k) factorials *= static_cast<double>(k);

    const double ln_npair = std::log(static_cast<double>(n1 * n2));
    const std::size_t nln1 = s1.max_ln_coeff.size();
    const std::size_t nln2 = s2.max_ln_coeff.size();
    double best = std::numeric_limits<double>::lowest();

    for (std::size_t p1 = 0; p1 < n1; ++p1) {
        const double exp1 = s1.alpha[p1];
        const double c1 = p1 < nln1 ? s1.max_ln_coeff[p1] : 0.0;
        for (std::size_t p2 = 0; p2 < n2; ++p2) {
            const double exp2 = s2.alpha[p2];
            const double exp_sum = exp1 + exp2;
            if (!(exp_sum > 0.0)) continue;
            const double inv_exp_sum = 1.0 / exp_sum;
            const double decay = -exp1 * exp2 * inv_exp_sum * AB2;
            const double c2 = p2 < nln2 ? s2.max_ln_coeff[p2] : 0.0;

            double max_pa = 0.0, max_pb = 0.0;
            if (AB2 != 0.0) {
                for (int k = 0; k < 3; ++k) {
                    const double pk =
                        (exp1 * s1.O[static_cast<std::size_t>(k)] +
                         exp2 * s2.O[static_cast<std::size_t>(k)]) *
                        inv_exp_sum;
                    max_pa = std::max(max_pa, std::abs(pk - s1.O[static_cast<std::size_t>(k)]));
                    max_pb = std::max(max_pb, std::abs(pk - s2.O[static_cast<std::size_t>(k)]));
                }
            }
            const double nonsph = std::max(
                std::pow(max_pa, l1) * std::pow(max_pb, l2),
                factorials * std::pow(inv_exp_sum, l1 + l2));
            const double ln_scr =
                decay + c1 + c2 +
                std::log(kPrefactor * inv_exp_sum) +
                std::log(std::max(nonsph, 1.0)) +
                ln_npair;
            if (!std::isnan(ln_scr)) {
                best = std::max(best, ln_scr);
            }
        }
    }
    return best;
}

double sq_dist(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

// Fast arena-backed per-thread fallback cache for ScreeningMethod::Original
// when UID assignment is unavailable (e.g., table probe limit reached).
class OriginalPairScrCache {
public:
    bool lookup(const Shell& s1, const Shell& s2, std::uint64_t key, double& out) const noexcept
    {
        const Slot& sl = slots_[key & (kNumSlots - 1)];
        if (sl.hash != key || sl.idx == kEmpty) return false;
        const Entry& e = entries_[sl.idx];
        if (!same_shell(e.s1, s1) || !same_shell(e.s2, s2)) return false;
        out = e.best;
        return true;
    }

    void insert(const Shell& s1, const Shell& s2, std::uint64_t key, double best)
    {
        const std::size_t need_prims = s1.alpha.size() + s2.alpha.size();
        if (need_prims > kMaxArenaPrims) return;
        if (entries_.size() >= kMaxEntries ||
            prim_arena_.size() + need_prims > kMaxArenaPrims) {
            slots_.fill(Slot{});
            entries_.clear();
            prim_arena_.clear();
        }
        if (prim_arena_.empty()) prim_arena_.reserve(kMaxArenaPrims);
        Entry e{};
        e.s1 = store_shell(s1);
        e.s2 = store_shell(s2);
        e.best = best;
        const auto idx = static_cast<std::uint32_t>(entries_.size());
        entries_.push_back(e);
        slots_[key & (kNumSlots - 1)] = {key, idx};
    }

    static std::uint64_t hash_pair(const Shell& s1, const Shell& s2) noexcept
    {
        return hash_one(hash_one(0x9e3779b97f4a7c15ULL, s1), s2) | 1ULL;
    }

private:
    static constexpr std::size_t kNumSlots = 8192;
    static constexpr std::size_t kMaxEntries = 8192;
    static constexpr std::size_t kMaxArenaPrims = 65536;
    static constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

    struct Prim {
        double alpha;
        double max_ln_c;
    };
    struct ShellRef {
        std::uint32_t off;
        std::uint32_t n;
        std::array<double, 3> O;
    };
    struct Entry {
        ShellRef s1;
        ShellRef s2;
        double best;
    };
    struct Slot {
        std::uint64_t hash = 0;
        std::uint32_t idx = kEmpty;
    };

    static std::uint64_t hash_one(std::uint64_t h, const Shell& s) noexcept
    {
        for (int k = 0; k < 3; ++k) {
            h = engine::hash_mix(h, engine::double_bits(s.O[static_cast<std::size_t>(k)]));
        }
        const std::size_t n = s.alpha.size();
        const std::size_t nln = s.max_ln_coeff.size();
        h = engine::hash_mix(h, n);
        for (std::size_t p = 0; p < n; ++p) {
            h = engine::hash_mix(h, engine::double_bits(s.alpha[p]));
            h = engine::hash_mix(h, engine::double_bits(p < nln ? s.max_ln_coeff[p] : 0.0));
        }
        return h;
    }

    ShellRef store_shell(const Shell& s)
    {
        const auto off = static_cast<std::uint32_t>(prim_arena_.size());
        const std::size_t n = s.alpha.size();
        const std::size_t nln = s.max_ln_coeff.size();
        for (std::size_t p = 0; p < n; ++p) {
            prim_arena_.push_back({s.alpha[p], p < nln ? s.max_ln_coeff[p] : 0.0});
        }
        return {off, static_cast<std::uint32_t>(n), s.O};
    }

    bool same_shell(const ShellRef& r, const Shell& s) const noexcept
    {
        if (r.n != s.alpha.size() || r.O != s.O) return false;
        const Prim* pa = prim_arena_.data() + r.off;
        const std::size_t nln = s.max_ln_coeff.size();
        for (std::size_t p = 0; p < r.n; ++p) {
            const double c = p < nln ? s.max_ln_coeff[p] : 0.0;
            if (pa[p].alpha != s.alpha[p] || pa[p].max_ln_c != c) return false;
        }
        return true;
    }

    std::array<Slot, kNumSlots> slots_{};
    std::vector<Entry> entries_;
    std::vector<Prim> prim_arena_;
};

// Verified collision-free per-thread Shell UID registry + 1024-entry L1 pointer memo.
// Verifies full shell contents (l, O, alpha, coeff, max_ln_coeff) against a flat
// contiguous arena so in-place mutations at the same &Shell address are always detected.
class ShellUidRegistry {
public:
    std::uint32_t get_or_assign(const Shell& s)
    {
        if (s.contr.size() != 1 || s.contr[0].coeff.size() != s.alpha.size()) return 0;
        const auto& c = s.contr[0];
        const std::size_t mslot = static_cast<std::size_t>(
            (reinterpret_cast<std::uintptr_t>(&s) * 11400714819323198485ULL) >> 54);
        Memo& m = memo_[mslot];
        if (m.uid != 0 && m.ptr == &s &&
            same_registered_shell(records_[m.uid - 1], s)) [[likely]] {
            return m.uid;
        }

        if (c.l < 0 || c.l > max_shell_am || s.alpha.empty() ||
            !std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
            return 0;
        }
        const std::size_t nprim = s.alpha.size();
        for (std::size_t p = 0; p < nprim; ++p) {
            if (!(s.alpha[p] > 0.0) || !std::isfinite(s.alpha[p]) ||
                !std::isfinite(c.coeff[p])) {
                return 0;
            }
        }

        std::uint64_t h = 0x9e3779b97f4a7c15ULL;
        h = engine::hash_mix(h, static_cast<std::uint64_t>(c.l));
        for (int k = 0; k < 3; ++k) {
            h = engine::hash_mix(h, engine::double_bits(s.O[static_cast<std::size_t>(k)]));
        }
        const std::size_t nln = s.max_ln_coeff.size();
        h = engine::hash_mix(h, nprim);
        for (std::size_t p = 0; p < nprim; ++p) {
            h = engine::hash_mix(h, engine::double_bits(s.alpha[p]));
            h = engine::hash_mix(h, engine::double_bits(c.coeff[p]));
        }
        h = engine::hash_mix(h, nln);
        for (std::size_t p = 0; p < nln; ++p) {
            h = engine::hash_mix(h, engine::double_bits(s.max_ln_coeff[p]));
        }

        const std::size_t mask = kTableSlots - 1;
        const std::size_t pos = static_cast<std::size_t>(h) & mask;
        for (std::size_t pr = 0; pr < 16; ++pr) {
            const std::size_t idx_slot = (pos + pr) & mask;
            const std::uint32_t uid = table_[idx_slot];
            if (uid == 0) {
                const std::size_t needed = 2 * nprim + nln;
                if (records_.size() >= kMaxShells ||
                    prim_data_.size() + needed > kMaxArenaDoubles) {
                    return 0;
                }
                if (prim_data_.empty()) prim_data_.reserve(8192);
                const auto data_off = static_cast<std::uint32_t>(prim_data_.size());
                prim_data_.insert(prim_data_.end(), s.alpha.begin(), s.alpha.end());
                prim_data_.insert(prim_data_.end(), c.coeff.begin(), c.coeff.end());
                prim_data_.insert(prim_data_.end(), s.max_ln_coeff.begin(), s.max_ln_coeff.end());

                const auto new_uid = static_cast<std::uint32_t>(records_.size() + 1);
                records_.push_back({
                    c.l,
                    data_off,
                    static_cast<std::uint32_t>(nprim),
                    static_cast<std::uint32_t>(nln),
                    s.O,
                });
                table_[idx_slot] = new_uid;
                m = {&s, new_uid};
                return new_uid;
            }
            if (same_registered_shell(records_[uid - 1], s)) {
                m = {&s, uid};
                return uid;
            }
        }
        return 0;
    }

    bool needs_reset() const noexcept
    {
        return records_.size() + 8 >= kMaxShells ||
               prim_data_.size() + 1024 >= kMaxArenaDoubles;
    }

    void clear() noexcept
    {
        memo_.fill(Memo{});
        table_.fill(0);
        records_.clear();
        prim_data_.clear();
    }

private:
    static constexpr std::size_t kTableSlots = 65536;
    static constexpr std::size_t kMaxShells = 32768;
    static constexpr std::size_t kMaxArenaDoubles = 524288;

    struct Memo {
        const Shell* ptr = nullptr;
        std::uint32_t uid = 0;
    };

    struct Rec {
        int l = 0;
        std::uint32_t data_off = 0;
        std::uint32_t nprim = 0;
        std::uint32_t nln = 0;
        std::array<double, 3> O{};
    };

    bool same_registered_shell(const Rec& r, const Shell& s) const noexcept
    {
        const auto& c = s.contr[0];
        if (r.l != c.l || r.nprim != s.alpha.size() || r.nln != s.max_ln_coeff.size() ||
            r.O != s.O) {
            return false;
        }
        const double* pa = prim_data_.data() + r.data_off;
        const double* pc = pa + r.nprim;
        const double* pl = pc + r.nprim;
        for (std::size_t p = 0; p < r.nprim; ++p) {
            if (pa[p] != s.alpha[p] || pc[p] != c.coeff[p]) return false;
        }
        for (std::size_t p = 0; p < r.nln; ++p) {
            if (pl[p] != s.max_ln_coeff[p]) return false;
        }
        return true;
    }

    std::array<Memo, 1024> memo_{};
    std::array<std::uint32_t, kTableSlots> table_{};
    std::vector<Rec> records_;
    std::vector<double> prim_data_;
};

void to_engine_shell_fallback(const Shell& s, engine::md_eri::Shell& out)
{
    validate_and_convert_shell(
        s, engine::ShellId{},
        /*require_positive_exponents=*/false,
        /*require_nonempty=*/false,
        "libaoint::Engine",
        out);
}

double max_ln_coeff_of_shell(const Shell& s) noexcept
{
    if (s.max_ln_coeff.empty()) return 0.0;
    double best = s.max_ln_coeff[0];
    for (std::size_t p = 1; p < s.max_ln_coeff.size(); ++p) {
        best = std::max(best, s.max_ln_coeff[p]);
    }
    return best;
}

double estimate_pair_screening_impl(
    const Shell& s1_in, const Shell& s2_in,
    bool is_unit_1, bool is_unit_2,
    ScreeningMethod method,
    engine::ShellId id1, engine::ShellId id2,
    UidPairScrCache& uid_cache,
    OriginalPairScrCache* fallback_scr_cache)
{
    const Shell& s1 = is_unit_1 ? Shell::unit() : s1_in;
    const Shell& s2 = is_unit_2 ? Shell::unit() : s2_in;

    double best = std::numeric_limits<double>::lowest();
    if (method != ScreeningMethod::Original) {
        const engine::ShellId eid1 = is_unit_1 ? engine::ShellId::unit() : id1;
        const engine::ShellId eid2 = is_unit_2 ? engine::ShellId::unit() : id2;
        if (eid1.valid() && eid2.valid()) {
            const std::uint64_t k1 = eid1.screening_key(/*conservative=*/true);
            const std::uint64_t k2 = eid2.screening_key(/*conservative=*/false);
            if (uid_cache.lookup(k1, k2, best)) return best;
            best = compute_conservative_pair_estimate_ab2(s1, s2, sq_dist(s1.O, s2.O));
            uid_cache.insert(k1, k2, best);
            return best;
        }
        return compute_conservative_pair_estimate_ab2(s1, s2, sq_dist(s1.O, s2.O));
    }

    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return best;

    if (is_unit_2) return max_ln_coeff_of_shell(s1);
    if (is_unit_1) return max_ln_coeff_of_shell(s2);

    const double AB2 = sq_dist(s1.O, s2.O);
    if (n1 == 1 && n2 == 1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        if (AB2 == 0.0) return c1 + c2;
        const double a1 = s1.alpha[0], a2 = s2.alpha[0];
        return -a1 * a2 / (a1 + a2) * AB2 + c1 + c2;
    }

    if (AB2 == 0.0) {
        return max_ln_coeff_of_shell(s1) + max_ln_coeff_of_shell(s2);
    }

    const bool cacheable = (n1 * n2 >= 4);
    if (cacheable && id1.valid() && id2.valid()) {
        const std::uint64_t k1 = id1.screening_key(/*conservative=*/false);
        const std::uint64_t k2 = id2.screening_key(/*conservative=*/false);
        if (uid_cache.lookup(k1, k2, best)) return best;
        best = compute_original_pair_estimate_ab2(s1, s2, AB2);
        uid_cache.insert(k1, k2, best);
        return best;
    }

    std::uint64_t hkey = 0;
    if (cacheable && fallback_scr_cache != nullptr) {
        hkey = OriginalPairScrCache::hash_pair(s1, s2);
        if (fallback_scr_cache->lookup(s1, s2, hkey, best)) return best;
    }
    best = compute_original_pair_estimate_ab2(s1, s2, AB2);
    if (hkey != 0 && fallback_scr_cache != nullptr) {
        fallback_scr_cache->insert(s1, s2, hkey, best);
    }
    return best;
}

}  // namespace

bool UidPairScrCache::lookup(std::uint64_t k1, std::uint64_t k2, double& out) const noexcept
{
    if (slots_.empty()) return false;
    const std::size_t idx =
        static_cast<std::size_t>(engine::hash_mix(k1, k2)) & (kSlots - 1u);
    const Slot& sl = slots_[idx];
    if (sl.key1 != k1 || sl.key2 != k2) return false;
    out = sl.best;
    return true;
}

void UidPairScrCache::insert(std::uint64_t k1, std::uint64_t k2, double best)
{
    if (slots_.empty()) [[unlikely]] {
        slots_.resize(kSlots);
    }
    const std::size_t idx =
        static_cast<std::size_t>(engine::hash_mix(k1, k2)) & (kSlots - 1u);
    slots_[idx] = {k1, k2, best};
}

void UidPairScrCache::clear() noexcept
{
    if (!slots_.empty()) {
        std::fill(slots_.begin(), slots_.end(), Slot{});
    }
}

double estimate_pair_screening_uid(
    const Shell& s1, const Shell& s2,
    bool is_unit_1, bool is_unit_2,
    ScreeningMethod method,
    engine::ShellId id1, engine::ShellId id2,
    UidPairScrCache& uid_cache)
{
    return estimate_pair_screening_impl(
        s1, s2, is_unit_1, is_unit_2, method, id1, id2, uid_cache, nullptr);
}

struct CachedEngineShellSet {
    bool base_built = false;
    bool deriv1_built = false;
    bool deriv2_built = false;
    engine::md_eri::Shell base;
    engine::md_eri::Shell up;
    engine::md_eri::Shell dn;
    engine::md_eri::Shell up_up;
    engine::md_eri::Shell mid2;
    engine::md_eri::Shell dn_dn;
};

struct EngineThreadCache::Impl {
    ShellUidRegistry uid_reg;
    UidPairScrCache uid_scr_cache;
    OriginalPairScrCache scr_cache;
    std::deque<CachedEngineShellSet> cached_shells;
    std::array<engine::md_eri::Shell, 4> unit_shells;

    Impl()
    {
        for (auto& u : unit_shells) {
            make_unit_shell({0.0, 0.0, 0.0}, u);
        }
    }
};

double largest_pair_estimate(const ShellPair& pair) noexcept
{
    double best = std::numeric_limits<double>::lowest();
    for (const auto& prim : pair.primpairs) best = std::max(best, prim.ln_scr);
    return best;
}

EngineThreadCache::EngineThreadCache() : impl_(new Impl()) {}
EngineThreadCache::~EngineThreadCache() { delete impl_; }

void EngineThreadCache::maybe_reset_uid_caches() noexcept
{
    if (!impl_->uid_reg.needs_reset()) [[likely]] return;
    impl_->uid_reg.clear();
    impl_->uid_scr_cache.clear();
    impl_->cached_shells.clear();
    for (auto& sh : shells) {
        sh.id = engine::ShellId{};
        sh.shifted_up = nullptr;
        sh.shifted_dn = nullptr;
    }
    engine::clear_thread_pair_caches();
}

std::uint32_t EngineThreadCache::get_or_assign_uid(const Shell& s)
{
    return impl_->uid_reg.get_or_assign(s);
}

const engine::md_eri::Shell& EngineThreadCache::get_engine_shell(
    const Shell& s, std::uint32_t uid, int deriv_order, std::size_t fallback_slot)
{
    if (uid == 0) [[unlikely]] {
        auto& dst = shells[fallback_slot];
        to_engine_shell_fallback(s, dst);
        return dst;
    }
    if (impl_->cached_shells.size() < uid) {
        impl_->cached_shells.resize(uid);
    }
    CachedEngineShellSet& cs = impl_->cached_shells[uid - 1];
    if (!cs.base_built) [[unlikely]] {
        convert_shell_unchecked(s, engine::ShellId::thread_local_id(uid), cs.base);
        cs.base_built = true;
    }
    if (deriv_order >= 1 && !cs.deriv1_built) [[unlikely]] {
        attach_shifted_shells_d1(cs.base, cs.up, cs.dn);
        cs.deriv1_built = true;
    }
    if (deriv_order >= 2 && !cs.deriv2_built) [[unlikely]] {
        attach_shifted_shells_d2(cs.base, cs.up, cs.dn, cs.up_up, cs.mid2, cs.dn_dn);
        cs.deriv2_built = true;
    }
    return cs.base;
}

const engine::md_eri::Shell& EngineThreadCache::get_unit_shell(
    const std::array<double, 3>& center, std::size_t slot) noexcept
{
    auto& u = impl_->unit_shells[slot];
    u.center = center;
    return u;
}

double EngineThreadCache::estimate_pair_screening(
    const Shell& s1_in, const Shell& s2_in,
    bool is_unit_1, bool is_unit_2,
    ScreeningMethod method,
    engine::ShellId id1, engine::ShellId id2)
{
    return estimate_pair_screening_impl(
        s1_in, s2_in, is_unit_1, is_unit_2, method, id1, id2,
        impl_->uid_scr_cache, &impl_->scr_cache);
}

namespace {

std::unique_ptr<EngineThreadCache>& thread_cache_holder() noexcept
{
    static thread_local std::unique_ptr<EngineThreadCache> cache;
    return cache;
}

}  // namespace

EngineThreadCache& engine_thread_cache()
{
    auto& ptr = thread_cache_holder();
    if (!ptr) [[unlikely]] {
        ptr = std::make_unique<EngineThreadCache>();
    }
    return *ptr;
}

void release_engine_thread_cache() noexcept
{
    thread_cache_holder().reset();
}

}  // namespace libaoint::detail
