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

double sq_dist(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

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
            s.alpha.size() > max_shell_nprim ||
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
    UidPairScrCache& uid_cache)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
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
            best = ShellPair::max_ln_scr_estimate(
                s1, s2, sq_dist(s1.O, s2.O), /*conservative=*/true);
            uid_cache.insert(k1, k2, best);
            return best;
        }
        return ShellPair::max_ln_scr_estimate(
            s1, s2, sq_dist(s1.O, s2.O), /*conservative=*/true);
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
        best = ShellPair::max_ln_scr_estimate(s1, s2, AB2, /*conservative=*/false);
        uid_cache.insert(k1, k2, best);
        return best;
    }
    return ShellPair::max_ln_scr_estimate(s1, s2, AB2, /*conservative=*/false);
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
        s1, s2, is_unit_1, is_unit_2, method, id1, id2, uid_cache);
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

EngineThreadCache::EngineThreadCache() : impl_(std::make_unique<Impl>()) {}
EngineThreadCache::EngineThreadCache(EngineThreadCache&&) noexcept = default;
EngineThreadCache& EngineThreadCache::operator=(EngineThreadCache&&) noexcept = default;
EngineThreadCache::~EngineThreadCache() = default;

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
        impl_->uid_scr_cache);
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
    engine::clear_thread_pair_caches();
}

}  // namespace libaoint::detail
