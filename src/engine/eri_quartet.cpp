// SPDX-License-Identifier: Apache-2.0
//
// Shell-quartet ERI driver dispatching across 2-centre DF Hermite, generated
// PH+MD kernels, Direct Rys (Global / PH-CYL + SO(3)), and general
// McMurchie-Davidson fallback.

#include "eri_quartet.hpp"
#include "eri_quartet_internal.hpp"

#include "axis_transform.hpp"
#include "df_2center.hpp"
#include "df_3center.hpp"
#include "engine_scratch.hpp"
#include "eri_dispatch.hpp"
#include "md_eri_simd.hpp"
#include "md_general.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "phmd_dispatch.hpp"
#include "rys_direct.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace libaoint::engine {

PhmdTnScratch& phmd_tn_scratch() noexcept
{
    return engine_scratch_slot<ScratchSlot::PhmdTn, PhmdTnScratch>();
}

namespace {

// Warm per-Workspace / per-thread L1D buffers for PH+MD kernel output and rotate-back.
struct PhmdWork {
    alignas(64) double rotated[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double rotated2[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
};

PhmdWork& phmd_work() noexcept
{
    return engine_scratch_slot<ScratchSlot::PhmdWork, PhmdWork>();
}

// Consolidated heap scratch for Rys and general-MD quartet evaluation.
struct EriQuartetScratch {
    std::vector<double> rys_acc;
    std::vector<double> gen_buf;
    TwoBodyKernel coulomb_kernel;
};

EriQuartetScratch& eri_quartet_scratch()
{
    return engine_scratch_slot<ScratchSlot::EriQuartet, EriQuartetScratch>();
}

// ---------------------------------------------------------------------------
// PH+MD quartet driver over generated kernels.
// ---------------------------------------------------------------------------

detail::QuartetPhCacheEntry& lookup_or_build_ph_cache(
    detail::QuartetPhCache& cache,
    std::uint8_t key,
    const std::array<double, 3>& pA,
    const std::array<double, 3>& pB,
    const std::array<double, 3>& pC,
    const std::array<double, 3>& pD,
    const QuartetConfig& config,
    int req_max_l) noexcept
{
    detail::QuartetPhCacheEntry* entry = nullptr;
    for (int i = 0; i < cache.count; ++i) {
        if (cache.entries[static_cast<std::size_t>(i)].key == key) {
            entry = &cache.entries[static_cast<std::size_t>(i)];
            break;
        }
    }
    if (entry == nullptr) {
        const int slot = (cache.count < detail::QuartetPhCache::kMaxEntries)
                             ? (cache.count++)
                             : (detail::QuartetPhCache::kMaxEntries - 1);
        entry = &cache.entries[static_cast<std::size_t>(slot)];
        entry->key = key;
        entry->built_max_l = 0;
        compute_ph_rotation(pA, pB, pC, pD, entry->ph);
        entry->is_identity_rot = rotation_is_identity(entry->ph.rot);
    }
    entry->ph.core = make_phmd_core_params(config);
    const int target_l = std::min(3, req_max_l);
    if (!entry->is_identity_rot && target_l > entry->built_max_l) {
        double* d_ptrs[4] = {
            nullptr, entry->d_raw_1, entry->d_raw_2, entry->d_raw_3};
        build_d_raw_matrices_ptrs(
            entry->ph.rot, target_l,
            /*need_1=*/(entry->built_max_l < 1),
            /*need_2=*/(target_l >= 2 && entry->built_max_l < 2),
            d_ptrs);
        entry->built_max_l = target_l;
    }
    return *entry;
}

void compute_quartet_phmd_d(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double* __restrict__ out,
    detail::QuartetPhCache* ph_cache = nullptr)
{
    phmd_pool_begin();
    const std::array<const md_eri::Shell*, 4> in{&a, &b, &c, &d};
    const std::array<int, 4> l_in{a.l, b.l, c.l, d.l};
    const std::array<int, 4> out_dims_in{
        axis_output_dim(a.l, config.axis_modes[0]),
        axis_output_dim(b.l, config.axis_modes[1]),
        axis_output_dim(c.l, config.axis_modes[2]),
        axis_output_dim(d.l, config.axis_modes[3]),
    };
    const std::size_t n_out = dims_size(out_dims_in);

    const PhmdCanon cn = canonicalize_phmd(l_in);
    std::array<int, 4> eff_pos = cn.pos;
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
    const std::array<int, 4> l_can = cn.l;

    // Compact symmetric types (ket-SIMD active) put the larger pool on ket;
    // larger symmetric types (bra-SIMD active) put it on bra.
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
            std::swap(eff_pos[0], eff_pos[2]);
            std::swap(eff_pos[1], eff_pos[3]);
            std::swap(bra_prims, ket_prims);
            swap_bk = !swap_bk;
        }
    }

    if (bra_prims.empty() || ket_prims.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    PhmdWork& hw = phmd_work();
    double* const rotated = hw.rotated;

    if (ph_cache != nullptr) {
        const auto key = static_cast<std::uint8_t>(
            eff_pos[0] | (eff_pos[1] << 2) | (eff_pos[2] << 4) | (eff_pos[3] << 6));
        const int max_l = std::max(std::max(l_can[0], l_can[1]), std::max(l_can[2], l_can[3]));
        auto& ce = lookup_or_build_ph_cache(
            *ph_cache, key, A->center, B->center, C->center, D->center, config, max_l);
        dispatch_kernel_d_ph(
            bra_prims.data(), static_cast<int>(bra_prims.size()),
            ket_prims.data(), static_cast<int>(ket_prims.size()),
            l_can[0], l_can[1], l_can[2], l_can[3], ce.ph, rotated);
        const double* d_ptrs[4] = {nullptr, ce.d_raw_1, ce.d_raw_2, ce.d_raw_3};
        if (!cn.swap_ab && !cn.swap_cd && !swap_bk) {
            apply_ph_transform_precomputed(
                ce.is_identity_rot, d_ptrs, l_can, m_can, config.prescale, rotated, out);
            return;
        }
        double* const unrot = hw.unrot;
        apply_ph_transform_precomputed(
            ce.is_identity_rot, d_ptrs, l_can, m_can, config.prescale, rotated, unrot);
        const std::array<int, 4> out_dims_can{
            axis_output_dim(l_can[0], m_can[0]),
            axis_output_dim(l_can[1], m_can[1]),
            axis_output_dim(l_can[2], m_can[2]),
            axis_output_dim(l_can[3], m_can[3]),
        };
        reorder_from_canonical_dims(
            cn.swap_ab, cn.swap_cd, swap_bk, out_dims_in, out_dims_can, unrot, out);
        return;
    }

    PhRotation ph;
    compute_ph_rotation(A->center, B->center, C->center, D->center, ph);
    ph.core = make_phmd_core_params(config);

    dispatch_kernel_d_ph(
        bra_prims.data(), static_cast<int>(bra_prims.size()),
        ket_prims.data(), static_cast<int>(ket_prims.size()),
        l_can[0], l_can[1], l_can[2], l_can[3], ph, rotated);

    if (!cn.swap_ab && !cn.swap_cd && !swap_bk) {
        apply_ph_transform_to_modes(ph.rot, l_can, m_can, config.prescale, rotated, out);
        return;
    }

    double* const unrot = hw.unrot;
    apply_ph_transform_to_modes(ph.rot, l_can, m_can, config.prescale, rotated, unrot);
    const std::array<int, 4> out_dims_can{
        axis_output_dim(l_can[0], m_can[0]),
        axis_output_dim(l_can[1], m_can[1]),
        axis_output_dim(l_can[2], m_can[2]),
        axis_output_dim(l_can[3], m_can[3]),
    };
    reorder_from_canonical_dims(cn.swap_ab, cn.swap_cd, swap_bk, out_dims_in, out_dims_can,
                                unrot, out);
}

// ---------------------------------------------------------------------------
// Direct Rys quartet driver (Global Direct vs PH-CYL + SO(3)).
// ---------------------------------------------------------------------------

void compute_quartet_rys(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    const bool swap_ab = (b.l == 0 && a.l > 0);
    const bool swap_cd = (d.l == 0 && c.l > 0);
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
    const std::array<int, 4> dims_in{
        axis_output_dim(a.l, config.axis_modes[0]),
        axis_output_dim(b.l, config.axis_modes[1]),
        axis_output_dim(c.l, config.axis_modes[2]),
        axis_output_dim(d.l, config.axis_modes[3]),
    };
    const std::size_t n_out = dims_size(dims_in);

    rys_pool_begin();
    const std::span<const RysPairWork> bra_pairs = rys_pool(s1, s2, config.precision);
    const std::span<const RysPairWork> ket_pairs = rys_pool(s3, s4, config.precision);
    if (bra_pairs.empty() || ket_pairs.empty()) {
        std::fill(out, out + n_out, 0.0);
        return;
    }

    const double* pA = (is_unit_shell(s1) ? s2 : s1).center.data();
    const double* pB = (is_unit_shell(s2) ? s1 : s2).center.data();
    const double* pC = (is_unit_shell(s3) ? s4 : s3).center.data();
    const double* pD = (is_unit_shell(s4) ? s3 : s4).center.data();

    const int n_bra_p = static_cast<int>(bra_pairs.size());
    const int n_ket_p = static_cast<int>(ket_pairs.size());
    const int n_op_passes =
        ((config.full_scale != 0.0) ? 1 : 0) +
        ((config.erf_scale != 0.0 && config.omega > 0.0) ? 1 : 0);
    const auto ph_sel = evaluate_rys_direct_cost_envelope(
        l1, l2, l3, l4, pA, pB, pC, pD, n_bra_p, n_ket_p, m_ord, std::max(1, n_op_passes));

    const bool mem_swap_ab = swap_ab && (dims_in[0] > 1 && dims_in[1] > 1);
    const bool mem_swap_cd = swap_cd && (dims_in[2] > 1 && dims_in[3] > 1);
    const bool bk_changes_mem =
        (dims_in[0] * dims_in[1] > 1) && (dims_in[2] * dims_in[3] > 1);
    const bool need_mem_reorder =
        mem_swap_ab || mem_swap_cd || (ph_sel.swap_braket && bk_changes_mem);

    double* target = out;
    if (need_mem_reorder) {
        auto& acc = eri_quartet_scratch().rys_acc;
        if (acc.size() < n_out) acc.resize(n_out);
        target = acc.data();
    }

    if (ph_sel.use_ph_cyl) {
        if (ph_sel.swap_braket) {
            const std::array<ShellAxisMode, 4> swapped_modes{
                m_ord[2], m_ord[3], m_ord[0], m_ord[1]};
            contract_rys_cart_from_pairs_full_direct_ph_cyl(
                l3, l4, l1, l2, pC, pD, pA, pB,
                ket_pairs.data(), n_ket_p, bra_pairs.data(), n_bra_p,
                swapped_modes, config.prescale,
                config.full_scale, config.erf_scale, config.omega, target);
        } else {
            contract_rys_cart_from_pairs_full_direct_ph_cyl(
                l1, l2, l3, l4, pA, pB, pC, pD,
                bra_pairs.data(), n_bra_p, ket_pairs.data(), n_ket_p,
                m_ord, config.prescale,
                config.full_scale, config.erf_scale, config.omega, target);
        }
    } else {
        if (ph_sel.swap_braket) {
            const std::array<ShellAxisMode, 4> swapped_modes{
                m_ord[2], m_ord[3], m_ord[0], m_ord[1]};
            contract_rys_cart_from_pairs_full_direct(
                l3, l4, l1, l2, pC, pD, pA, pB,
                ket_pairs.data(), n_ket_p, bra_pairs.data(), n_bra_p,
                swapped_modes, config.prescale,
                config.full_scale, config.erf_scale, config.omega, target);
        } else {
            contract_rys_cart_from_pairs_full_direct(
                l1, l2, l3, l4, pA, pB, pC, pD,
                bra_pairs.data(), n_bra_p, ket_pairs.data(), n_ket_p,
                m_ord, config.prescale,
                config.full_scale, config.erf_scale, config.omega, target);
        }
    }

    if (!need_mem_reorder) return;

    const int n1_out = axis_output_dim(l1, m_ord[0]);
    const int n2_out = axis_output_dim(l2, m_ord[1]);
    const int n3_out = axis_output_dim(l3, m_ord[2]);
    const int n4_out = axis_output_dim(l4, m_ord[3]);
    const std::array<int, 4> dims_can =
        ph_sel.swap_braket ? std::array<int, 4>{n3_out, n4_out, n1_out, n2_out}
                           : std::array<int, 4>{n1_out, n2_out, n3_out, n4_out};
    reorder_from_canonical_dims(
        swap_ab, swap_cd, ph_sel.swap_braket, dims_in, dims_can, target, out);
}

void compute_quartet_general_with_modes(
    const TwoBodyKernel& kernel,
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d,
    double* out)
{
    const bool all_uniform =
        config.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[2] == ShellAxisMode::uniform_cartesian &&
        config.axis_modes[3] == ShellAxisMode::uniform_cartesian;
    if (all_uniform && config.prescale == 1.0) {
        compute_quartet_general(kernel, config.precision, a, b, c, d, out);
        return;
    }
    const std::size_t n_cart =
        static_cast<std::size_t>(ncart(a.l)) * ncart(b.l) * ncart(c.l) * ncart(d.l);
    auto& gen_buf = eri_quartet_scratch().gen_buf;
    if (gen_buf.size() < n_cart) gen_buf.resize(n_cart);
    compute_quartet_general(kernel, config.precision, a, b, c, d, gen_buf.data());
    convert_uniform_cart_quartet_to_modes(
        {a.l, b.l, c.l, d.l}, config.axis_modes, config.prescale, gen_buf.data(), out);
}

}  // namespace

namespace detail {

bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered,
    QuartetPhCache* ph_cache,
    bool trusted_same_exponents)
{
    if (!trusted_same_exponents) {
        if (raised.center != lowered.center ||
            raised.primitives.size() != lowered.primitives.size()) {
            return false;
        }
        for (std::size_t p = 0; p < raised.primitives.size(); ++p) {
            if (raised.primitives[p].exponent != lowered.primitives[p].exponent) {
                return false;
            }
        }
    }
    auto sr = base;
    auto sl = base;
    sr[static_cast<std::size_t>(pos)] = &raised;
    sl[static_cast<std::size_t>(pos)] = &lowered;
    const std::array<int, 4> lr{sr[0]->l, sr[1]->l, sr[2]->l, sr[3]->l};
    const std::array<int, 4> ll{sl[0]->l, sl[1]->l, sl[2]->l, sl[3]->l};
    const int max_lr = std::max(std::max(lr[0], lr[1]), std::max(lr[2], lr[3]));
    if (max_lr > 3) return false;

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

    phmd_pool_begin();
    const bool on_bra = (slot < 2);
    const int s0 = on_bra ? 0 : 2;
    const int o0 = on_bra ? 2 : 0;
    const auto at = [&](int k) { return static_cast<std::size_t>(c.pos[static_cast<std::size_t>(k)]); };
    auto pool_r = phmd_pool(*sr[at(s0)], *sr[at(s0 + 1)],
                            sl[at(s0)], sl[at(s0 + 1)],
                            config.precision);
    auto pool_l = phmd_pool(*sl[at(s0)], *sl[at(s0 + 1)],
                            sr[at(s0)], sr[at(s0 + 1)],
                            config.precision);
    auto pool_o = phmd_pool(*base[at(o0)], *base[at(o0 + 1)], nullptr, nullptr,
                            config.precision);
    if (pool_r.size() != pool_l.size()) return false;
    if (pool_r.empty() || pool_o.empty()) {
        std::size_t sz_r = 1, sz_l = 1;
        for (std::size_t k = 0; k < 4; ++k) {
            sz_r *= static_cast<std::size_t>(axis_output_dim(lr[k], config.axis_modes[k]));
            sz_l *= static_cast<std::size_t>(axis_output_dim(ll[k], config.axis_modes[k]));
        }
        if (out_raised.size() < sz_r) out_raised.resize(sz_r);
        if (out_lowered.size() < sz_l) out_lowered.resize(sz_l);
        std::memset(out_raised.data(), 0, sz_r * sizeof(double));
        std::memset(out_lowered.data(), 0, sz_l * sizeof(double));
        return true;
    }

    PhmdWork& hw = phmd_work();
    double* const rotated_r = hw.rotated;
    double* const rotated_l = hw.rotated2;
    double* const unrot = hw.unrot;

    const std::array<ShellAxisMode, 4> m_can{
        config.axis_modes[at(0)],
        config.axis_modes[at(1)],
        config.axis_modes[at(2)],
        config.axis_modes[at(3)],
    };
    const bool id_order =
        (c.pos[0] == 0 && c.pos[1] == 1 && c.pos[2] == 2 && c.pos[3] == 3);

    if (ph_cache != nullptr) {
        const auto key = static_cast<std::uint8_t>(
            c.pos[0] | (c.pos[1] << 2) | (c.pos[2] << 4) | (c.pos[3] << 6));
        auto& ce = lookup_or_build_ph_cache(
            *ph_cache, key,
            sr[at(0)]->center, sr[at(1)]->center,
            sr[at(2)]->center, sr[at(3)]->center,
            config, max_lr);
        dispatch_kernel_d_ph_pair(
            pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
            pool_o.data(), static_cast<int>(pool_o.size()),
            c.l[0], c.l[1], c.l[2], c.l[3], slot, ce.ph, rotated_r, rotated_l);
        const double* d_ptrs[4] = {nullptr, ce.d_raw_1, ce.d_raw_2, ce.d_raw_3};
        const auto finish_cached = [&](const std::array<int, 4>& l_can_cur,
                                       const std::array<int, 4>& l_in_cur,
                                       const double* rotated, std::vector<double>& out) {
            const std::array<int, 4> dims_in{
                axis_output_dim(l_in_cur[0], config.axis_modes[0]),
                axis_output_dim(l_in_cur[1], config.axis_modes[1]),
                axis_output_dim(l_in_cur[2], config.axis_modes[2]),
                axis_output_dim(l_in_cur[3], config.axis_modes[3]),
            };
            const std::size_t need_sz = dims_size(dims_in);
            if (out.size() < need_sz) out.resize(need_sz);
            if (id_order) {
                apply_ph_transform_precomputed(
                    ce.is_identity_rot, d_ptrs, l_can_cur, m_can, config.prescale, rotated,
                    out.data());
                return;
            }
            apply_ph_transform_precomputed(
                ce.is_identity_rot, d_ptrs, l_can_cur, m_can, config.prescale, rotated, unrot);
            const std::array<int, 4> dims_can{
                axis_output_dim(l_can_cur[0], m_can[0]),
                axis_output_dim(l_can_cur[1], m_can[1]),
                axis_output_dim(l_can_cur[2], m_can[2]),
                axis_output_dim(l_can_cur[3], m_can[3]),
            };
            reorder_from_pos_dims(c.pos, dims_in, dims_can, unrot, out.data());
        };
        finish_cached(c.l, lr, rotated_r, out_raised);
        finish_cached(l_low_can, ll, rotated_l, out_lowered);
        return true;
    }

    PhRotation ph;
    compute_ph_rotation(sr[at(0)]->center, sr[at(1)]->center,
                        sr[at(2)]->center, sr[at(3)]->center, ph);
    ph.core = make_phmd_core_params(config);

    dispatch_kernel_d_ph_pair(
        pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
        pool_o.data(), static_cast<int>(pool_o.size()),
        c.l[0], c.l[1], c.l[2], c.l[3], slot, ph, rotated_r, rotated_l);

    const auto finish = [&](const std::array<int, 4>& l_can_cur,
                            const std::array<int, 4>& l_in_cur,
                            const double* rotated, std::vector<double>& out) {
        const std::array<int, 4> dims_in{
            axis_output_dim(l_in_cur[0], config.axis_modes[0]),
            axis_output_dim(l_in_cur[1], config.axis_modes[1]),
            axis_output_dim(l_in_cur[2], config.axis_modes[2]),
            axis_output_dim(l_in_cur[3], config.axis_modes[3]),
        };
        const std::size_t need_sz = dims_size(dims_in);
        if (out.size() < need_sz) out.resize(need_sz);
        if (id_order) {
            apply_ph_transform_to_modes(ph.rot, l_can_cur, m_can, config.prescale, rotated, out.data());
            return;
        }
        apply_ph_transform_to_modes(ph.rot, l_can_cur, m_can, config.prescale, rotated, unrot);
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

void compute_quartet_with_ph_cache(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out,
    QuartetPhCache* ph_cache)
{
    if (is_unit_shell(b) && is_unit_shell(d) && !is_unit_shell(a) && !is_unit_shell(c)) {
        const Df2cShiftBlock blk{0, 0, 0, config.prescale, out};
        compute_df_2center_blocks(config, a, c, 0, &blk, 1);
        return;
    }
    if (prefer_phmd_quartet_k(config, a, b, c, d)) {
        compute_quartet_phmd_d(config, a, b, c, d, out, ph_cache);
        return;
    }
    const int lsum = a.l + b.l + c.l + d.l;
    const int qmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    const bool can_rys =
        (config.kernel == nullptr) && (qmax <= kGeneralMaxL) && ((lsum / 2 + 1) <= rys::N_RYS_MAX);
    if (!is_unit_shell(a) && is_unit_shell(b) && !is_unit_shell(c) && !is_unit_shell(d)) {
        if (can_rys && (c.l + d.l) >= 1) {
            compute_quartet_rys(config, a, b, c, d, out);
            return;
        }
        compute_df_3center(
            config, a, config.axis_modes[0], c, config.axis_modes[2], d, config.axis_modes[3],
            /*p_on_bra=*/true, out);
        return;
    }
    if (!is_unit_shell(a) && !is_unit_shell(b) && !is_unit_shell(c) && is_unit_shell(d)) {
        if (can_rys && (a.l + b.l) >= 1) {
            compute_quartet_rys(config, a, b, c, d, out);
            return;
        }
        compute_df_3center(
            config, c, config.axis_modes[2], a, config.axis_modes[0], b, config.axis_modes[1],
            /*p_on_bra=*/false, out);
        return;
    }
    if (config.kernel != nullptr) {
        compute_quartet_general_with_modes(*config.kernel, config, a, b, c, d, out);
        return;
    }
    if (!can_rys) {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        auto& coulomb_kernel = eri_quartet_scratch().coulomb_kernel;
        coulomb_kernel.terms.clear();
        if (full_scale != 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::coulomb, full_scale, 0.0});
        }
        if (erf_scale != 0.0 && omega2 > 0.0) {
            coulomb_kernel.terms.push_back({KernelKind::erf_coulomb, erf_scale, omega});
        }
        compute_quartet_general_with_modes(coulomb_kernel, config, a, b, c, d, out);
        return;
    }
    compute_quartet_rys(config, a, b, c, d, out);
}

}  // namespace detail

void compute_quartet(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out)
{
    detail::compute_quartet_with_ph_cache(config, a, b, c, d, out, nullptr);
}

}  // namespace libaoint::engine
