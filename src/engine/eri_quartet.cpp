// SPDX-License-Identifier: Apache-2.0
//
// Shell-quartet ERI dispatcher and shift-and-fold derivative orchestrator.
//
// Subsystems live in dedicated engine modules:
//   - simd.hpp / boys_eval.hpp / math_tables.hpp : unified Vec4d, Boys, math helpers
//   - pair_cache.{hpp,cpp}                       : thread-local primitive-pair caches
//   - ph_frame.hpp                               : Pople-Hehre frame & canonicalization
//   - axis_transform.{hpp,cpp}                   : fused 4-axis rotation & basis transforms
//   - wigner_so3.{hpp,cpp}                       : Pinchon-Hoggan SO(3) Wigner-D & CYL projection
//   - rys_direct.{hpp,cpp}                       : Global / PH-CYL Direct Rys & 1-pass derivs
//   - df_2center.{hpp,cpp}                       : dedicated 1-pass 2-centre DF Hermite evaluator

#include "eri_quartet.hpp"

#include "axis_transform.hpp"
#include "derivative_shift.hpp"
#include "df_2center.hpp"
#include "md_eri_simd.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_direct.hpp"
#include "rys_eri.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gtoint::engine {

namespace {

// ---------------------------------------------------------------------------
// PH+MD quartet driver over generated kernels.
// ---------------------------------------------------------------------------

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
    const std::size_t n_out = dims_size(out_dims_in);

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
    ph.core = make_phmd_core_params(config);

    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated = hw.rotated;
    dispatch_kernel_d_ph(
        bra_prims.data(), static_cast<int>(bra_prims.size()),
        ket_prims.data(), static_cast<int>(ket_prims.size()),
        l_can[0], l_can[1], l_can[2], l_can[3], ph, rotated);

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

// ---------------------------------------------------------------------------
// Rys quartet driver (Direct Rys vs Rys+HRR).
// ---------------------------------------------------------------------------

void contract_rys_cart_from_pairs_hrr(
    int la, int lb, int lc, int ld,
    const RysPairWork* bra_pairs, int n_bra_pairs, const double bra_AB[3],
    const RysPairWork* ket_pairs, int n_ket_pairs, const double ket_AB[3],
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc)
{
    rys::contracted_eri_pair_hrr(
        la, lb, bra_pairs, n_bra_pairs,
        lc, ld, ket_pairs, n_ket_pairs,
        bra_AB, ket_AB, acc, full_scale, erf_scale, omega);
    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
}

// Returns true when the result was written in (cd|ab) order.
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

    double AB[3], CD[3];
    for (int k = 0; k < 3; ++k) {
        AB[k] = A[k] - B[k];
        CD[k] = C[k] - D[k];
    }
    const std::size_t n_cart =
        static_cast<std::size_t>(ncart(la)) * ncart(lb) * ncart(lc) * ncart(ld);
    std::fill(acc, acc + n_cart, 0.0);
    contract_rys_cart_from_pairs_hrr(
        la, lb, lc, ld, bra_pairs, n_bra_pairs, AB, ket_pairs, n_ket_pairs, CD,
        modes, prescale, full_scale, erf_scale, omega, acc);
    return false;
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
    const std::size_t n_cart =
        static_cast<std::size_t>(ncart(l1)) * ncart(l2) * ncart(l3) * ncart(l4);
    const std::array<int, 4> dims_in{
        axis_output_dim(a.l, config.axis_modes[0]),
        axis_output_dim(b.l, config.axis_modes[1]),
        axis_output_dim(c.l, config.axis_modes[2]),
        axis_output_dim(d.l, config.axis_modes[3]),
    };
    const std::size_t n_out = dims_size(dims_in);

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
        acc.assign(n_cart, 0.0);
        contract_rys_cart_from_pairs_hrr(
            l1, l2, l3, l4,
            bra_pairs.data(), static_cast<int>(bra_pairs.size()), AB,
            ket_pairs.data(), static_cast<int>(ket_pairs.size()), CD,
            m_ord, config.prescale,
            config.full_scale, config.erf_scale, config.omega,
            acc.data());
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
    const std::array<int, 4> dims_can =
        swap_braket ? std::array<int, 4>{n3_out, n4_out, n1_out, n2_out}
                    : std::array<int, 4>{n1_out, n2_out, n3_out, n4_out};
    reorder_from_canonical_dims(swap_ab, swap_cd, swap_braket, dims_in, dims_can, acc.data(), out);
}

// ---------------------------------------------------------------------------
// PH+MD vs Rys dispatch heuristics & batched raised/lowered pair driver.
// ---------------------------------------------------------------------------

bool use_f_phmd_kernels_for_quartet(
    int basis_lmax, int la, int lb, int lc, int ld) noexcept
{
    const int ltotal = la + lb + lc + ld;
    const int q_lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (q_lmax > 3) return false;
    const int ltotal_max = (basis_lmax <= 2) ? 9 : 8;
    return ltotal <= ltotal_max;
}

bool use_phmd_quartet(const QuartetConfig& config, const std::array<int, 4>& l) noexcept
{
    if (std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) > kEngineMaxL) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const bool quartet_has_f_sh = std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) >= 3;
    const bool enable_f_phmd_kernels =
        !quartet_has_f_sh ||
        use_f_phmd_kernels_for_quartet(config.basis_lmax, cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
    return enable_f_phmd_kernels && phmd_has_kernel(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
}

bool prefer_phmd_quartet_k(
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
    ph.core = make_phmd_core_params(config);

    PhmdHotWork& hw = phmd_hot_work();
    double* const rotated_r = hw.rotated;
    double* const rotated_l = hw.rotated2;
    double* const unrot = hw.unrot;
    dispatch_kernel_d_ph_pair(
        pool_r.data(), pool_l.data(), static_cast<int>(pool_r.size()),
        pool_o.data(), static_cast<int>(pool_o.size()),
        c.l[0], c.l[1], c.l[2], c.l[3], slot, ph, rotated_r, rotated_l);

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
        out.resize(dims_size(dims_in));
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

// ---------------------------------------------------------------------------
// Shift-and-fold derivative helpers.
// ---------------------------------------------------------------------------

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

}  // namespace

// ---------------------------------------------------------------------------
// Public (library-internal) entry points.
// ---------------------------------------------------------------------------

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
    compute_quartet_rys(config, a, b, c, d, out);
}

int choose_derivative_dropped_center(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    unsigned center_mask) noexcept
{
    const int ncenter = std::popcount(center_mask & 0xFu);
    if (deriv_order < 1 || ncenter < 2) return -1;

    const std::array<int, 4> bl{
        shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
    const std::array<int, 4> np{
        static_cast<int>(shells[0]->primitives.size()),
        static_cast<int>(shells[1]->primitives.size()),
        static_cast<int>(shells[2]->primitives.size()),
        static_cast<int>(shells[3]->primitives.size())};
    const int k_ab = np[0] * np[1];
    const int k_cd = np[2] * np[3];
    const int k4 = k_ab * k_cd;
    const int lsum = bl[0] + bl[1] + bl[2] + bl[3];

    int max_act_l = -1;
    int n_max_ties = 0;
    int first_max_pos = -1;
    unsigned f_or_higher_mask = 0;
    for (int pos = 0; pos < 4; ++pos) {
        if ((center_mask & (1u << pos)) == 0) continue;
        if (bl[pos] >= 3) f_or_higher_mask |= (1u << pos);
        if (bl[pos] > max_act_l) {
            max_act_l = bl[pos];
            n_max_ties = 1;
            first_max_pos = pos;
        } else if (bl[pos] == max_act_l) {
            ++n_max_ties;
        }
    }

    int dropped = -1;
    const bool coulomb_auto = (config.kernel == nullptr) && !config.rys_hrr_only;
    const int ltot_phmd_max = (config.basis_lmax <= 2) ? 9 : 8;
    const bool direct_rys_1pass =
        coulomb_auto && ncenter == 4 &&
        ((deriv_order == 1 && k4 <= 16 &&
          (max_act_l >= 4 || (max_act_l == 3 && lsum >= 7))) ||
         (deriv_order == 2 && k4 <= 64 &&
          (max_act_l >= 4 || lsum + 2 > ltot_phmd_max)));

    if (direct_rys_1pass) {
        const int d_shift = deriv_order;
        const int a0 = (bl[0] <= bl[1]) ? 0 : 1, a1 = 1 - a0;
        const int c0 = (bl[2] <= bl[3]) ? 2 : 3, c1 = 5 - c0;
        double best_cost = std::numeric_limits<double>::infinity();
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const unsigned m = center_mask & ~(1u << pos);
            if (deriv_order == 1 && max_act_l == 3 && lsum + 1 <= ltot_phmd_max &&
                (m & f_or_higher_mask) == 0u) {
                continue;
            }
            const int la_e = bl[a0] + ((m & (1u << a0)) ? d_shift : 0);
            const int lb_e = bl[a1] + ((m & (1u << a1)) ? d_shift : 0);
            const int lc_e = bl[c0] + ((m & (1u << c0)) ? d_shift : 0);
            const int ld_e = bl[c1] + ((m & (1u << c1)) ? d_shift : 0);
            const int max_e = std::max(std::max(la_e, lb_e), std::max(lc_e, ld_e));
            if (max_e > kEngineMaxL) continue;
            double cost = static_cast<double>(lc_e + ld_e + 1) * (lc_e + 1) *
                          (la_e + lb_e + 1) * (la_e + 1);
            for (int c = 0; c < 4; ++c) {
                if (m & (1u << c)) cost += 0.35 * ncart(bl[c]);
            }
            if (cost < best_cost) {
                best_cost = cost;
                dropped = pos;
            }
        }
    }

    if (dropped < 0) {
        if (n_max_ties <= 1) {
            dropped = first_max_pos;
        } else {
            int best_score = -1000000000;
            const int L_raised = lsum + deriv_order;
            for (int pos = 0; pos < 4; ++pos) {
                if ((center_mask & (1u << pos)) == 0 || bl[pos] != max_act_l) continue;
                const int partner = pos ^ 1;
                const int side_k = (pos < 2) ? k_ab : k_cd;
                const int other_k = (pos < 2) ? k_cd : k_ab;
                int score = 10000 * bl[partner];
                if (L_raised <= 3) {
                    score += 64 * side_k + 8 * np[pos];
                } else if (L_raised >= 5) {
                    score += 64 * other_k + 4 * np[pos];
                } else {
                    score += 8 * np[pos] + side_k;
                }
                if (score > best_score) {
                    best_score = score;
                    dropped = pos;
                }
            }
        }
    }
    return dropped;
}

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

        const int nvariant = (shell.l == 0) ? 1 : 2;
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
    static thread_local std::array<std::array<md_eri::Shell, 2>, 4> first_shell;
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
            make_shifted_shell(
                shell, v, first_shell[static_cast<std::size_t>(center)][static_cast<std::size_t>(v)]);
        }
    }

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
                const md_eri::Shell& xsh = first_shell[Xs][static_cast<std::size_t>(v1)];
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
