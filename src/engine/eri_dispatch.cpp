// SPDX-License-Identifier: Apache-2.0
//
// Unified ERI dispatch heuristics, cost-envelope models, 1st/2nd derivative
// backend planning, and translational-invariance dropped-center selection.

#include "eri_dispatch.hpp"

#include "math_tables.hpp"
#include "md_eri_simd.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_direct.hpp"
#include "wigner_so3.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace libaoint::engine {

namespace {

// Calibrated x86-64 AVX2/FMA cost-envelope parameters (in nanoseconds) comparing
// Global Direct Rys, PH-CYL + SO(3)/Cartesian Direct Rys, and generated PH+MD.
struct DispatchCostParams {
    double ket_simd4_pair_weight = 0.74;

    double glob_base_ns = 240.0;
    double glob_per_cart_ns = 1.45;
    double glob_swap_base_ns = 280.0;
    double glob_swap_per_cart_ns = 1.70;
    double glob_pair_setup_ns = 135.0;
    double rys_root_rep_ns = 0.52;

    double ph_coplanar_parity_factor = 0.52;
    double ph_so3_base_ns = 400.0;
    double ph_so3_swap_base_ns = 440.0;
    double ph_so3_per_rep_ns = 0.35;
    double ph_so3_per_pure_ns = 0.70;
    double ph_so3_swap_per_pure_ns = 0.82;
    double ph_cart_low_l_base_ns = 540.0;
    double ph_cart_low_l_per_cart_ns = 1.65;
    double ph_cart_high_l_base_ns = 820.0;
    double ph_cart_high_l_per_cart_ns = 1.85;
    double ph_cart_swap_base_ns = 40.0;
    double ph_cart_swap_per_cart_ns = 0.18;
    double ph_pair_setup_ns = 115.0;

    double phmd_single_bra_blocks = 1.35;
    double phmd_coplanar_factor = 0.45;

    double phmd_deriv1_pair_kernel_nvar = 1.35;
    double phmd_deriv1_high_l_penalty = 2.8;
    double phmd_deriv2_high_l_penalty = 2.2;
};

inline constexpr DispatchCostParams kDispatchCost{};

inline int cyl_class_count(int la, int lb) noexcept
{
    return (la + 1) * (lb + 1) * (la + lb + 2) / 2;
}

inline bool same_center3(const double P[3], const double Q[3]) noexcept
{
    return P[0] == Q[0] && P[1] == Q[1] && P[2] == Q[2];
}

inline double rys_ket_simd_pairs(int kb, int kk) noexcept
{
    return static_cast<double>(kb) *
           (kDispatchCost.ket_simd4_pair_weight * static_cast<double>(kk & ~3) +
            static_cast<double>(kk & 3));
}

bool use_f_phmd_kernels_for_quartet(int la, int lb, int lc, int ld) noexcept
{
    const int ltotal = la + lb + lc + ld;
    const int q_lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (q_lmax > 3) return false;
    return ltotal <= kPhmdFLTotalLimit;
}

bool phmd_deriv1_center_supported(const std::array<int, 4>& base_l, int center) noexcept
{
    const auto idx = static_cast<std::size_t>(center);
    auto lr = base_l;
    lr[idx] += 1;
    if (base_l[idx] > 0 && use_phmd_deriv_pair(lr, center)) return true;
    if (!use_phmd_quartet(lr)) return false;
    if (base_l[idx] == 0) return true;
    auto ll = base_l;
    ll[idx] -= 1;
    return use_phmd_quartet(ll);
}

bool phmd_deriv2_pair_supported(const std::array<int, 4>& base_l, int X, int Y) noexcept
{
    auto lrr = base_l;
    lrr[static_cast<std::size_t>(X)] += 1;
    lrr[static_cast<std::size_t>(Y)] += 1;
    return use_phmd_quartet(lrr) ||
           ((X == Y || base_l[static_cast<std::size_t>(Y)] > 0) &&
            use_phmd_deriv_pair(lrr, Y)) ||
           (base_l[static_cast<std::size_t>(X)] > 0 &&
            use_phmd_deriv_pair(lrr, X));
}

}  // namespace

unsigned real_shell_mask(const std::array<const md_eri::Shell*, 4>& shells) noexcept
{
    unsigned mask = 0;
    for (int c = 0; c < 4; ++c) {
        if (!is_unit_shell(*shells[static_cast<std::size_t>(c)])) {
            mask |= (1u << c);
        }
    }
    return mask;
}

std::size_t quartet_primitive_k4(const std::array<const md_eri::Shell*, 4>& shells) noexcept
{
    std::size_t prod = 1u;
    for (int c = 0; c < 4; ++c) {
        const std::size_t n = shells[static_cast<std::size_t>(c)]->primitives.size();
        if (n == 0u) return 0u;
        if (prod > std::numeric_limits<std::size_t>::max() / n) {
            return std::numeric_limits<std::size_t>::max();
        }
        prod *= n;
    }
    return prod;
}

RysDirectCostChoice evaluate_rys_direct_cost_envelope(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    int k_bra, int k_ket,
    const std::array<ShellAxisMode, 4>& modes,
    int n_op_passes) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    const int nroots_tot = ((lsum / 2) + 1) * std::max(1, n_op_passes);

    const bool same_ab = same_center3(A, B);
    const bool same_cd = same_center3(C, D);
    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    const int n_cart4 = nAB * nCD;

    const int rep_ab_glob = same_ab ? ncart(la + lb) : nAB;
    const int rep_cd_glob = same_cd ? ncart(lc + ld) : nCD;
    const int t_glob = rep_ab_glob * rep_cd_glob;

    const double c_glob_no =
        kDispatchCost.glob_base_ns +
        kDispatchCost.glob_per_cart_ns * static_cast<double>(n_cart4) +
        (kDispatchCost.glob_pair_setup_ns +
         kDispatchCost.rys_root_rep_ns * static_cast<double>(nroots_tot) *
             static_cast<double>(t_glob)) *
            rys_ket_simd_pairs(k_bra, k_ket);
    const double c_glob_sw =
        kDispatchCost.glob_swap_base_ns +
        kDispatchCost.glob_swap_per_cart_ns * static_cast<double>(n_cart4) +
        (kDispatchCost.glob_pair_setup_ns +
         kDispatchCost.rys_root_rep_ns * static_cast<double>(nroots_tot) *
             static_cast<double>(t_glob)) *
            rys_ket_simd_pairs(k_ket, k_bra);
    const bool glob_swap = (c_glob_sw < c_glob_no);

    RysDirectCostChoice res{false, glob_swap, glob_swap ? c_glob_sw : c_glob_no};
    const double c_glob = res.best_cost_ns;
    if (!use_ph_direct_rys(la, lb, lc, ld)) return res;
    if (k_bra == 1 && k_ket == 1 && lmax <= 2 && !same_ab && !same_cd) return res;

    const int rep_ab_no = same_ab ? ncart(la + lb) : cyl_class_count(la, lb);
    const int rep_cd_no = same_cd ? ncart(lc + ld)
                                  : (same_ab ? cyl_class_count(lc, ld) : nCD);
    const int t_ph_no = rep_ab_no * rep_cd_no;

    const int rep_ab_sw = same_cd ? ncart(lc + ld) : cyl_class_count(lc, ld);
    const int rep_cd_sw = same_ab ? ncart(la + lb)
                                  : (same_cd ? cyl_class_count(la, lb) : nAB);
    const int t_ph_sw = rep_ab_sw * rep_cd_sw;

    const bool coplanar_ph =
        same_ab || same_cd ||
        centers_are_coplanar({A[0], A[1], A[2]}, {B[0], B[1], B[2]},
                             {C[0], C[1], C[2]}, {D[0], D[1], D[2]});
    const double parity_fac = coplanar_ph ? kDispatchCost.ph_coplanar_parity_factor : 1.0;
    const double t_ph_no_eff = parity_fac * static_cast<double>(t_ph_no);
    const double t_ph_sw_eff = parity_fac * static_cast<double>(t_ph_sw);
    const double t_glob_d = static_cast<double>(t_glob);

    if (std::min(t_ph_no_eff, t_ph_sw_eff) >= t_glob_d) return res;

    double rot_no = 0.0;
    double rot_sw = 0.0;
    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        const double n_pure4 = static_cast<double>(2 * la + 1) * (2 * lb + 1) *
                               (2 * lc + 1) * (2 * ld + 1);
        rot_no = kDispatchCost.ph_so3_base_ns +
                 kDispatchCost.ph_so3_per_rep_ns * static_cast<double>(t_ph_no) +
                 kDispatchCost.ph_so3_per_pure_ns * n_pure4;
        rot_sw = kDispatchCost.ph_so3_swap_base_ns +
                 kDispatchCost.ph_so3_per_rep_ns * static_cast<double>(t_ph_sw) +
                 kDispatchCost.ph_so3_swap_per_pure_ns * n_pure4;
    } else {
        const double rot_fixed =
            (lmax <= 3)
                ? (kDispatchCost.ph_cart_low_l_base_ns +
                   kDispatchCost.ph_cart_low_l_per_cart_ns * static_cast<double>(n_cart4))
                : (kDispatchCost.ph_cart_high_l_base_ns +
                   kDispatchCost.ph_cart_high_l_per_cart_ns * static_cast<double>(n_cart4));
        rot_no = rot_fixed;
        rot_sw = rot_fixed + kDispatchCost.ph_cart_swap_base_ns +
                 kDispatchCost.ph_cart_swap_per_cart_ns * static_cast<double>(n_cart4);
    }

    const double c_ph_no =
        rot_no +
        (kDispatchCost.ph_pair_setup_ns +
         kDispatchCost.rys_root_rep_ns * static_cast<double>(nroots_tot) * t_ph_no_eff) *
            rys_ket_simd_pairs(k_bra, k_ket);
    const double c_ph_sw =
        rot_sw +
        (kDispatchCost.ph_pair_setup_ns +
         kDispatchCost.rys_root_rep_ns * static_cast<double>(nroots_tot) * t_ph_sw_eff) *
            rys_ket_simd_pairs(k_ket, k_bra);

    if (c_ph_sw < c_ph_no && c_ph_sw < c_glob && t_ph_sw_eff < t_glob_d) {
        return {true, true, c_ph_sw};
    }
    if (c_ph_no < c_glob && t_ph_no_eff < t_glob_d) {
        return {true, false, c_ph_no};
    }
    return res;
}

bool use_phmd_quartet(const std::array<int, 4>& l) noexcept
{
    if (std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) > kEngineMaxL) return false;
    const PhmdCanon cn = canonicalize_phmd(l);
    const bool quartet_has_f_sh = std::max(std::max(l[0], l[1]), std::max(l[2], l[3])) >= 3;
    const bool enable_f_phmd_kernels =
        !quartet_has_f_sh ||
        use_f_phmd_kernels_for_quartet(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
    return enable_f_phmd_kernels && phmd_has_kernel(cn.l[0], cn.l[1], cn.l[2], cn.l[3]);
}

bool use_phmd_deriv_pair(const std::array<int, 4>& l_raised, int pos) noexcept
{
    if (pos < 0 || pos > 3) return false;
    if (std::max(std::max(l_raised[0], l_raised[1]),
                 std::max(l_raised[2], l_raised[3])) > 3) {
        return false;
    }
    PhmdCanon c = canonicalize_phmd(l_raised);
    int slot = 0;
    while (c.pos[static_cast<std::size_t>(slot)] != pos) ++slot;
    if (slot >= 2 && c.l[0] == c.l[2] && c.l[1] == c.l[3]) {
        slot -= 2;
    }
    if (slot == 1 && c.l[0] == c.l[1]) {
        slot = 0;
    } else if (slot == 3 && c.l[2] == c.l[3]) {
        slot = 2;
    }
    return phmd_has_pair_kernel(c.l[0], c.l[1], c.l[2], c.l[3], slot);
}

bool prefer_phmd_quartet_k(
    const QuartetConfig& config,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const md_eri::Shell& c, const md_eri::Shell& d)
{
    if ((a.l | b.l | c.l | d.l) < 0) return false;
    const int qmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    const int qmin = std::min(std::min(a.l, b.l), std::min(c.l, d.l));
    const int lsum = a.l + b.l + c.l + d.l;
    if (config.kernel == nullptr && qmax <= 2 && qmin >= 1 &&
        a.primitives.size() == 1 && b.primitives.size() == 1 &&
        c.primitives.size() == 1 && d.primitives.size() == 1 &&
        !centers_are_coplanar(a.center, b.center, c.center, d.center)) {
        return false;
    }
    if (qmax <= 2 && lsum <= 6) [[likely]] return true;

    const std::array<int, 4> l{a.l, b.l, c.l, d.l};
    if (config.kernel != nullptr) {
        return use_phmd_quartet(l);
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
        (kb_eff == 1) ? kDispatchCost.phmd_single_bra_blocks
                      : static_cast<double>((kb_eff + 3) / 4);
    double c_phmd = 0.0;
    if (L == 7) {
        if (lc + ld == 1) {
            c_phmd = 1500.0 + 650.0 * kk_eff + 800.0 * bra_blocks * kk_eff;
        } else if (ld == 0) {
            c_phmd = 800.0 + 2200.0 * kk_eff + 450.0 * bra_blocks * kk_eff;
        } else {
            c_phmd = 1200.0 + 2900.0 * kk_eff + 550.0 * bra_blocks * kk_eff;
        }
    } else {
        c_phmd = 3000.0 + 7800.0 * kk_eff + 1400.0 * bra_blocks * kk_eff;
    }
    if (coplanar) c_phmd *= kDispatchCost.phmd_coplanar_factor;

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

DerivDispatchPlan plan_eri_deriv_dispatch(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    unsigned eval_mask) noexcept
{
    DerivDispatchPlan plan;
    plan.real_mask = real_shell_mask(shells);
    plan.unit_zero_mask = (eval_mask & 0xFu) & ~plan.real_mask;
    plan.active_mask = (eval_mask & 0xFu) & plan.real_mask;
    if (plan.active_mask == 0u || (deriv_order != 1 && deriv_order != 2)) return plan;

    if (plan.real_mask == 0b0101u) {
        plan.is_df_2center = true;
        return plan;
    }

    const bool invalid_unit_pair =
        ((plan.real_mask & 0b0011u) == 0u) || ((plan.real_mask & 0b1100u) == 0u);
    const std::array<int, 4> base_l{
        shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
    const int base_lsum = base_l[0] + base_l[1] + base_l[2] + base_l[3];
    const bool can_direct_rys =
        rys_config_total_roots(config, (base_lsum + deriv_order) / 2 + 1, invalid_unit_pair) >= 0;
    const bool sep_1root = is_1root_per_term_rys_kernel(config.kernel);

    if (can_direct_rys && config.kernel != nullptr &&
        config.kernel->terms.size() == 1u && sep_1root) {
        plan.rys_before_ss_k4_limit =
            (deriv_order == 1) ? kDirectRysDeriv1SeparableK4Limit
                               : kDirectRysDeriv2SeparableK4Limit;
    }

    plan.try_hermite_ss_side =
        !invalid_unit_pair && (base_l[0] + base_l[1] == 0 || base_l[2] + base_l[3] == 0);

    const bool is_3c = (std::popcount(plan.real_mask) == 3);
    const std::size_t k4_bound = quartet_primitive_k4(shells);

    if (deriv_order == 1) {
        if (can_direct_rys && config.kernel == nullptr) {
            if (is_3c) {
                plan.rys_full_k4_limit =
                    std::max(plan.rys_full_k4_limit, kDirectRysDeriv13cK4Limit);
            }
            if ((k4_bound == 1u ||
                 (base_lsum >= 7 && k4_bound <= kDirectRysDeriv1HighLNonCoplanarK4Limit)) &&
                !centers_are_coplanar(shells[0]->center, shells[1]->center,
                                      shells[2]->center, shells[3]->center)) {
                plan.rys_full_k4_limit =
                    std::max(plan.rys_full_k4_limit, kDirectRysDeriv1HighLNonCoplanarK4Limit);
            }
        }

        unsigned non_phmd = 0;
        for (int c = 0; c < 4; ++c) {
            if ((plan.active_mask & (1u << c)) == 0u) continue;
            if (!phmd_deriv1_center_supported(base_l, c)) non_phmd |= (1u << c);
        }
        plan.non_phmd_mask = non_phmd;
        if (non_phmd != 0u) {
            if (can_direct_rys) {
                const std::size_t all_lim =
                    sep_1root ? kDirectRysDeriv1NonPhmdK4Limit : kDirectRysDeriv1AllK4Limit;
                plan.rys_full_k4_limit = std::max(plan.rys_full_k4_limit, all_lim);
                plan.rys_partial_mask = non_phmd;
                plan.rys_partial_k4_limit = kDirectRysDeriv1NonPhmdK4Limit;
            }
            plan.use_general_md_d1 = (config.kernel != nullptr);
        }
    } else {
        if (can_direct_rys) {
            if (config.kernel == nullptr) {
                if (is_3c) {
                    plan.rys_full_k4_limit =
                        std::max(plan.rys_full_k4_limit, kDirectRysDeriv23cK4Limit);
                }
                if (!is_3c && k4_bound == 1u &&
                    !centers_are_coplanar(shells[0]->center, shells[1]->center,
                                          shells[2]->center, shells[3]->center)) {
                    plan.rys_full_k4_limit = std::max<std::size_t>(plan.rys_full_k4_limit, 1u);
                }
            }
            bool any_non_phmd = false;
            bool all_non_phmd = true;
            for (int X = 0; X < 4; ++X) {
                if ((plan.active_mask & (1u << X)) == 0u) continue;
                for (int Y = X; Y < 4; ++Y) {
                    if ((plan.active_mask & (1u << Y)) == 0u) continue;
                    if (!phmd_deriv2_pair_supported(base_l, X, Y)) {
                        any_non_phmd = true;
                    } else {
                        all_non_phmd = false;
                    }
                }
            }
            if (any_non_phmd) {
                const int max_base_l =
                    std::max(std::max(base_l[0], base_l[1]), std::max(base_l[2], base_l[3]));
                const std::size_t mixed_limit =
                    sep_1root ? kDirectRysDeriv1NonPhmdK4Limit
                              : ((max_base_l >= 3) ? kDirectRysDeriv2HighLMixedK4Limit
                                                   : kDirectRysDeriv2MixedK4Limit);
                const std::size_t non_phmd_lim =
                    all_non_phmd ? (sep_1root ? kDirectRysDeriv1NonPhmdK4Limit
                                              : kDirectRysDeriv2AllNonPhmdK4Limit)
                                 : mixed_limit;
                plan.rys_full_k4_limit = std::max(plan.rys_full_k4_limit, non_phmd_lim);
            }
        }
    }

    return plan;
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
    const std::array<std::int64_t, 4> np{
        static_cast<std::int64_t>(shells[0]->primitives.size()),
        static_cast<std::int64_t>(shells[1]->primitives.size()),
        static_cast<std::int64_t>(shells[2]->primitives.size()),
        static_cast<std::int64_t>(shells[3]->primitives.size())};
    const std::int64_t k_ab = np[0] * np[1];
    const std::int64_t k_cd = np[2] * np[3];
    const std::size_t k4 = quartet_primitive_k4(shells);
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
    const unsigned rmask = real_shell_mask(shells);
    const bool is_3c = (std::popcount(rmask) == 3);
    const bool non_ss_both = (bl[0] + bl[1] >= 1) && (bl[2] + bl[3] >= 1);
    const bool single_term_sep =
        config.kernel != nullptr && config.kernel->terms.size() == 1u &&
        is_1root_per_term_rys_kernel(config.kernel);

    // Check via `plan_eri_deriv_dispatch` whether dropping an active center routes
    // the remaining centers through 1-pass Direct Rys (rather than Hermite (s,s)
    // or PH+MD shift-and-fold).
    bool direct_rys_1pass = false;
    if ((ncenter == 3 || ncenter == 4) &&
        (config.kernel == nullptr || single_term_sep) &&
        (non_ss_both || max_act_l >= 4 || single_term_sep)) {
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const unsigned m = center_mask & ~(1u << pos);
            if (!is_3c && config.kernel == nullptr && deriv_order == 1 &&
                max_act_l == 3 && lsum + 1 <= kPhmdPairMaxLTotal &&
                (m & f_or_higher_mask) == 0u) {
                continue;
            }
            const auto p = plan_eri_deriv_dispatch(config, shells, deriv_order, m);
            const std::size_t lim = std::max(p.rys_before_ss_k4_limit, p.rys_full_k4_limit);
            if (lim > 0u && k4 <= lim) {
                direct_rys_1pass = true;
                break;
            }
        }
    }

    auto shell_max_exp = [](const md_eri::Shell& s) noexcept {
        double mx = 0.0;
        for (const auto& p : s.primitives) {
            if (p.exponent > mx) mx = p.exponent;
        }
        return mx;
    };

    if (direct_rys_1pass) {
        const int d_shift = deriv_order;
        const bool same_ab =
            is_unit_shell(*shells[0]) || is_unit_shell(*shells[1]) ||
            same_center3(shells[0]->center.data(), shells[1]->center.data());
        const bool same_cd =
            is_unit_shell(*shells[2]) || is_unit_shell(*shells[3]) ||
            same_center3(shells[2]->center.data(), shells[3]->center.data());
        const std::array<double, 4> max_exp{
            shell_max_exp(*shells[0]), shell_max_exp(*shells[1]),
            shell_max_exp(*shells[2]), shell_max_exp(*shells[3])};
        auto pair_axis_cost = [](int l0, int l1, bool same_center) noexcept {
            const double full_2d = static_cast<double>((l0 + 1) * (l1 + 1));
            if (!same_center) return full_2d;
            const double sum_1d = static_cast<double>(l0 + l1 + 1);
            return (l0 == 0 || l1 == 0) ? sum_1d : (0.35 * full_2d + 0.65 * sum_1d);
        };

        const int max_allowed_ext = is_3c ? kGeneralMaxL : kEngineMaxL;
        double best_cost = std::numeric_limits<double>::infinity();
        double best_drop_exp = -1.0;
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            const unsigned m = center_mask & ~(1u << pos);
            if (!is_3c && config.kernel == nullptr && deriv_order == 1 &&
                max_act_l == 3 && lsum + 1 <= kPhmdPairMaxLTotal &&
                (m & f_or_higher_mask) == 0u) {
                continue;
            }
            const auto p = plan_eri_deriv_dispatch(config, shells, deriv_order, m);
            const std::size_t lim = std::max(p.rys_before_ss_k4_limit, p.rys_full_k4_limit);
            if (lim == 0u || k4 > lim) continue;

            const int le0 = bl[0] + ((m & 1u) ? d_shift : 0);
            const int le1 = bl[1] + ((m & 2u) ? d_shift : 0);
            const int le2 = bl[2] + ((m & 4u) ? d_shift : 0);
            const int le3 = bl[3] + ((m & 8u) ? d_shift : 0);
            const int max_e = std::max(std::max(le0, le1), std::max(le2, le3));
            if (max_e > max_allowed_ext) continue;

            // Compact HRR-free Direct Rys builds [ld_e+1][lc_e+1][lb_e+1][la_e+1]
            // directly via 4-center VRR (collapsing to 1D sum along coincident pairs).
            double cost = pair_axis_cost(le0, le1, same_ab) *
                          pair_axis_cost(le2, le3, same_cd);
            for (int c = 0; c < 4; ++c) {
                if (m & (1u << c)) cost += 0.35 * ncart(bl[c]);
            }
            // On exact ties, drop the tighter shell to avoid scaling its active
            // derivative slices by large 2*alpha / 4*alpha^2 factors.
            const double drop_exp = max_exp[static_cast<std::size_t>(pos)];
            if (cost < best_cost || (cost == best_cost && drop_exp > best_drop_exp)) {
                best_cost = cost;
                best_drop_exp = drop_exp;
                dropped = pos;
            }
        }
    }

    if (dropped < 0) {
        if (n_max_ties <= 1) {
            dropped = first_max_pos;
        } else {
            std::int64_t best_score = std::numeric_limits<std::int64_t>::min();
            double best_drop_exp = -1.0;
            const int L_raised = lsum + deriv_order;
            for (int pos = 0; pos < 4; ++pos) {
                if ((center_mask & (1u << pos)) == 0 || bl[pos] != max_act_l) continue;
                const int partner = pos ^ 1;
                const std::int64_t side_k = (pos < 2) ? k_ab : k_cd;
                const std::int64_t other_k = (pos < 2) ? k_cd : k_ab;
                std::int64_t score = 10000LL * bl[partner];
                if (L_raised <= 3) {
                    score += 64LL * side_k + 8LL * np[pos];
                } else if (L_raised >= 5) {
                    score += 64LL * other_k + 4LL * np[pos];
                } else {
                    score += 8LL * np[pos] + side_k;
                }
                const double drop_exp = shell_max_exp(*shells[static_cast<std::size_t>(pos)]);
                if (score > best_score || (score == best_score && drop_exp > best_drop_exp)) {
                    best_score = score;
                    best_drop_exp = drop_exp;
                    dropped = pos;
                }
            }
        }
    }
    return dropped;
}

namespace {

double estimate_slot_deriv1_cost(
    const std::array<const md_eri::Shell*, 4>& shells,
    int pos) noexcept
{
    const std::array<int, 4> bl{
        shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
    const int l_pos = bl[static_cast<std::size_t>(pos)];
    const int l_partner = bl[static_cast<std::size_t>(pos ^ 1)];
    auto l_raised = bl;
    l_raised[static_cast<std::size_t>(pos)] += 1;

    const double nvar =
        (l_pos == 0)
            ? 1.0
            : (use_phmd_deriv_pair(l_raised, pos) ? kDispatchCost.phmd_deriv1_pair_kernel_nvar
                                                  : 2.0);
    const double high_l_penalty =
        (l_pos + 1 >= 4) ? kDispatchCost.phmd_deriv1_high_l_penalty : 1.0;

    const std::size_t np0 = shells[0]->primitives.size();
    const std::size_t np1 = shells[1]->primitives.size();
    const std::size_t np2 = shells[2]->primitives.size();
    const std::size_t np3 = shells[3]->primitives.size();
    const double k_side =
        static_cast<double>((pos < 2) ? (np0 * np1) : (np2 * np3));
    const double k_other =
        static_cast<double>((pos < 2) ? (np2 * np3) : (np0 * np1));

    const double angular_work =
        static_cast<double>(ncart(l_pos + 1) * std::max<int>(1, ncart(l_partner)));
    return nvar * high_l_penalty * angular_work * (6.0 + k_side + 0.35 * k_other);
}

}  // namespace

int choose_derivative_dropped_atom_group(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    int group_count,
    const std::array<std::uint8_t, 4>& center_mask_of_group) noexcept
{
    if (group_count <= 0) return -1;
    if (group_count == 1) return 0;
    if (group_count == 4) {
        const int dropped = choose_derivative_dropped_center(config, shells, deriv_order, 0xFu);
        return (dropped >= 0) ? dropped : 3;
    }

    double best_saved = -1.0;
    int best_group = 0;
    for (int g = 0; g < group_count; ++g) {
        const std::uint8_t cmask = center_mask_of_group[static_cast<std::size_t>(g)];
        double saved = 0.0;
        for (int pos = 0; pos < 4; ++pos) {
            if ((cmask & (1u << pos)) == 0) continue;
            const double c1 = estimate_slot_deriv1_cost(shells, pos);
            if (deriv_order >= 2) {
                const int lp = shells[static_cast<std::size_t>(pos)]->l;
                const double hi2 =
                    (lp + 2 >= 4) ? kDispatchCost.phmd_deriv2_high_l_penalty : 1.0;
                saved += hi2 * c1 * static_cast<double>(ncart(lp + 2)) /
                         static_cast<double>(ncart(lp + 1));
            } else {
                saved += c1;
            }
        }
        if (saved > best_saved) {
            best_saved = saved;
            best_group = g;
        }
    }
    return best_group;
}

}  // namespace libaoint::engine
