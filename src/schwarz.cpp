// SPDX-License-Identifier: Apache-2.0

#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_params.hpp"

#include "engine/axis_transform.hpp"
#include "engine/derivative_shift.hpp"
#include "engine/eri_quartet.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint {

Deriv1QuartetClass classify_deriv1_quartet_atoms(
    int atom_a, int atom_b, int atom_c, int atom_d) noexcept
{
    const int a = (atom_a >= 0) ? atom_a : -1;
    const int b = (atom_b >= 0) ? atom_b : -2;
    const int c = (atom_c >= 0) ? atom_c : -3;
    const int d = (atom_d >= 0) ? atom_d : -4;

    const bool ab = (a == b);
    const bool ac = (a == c);
    const bool ad = (a == d);
    const bool bc = (b == c);
    const bool bd = (b == d);
    const bool cd = (c == d);

    if (ab && ac && ad) return Deriv1QuartetClass::AaAa;
    if (!ab && bc && bd) return Deriv1QuartetClass::AbBb;
    if (!ab && ac && ad) return Deriv1QuartetClass::BaBb;
    if (ab && !ac && bd) return Deriv1QuartetClass::BbAb;
    if (ab && ac && !ad) return Deriv1QuartetClass::BbBa;
    if (ab && cd && !ac) return Deriv1QuartetClass::AaBb;
    if (ac && bd && !ab) return Deriv1QuartetClass::AbAb;
    if (ad && bc && !ab) return Deriv1QuartetClass::AbBa;
    if (cd && !ab && !ac && !bc) return Deriv1QuartetClass::AbCc;
    if (ab && !cd && !ac && !ad) return Deriv1QuartetClass::CcAb;
    if (ac && !ab && !ad && !bd) return Deriv1QuartetClass::BaBc;
    if (ad && !ab && !ac && !bc) return Deriv1QuartetClass::BaCb;
    if (bc && !ab && !bd && !ad) return Deriv1QuartetClass::AbBc;
    if (bd && !ab && !bc && !ac) return Deriv1QuartetClass::AbCb;
    return Deriv1QuartetClass::AbCd;
}

namespace {

struct PairBoundRecord {
    double eri = 0.0;
    double sqrt_eri = 0.0;
    std::array<double, 3> d_first{{0.0, 0.0, 0.0}};
    std::array<double, 3> d_second{{0.0, 0.0, 0.0}};
    std::array<double, 3> sqrt_d_first{{0.0, 0.0, 0.0}};
    std::array<double, 3> sqrt_d_second{{0.0, 0.0, 0.0}};
};

struct SparseShiftTerm {
    int kind = 0;  // 0 = raised (l + 1), 1 = lowered (l - 1)
    int idx = 0;   // Cartesian component index in shifted shell
    double weight = 0.0;
};

using ShellDerivBasis = std::array<std::vector<std::vector<SparseShiftTerm>>, 3>;

// Build sparse mapping from target basis functions `mu in [0, dim_out)` of a
// shell `(l, mode)` to uniform-Cartesian components of its `l + 1` (kind 0) and
// `l - 1` (kind 1) derivative-shifted shells for each axis `u in {0, 1, 2}`.
ShellDerivBasis build_shell_deriv_basis(int l, engine::ShellAxisMode mode)
{
    const auto& ftab = engine::fused_transform_tables();
    const int nc = ncart(l);
    const int nout = engine::axis_output_dim(l, mode);
    const int nc_up = ncart(l + 1);
    const int nc_dn = (l > 0) ? ncart(l - 1) : 0;

    auto t_elem = [&](int mu, int s) -> double {
        if (l <= 0 || mode == engine::ShellAxisMode::uniform_cartesian ||
            (l == 1 && mode == engine::ShellAxisMode::xl_cartesian)) {
            return (mu == s) ? 1.0 : 0.0;
        }
        if (mode == engine::ShellAxisMode::xl_cartesian) {
            return (mu == s) ? ftab.inv_corr[static_cast<std::size_t>(l)][static_cast<std::size_t>(s)]
                             : 0.0;
        }
        if (mode == engine::ShellAxisMode::pure_standard) {
            return ftab.dense_std_over_corr[static_cast<std::size_t>(l)]
                                           [static_cast<std::size_t>(mu * nc + s)];
        }
        return ftab.dense_gauss_over_corr[static_cast<std::size_t>(l)]
                                         [static_cast<std::size_t>(mu * nc + s)];
    };

    ShellDerivBasis out;
    std::vector<double> acc_up(static_cast<std::size_t>(nc_up), 0.0);
    std::vector<double> acc_dn(static_cast<std::size_t>(std::max(1, nc_dn)), 0.0);

    for (int ax = 0; ax < 3; ++ax) {
        const auto& st = engine::derivative_shift_tables(l, ax);
        auto& by_mu = out[static_cast<std::size_t>(ax)];
        by_mu.resize(static_cast<std::size_t>(nout));

        for (int mu = 0; mu < nout; ++mu) {
            std::fill(acc_up.begin(), acc_up.end(), 0.0);
            if (nc_dn > 0) std::fill(acc_dn.begin(), acc_dn.end(), 0.0);

            for (int s = 0; s < nc; ++s) {
                const double t_ms = t_elem(mu, s);
                if (t_ms == 0.0) continue;
                const int up_idx = st.raised.shifted_by_source[static_cast<std::size_t>(s)];
                if (up_idx >= 0) {
                    acc_up[static_cast<std::size_t>(up_idx)] +=
                        t_ms * st.raised.scale_by_source[static_cast<std::size_t>(s)];
                }
                if (st.lowered.present) {
                    const int dn_idx = st.lowered.shifted_by_source[static_cast<std::size_t>(s)];
                    if (dn_idx >= 0) {
                        acc_dn[static_cast<std::size_t>(dn_idx)] +=
                            t_ms * st.lowered.scale_by_source[static_cast<std::size_t>(s)];
                    }
                }
            }

            auto& terms = by_mu[static_cast<std::size_t>(mu)];
            for (int t = 0; t < nc_up; ++t) {
                const double w = acc_up[static_cast<std::size_t>(t)];
                if (w != 0.0) terms.push_back({0, t, w});
            }
            for (int t = 0; t < nc_dn; ++t) {
                const double w = acc_dn[static_cast<std::size_t>(t)];
                if (w != 0.0) terms.push_back({1, t, w});
            }
        }
    }
    return out;
}

struct SinglePairDerivWork {
    engine::md_eri::Shell up;
    engine::md_eri::Shell dn;
    std::vector<double> m_uu;
    std::vector<double> m_ud;
    std::vector<double> m_dd;
};

// Compute exact `max_{mu in a, nu in b} |(d_u mu  nu | d_u mu  nu)|` for all 3
// axes `u in {0, 1, 2}` from at most 3 axis-independent shifted self-quartets.
std::array<double, 3> compute_exact_single_deriv_pair_bounds(
    const engine::QuartetConfig& base_cfg,
    const engine::md_eri::Shell& sh_a,
    const ShellDerivBasis& basis_a,
    const engine::md_eri::Shell& sh_b,
    engine::ShellAxisMode mode_b,
    SinglePairDerivWork& work)
{
    const int la = sh_a.l;
    const int nb = engine::axis_output_dim(sh_b.l, mode_b);
    const int nc_up = ncart(la + 1);
    const int nc_dn = (la > 0) ? ncart(la - 1) : 0;

    engine::make_derivative_shifted_shell(sh_a, 1, la + 1, work.up, /*update_uid=*/true);
    if (la > 0) {
        engine::make_derivative_shifted_shell(sh_a, 1, la - 1, work.dn, /*update_uid=*/true);
    }

    engine::QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {
        engine::ShellAxisMode::uniform_cartesian,
        mode_b,
        engine::ShellAxisMode::uniform_cartesian,
        mode_b,
    };

    const std::size_t row_up = static_cast<std::size_t>(nc_up * nb);
    const std::size_t row_dn = static_cast<std::size_t>(nc_dn * nb);

    work.m_uu.resize(row_up * row_up);
    engine::compute_quartet(cfg, work.up, sh_b, work.up, sh_b, work.m_uu.data());

    if (la > 0) {
        work.m_ud.resize(row_up * row_dn);
        work.m_dd.resize(row_dn * row_dn);
        engine::compute_quartet(cfg, work.up, sh_b, work.dn, sh_b, work.m_ud.data());
        engine::compute_quartet(cfg, work.dn, sh_b, work.dn, sh_b, work.m_dd.data());
    }

    auto lookup = [&](int k1, int t1, int k2, int t2, int nu) noexcept -> double {
        const auto r1 = static_cast<std::size_t>(t1 * nb + nu);
        const auto r2 = static_cast<std::size_t>(t2 * nb + nu);
        if (k1 == 0 && k2 == 0) return work.m_uu[r1 * row_up + r2];
        if (k1 == 0 && k2 == 1) return work.m_ud[r1 * row_dn + r2];
        if (k1 == 1 && k2 == 0) return work.m_ud[r2 * row_dn + r1];
        return work.m_dd[r1 * row_dn + r2];
    };

    std::array<double, 3> best{{0.0, 0.0, 0.0}};
    for (int ax = 0; ax < 3; ++ax) {
        const auto& by_mu = basis_a[static_cast<std::size_t>(ax)];
        double max_val = 0.0;
        for (const auto& terms : by_mu) {
            const std::size_t nt = terms.size();
            if (nt == 0) continue;
            for (int nu = 0; nu < nb; ++nu) {
                double sum = 0.0;
                for (std::size_t p = 0; p < nt; ++p) {
                    const auto& tp = terms[p];
                    sum += tp.weight * tp.weight * lookup(tp.kind, tp.idx, tp.kind, tp.idx, nu);
                    for (std::size_t q = p + 1; q < nt; ++q) {
                        const auto& tq = terms[q];
                        sum += 2.0 * tp.weight * tq.weight *
                               lookup(tp.kind, tp.idx, tq.kind, tq.idx, nu);
                    }
                }
                max_val = std::max(max_val, std::abs(sum));
            }
        }
        best[static_cast<std::size_t>(ax)] = max_val;
    }
    return best;
}

struct DoubleShellDerivWork {
    engine::md_eri::Shell up;
    engine::md_eri::Shell dn;
    std::vector<double> q_uuuu;
    std::vector<double> q_uuud;
    std::vector<double> q_uudd;
    std::vector<double> q_udud;
    std::vector<double> q_uddd;
    std::vector<double> q_dddd;
};

// Compute exact `G_{a,u} = max_{mu in a} |(d_u mu d_u mu | d_u mu d_u mu)|` for
// `u in {0, 1, 2}` from the 6 canonical single-shell shifted self-quartets.
std::array<double, 3> compute_exact_double_shell_bounds(
    const engine::QuartetConfig& base_cfg,
    const engine::md_eri::Shell& sh_a,
    const ShellDerivBasis& basis_a,
    DoubleShellDerivWork& work)
{
    const int la = sh_a.l;
    const int nu = ncart(la + 1);
    const int nd = (la > 0) ? ncart(la - 1) : 0;

    engine::make_derivative_shifted_shell(sh_a, 1, la + 1, work.up, /*update_uid=*/true);
    if (la > 0) {
        engine::make_derivative_shifted_shell(sh_a, 1, la - 1, work.dn, /*update_uid=*/true);
    }

    engine::QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
        engine::ShellAxisMode::uniform_cartesian,
    };

    const auto suu = static_cast<std::size_t>(nu * nu);
    const auto sud = static_cast<std::size_t>(nu * nd);
    const auto sdd = static_cast<std::size_t>(nd * nd);

    work.q_uuuu.resize(suu * suu);
    engine::compute_quartet(cfg, work.up, work.up, work.up, work.up, work.q_uuuu.data());

    if (la > 0) {
        work.q_uuud.resize(suu * sud);
        work.q_uudd.resize(suu * sdd);
        work.q_udud.resize(sud * sud);
        work.q_uddd.resize(sud * sdd);
        work.q_dddd.resize(sdd * sdd);
        engine::compute_quartet(cfg, work.up, work.up, work.up, work.dn, work.q_uuud.data());
        engine::compute_quartet(cfg, work.up, work.up, work.dn, work.dn, work.q_uudd.data());
        engine::compute_quartet(cfg, work.up, work.dn, work.up, work.dn, work.q_udud.data());
        engine::compute_quartet(cfg, work.up, work.dn, work.dn, work.dn, work.q_uddd.data());
        engine::compute_quartet(cfg, work.dn, work.dn, work.dn, work.dn, work.q_dddd.data());
    }

    struct CanonPair {
        int pair_kind;       // 0 = (up,up), 1 = (up,dn), 2 = (dn,dn)
        std::size_t offset;  // linear index inside that pair space
        double weight;
    };

    auto lookup_4 = [&](int pk1, std::size_t off1, int pk2, std::size_t off2) noexcept -> double {
        if (pk1 > pk2) {
            std::swap(pk1, pk2);
            std::swap(off1, off2);
        }
        if (pk1 == 0 && pk2 == 0) return work.q_uuuu[off1 * suu + off2];
        if (pk1 == 0 && pk2 == 1) return work.q_uuud[off1 * sud + off2];
        if (pk1 == 0 && pk2 == 2) return work.q_uudd[off1 * sdd + off2];
        if (pk1 == 1 && pk2 == 1) return work.q_udud[off1 * sud + off2];
        if (pk1 == 1 && pk2 == 2) return work.q_uddd[off1 * sdd + off2];
        return work.q_dddd[off1 * sdd + off2];
    };

    std::array<double, 3> best{{0.0, 0.0, 0.0}};
    std::vector<CanonPair> pairs;
    for (int ax = 0; ax < 3; ++ax) {
        const auto& by_mu = basis_a[static_cast<std::size_t>(ax)];
        double max_val = 0.0;
        for (const auto& terms : by_mu) {
            const std::size_t nt = terms.size();
            if (nt == 0) continue;
            pairs.clear();
            pairs.reserve(nt * (nt + 1) / 2);
            for (std::size_t a = 0; a < nt; ++a) {
                for (std::size_t b = a; b < nt; ++b) {
                    int k1 = terms[a].kind, i1 = terms[a].idx;
                    int k2 = terms[b].kind, i2 = terms[b].idx;
                    if (k1 > k2) {
                        std::swap(k1, k2);
                        std::swap(i1, i2);
                    }
                    const int pk = k1 + k2;
                    const std::size_t off =
                        (pk == 0) ? static_cast<std::size_t>(i1 * nu + i2)
                        : (pk == 1) ? static_cast<std::size_t>(i1 * nd + i2)
                                    : static_cast<std::size_t>(i1 * nd + i2);
                    const double w =
                        (a == b ? 1.0 : 2.0) * terms[a].weight * terms[b].weight;
                    pairs.push_back({pk, off, w});
                }
            }
            double val = 0.0;
            const std::size_t np = pairs.size();
            for (std::size_t p = 0; p < np; ++p) {
                const auto& cp = pairs[p];
                val += cp.weight * cp.weight *
                       lookup_4(cp.pair_kind, cp.offset, cp.pair_kind, cp.offset);
                for (std::size_t q = p + 1; q < np; ++q) {
                    const auto& cq = pairs[q];
                    val += 2.0 * cp.weight * cq.weight *
                           lookup_4(cp.pair_kind, cp.offset, cq.pair_kind, cq.offset);
                }
            }
            max_val = std::max(max_val, std::abs(val));
        }
        best[static_cast<std::size_t>(ax)] = max_val;
    }
    return best;
}

bool unpack_two_body_params_and_check_psd(
    Operator oper,
    const any& params,
    double& out_omega,
    std::array<double, 3>& out_triple,
    ContractedGaussianGeminal& out_geminal)
{
    out_omega = 0.0;
    out_triple = {{0.0, 0.0, 0.0}};
    out_geminal.clear();

    switch (oper) {
    case Operator::coulomb:
    case Operator::delta:
        return true;

    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
        if (params.has_value()) {
            const auto* v = any_cast<scalar_type>(&params);
            if (!v || std::isnan(*v)) return false;
            out_omega = *v;
        }
        return true;

    case Operator::stg:
    case Operator::stg_x_coulomb:
        if (params.has_value()) {
            const auto* v = any_cast<scalar_type>(&params);
            if (!v || !(*v >= 0.0) || !std::isfinite(*v)) return false;
            out_omega = *v;
        }
        return true;

    case Operator::erfx_coulomb:
        if (params.has_value()) {
            const auto* tr = any_cast<std::array<scalar_type, 3>>(&params);
            if (!tr) return false;
            if (std::isnan((*tr)[0]) || !std::isfinite((*tr)[1]) || !std::isfinite((*tr)[2])) {
                return false;
            }
            out_triple = *tr;
            out_omega = (*tr)[0];
            // Write v(r) = c_sr * erfc(|w|r)/r + c_lr * erf(|w|r)/r.
            // Definite in Fourier and real space iff c_sr and c_lr share sign.
            const double w = (*tr)[0];
            const double lam = (*tr)[1];
            const double sig = (*tr)[2];
            if (w == 0.0) return true;  // reduces to sig / r
            if (std::isinf(w)) return true;
            // Exact Fourier coefficients at k->0 and k->inf:
            // v(r) = full/r + erf_s * erf(|w|r)/r with full = sig, erf_s = sign(w)*(lam - sig).
            // FT(k) = (4 pi / k^2) [ full * (1 - exp(-k^2/4w^2)) + (full + erf_s) * exp(-k^2/4w^2) ].
            // Monotone between limits `full` (k->inf) and `full + erf_s` (k->0).
            const double full = sig;
            const double erf_s = (w >= 0.0) ? (lam - sig) : (sig - lam);
            const double lim_inf = full;
            const double lim_zero = full + erf_s;
            return (lim_inf >= 0.0 && lim_zero >= 0.0) ||
                   (lim_inf <= 0.0 && lim_zero <= 0.0);
        }
        return true;

    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
        if (params.has_value()) {
            const auto* gem = any_cast<ContractedGaussianGeminal>(&params);
            if (!gem) return false;
            bool has_pos = false, has_neg = false;
            for (const auto& g : *gem) {
                if (!(g.first >= 0.0) || !std::isfinite(g.first) || !std::isfinite(g.second)) {
                    return false;
                }
                if (g.second > 0.0) has_pos = true;
                if (g.second < 0.0) has_neg = true;
            }
            if (has_pos && has_neg) return false;
            out_geminal = *gem;
        }
        return true;

    default:
        return false;
    }
}

int selector_group_for_class(double value, double threshold, double lower_bound) noexcept
{
    if (value < lower_bound) return 0;
    const double sqrt_tau = std::sqrt(threshold);
    if (value >= sqrt_tau) return 1;
    if (value >= threshold) return 2;
    if (value >= threshold * sqrt_tau) return 3;
    return 4;
}

enum class ClassRuleSet : int {
    Eq189 = 0,
    Eq193 = 1,
    Eq194 = 2,
    Eq196 = 3,
    Eq197 = 4,
    Eq190AndEq191 = 5,
    Eq189OrEq190 = 6,
    Eq193OrEq194OrEq195 = 7,
    Eq192OrEq194OrEq197 = 8,
    Eq192OrEq193OrEq196 = 9,
    Eq192OrEq193OrEq194 = 10,
    Count = 11,
};

constexpr int kClassRuleSetCount = static_cast<int>(ClassRuleSet::Count);

struct ClassProductRule {
    Deriv1QuartetClass qclass;
    ClassRuleSet bra_set;
    ClassRuleSet ket_set;
};

constexpr std::array<ClassProductRule, 14> kClassProductRules = {{
    {Deriv1QuartetClass::AbBb, ClassRuleSet::Eq193, ClassRuleSet::Eq189},
    {Deriv1QuartetClass::BaBb, ClassRuleSet::Eq194, ClassRuleSet::Eq189},
    {Deriv1QuartetClass::BbAb, ClassRuleSet::Eq189, ClassRuleSet::Eq193},
    {Deriv1QuartetClass::BbBa, ClassRuleSet::Eq189, ClassRuleSet::Eq194},
    {Deriv1QuartetClass::AaBb, ClassRuleSet::Eq190AndEq191, ClassRuleSet::Eq190AndEq191},
    {Deriv1QuartetClass::AbAb, ClassRuleSet::Eq196, ClassRuleSet::Eq196},
    {Deriv1QuartetClass::AbBa, ClassRuleSet::Eq196, ClassRuleSet::Eq197},
    {Deriv1QuartetClass::AbCc, ClassRuleSet::Eq193OrEq194OrEq195, ClassRuleSet::Eq189OrEq190},
    {Deriv1QuartetClass::CcAb, ClassRuleSet::Eq189OrEq190, ClassRuleSet::Eq193OrEq194OrEq195},
    {Deriv1QuartetClass::BaBc, ClassRuleSet::Eq192OrEq194OrEq197, ClassRuleSet::Eq192OrEq194OrEq197},
    {Deriv1QuartetClass::BaCb, ClassRuleSet::Eq192OrEq194OrEq197, ClassRuleSet::Eq192OrEq193OrEq196},
    {Deriv1QuartetClass::AbBc, ClassRuleSet::Eq192OrEq193OrEq196, ClassRuleSet::Eq192OrEq194OrEq197},
    {Deriv1QuartetClass::AbCb, ClassRuleSet::Eq192OrEq193OrEq196, ClassRuleSet::Eq192OrEq193OrEq196},
    {Deriv1QuartetClass::AbCd, ClassRuleSet::Eq192OrEq193OrEq194, ClassRuleSet::Eq192OrEq193OrEq194},
}};

int eval_class_rule_set_group(
    const SchwarzBounds& bounds,
    int a, int b, int axis, double threshold,
    ClassRuleSet rset) noexcept
{
    auto g_of = [&](Deriv1PairRule r) noexcept {
        return bounds.select_pair(a, b, axis, threshold, r).group;
    };
    auto any2 = [&](Deriv1PairRule r1, Deriv1PairRule r2) noexcept {
        const int g1 = g_of(r1), g2 = g_of(r2);
        int best = 5;
        if (g1 > 0) best = std::min(best, g1);
        if (g2 > 0) best = std::min(best, g2);
        return best <= 4 ? best : 0;
    };
    auto any3 = [&](Deriv1PairRule r1, Deriv1PairRule r2, Deriv1PairRule r3) noexcept {
        const int g1 = g_of(r1), g2 = g_of(r2), g3 = g_of(r3);
        int best = 5;
        if (g1 > 0) best = std::min(best, g1);
        if (g2 > 0) best = std::min(best, g2);
        if (g3 > 0) best = std::min(best, g3);
        return best <= 4 ? best : 0;
    };
    switch (rset) {
    case ClassRuleSet::Eq189: return g_of(Deriv1PairRule::Eq189);
    case ClassRuleSet::Eq193: return g_of(Deriv1PairRule::Eq193);
    case ClassRuleSet::Eq194: return g_of(Deriv1PairRule::Eq194);
    case ClassRuleSet::Eq196: return g_of(Deriv1PairRule::Eq196);
    case ClassRuleSet::Eq197: return g_of(Deriv1PairRule::Eq197);
    case ClassRuleSet::Eq190AndEq191: {
        const int g1 = g_of(Deriv1PairRule::Eq190);
        const int g2 = g_of(Deriv1PairRule::Eq191);
        return (g1 > 0 && g2 > 0) ? std::min(g1, g2) : 0;
    }
    case ClassRuleSet::Eq189OrEq190:
        return any2(Deriv1PairRule::Eq189, Deriv1PairRule::Eq190);
    case ClassRuleSet::Eq193OrEq194OrEq195:
        return any3(Deriv1PairRule::Eq193, Deriv1PairRule::Eq194, Deriv1PairRule::Eq195);
    case ClassRuleSet::Eq192OrEq194OrEq197:
        return any3(Deriv1PairRule::Eq192, Deriv1PairRule::Eq194, Deriv1PairRule::Eq197);
    case ClassRuleSet::Eq192OrEq193OrEq196:
        return any3(Deriv1PairRule::Eq192, Deriv1PairRule::Eq193, Deriv1PairRule::Eq196);
    case ClassRuleSet::Eq192OrEq193OrEq194:
        return any3(Deriv1PairRule::Eq192, Deriv1PairRule::Eq193, Deriv1PairRule::Eq194);
    case ClassRuleSet::Count:
        break;
    }
    return 0;
}

}  // namespace

struct SchwarzBounds::Impl {
    BasisContext basis;
    BasisContext aux_basis;
    Operator oper = Operator::coulomb;
    int max_deriv_order = 0;

    std::vector<PairBoundRecord> pairs;
    std::vector<std::array<double, 3>> aa_deriv;
    std::vector<double> aux_eri;
    std::vector<double> aux_sqrt_eri;

    double emax = 0.0;
    double sqrt_emax = 0.0;
    double gmax = 0.0;
    double sqrt_gmax = 0.0;
    double dmax = 0.0;
    double w = 0.0;
    double sqrt_w = 0.0;

    std::size_t tri_index(int i, int j) const noexcept
    {
        const int p = (i >= j) ? i : j;
        const int q = (i >= j) ? j : i;
        return static_cast<std::size_t>(p) * static_cast<std::size_t>(p + 1) / 2 +
               static_cast<std::size_t>(q);
    }

    void check_shell(int sh) const
    {
        if (sh < 0 || sh >= basis.nshells()) {
            throw std::out_of_range("libaoint::SchwarzBounds: shell index out of range");
        }
    }

    void check_aux_shell(int p) const
    {
        if (p < 0 || p >= aux_basis.nshells()) {
            throw std::out_of_range("libaoint::SchwarzBounds: auxiliary shell index out of range");
        }
    }

    void check_deriv1_axis(int axis) const
    {
        if (max_deriv_order < 1) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: 1st-derivative bounds were not computed (max_deriv_order < 1)");
        }
        if (axis < 0 || axis >= 3) {
            throw std::out_of_range("libaoint::SchwarzBounds: axis must be 0, 1 or 2");
        }
    }

    double first_norm_unchecked(int a, int b, int axis) const noexcept
    {
        const auto& rec = pairs[tri_index(a, b)];
        const auto ax = static_cast<std::size_t>(axis);
        return (a < b) ? rec.sqrt_d_second[ax] : rec.sqrt_d_first[ax];
    }

    double second_norm_unchecked(int a, int b, int axis) const noexcept
    {
        const auto& rec = pairs[tri_index(a, b)];
        const auto ax = static_cast<std::size_t>(axis);
        return (a < b) ? rec.sqrt_d_first[ax] : rec.sqrt_d_second[ax];
    }
};

bool SchwarzBounds::supports_operator(Operator oper, const any& params)
{
    double omega = 0.0;
    std::array<double, 3> triple{{0.0, 0.0, 0.0}};
    ContractedGaussianGeminal gem;
    return unpack_two_body_params_and_check_psd(oper, params, omega, triple, gem);
}

SchwarzBounds::SchwarzBounds(
    const BasisContext& basis,
    const BasisContext& aux_basis,
    Operator oper,
    int max_deriv_order,
    const any& params,
    CartesianShellNormalization cart_norm)
{
    if (max_deriv_order < 0 || max_deriv_order > 1) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: max_deriv_order must be 0 or 1");
    }
    double omega = 0.0;
    std::array<double, 3> triple{{0.0, 0.0, 0.0}};
    ContractedGaussianGeminal gem;
    if (!unpack_two_body_params_and_check_psd(oper, params, omega, triple, gem)) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: operator / parameters do not define a definite "
            "Cauchy-Schwarz kernel");
    }

    if (!basis.empty()) {
        const int limit = max_am(max_deriv_order);
        if (basis.max_l() > limit) {
            detail::throw_lmax_exceeded(oper, BraKet::xx_xx, max_deriv_order,
                                        static_cast<std::size_t>(limit),
                                        static_cast<std::size_t>(basis.max_l()));
        }
    }
    if (!aux_basis.empty()) {
        const int fit_limit = max_am_fitting(0);
        if (aux_basis.max_l() > fit_limit) {
            detail::throw_lmax_exceeded(oper, BraKet::xs_xs, 0,
                                        static_cast<std::size_t>(fit_limit),
                                        static_cast<std::size_t>(aux_basis.max_l()));
        }
    }

    auto impl = std::make_shared<Impl>();
    impl->basis = basis;
    impl->aux_basis = aux_basis;
    impl->oper = oper;
    impl->max_deriv_order = max_deriv_order;

    const detail::ShellConvention conv{
        cart_norm == CartesianShellNormalization::uniform,
        solid_harmonics_ordering() != SHGShellOrdering_Standard};

    engine::TwoBodyKernel kernel;
    engine::QuartetConfig base_cfg;
    base_cfg.basis_lmax = std::min(
        std::max({0, basis.max_l(), aux_basis.max_l()}), engine::kEngineMaxL);
    base_cfg.precision = 0.0;
    base_cfg.prescale = 1.0;
    const bool zero_op =
        detail::populate_two_body_operator(oper, omega, triple, gem, kernel, base_cfg);

    const auto& b_impl = basis.impl();
    const int nsh = basis.nshells();
    const std::size_t npair =
        detail::checked_mul(static_cast<std::size_t>(nsh),
                            static_cast<std::size_t>(nsh + 1),
                            "libaoint::SchwarzBounds") / 2;
    impl->pairs.resize(npair);

    std::vector<engine::ShellAxisMode> modes(static_cast<std::size_t>(nsh));
    for (int i = 0; i < nsh; ++i) {
        const auto& c = b_impl.shells[static_cast<std::size_t>(i)].contr[0];
        modes[static_cast<std::size_t>(i)] = detail::to_shell_axis_mode(c.l, c.pure, conv);
    }

    if (!zero_op && nsh > 0) {
        std::vector<double> self_buf(
            basis.max_shell_size() * basis.max_shell_size() *
            basis.max_shell_size() * basis.max_shell_size());

        for (int i = 0; i < nsh; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const auto& shi = b_impl.engine_shells[si];
            const std::size_t ni = b_impl.shell_sizes[si];

            for (int j = 0; j <= i; ++j) {
                const auto sj = static_cast<std::size_t>(j);
                const auto& shj = b_impl.engine_shells[sj];
                const std::size_t nj = b_impl.shell_sizes[sj];
                const std::size_t n_ij = ni * nj;

                engine::QuartetConfig cfg = base_cfg;
                cfg.axis_modes = {modes[si], modes[sj], modes[si], modes[sj]};
                engine::compute_quartet(cfg, shi, shj, shi, shj, self_buf.data());

                double max_diag = 0.0;
                for (std::size_t idx = 0; idx < n_ij; ++idx) {
                    max_diag = std::max(max_diag, std::abs(self_buf[idx * n_ij + idx]));
                }
                auto& rec = impl->pairs[impl->tri_index(i, j)];
                rec.eri = max_diag;
                rec.sqrt_eri = std::sqrt(max_diag);
                impl->emax = std::max(impl->emax, max_diag);
            }
        }

        if (max_deriv_order >= 1) {
            impl->aa_deriv.assign(static_cast<std::size_t>(nsh), {{0.0, 0.0, 0.0}});
            std::vector<ShellDerivBasis> deriv_bases(static_cast<std::size_t>(nsh));
            for (int i = 0; i < nsh; ++i) {
                const auto si = static_cast<std::size_t>(i);
                deriv_bases[si] = build_shell_deriv_basis(b_impl.engine_shells[si].l, modes[si]);
            }

            {
                DoubleShellDerivWork gwork;
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    const auto g_axes = compute_exact_double_shell_bounds(
                        base_cfg, b_impl.engine_shells[si], deriv_bases[si], gwork);
                    impl->aa_deriv[si] = g_axes;
                    for (int ax = 0; ax < 3; ++ax) {
                        impl->gmax = std::max(impl->gmax, g_axes[static_cast<std::size_t>(ax)]);
                    }
                }
            }

            {
                SinglePairDerivWork dwork;
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    for (int j = 0; j <= i; ++j) {
                        const auto sj = static_cast<std::size_t>(j);
                        auto& rec = impl->pairs[impl->tri_index(i, j)];
                        rec.d_first = compute_exact_single_deriv_pair_bounds(
                            base_cfg,
                            b_impl.engine_shells[si], deriv_bases[si],
                            b_impl.engine_shells[sj], modes[sj],
                            dwork);
                        if (i == j) {
                            rec.d_second = rec.d_first;
                        } else {
                            rec.d_second = compute_exact_single_deriv_pair_bounds(
                                base_cfg,
                                b_impl.engine_shells[sj], deriv_bases[sj],
                                b_impl.engine_shells[si], modes[si],
                                dwork);
                        }
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto u = static_cast<std::size_t>(ax);
                            rec.sqrt_d_first[u] = std::sqrt(rec.d_first[u]);
                            rec.sqrt_d_second[u] = std::sqrt(rec.d_second[u]);
                            impl->dmax = std::max({impl->dmax, rec.d_first[u], rec.d_second[u]});
                        }
                    }
                }
            }
        }
    }

    if (!aux_basis.empty()) {
        const auto& a_impl = aux_basis.impl();
        const int naux = aux_basis.nshells();
        impl->aux_eri.assign(static_cast<std::size_t>(naux), 0.0);
        impl->aux_sqrt_eri.assign(static_cast<std::size_t>(naux), 0.0);

        if (!zero_op) {
            std::vector<double> aux_buf(
                aux_basis.max_shell_size() * aux_basis.max_shell_size());
            engine::md_eri::Shell unit;
            unit.l = 0;
            unit.primitives = {{0.0, 1.0}};

            for (int p = 0; p < naux; ++p) {
                const auto sp = static_cast<std::size_t>(p);
                const auto& shp = a_impl.engine_shells[sp];
                const auto& c = a_impl.shells[sp].contr[0];
                const auto mode_p = detail::to_shell_axis_mode(c.l, c.pure, conv);
                unit.center = shp.center;

                engine::QuartetConfig cfg = base_cfg;
                cfg.axis_modes = {
                    mode_p,
                    engine::ShellAxisMode::uniform_cartesian,
                    mode_p,
                    engine::ShellAxisMode::uniform_cartesian,
                };
                engine::compute_quartet(cfg, shp, unit, shp, unit, aux_buf.data());
                const std::size_t np = a_impl.shell_sizes[sp];
                double max_diag = 0.0;
                for (std::size_t idx = 0; idx < np; ++idx) {
                    max_diag = std::max(max_diag, std::abs(aux_buf[idx * np + idx]));
                }
                impl->aux_eri[sp] = max_diag;
                impl->aux_sqrt_eri[sp] = std::sqrt(max_diag);
            }
        }
    }

    impl->sqrt_emax = std::sqrt(impl->emax);
    impl->sqrt_gmax = std::sqrt(impl->gmax);
    impl->w = impl->sqrt_emax * impl->sqrt_gmax;
    impl->sqrt_w = std::sqrt(impl->w);
    impl_ = std::move(impl);
}

const BasisContext& SchwarzBounds::basis() const noexcept { return impl_->basis; }
const BasisContext& SchwarzBounds::aux_basis() const noexcept { return impl_->aux_basis; }
Operator SchwarzBounds::oper() const noexcept { return impl_->oper; }
int SchwarzBounds::nshells() const noexcept { return impl_->basis.nshells(); }
int SchwarzBounds::aux_nshells() const noexcept { return impl_->aux_basis.nshells(); }
int SchwarzBounds::max_deriv_order() const noexcept { return impl_->max_deriv_order; }
bool SchwarzBounds::has_deriv1() const noexcept { return impl_->max_deriv_order >= 1; }
bool SchwarzBounds::has_aux() const noexcept { return !impl_->aux_basis.empty(); }

std::size_t SchwarzBounds::pair_index(int i, int j) const
{
    impl_->check_shell(i);
    impl_->check_shell(j);
    return impl_->tri_index(i, j);
}

double SchwarzBounds::eri_bound(int i, int j) const
{
    return impl_->pairs[pair_index(i, j)].eri;
}

double SchwarzBounds::schwarz_norm(int i, int j) const
{
    return impl_->pairs[pair_index(i, j)].sqrt_eri;
}

double SchwarzBounds::aux_eri_bound(int p_aux) const
{
    impl_->check_aux_shell(p_aux);
    return impl_->aux_eri[static_cast<std::size_t>(p_aux)];
}

double SchwarzBounds::aux_schwarz_norm(int p_aux) const
{
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_eri[static_cast<std::size_t>(p_aux)];
}

double SchwarzBounds::quartet_bound_d0(int i, int j, int k, int l) const
{
    return schwarz_norm(i, j) * schwarz_norm(k, l);
}

double SchwarzBounds::triplet_bound_d0(int p_aux, int i, int j) const
{
    return aux_schwarz_norm(p_aux) * schwarz_norm(i, j);
}

double SchwarzBounds::aux_pair_bound_d0(int p_aux, int q_aux) const
{
    return aux_schwarz_norm(p_aux) * aux_schwarz_norm(q_aux);
}

double SchwarzBounds::deriv1_first_bound(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    const auto& rec = impl_->pairs[pair_index(a, b)];
    const auto ax = static_cast<std::size_t>(axis);
    return (a < b) ? rec.d_second[ax] : rec.d_first[ax];
}

double SchwarzBounds::deriv1_second_bound(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    const auto& rec = impl_->pairs[pair_index(a, b)];
    const auto ax = static_cast<std::size_t>(axis);
    return (a < b) ? rec.d_first[ax] : rec.d_second[ax];
}

double SchwarzBounds::deriv1_first_norm(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(a);
    impl_->check_shell(b);
    return impl_->first_norm_unchecked(a, b, axis);
}

double SchwarzBounds::deriv1_second_norm(int a, int b, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(a);
    impl_->check_shell(b);
    return impl_->second_norm_unchecked(a, b, axis);
}

double SchwarzBounds::deriv1_aa_bound(int a, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(a);
    return impl_->aa_deriv[static_cast<std::size_t>(a)][static_cast<std::size_t>(axis)];
}

double SchwarzBounds::deriv1_slot_bound(int i, int j, int k, int l, int slot, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    const double s_ij = impl_->pairs[impl_->tri_index(i, j)].sqrt_eri;
    const double s_kl = impl_->pairs[impl_->tri_index(k, l)].sqrt_eri;
    switch (slot) {
    case 0: return impl_->first_norm_unchecked(i, j, axis) * s_kl;
    case 1: return impl_->second_norm_unchecked(i, j, axis) * s_kl;
    case 2: return s_ij * impl_->first_norm_unchecked(k, l, axis);
    case 3: return s_ij * impl_->second_norm_unchecked(k, l, axis);
    default:
        throw std::out_of_range("libaoint::SchwarzBounds::deriv1_slot_bound: slot must be 0..3");
    }
}

double SchwarzBounds::max_quartet_bound_d1(int i, int j, int k, int l) const
{
    impl_->check_deriv1_axis(0);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    const double s_ij = impl_->pairs[impl_->tri_index(i, j)].sqrt_eri;
    const double s_kl = impl_->pairs[impl_->tri_index(k, l)].sqrt_eri;
    double best = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
        best = std::max({
            best,
            impl_->first_norm_unchecked(i, j, ax) * s_kl,
            impl_->second_norm_unchecked(i, j, ax) * s_kl,
            s_ij * impl_->first_norm_unchecked(k, l, ax),
            s_ij * impl_->second_norm_unchecked(k, l, ax),
        });
    }
    return best;
}

double SchwarzBounds::emax() const noexcept { return impl_->emax; }
double SchwarzBounds::gmax() const noexcept { return impl_->gmax; }
double SchwarzBounds::dmax() const noexcept { return impl_->dmax; }
double SchwarzBounds::w() const noexcept { return impl_->w; }

Deriv1PairSelection SchwarzBounds::select_pair(
    int a, int b, int axis, double threshold, Deriv1PairRule rule) const
{
    impl_->check_deriv1_axis(axis);
    if (!(threshold > 0.0) || !std::isfinite(threshold)) {
        throw std::invalid_argument("libaoint::SchwarzBounds::select_pair: threshold must be > 0");
    }
    const auto& rec = impl_->pairs[pair_index(a, b)];
    const double eab = rec.eri;
    const double sqrt_eab = rec.sqrt_eri;
    const auto u = static_cast<std::size_t>(axis);
    const double da = (a < b) ? rec.d_second[u] : rec.d_first[u];
    const double db = (a < b) ? rec.d_first[u] : rec.d_second[u];
    const double sqrt_da = (a < b) ? rec.sqrt_d_second[u] : rec.sqrt_d_first[u];
    const double sqrt_db = (a < b) ? rec.sqrt_d_first[u] : rec.sqrt_d_second[u];
    const double eps2 = threshold * threshold;

    Deriv1PairSelection sel;
    switch (rule) {
    case Deriv1PairRule::Eq189:
    case Deriv1PairRule::Eq192:
        if (!(impl_->w > 0.0)) return sel;
        sel.value = eab;
        sel.lower_bound = eps2 / impl_->w;
        break;
    case Deriv1PairRule::Eq190:
        if (!(impl_->w > 0.0)) return sel;
        sel.value = eab;
        sel.lower_bound = eps2 / (4.0 * impl_->w);
        break;
    case Deriv1PairRule::Eq191:
    case Deriv1PairRule::Eq195:
        if (!(impl_->emax > 0.0)) return sel;
        sel.value = 2.0 * (da + db);
        sel.lower_bound = eps2 / impl_->emax;
        break;
    case Deriv1PairRule::Eq193:
        if (!(impl_->emax > 0.0)) return sel;
        sel.value = da;
        sel.lower_bound = eps2 / impl_->emax;
        break;
    case Deriv1PairRule::Eq194:
        if (!(impl_->emax > 0.0)) return sel;
        sel.value = db;
        sel.lower_bound = eps2 / impl_->emax;
        break;
    case Deriv1PairRule::Eq196:
        sel.value = impl_->sqrt_w * sqrt_eab + impl_->sqrt_emax * sqrt_da;
        sel.lower_bound = threshold;
        break;
    case Deriv1PairRule::Eq197:
        sel.value = impl_->sqrt_w * sqrt_eab + impl_->sqrt_emax * sqrt_db;
        sel.lower_bound = threshold;
        break;
    }
    sel.group = selector_group_for_class(sel.value, threshold, sel.lower_bound);
    sel.keep = (sel.group != 0);
    return sel;
}

std::uint8_t SchwarzBounds::classify_quartet_axes(
    int i, int j, int k, int l, double threshold) const
{
    impl_->check_deriv1_axis(0);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    if (!(threshold > 0.0) || !std::isfinite(threshold)) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds::classify_quartet_axes: threshold must be > 0");
    }

    const auto& s2a = impl_->basis.impl().shell2atom;
    const auto qcls = classify_deriv1_quartet_atoms(
        s2a[static_cast<std::size_t>(i)],
        s2a[static_cast<std::size_t>(j)],
        s2a[static_cast<std::size_t>(k)],
        s2a[static_cast<std::size_t>(l)]);
    if (qcls == Deriv1QuartetClass::AaAa) return 0u;

    const auto& prod_rule = kClassProductRules[static_cast<std::size_t>(qcls)];
    std::uint8_t mask = 0u;
    for (int ax = 0; ax < 3; ++ax) {
        const int g_bra = eval_class_rule_set_group(*this, i, j, ax, threshold, prod_rule.bra_set);
        if (g_bra == 0) continue;
        const int g_ket = eval_class_rule_set_group(*this, k, l, ax, threshold, prod_rule.ket_set);
        if (g_ket == 0) continue;
        if (g_bra + g_ket <= 5) {
            mask |= static_cast<std::uint8_t>(1u << ax);
        }
    }
    return mask;
}

std::vector<ShellPairBoundEntry> SchwarzBounds::significant_pairs_d0(double threshold) const
{
    const int nsh = nshells();
    std::vector<ShellPairBoundEntry> out;
    if (nsh == 0) return out;
    const double eff_thresh = (threshold > 0.0) ? threshold : 0.0;
    const double max_norm = impl_->sqrt_emax;
    if (eff_thresh > 0.0 && !(max_norm > 0.0)) return out;

    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            const double sn = impl_->pairs[impl_->tri_index(i, j)].sqrt_eri;
            if (eff_thresh <= 0.0 || sn * max_norm >= eff_thresh) {
                out.push_back({i, j, sn});
            }
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const ShellPairBoundEntry& a, const ShellPairBoundEntry& b) {
                         return a.norm > b.norm;
                     });
    return out;
}

// ---------------------------------------------------------------------------
// Evaluator internal hooks (`src/context_internal.hpp`)
// ---------------------------------------------------------------------------

namespace detail {

bool check_schwarz_cutoff_2body(
    const SchwarzBounds* bounds,
    BraKet braket,
    int deriv_order,
    int s0, int s1, int s2, int s3,
    double cutoff) noexcept
{
    if (bounds == nullptr || !(cutoff > 0.0)) return true;
    try {
        if (deriv_order == 0) {
            switch (braket) {
            case BraKet::xx_xx:
                return bounds->quartet_bound_d0(s0, s1, s2, s3) >= cutoff;
            case BraKet::xs_xx:
                return bounds->has_aux()
                           ? (bounds->triplet_bound_d0(s0, s2, s3) >= cutoff)
                           : true;
            case BraKet::xx_xs:
                return bounds->has_aux()
                           ? (bounds->triplet_bound_d0(s2, s0, s1) >= cutoff)
                           : true;
            case BraKet::xs_xs:
                return bounds->has_aux()
                           ? (bounds->aux_pair_bound_d0(s0, s2) >= cutoff)
                           : true;
            default:
                return true;
            }
        }
        if (deriv_order == 1 && braket == BraKet::xx_xx && bounds->has_deriv1()) {
            return bounds->max_quartet_bound_d1(s0, s1, s2, s3) >= cutoff;
        }
    } catch (...) {
        return true;
    }
    return true;
}

void apply_deriv1_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomPlan& plan) noexcept
{
    if (!bounds.has_deriv1() || plan.group_count <= 1 || plan.active_axes == 0 ||
        !(threshold > 0.0)) {
        return;
    }
    if (!(density_factor > 0.0)) {
        for (auto& m : plan.axis_mask_of_group) m = 0u;
        plan.active_axes = 0u;
        return;
    }

    const auto& b_impl = bounds.impl();
    const double s_ij = b_impl.pairs[b_impl.tri_index(i, j)].sqrt_eri;
    const double s_kl = b_impl.pairs[b_impl.tri_index(k, l)].sqrt_eri;

    std::uint8_t new_active = 0u;
    for (int ax = 0; ax < 3; ++ax) {
        const auto axis_bit = static_cast<std::uint8_t>(1u << ax);
        if ((plan.active_axes & axis_bit) == 0u) continue;

        const std::array<double, 4> slot_b{
            b_impl.first_norm_unchecked(i, j, ax) * s_kl,
            b_impl.second_norm_unchecked(i, j, ax) * s_kl,
            s_ij * b_impl.first_norm_unchecked(k, l, ax),
            s_ij * b_impl.second_norm_unchecked(k, l, ax),
        };

        std::array<double, 4> group_b{{0.0, 0.0, 0.0, 0.0}};
        double total_b = 0.0;
        for (int g = 0; g < plan.group_count; ++g) {
            const std::uint8_t cmask = plan.center_mask_of_group[static_cast<std::size_t>(g)];
            double gb = 0.0;
            for (int pos = 0; pos < 4; ++pos) {
                if (cmask & (1u << pos)) gb += slot_b[static_cast<std::size_t>(pos)];
            }
            group_b[static_cast<std::size_t>(g)] = gb;
            total_b += gb;
        }

        // Exact translational-invariance bound on every atom group `g` (including
        // `skipped_group`): `|J_g| <= min(B_g, sum_{h != g} B_h)`.
        double max_tight_b = 0.0;
        for (int g = 0; g < plan.group_count; ++g) {
            const double bg = group_b[static_cast<std::size_t>(g)];
            const double tight = std::min(bg, total_b - bg);
            max_tight_b = std::max(max_tight_b, tight);
        }
        if (max_tight_b * density_factor < threshold) {
            for (int g = 0; g < plan.group_count; ++g) {
                plan.axis_mask_of_group[static_cast<std::size_t>(g)] &=
                    static_cast<std::uint8_t>(~axis_bit);
            }
            continue;
        }

        // Otherwise, individual non-skipped groups may still be omitted in
        // ascending order of `B_g` as long as the cumulative omitted sum
        // `sum_{g in omitted} B_g * density_factor < threshold`, which guarantees
        // that `skipped_group` (recovered by `-sum`) also incurs `< threshold` error.
        std::array<int, 4> order{{0, 1, 2, 3}};
        int n_cand = 0;
        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            if ((plan.axis_mask_of_group[static_cast<std::size_t>(g)] & axis_bit) == 0u) continue;
            order[static_cast<std::size_t>(n_cand++)] = g;
        }
        std::sort(order.begin(), order.begin() + n_cand, [&](int g1, int g2) {
            return group_b[static_cast<std::size_t>(g1)] < group_b[static_cast<std::size_t>(g2)];
        });

        double omitted_sum = 0.0;
        for (int idx = 0; idx < n_cand; ++idx) {
            const int g = order[static_cast<std::size_t>(idx)];
            const double bg = group_b[static_cast<std::size_t>(g)];
            if ((omitted_sum + bg) * density_factor < threshold) {
                omitted_sum += bg;
                plan.axis_mask_of_group[static_cast<std::size_t>(g)] &=
                    static_cast<std::uint8_t>(~axis_bit);
            }
        }

        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            if (plan.axis_mask_of_group[static_cast<std::size_t>(g)] & axis_bit) {
                new_active |= axis_bit;
                break;
            }
        }
    }
    plan.active_axes = new_active;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// O(N_shell^2)-memory `Deriv1Screener` (`Bilinear` and `Class` modes)
// ---------------------------------------------------------------------------

struct Deriv1ScreenerScratch::Impl {
    std::vector<std::uint32_t> stamp;
    std::uint32_t epoch = 1;
    std::vector<std::uint8_t> row_axes;
    std::vector<std::size_t> touched_kl;
    std::vector<Deriv1QuartetCandidate> pending_row;
    std::size_t pending_offset = 0;

    void advance_epoch(std::size_t npair)
    {
        if (stamp.size() < npair) {
            stamp.assign(npair, 0u);
            epoch = 1u;
            return;
        }
        ++epoch;
        if (epoch == 0u) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            epoch = 1u;
        }
    }
};

Deriv1ScreenerScratch::Deriv1ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv1ScreenerScratch::~Deriv1ScreenerScratch() = default;
Deriv1ScreenerScratch::Deriv1ScreenerScratch(const Deriv1ScreenerScratch& other)
    : impl_(std::make_unique<Impl>(*other.impl_))
{
}
Deriv1ScreenerScratch::Deriv1ScreenerScratch(Deriv1ScreenerScratch&&) noexcept = default;
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(const Deriv1ScreenerScratch& other)
{
    if (this != &other) *impl_ = *other.impl_;
    return *this;
}
Deriv1ScreenerScratch& Deriv1ScreenerScratch::operator=(Deriv1ScreenerScratch&&) noexcept = default;

namespace {

struct SortedPairNode {
    std::size_t pair_idx = 0;
    double key = 0.0;
};

struct ClassAxisPairBuckets {
    // `groups[ij * kClassRuleSetCount + rset]` in `0..4`
    std::vector<std::uint8_t> groups;
    // `ket_buckets[rset][group 1..4]` sorted ascending by `kl` for `kl > ij` break!
    std::array<std::array<std::vector<std::size_t>, 5>, kClassRuleSetCount> ket_buckets;
};

}  // namespace

struct Deriv1Screener::Impl {
    explicit Impl(SchwarzBounds b) : bounds(std::move(b)) {}

    SchwarzBounds bounds;
    double threshold = 0.0;
    Deriv1ScreenMode mode = Deriv1ScreenMode::Bilinear;
    double max_density_factor = 1.0;

    int nshells = 0;
    std::size_t npair = 0;
    std::vector<int> first_shell;
    std::vector<int> second_shell;
    std::vector<int> shell_atom;

    // Bilinear mode O(N_shell^2) structures
    std::vector<double> pair_e_norm;
    std::vector<double> pair_d_sum_max;
    std::vector<SortedPairNode> sorted_by_e;
    std::vector<SortedPairNode> sorted_by_d;
    double max_e_norm = 0.0;
    double max_d_sum = 0.0;

    // Class mode O(N_shell^2) structures
    std::array<ClassAxisPairBuckets, 3> class_axes;

    std::uint8_t eval_bilinear_quartet_axes(std::size_t ij, std::size_t kl) const noexcept
    {
        const int i = first_shell[ij], j = second_shell[ij];
        const int k = first_shell[kl], l = second_shell[kl];
        const int ai = shell_atom[static_cast<std::size_t>(i)];
        const int aj = shell_atom[static_cast<std::size_t>(j)];
        const int ak = shell_atom[static_cast<std::size_t>(k)];
        const int al = shell_atom[static_cast<std::size_t>(l)];

        std::array<int, 4> group_atoms{{-1, -1, -1, -1}};
        std::array<std::uint8_t, 4> group_cmask{{0, 0, 0, 0}};
        int ngroups = 0;
        const std::array<int, 4> slots_atom{{ai, aj, ak, al}};
        for (int pos = 0; pos < 4; ++pos) {
            const int at = slots_atom[static_cast<std::size_t>(pos)];
            int g = -1;
            if (at >= 0) {
                for (int idx = 0; idx < ngroups; ++idx) {
                    if (group_atoms[static_cast<std::size_t>(idx)] == at) {
                        g = idx;
                        break;
                    }
                }
            }
            if (g < 0) {
                g = ngroups++;
                group_atoms[static_cast<std::size_t>(g)] = (at >= 0) ? at : (-1 - pos);
            }
            group_cmask[static_cast<std::size_t>(g)] |= static_cast<std::uint8_t>(1u << pos);
        }
        if (ngroups <= 1) return 0u;

        const auto& b_impl = bounds.impl();
        const auto& rec_ij = b_impl.pairs[ij];
        const auto& rec_kl = b_impl.pairs[kl];
        const double s_ij = rec_ij.sqrt_eri;
        const double s_kl = rec_kl.sqrt_eri;

        std::uint8_t mask = 0u;
        for (int ax = 0; ax < 3; ++ax) {
            const auto u = static_cast<std::size_t>(ax);
            const std::array<double, 4> sb{{
                rec_ij.sqrt_d_first[u] * s_kl,
                rec_ij.sqrt_d_second[u] * s_kl,
                s_ij * rec_kl.sqrt_d_first[u],
                s_ij * rec_kl.sqrt_d_second[u],
            }};
            std::array<double, 4> gb{{0.0, 0.0, 0.0, 0.0}};
            double tot = 0.0;
            for (int g = 0; g < ngroups; ++g) {
                const std::uint8_t cm = group_cmask[static_cast<std::size_t>(g)];
                double s = 0.0;
                for (int pos = 0; pos < 4; ++pos) {
                    if (cm & (1u << pos)) s += sb[static_cast<std::size_t>(pos)];
                }
                gb[static_cast<std::size_t>(g)] = s;
                tot += s;
            }
            double best = 0.0;
            for (int g = 0; g < ngroups; ++g) {
                const double v = gb[static_cast<std::size_t>(g)];
                best = std::max(best, std::min(v, tot - v));
            }
            if (best * max_density_factor >= threshold) {
                mask |= static_cast<std::uint8_t>(1u << ax);
            }
        }
        return mask;
    }
};

Deriv1Screener::Deriv1Screener(
    const SchwarzBounds& bounds,
    double threshold,
    Deriv1ScreenMode mode,
    double max_density_factor)
{
    if (!bounds.has_deriv1()) {
        throw std::invalid_argument(
            "libaoint::Deriv1Screener: SchwarzBounds must be built with max_deriv_order >= 1");
    }
    if (!(threshold > 0.0) || !std::isfinite(threshold)) {
        throw std::invalid_argument("libaoint::Deriv1Screener: threshold must be finite and > 0");
    }
    if (mode == Deriv1ScreenMode::Bilinear &&
        (!(max_density_factor >= 0.0) || !std::isfinite(max_density_factor))) {
        throw std::invalid_argument(
            "libaoint::Deriv1Screener: max_density_factor must be finite and >= 0");
    }

    auto impl = std::make_shared<Impl>(bounds);
    impl->threshold = threshold;
    impl->mode = mode;
    impl->max_density_factor = (mode == Deriv1ScreenMode::Class) ? 1.0 : max_density_factor;
    impl->nshells = bounds.nshells();
    impl->npair = static_cast<std::size_t>(impl->nshells) *
                  static_cast<std::size_t>(impl->nshells + 1) / 2;
    impl->first_shell.resize(impl->npair);
    impl->second_shell.resize(impl->npair);
    impl->shell_atom = bounds.basis().shell2atom();

    for (int i = 0; i < impl->nshells; ++i) {
        for (int j = 0; j <= i; ++j) {
            const std::size_t ij =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2 +
                static_cast<std::size_t>(j);
            impl->first_shell[ij] = i;
            impl->second_shell[ij] = j;
        }
    }

    const auto& b_impl = bounds.impl();
    if (mode == Deriv1ScreenMode::Bilinear) {
        impl->pair_e_norm.resize(impl->npair, 0.0);
        impl->pair_d_sum_max.resize(impl->npair, 0.0);
        for (std::size_t ij = 0; ij < impl->npair; ++ij) {
            const auto& rec = b_impl.pairs[ij];
            impl->pair_e_norm[ij] = rec.sqrt_eri;
            double dsum = 0.0;
            for (std::size_t u = 0; u < 3; ++u) {
                dsum = std::max(dsum, rec.sqrt_d_first[u] + rec.sqrt_d_second[u]);
            }
            impl->pair_d_sum_max[ij] = dsum;
            impl->max_e_norm = std::max(impl->max_e_norm, rec.sqrt_eri);
            impl->max_d_sum = std::max(impl->max_d_sum, dsum);
        }

        if (impl->max_density_factor > 0.0 && impl->max_e_norm > 0.0 && impl->max_d_sum > 0.0) {
            const double half_tau_over_p = 0.5 * threshold / impl->max_density_factor;
            const double min_e = half_tau_over_p / impl->max_d_sum;
            const double min_d = half_tau_over_p / impl->max_e_norm;

            for (std::size_t ij = 0; ij < impl->npair; ++ij) {
                if (impl->pair_e_norm[ij] >= min_e) {
                    impl->sorted_by_e.push_back({ij, impl->pair_e_norm[ij]});
                }
                if (impl->pair_d_sum_max[ij] >= min_d) {
                    impl->sorted_by_d.push_back({ij, impl->pair_d_sum_max[ij]});
                }
            }
            auto desc = [](const SortedPairNode& a, const SortedPairNode& b) {
                if (a.key != b.key) return a.key > b.key;
                return a.pair_idx < b.pair_idx;
            };
            std::sort(impl->sorted_by_e.begin(), impl->sorted_by_e.end(), desc);
            std::sort(impl->sorted_by_d.begin(), impl->sorted_by_d.end(), desc);
        }
    } else {
        for (int ax = 0; ax < 3; ++ax) {
            auto& ca = impl->class_axes[static_cast<std::size_t>(ax)];
            ca.groups.assign(impl->npair * static_cast<std::size_t>(kClassRuleSetCount), 0u);
            for (std::size_t ij = 0; ij < impl->npair; ++ij) {
                const int i = impl->first_shell[ij];
                const int j = impl->second_shell[ij];
                for (int r = 0; r < kClassRuleSetCount; ++r) {
                    const int g = eval_class_rule_set_group(
                        bounds, i, j, ax, threshold, static_cast<ClassRuleSet>(r));
                    if (g >= 1 && g <= 4) {
                        ca.groups[ij * static_cast<std::size_t>(kClassRuleSetCount) +
                                  static_cast<std::size_t>(r)] = static_cast<std::uint8_t>(g);
                        ca.ket_buckets[static_cast<std::size_t>(r)][static_cast<std::size_t>(g)]
                            .push_back(ij);
                    }
                }
            }
        }
    }

    impl_ = std::move(impl);
}

Deriv1ScreenMode Deriv1Screener::mode() const noexcept { return impl_->mode; }
double Deriv1Screener::threshold() const noexcept { return impl_->threshold; }
double Deriv1Screener::max_density_factor() const noexcept { return impl_->max_density_factor; }
std::size_t Deriv1Screener::num_bra_pairs() const noexcept { return impl_->npair; }

void Deriv1Screener::scan_bra_pair(
    std::size_t bra_pair_idx,
    Deriv1ScreenerScratch& scratch,
    std::vector<Deriv1QuartetCandidate>& out_row) const
{
    out_row.clear();
    if (bra_pair_idx >= impl_->npair) {
        throw std::out_of_range("libaoint::Deriv1Screener::scan_bra_pair: pair index out of range");
    }
    auto& scr = scratch.impl();
    const int i = impl_->first_shell[bra_pair_idx];
    const int j = impl_->second_shell[bra_pair_idx];

    if (impl_->mode == Deriv1ScreenMode::Bilinear) {
        if (!(impl_->max_density_factor > 0.0)) return;
        const double half_tau_over_p = 0.5 * impl_->threshold / impl_->max_density_factor;
        const double d_bra = impl_->pair_d_sum_max[bra_pair_idx];
        const double e_bra = impl_->pair_e_norm[bra_pair_idx];

        scr.advance_epoch(impl_->npair);
        const std::uint32_t ep = scr.epoch;
        scr.touched_kl.clear();

        if (d_bra > 0.0) {
            const double cut_e_ket = half_tau_over_p / d_bra;
            for (const auto& node : impl_->sorted_by_e) {
                if (node.key < cut_e_ket) break;
                if (node.pair_idx > bra_pair_idx) continue;
                scr.stamp[node.pair_idx] = ep;
                scr.touched_kl.push_back(node.pair_idx);
            }
        }
        if (e_bra > 0.0) {
            const double cut_d_ket = half_tau_over_p / e_bra;
            for (const auto& node : impl_->sorted_by_d) {
                if (node.key < cut_d_ket) break;
                if (node.pair_idx > bra_pair_idx) continue;
                if (scr.stamp[node.pair_idx] != ep) {
                    scr.stamp[node.pair_idx] = ep;
                    scr.touched_kl.push_back(node.pair_idx);
                }
            }
        }

        std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
        for (const std::size_t kl : scr.touched_kl) {
            const std::uint8_t amask = impl_->eval_bilinear_quartet_axes(bra_pair_idx, kl);
            if (amask != 0u) {
                out_row.push_back({
                    i, j,
                    impl_->first_shell[kl],
                    impl_->second_shell[kl],
                    amask,
                });
            }
        }
        return;
    }

    // `Deriv1ScreenMode::Class` — O(N_shell^2)-memory per-bra-row streaming
    if (scr.row_axes.size() < impl_->npair) {
        scr.row_axes.assign(impl_->npair, 0u);
    }
    scr.touched_kl.clear();
    const int ai = impl_->shell_atom[static_cast<std::size_t>(i)];
    const int aj = impl_->shell_atom[static_cast<std::size_t>(j)];
    const bool bra_same_atom = (ai >= 0 && ai == aj);

    for (int ax = 0; ax < 3; ++ax) {
        const auto axis_bit = static_cast<std::uint8_t>(1u << ax);
        const auto& ca = impl_->class_axes[static_cast<std::size_t>(ax)];
        const std::uint8_t* bra_groups =
            ca.groups.data() + bra_pair_idx * static_cast<std::size_t>(kClassRuleSetCount);

        for (const auto& pr : kClassProductRules) {
            // Fast pre-filter: skip product rules incompatible with `bra_same_atom`
            const bool rule_bra_same =
                (pr.qclass == Deriv1QuartetClass::BbAb ||
                 pr.qclass == Deriv1QuartetClass::BbBa ||
                 pr.qclass == Deriv1QuartetClass::AaBb ||
                 pr.qclass == Deriv1QuartetClass::CcAb);
            if (bra_same_atom != rule_bra_same) continue;

            const int g_bra = bra_groups[static_cast<std::size_t>(pr.bra_set)];
            if (g_bra == 0) continue;

            const int max_ket_g = 5 - g_bra;
            const auto& ket_by_g = ca.ket_buckets[static_cast<std::size_t>(pr.ket_set)];
            for (int gk = 1; gk <= max_ket_g; ++gk) {
                for (const std::size_t kl : ket_by_g[static_cast<std::size_t>(gk)]) {
                    if (kl > bra_pair_idx) break;  // buckets are ascending in `kl`
                    const int k = impl_->first_shell[kl];
                    const int l = impl_->second_shell[kl];
                    if (classify_deriv1_quartet_atoms(
                            ai, aj,
                            impl_->shell_atom[static_cast<std::size_t>(k)],
                            impl_->shell_atom[static_cast<std::size_t>(l)]) != pr.qclass) {
                        continue;
                    }
                    if (scr.row_axes[kl] == 0u) {
                        scr.touched_kl.push_back(kl);
                    }
                    scr.row_axes[kl] |= axis_bit;
                }
            }
        }
    }

    std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
    out_row.reserve(scr.touched_kl.size());
    for (const std::size_t kl : scr.touched_kl) {
        const std::uint8_t amask = scr.row_axes[kl];
        scr.row_axes[kl] = 0u;
        out_row.push_back({
            i, j,
            impl_->first_shell[kl],
            impl_->second_shell[kl],
            amask,
        });
    }
}

std::size_t Deriv1Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv1ScreenerScratch& scratch,
    Deriv1QuartetCandidate* out,
    std::size_t max_out) const
{
    if (inout_bra_pair_cursor == nullptr) {
        throw std::invalid_argument("libaoint::Deriv1Screener::next_batch: null cursor");
    }
    if (max_out == 0) return 0;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Deriv1Screener::next_batch: null output buffer");
    }

    auto& scr = scratch.impl();
    std::size_t written = 0;

    while (written < max_out) {
        if (scr.pending_offset < scr.pending_row.size()) {
            const std::size_t avail = scr.pending_row.size() - scr.pending_offset;
            const std::size_t take = std::min(avail, max_out - written);
            std::copy_n(scr.pending_row.data() + scr.pending_offset, take, out + written);
            scr.pending_offset += take;
            written += take;
            if (scr.pending_offset == scr.pending_row.size()) {
                scr.pending_row.clear();
                scr.pending_offset = 0;
            }
            continue;
        }
        if (*inout_bra_pair_cursor >= impl_->npair) break;
        const std::size_t ij = (*inout_bra_pair_cursor)++;
        scan_bra_pair(ij, scratch, scr.pending_row);
        scr.pending_offset = 0;
    }
    return written;
}

}  // namespace libaoint
