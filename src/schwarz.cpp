// SPDX-License-Identifier: Apache-2.0

#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_params.hpp"
#include "schwarz_internal.hpp"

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

namespace {

using detail::PairDeriv1Norms;
using detail::tri3_index;
using detail::tri6_index;

inline double upper_sqrt(double val) noexcept
{
    if (!(val > 0.0)) return 0.0;
    double s = std::sqrt(val);
    if (s * s < val) {
        s = std::nextafter(s, std::numeric_limits<double>::infinity());
    }
    return s;
}

struct SparseShiftTerm {
    int kind = 0;  // 0 = raised (l + 1), 1 = lowered (l - 1)
    int idx = 0;   // Cartesian component index in shifted shell
    double weight = 0.0;
};

using ShellDerivBasis = std::array<std::vector<std::vector<SparseShiftTerm>>, 3>;
using ShellDeriv2Basis = std::array<std::vector<std::vector<SparseShiftTerm>>, 6>;

double target_axis_elem(
    const engine::FusedTransformTables& ftab,
    int l,
    engine::ShellAxisMode mode,
    int mu,
    int s) noexcept
{
    const int nc = ncart(l);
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
}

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
                const double t_ms = target_axis_elem(ftab, l, mode, mu, s);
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

// Build sparse mapping from target basis functions `mu in [0, dim_out)` of a
// shell `(l, mode)` to uniform-Cartesian components of its `order == 2`
// derivative-shifted shells `l + 2` (kind 0), `l` (kind 1), and `l - 2` (kind 2)
// for each of the 6 upper-triangle axis pairs `0 <= ax1 <= ax2 < 3`.
ShellDeriv2Basis build_shell_deriv2_basis(int l, engine::ShellAxisMode mode)
{
    const auto& ftab = engine::fused_transform_tables();
    const int nc = ncart(l);
    const int nout = engine::axis_output_dim(l, mode);
    const int nc_pp = ncart(l + 2);
    const int nc_z0 = nc;
    const int nc_mm = (l >= 2) ? ncart(l - 2) : 0;

    ShellDeriv2Basis out;
    std::vector<double> acc_pp(static_cast<std::size_t>(nc_pp), 0.0);
    std::vector<double> acc_z0(static_cast<std::size_t>(nc_z0), 0.0);
    std::vector<double> acc_mm(static_cast<std::size_t>(std::max(1, nc_mm)), 0.0);

    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const auto& st1 = engine::derivative_shift_tables(l, ax1);
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            auto& by_mu = out[tri3_index(ax1, ax2)];
            by_mu.resize(static_cast<std::size_t>(nout));

            for (int mu = 0; mu < nout; ++mu) {
                std::fill(acc_pp.begin(), acc_pp.end(), 0.0);
                std::fill(acc_z0.begin(), acc_z0.end(), 0.0);
                if (nc_mm > 0) std::fill(acc_mm.begin(), acc_mm.end(), 0.0);

                for (int s = 0; s < nc; ++s) {
                    const double t_ms = target_axis_elem(ftab, l, mode, mu, s);
                    if (t_ms == 0.0) continue;

                    for (int v1 = 0; v1 < 2; ++v1) {
                        const auto& term1 = (v1 == 0) ? st1.raised : st1.lowered;
                        if (!term1.present) continue;
                        const int t1 = term1.shifted_by_source[static_cast<std::size_t>(s)];
                        if (t1 < 0) continue;
                        const double w1 = t_ms * term1.scale_by_source[static_cast<std::size_t>(s)];
                        const int l1 = (v1 == 0) ? (l + 1) : (l - 1);
                        const auto& st2 = engine::derivative_shift_tables(l1, ax2);

                        for (int v2 = 0; v2 < 2; ++v2) {
                            const auto& term2 = (v2 == 0) ? st2.raised : st2.lowered;
                            if (!term2.present) continue;
                            const int t2 = term2.shifted_by_source[static_cast<std::size_t>(t1)];
                            if (t2 < 0) continue;
                            const double w12 = w1 * term2.scale_by_source[static_cast<std::size_t>(t1)];
                            const int kind = v1 + v2;
                            if (kind == 0) {
                                acc_pp[static_cast<std::size_t>(t2)] += w12;
                            } else if (kind == 1) {
                                acc_z0[static_cast<std::size_t>(t2)] += w12;
                            } else {
                                acc_mm[static_cast<std::size_t>(t2)] += w12;
                            }
                        }
                    }
                }

                auto& terms = by_mu[static_cast<std::size_t>(mu)];
                for (int t = 0; t < nc_pp; ++t) {
                    const double w = acc_pp[static_cast<std::size_t>(t)];
                    if (w != 0.0) terms.push_back({0, t, w});
                }
                for (int t = 0; t < nc_z0; ++t) {
                    const double w = acc_z0[static_cast<std::size_t>(t)];
                    if (w != 0.0) terms.push_back({1, t, w});
                }
                for (int t = 0; t < nc_mm; ++t) {
                    const double w = acc_mm[static_cast<std::size_t>(t)];
                    if (w != 0.0) terms.push_back({2, t, w});
                }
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

struct SameShellDeriv2PairWork {
    std::array<engine::md_eri::Shell, 3> sh;
    std::array<std::array<std::vector<double>, 3>, 3> mat;
};

// Compute exact `max_{mu in a, nu in b} |(d_u d_v mu  nu | d_u d_v mu  nu)|` for
// all 6 axis pairs `0 <= u <= v < 3` from at most 6 order-2 shifted self-quartets.
std::array<double, 6> compute_exact_same_shell_deriv2_pair_bounds(
    const engine::QuartetConfig& base_cfg,
    const engine::md_eri::Shell& sh_a,
    const ShellDeriv2Basis& basis2_a,
    const engine::md_eri::Shell& sh_b,
    engine::ShellAxisMode mode_b,
    SameShellDeriv2PairWork& work)
{
    const int la = sh_a.l;
    const int nb = engine::axis_output_dim(sh_b.l, mode_b);
    const std::array<int, 3> nc{{
        static_cast<int>(ncart(la + 2)),
        static_cast<int>(ncart(la)),
        (la >= 2) ? static_cast<int>(ncart(la - 2)) : 0,
    }};
    const int nkind = (la >= 2) ? 3 : 2;

    engine::make_derivative_shifted_shell(sh_a, 2, la + 2, work.sh[0], /*update_uid=*/false);
    engine::make_derivative_shifted_shell(sh_a, 2, la,     work.sh[1], /*update_uid=*/false);
    if (la >= 2) {
        engine::make_derivative_shifted_shell(sh_a, 2, la - 2, work.sh[2], /*update_uid=*/false);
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

    std::array<std::size_t, 3> row{{
        static_cast<std::size_t>(nc[0] * nb),
        static_cast<std::size_t>(nc[1] * nb),
        static_cast<std::size_t>(nc[2] * nb),
    }};
    for (int k1 = 0; k1 < nkind; ++k1) {
        for (int k2 = k1; k2 < nkind; ++k2) {
            auto& m = work.mat[static_cast<std::size_t>(k1)][static_cast<std::size_t>(k2)];
            m.resize(row[static_cast<std::size_t>(k1)] * row[static_cast<std::size_t>(k2)]);
            engine::compute_quartet(
                cfg,
                work.sh[static_cast<std::size_t>(k1)],
                sh_b,
                work.sh[static_cast<std::size_t>(k2)],
                sh_b,
                m.data());
        }
    }

    auto lookup = [&](int k1, int t1, int k2, int t2, int nu) noexcept -> double {
        auto r1 = static_cast<std::size_t>(t1 * nb + nu);
        auto r2 = static_cast<std::size_t>(t2 * nb + nu);
        if (k1 > k2) {
            std::swap(k1, k2);
            std::swap(r1, r2);
        }
        return work.mat[static_cast<std::size_t>(k1)][static_cast<std::size_t>(k2)]
                       [r1 * row[static_cast<std::size_t>(k2)] + r2];
    };

    std::array<double, 6> best{};
    for (std::size_t uv = 0; uv < 6; ++uv) {
        const auto& by_mu = basis2_a[uv];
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
        best[uv] = max_val;
    }
    return best;
}

struct CrossShellDeriv2PairWork {
    std::array<engine::md_eri::Shell, 2> sha;
    std::array<engine::md_eri::Shell, 2> shb;
    std::array<std::array<std::vector<double>, 4>, 4> q;
    struct ProdTerm {
        int pk = 0;
        std::size_t off = 0;
        double weight = 0.0;
    };
    std::vector<ProdTerm> prod;
};

// Compute exact `max_{mu in a, nu in b} |(d_{A_u} mu  d_{B_v} nu | d_{A_u} mu  d_{B_v} nu)|`
// for all 9 axis pairs `(u, v) in {0,1,2}^2` from at most 10 order-1 shifted self-quartets.
std::array<double, 9> compute_exact_cross_deriv2_pair_bounds(
    const engine::QuartetConfig& base_cfg,
    const engine::md_eri::Shell& sh_a,
    const ShellDerivBasis& basis1_a,
    const engine::md_eri::Shell& sh_b,
    const ShellDerivBasis& basis1_b,
    CrossShellDeriv2PairWork& work)
{
    const int la = sh_a.l;
    const int lb = sh_b.l;
    const int nka = (la > 0) ? 2 : 1;
    const int nkb = (lb > 0) ? 2 : 1;

    engine::make_derivative_shifted_shell(sh_a, 1, la + 1, work.sha[0], /*update_uid=*/true);
    if (la > 0) {
        engine::make_derivative_shifted_shell(sh_a, 1, la - 1, work.sha[1], /*update_uid=*/true);
    }
    engine::make_derivative_shifted_shell(sh_b, 1, lb + 1, work.shb[0], /*update_uid=*/true);
    if (lb > 0) {
        engine::make_derivative_shifted_shell(sh_b, 1, lb - 1, work.shb[1], /*update_uid=*/true);
    }

    const std::array<int, 2> dim_a{{
        static_cast<int>(ncart(la + 1)),
        (la > 0) ? static_cast<int>(ncart(la - 1)) : 0,
    }};
    const std::array<int, 2> dim_b{{
        static_cast<int>(ncart(lb + 1)),
        (lb > 0) ? static_cast<int>(ncart(lb - 1)) : 0,
    }};
    std::array<bool, 4> active{{false, false, false, false}};
    std::array<std::size_t, 4> pair_dim{{0, 0, 0, 0}};
    for (int ka = 0; ka < nka; ++ka) {
        for (int kb = 0; kb < nkb; ++kb) {
            const auto pk = static_cast<std::size_t>(ka * 2 + kb);
            active[pk] = true;
            pair_dim[pk] = static_cast<std::size_t>(
                dim_a[static_cast<std::size_t>(ka)] * dim_b[static_cast<std::size_t>(kb)]);
        }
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

    for (std::size_t pk1 = 0; pk1 < 4; ++pk1) {
        if (!active[pk1]) continue;
        for (std::size_t pk2 = pk1; pk2 < 4; ++pk2) {
            if (!active[pk2]) continue;
            auto& buf = work.q[pk1][pk2];
            buf.resize(pair_dim[pk1] * pair_dim[pk2]);
            engine::compute_quartet(
                cfg,
                work.sha[pk1 / 2],
                work.shb[pk1 % 2],
                work.sha[pk2 / 2],
                work.shb[pk2 % 2],
                buf.data());
        }
    }

    auto lookup_4 = [&](int pk1, std::size_t off1, int pk2, std::size_t off2) noexcept -> double {
        if (pk1 > pk2) {
            std::swap(pk1, pk2);
            std::swap(off1, off2);
        }
        const auto s1 = static_cast<std::size_t>(pk1);
        const auto s2 = static_cast<std::size_t>(pk2);
        return work.q[s1][s2][off1 * pair_dim[s2] + off2];
    };

    std::array<double, 9> best{};
    for (int u = 0; u < 3; ++u) {
        const auto& by_mu = basis1_a[static_cast<std::size_t>(u)];
        for (int v = 0; v < 3; ++v) {
            const auto& by_nu = basis1_b[static_cast<std::size_t>(v)];
            double max_val = 0.0;
            for (const auto& terms_a : by_mu) {
                if (terms_a.empty()) continue;
                for (const auto& terms_b : by_nu) {
                    if (terms_b.empty()) continue;
                    work.prod.clear();
                    work.prod.reserve(terms_a.size() * terms_b.size());
                    for (const auto& ta : terms_a) {
                        for (const auto& tb : terms_b) {
                            const int pk = ta.kind * 2 + tb.kind;
                            const std::size_t off = static_cast<std::size_t>(
                                ta.idx * dim_b[static_cast<std::size_t>(tb.kind)] + tb.idx);
                            work.prod.push_back({pk, off, ta.weight * tb.weight});
                        }
                    }
                    double val = 0.0;
                    const std::size_t np = work.prod.size();
                    for (std::size_t p = 0; p < np; ++p) {
                        const auto& cp = work.prod[p];
                        val += cp.weight * cp.weight *
                               lookup_4(cp.pk, cp.off, cp.pk, cp.off);
                        for (std::size_t q = p + 1; q < np; ++q) {
                            const auto& cq = work.prod[q];
                            val += 2.0 * cp.weight * cq.weight *
                                   lookup_4(cp.pk, cp.off, cq.pk, cq.off);
                        }
                    }
                    max_val = std::max(max_val, std::abs(val));
                }
            }
            best[static_cast<std::size_t>(u * 3 + v)] = max_val;
        }
    }
    return best;
}

bool is_psd_two_body_kernel(
    Operator oper,
    const detail::OperatorParamSlot& slot)
{
    switch (oper) {
    case Operator::coulomb:
    case Operator::delta:
    case Operator::erf_coulomb:
    case Operator::erfc_coulomb:
    case Operator::stg:
    case Operator::stg_x_coulomb:
        break;
    case Operator::erfx_coulomb:
    case Operator::cgtg:
    case Operator::cgtg_x_coulomb:
        break;
    default:
        return false;
    }

    if (!detail::validate_operator_params(
            oper, slot, /*prescale=*/1.0, /*check_values=*/true, "libaoint::SchwarzBounds")) {
        return false;
    }

    if (oper == Operator::erfx_coulomb) {
        const auto tr = slot.triple();
        const double w = tr[0];
        const double lam = tr[1];
        const double sig = tr[2];
        if (w == 0.0 || std::isinf(w)) return true;
        const double full = sig;
        const double erf_s = (w >= 0.0) ? (lam - sig) : (sig - lam);
        const double lim_inf = full;
        const double lim_zero = full + erf_s;
        return (lim_inf >= 0.0 && lim_zero >= 0.0) ||
               (lim_inf <= 0.0 && lim_zero <= 0.0);
    }
    if (oper == Operator::cgtg || oper == Operator::cgtg_x_coulomb) {
        bool has_pos = false, has_neg = false;
        for (const auto& g : slot.geminal()) {
            if (g.second > 0.0) has_pos = true;
            if (g.second < 0.0) has_neg = true;
        }
        return !(has_pos && has_neg);
    }
    return true;
}

}  // namespace

bool SchwarzBounds::supports_operator(Operator oper, const any& params)
{
    detail::OperatorParamSlot slot;
    if (params.has_value()) {
        slot.store_any(params);
    }
    slot.apply_defaults_if_empty(oper);
    return is_psd_two_body_kernel(oper, slot);
}

SchwarzBounds::SchwarzBounds(
    const BasisContext& basis,
    const BasisContext& aux_basis,
    Operator oper,
    int max_deriv_order,
    detail::OperatorParamSlot params,
    bool apply_defaults,
    CartesianShellNormalization cart_norm)
{
    if (max_deriv_order < 0 || max_deriv_order > 2) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: max_deriv_order must be 0, 1, or 2");
    }
    if (apply_defaults || params.is_empty()) {
        params.apply_defaults_if_empty(oper);
    }
    if (!is_psd_two_body_kernel(oper, params)) {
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
        detail::populate_two_body_operator(oper, params, kernel, base_cfg);

    const auto& b_impl = basis.impl();
    const int nsh = basis.nshells();
    const std::size_t npair =
        detail::checked_mul(static_cast<std::size_t>(nsh),
                            static_cast<std::size_t>(nsh + 1),
                            "libaoint::SchwarzBounds") / 2;
    impl->pairs_sqrt_d0.assign(npair, 0.0);
    if (max_deriv_order >= 1) {
        impl->pairs_sqrt_d1.resize(npair);
        impl->pair_max_sqrt_d1.assign(npair, 0.0);
    }
    if (max_deriv_order >= 2) {
        impl->pairs_sqrt_d2.resize(npair);
        impl->pair_max_sqrt_d2.assign(npair, 0.0);
    }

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
                impl->pairs_sqrt_d0[impl->tri_index(i, j)] = upper_sqrt(max_diag);
                impl->emax = std::max(impl->emax, max_diag);
            }
        }

        if (max_deriv_order >= 1) {
            std::vector<ShellDerivBasis> deriv_bases(static_cast<std::size_t>(nsh));
            for (int i = 0; i < nsh; ++i) {
                const auto si = static_cast<std::size_t>(i);
                deriv_bases[si] = build_shell_deriv_basis(b_impl.engine_shells[si].l, modes[si]);
            }

            {
                SinglePairDerivWork dwork;
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    for (int j = 0; j <= i; ++j) {
                        const auto sj = static_cast<std::size_t>(j);
                        const std::size_t ij = impl->tri_index(i, j);
                        auto& rec = impl->pairs_sqrt_d1[ij];
                        const auto d_first = compute_exact_single_deriv_pair_bounds(
                            base_cfg,
                            b_impl.engine_shells[si], deriv_bases[si],
                            b_impl.engine_shells[sj], modes[sj],
                            dwork);
                        const auto d_second =
                            (i == j)
                                ? d_first
                                : compute_exact_single_deriv_pair_bounds(
                                      base_cfg,
                                      b_impl.engine_shells[sj], deriv_bases[sj],
                                      b_impl.engine_shells[si], modes[si],
                                      dwork);
                        double max_sd1 = 0.0;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto u = static_cast<std::size_t>(ax);
                            rec.sqrt_d_first[u] = upper_sqrt(d_first[u]);
                            rec.sqrt_d_second[u] = upper_sqrt(d_second[u]);
                            max_sd1 = std::max({max_sd1, rec.sqrt_d_first[u], rec.sqrt_d_second[u]});
                            impl->dmax = std::max({impl->dmax, d_first[u], d_second[u]});
                        }
                        impl->pair_max_sqrt_d1[ij] = max_sd1;
                    }
                }
            }

            if (max_deriv_order >= 2) {
                std::vector<ShellDeriv2Basis> deriv2_bases(static_cast<std::size_t>(nsh));
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    deriv2_bases[si] =
                        build_shell_deriv2_basis(b_impl.engine_shells[si].l, modes[si]);
                }

                SameShellDeriv2PairWork swork;
                CrossShellDeriv2PairWork cwork;
                for (int i = 0; i < nsh; ++i) {
                    const auto si = static_cast<std::size_t>(i);
                    for (int j = 0; j <= i; ++j) {
                        const auto sj = static_cast<std::size_t>(j);
                        const std::size_t ij = impl->tri_index(i, j);

                        const auto aa = compute_exact_same_shell_deriv2_pair_bounds(
                            base_cfg,
                            b_impl.engine_shells[si], deriv2_bases[si],
                            b_impl.engine_shells[sj], modes[sj],
                            swork);
                        const auto bb =
                            (i == j)
                                ? aa
                                : compute_exact_same_shell_deriv2_pair_bounds(
                                      base_cfg,
                                      b_impl.engine_shells[sj], deriv2_bases[sj],
                                      b_impl.engine_shells[si], modes[si],
                                      swork);
                        const auto ab = compute_exact_cross_deriv2_pair_bounds(
                            base_cfg,
                            b_impl.engine_shells[si], deriv_bases[si],
                            b_impl.engine_shells[sj], deriv_bases[sj],
                            cwork);

                        std::array<double, 21> h{};
                        auto& sh = impl->pairs_sqrt_d2[ij];
                        for (int u = 0; u < 3; ++u) {
                            for (int v = u; v < 3; ++v) {
                                const std::size_t t3 = tri3_index(u, v);
                                h[tri6_index(u, v)] = aa[t3];
                                h[tri6_index(3 + u, 3 + v)] = bb[t3];
                            }
                            for (int v = 0; v < 3; ++v) {
                                h[tri6_index(u, 3 + v)] = ab[static_cast<std::size_t>(u * 3 + v)];
                            }
                        }

                        double max_sd2 = 0.0;
                        for (std::size_t t = 0; t < 21; ++t) {
                            sh[t] = upper_sqrt(h[t]);
                            max_sd2 = std::max(max_sd2, sh[t]);
                            impl->hmax = std::max(impl->hmax, h[t]);
                        }
                        impl->pair_max_sqrt_d2[ij] = max_sd2;
                    }
                }
            }
        }
    }

    if (!aux_basis.empty()) {
        const auto& a_impl = aux_basis.impl();
        const int naux = aux_basis.nshells();
        const auto unaux = static_cast<std::size_t>(naux);
        impl->aux_sqrt_d0.assign(unaux, 0.0);
        impl->aux_has_deriv1 =
            (max_deriv_order >= 1 && aux_basis.max_l() <= max_am_fitting(1));
        impl->aux_has_deriv2 =
            (max_deriv_order >= 2 && aux_basis.max_l() <= max_am_fitting(2));
        if (impl->aux_has_deriv1) {
            impl->aux_sqrt_d1.assign(unaux, std::array<double, 3>{{0.0, 0.0, 0.0}});
            impl->aux_max_sqrt_d1.assign(unaux, 0.0);
        }
        if (impl->aux_has_deriv2) {
            impl->aux_sqrt_d2.assign(unaux, std::array<double, 6>{});
            impl->aux_max_sqrt_d2.assign(unaux, 0.0);
        }

        if (!zero_op) {
            std::vector<double> aux_buf(
                aux_basis.max_shell_size() * aux_basis.max_shell_size());
            engine::md_eri::Shell unit;
            unit.l = 0;
            unit.primitives = {{0.0, 1.0}};

            SinglePairDerivWork aux_d1_work;
            SameShellDeriv2PairWork aux_d2_work;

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
                impl->aux_sqrt_d0[sp] = upper_sqrt(max_diag);

                if (impl->aux_has_deriv1) {
                    const auto db1 = build_shell_deriv_basis(shp.l, mode_p);
                    const auto d1 = compute_exact_single_deriv_pair_bounds(
                        base_cfg, shp, db1, unit,
                        engine::ShellAxisMode::uniform_cartesian, aux_d1_work);
                    double m1 = 0.0;
                    for (std::size_t u = 0; u < 3; ++u) {
                        const double s1 = upper_sqrt(d1[u]);
                        impl->aux_sqrt_d1[sp][u] = s1;
                        m1 = std::max(m1, s1);
                    }
                    impl->aux_max_sqrt_d1[sp] = m1;
                }

                if (impl->aux_has_deriv2) {
                    const auto db2 = build_shell_deriv2_basis(shp.l, mode_p);
                    const auto d2 = compute_exact_same_shell_deriv2_pair_bounds(
                        base_cfg, shp, db2, unit,
                        engine::ShellAxisMode::uniform_cartesian, aux_d2_work);
                    double m2 = 0.0;
                    for (std::size_t t = 0; t < 6; ++t) {
                        const double s2 = upper_sqrt(d2[t]);
                        impl->aux_sqrt_d2[sp][t] = s2;
                        m2 = std::max(m2, s2);
                    }
                    impl->aux_max_sqrt_d2[sp] = m2;
                }
            }
        }
    }

    impl->sqrt_emax = upper_sqrt(impl->emax);
    impl_ = std::move(impl);
}

const BasisContext& SchwarzBounds::basis() const noexcept { return impl_->basis; }
const BasisContext& SchwarzBounds::aux_basis() const noexcept { return impl_->aux_basis; }
Operator SchwarzBounds::oper() const noexcept { return impl_->oper; }
int SchwarzBounds::nshells() const noexcept { return impl_->basis.nshells(); }
int SchwarzBounds::aux_nshells() const noexcept { return impl_->aux_basis.nshells(); }
int SchwarzBounds::max_deriv_order() const noexcept { return impl_->max_deriv_order; }
bool SchwarzBounds::has_deriv1() const noexcept { return impl_->max_deriv_order >= 1; }
bool SchwarzBounds::has_deriv2() const noexcept { return impl_->max_deriv_order >= 2; }
bool SchwarzBounds::has_aux() const noexcept { return !impl_->aux_basis.empty(); }
bool SchwarzBounds::has_aux_deriv1() const noexcept { return impl_->aux_has_deriv1; }
bool SchwarzBounds::has_aux_deriv2() const noexcept { return impl_->aux_has_deriv2; }

std::size_t SchwarzBounds::memory_bytes() const noexcept
{
    return impl_->pairs_sqrt_d0.capacity() * sizeof(double) +
           impl_->pairs_sqrt_d1.capacity() * sizeof(PairDeriv1Norms) +
           impl_->pair_max_sqrt_d1.capacity() * sizeof(double) +
           impl_->pairs_sqrt_d2.capacity() * sizeof(std::array<double, 21>) +
           impl_->pair_max_sqrt_d2.capacity() * sizeof(double) +
           impl_->aux_sqrt_d0.capacity() * sizeof(double) +
           impl_->aux_sqrt_d1.capacity() * sizeof(std::array<double, 3>) +
           impl_->aux_max_sqrt_d1.capacity() * sizeof(double) +
           impl_->aux_sqrt_d2.capacity() * sizeof(std::array<double, 6>) +
           impl_->aux_max_sqrt_d2.capacity() * sizeof(double);
}

std::size_t SchwarzBounds::pair_index(int i, int j) const
{
    impl_->check_shell(i);
    impl_->check_shell(j);
    return impl_->tri_index(i, j);
}

double SchwarzBounds::eri_bound(int i, int j) const
{
    const double s = schwarz_norm(i, j);
    return s * s;
}

double SchwarzBounds::schwarz_norm(int i, int j) const
{
    return impl_->pairs_sqrt_d0[pair_index(i, j)];
}

double SchwarzBounds::aux_eri_bound(int p_aux) const
{
    const double s = aux_schwarz_norm(p_aux);
    return s * s;
}

double SchwarzBounds::aux_schwarz_norm(int p_aux) const
{
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d0[static_cast<std::size_t>(p_aux)];
}

double SchwarzBounds::aux_deriv1_bound(int p_aux, int axis) const
{
    const double s = aux_deriv1_norm(p_aux, axis);
    return s * s;
}

double SchwarzBounds::aux_deriv1_norm(int p_aux, int axis) const
{
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d1[static_cast<std::size_t>(p_aux)][static_cast<std::size_t>(axis)];
}

double SchwarzBounds::aux_deriv2_bound(int p_aux, int ax1, int ax2) const
{
    const double s = aux_deriv2_norm(p_aux, ax1, ax2);
    return s * s;
}

double SchwarzBounds::aux_deriv2_norm(int p_aux, int ax1, int ax2) const
{
    impl_->check_aux_deriv2_axes(ax1, ax2);
    impl_->check_aux_shell(p_aux);
    return impl_->aux_sqrt_d2[static_cast<std::size_t>(p_aux)][tri3_index(ax1, ax2)];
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

double SchwarzBounds::triplet_deriv1_slot_bound(
    int p_aux, int i, int j, int slot, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    const auto sp = static_cast<std::size_t>(p_aux);
    const auto u = static_cast<std::size_t>(axis);
    const std::size_t ij = impl_->tri_index(i, j);
    switch (slot) {
    case 0:
        return impl_->aux_sqrt_d1[sp][u] * impl_->pairs_sqrt_d0[ij];
    case 1:
        return impl_->aux_sqrt_d0[sp] * impl_->first_norm_unchecked(i, j, axis);
    case 2:
        return impl_->aux_sqrt_d0[sp] * impl_->second_norm_unchecked(i, j, axis);
    default:
        throw std::out_of_range(
            "libaoint::SchwarzBounds::triplet_deriv1_slot_bound: slot must be 0..2");
    }
}

double SchwarzBounds::max_triplet_bound_d1(int p_aux, int i, int j) const
{
    impl_->check_deriv1_axis(0);
    impl_->check_aux_deriv1_axis(0);
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    const auto sp = static_cast<std::size_t>(p_aux);
    const std::size_t ij = impl_->tri_index(i, j);
    return std::max(impl_->aux_max_sqrt_d1[sp] * impl_->pairs_sqrt_d0[ij],
                    impl_->aux_sqrt_d0[sp] * impl_->pair_max_sqrt_d1[ij]);
}

double SchwarzBounds::triplet_deriv2_block_bound(
    int p_aux, int i, int j, int c1, int c2) const
{
    if (impl_->max_deriv_order < 2 || !impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 3-centre 2nd-derivative bounds were not computed");
    }
    if (c1 < 0 || c1 >= 9 || c2 < 0 || c2 >= 9) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::triplet_deriv2_block_bound: coordinate index must be in 0..8");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    if (c1 > c2) std::swap(c1, c2);
    const auto sp = static_cast<std::size_t>(p_aux);
    const std::size_t ij = impl_->tri_index(i, j);
    if (c2 < 3) {
        return impl_->aux_sqrt_d2[sp][tri3_index(c1, c2)] * impl_->pairs_sqrt_d0[ij];
    }
    if (c1 < 3) {
        return impl_->aux_sqrt_d1[sp][static_cast<std::size_t>(c1)] *
               impl_->deriv1_local_norm_unchecked(i, j, c2 - 3);
    }
    return impl_->aux_sqrt_d0[sp] * impl_->deriv2_pair_norm_unchecked(i, j, c1 - 3, c2 - 3);
}

double SchwarzBounds::max_triplet_bound_d2(int p_aux, int i, int j) const
{
    if (impl_->max_deriv_order < 2 || !impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 3-centre 2nd-derivative bounds were not computed");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_shell(i);
    impl_->check_shell(j);
    const auto sp = static_cast<std::size_t>(p_aux);
    const std::size_t ij = impl_->tri_index(i, j);
    return std::max({
        impl_->aux_max_sqrt_d2[sp] * impl_->pairs_sqrt_d0[ij],
        impl_->aux_max_sqrt_d1[sp] * impl_->pair_max_sqrt_d1[ij],
        impl_->aux_sqrt_d0[sp] * impl_->pair_max_sqrt_d2[ij],
    });
}

double SchwarzBounds::aux_pair_deriv1_slot_bound(
    int p_aux, int q_aux, int slot, int axis) const
{
    impl_->check_aux_deriv1_axis(axis);
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    const auto sp = static_cast<std::size_t>(p_aux);
    const auto sq = static_cast<std::size_t>(q_aux);
    const auto u = static_cast<std::size_t>(axis);
    switch (slot) {
    case 0:
        return impl_->aux_sqrt_d1[sp][u] * impl_->aux_sqrt_d0[sq];
    case 1:
        return impl_->aux_sqrt_d0[sp] * impl_->aux_sqrt_d1[sq][u];
    default:
        throw std::out_of_range(
            "libaoint::SchwarzBounds::aux_pair_deriv1_slot_bound: slot must be 0..1");
    }
}

double SchwarzBounds::max_aux_pair_bound_d1(int p_aux, int q_aux) const
{
    impl_->check_aux_deriv1_axis(0);
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    const auto sp = static_cast<std::size_t>(p_aux);
    const auto sq = static_cast<std::size_t>(q_aux);
    return std::max(impl_->aux_max_sqrt_d1[sp] * impl_->aux_sqrt_d0[sq],
                    impl_->aux_sqrt_d0[sp] * impl_->aux_max_sqrt_d1[sq]);
}

double SchwarzBounds::aux_pair_deriv2_block_bound(
    int p_aux, int q_aux, int c1, int c2) const
{
    if (!impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: auxiliary 2nd-derivative bounds were not computed");
    }
    if (c1 < 0 || c1 >= 6 || c2 < 0 || c2 >= 6) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::aux_pair_deriv2_block_bound: coordinate index must be in 0..5");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    if (c1 > c2) std::swap(c1, c2);
    const auto sp = static_cast<std::size_t>(p_aux);
    const auto sq = static_cast<std::size_t>(q_aux);
    if (c2 < 3) {
        return impl_->aux_sqrt_d2[sp][tri3_index(c1, c2)] * impl_->aux_sqrt_d0[sq];
    }
    if (c1 < 3) {
        return impl_->aux_sqrt_d1[sp][static_cast<std::size_t>(c1)] *
               impl_->aux_sqrt_d1[sq][static_cast<std::size_t>(c2 - 3)];
    }
    return impl_->aux_sqrt_d0[sp] * impl_->aux_sqrt_d2[sq][tri3_index(c1 - 3, c2 - 3)];
}

double SchwarzBounds::max_aux_pair_bound_d2(int p_aux, int q_aux) const
{
    if (!impl_->aux_has_deriv2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: auxiliary 2nd-derivative bounds were not computed");
    }
    impl_->check_aux_shell(p_aux);
    impl_->check_aux_shell(q_aux);
    const auto sp = static_cast<std::size_t>(p_aux);
    const auto sq = static_cast<std::size_t>(q_aux);
    return std::max({
        impl_->aux_max_sqrt_d2[sp] * impl_->aux_sqrt_d0[sq],
        impl_->aux_max_sqrt_d1[sp] * impl_->aux_max_sqrt_d1[sq],
        impl_->aux_sqrt_d0[sp] * impl_->aux_max_sqrt_d2[sq],
    });
}

double SchwarzBounds::deriv1_first_bound(int a, int b, int axis) const
{
    const double s = deriv1_first_norm(a, b, axis);
    return s * s;
}

double SchwarzBounds::deriv1_second_bound(int a, int b, int axis) const
{
    const double s = deriv1_second_norm(a, b, axis);
    return s * s;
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

double SchwarzBounds::deriv1_slot_bound(int i, int j, int k, int l, int slot, int axis) const
{
    impl_->check_deriv1_axis(axis);
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    const double s_ij = impl_->pairs_sqrt_d0[impl_->tri_index(i, j)];
    const double s_kl = impl_->pairs_sqrt_d0[impl_->tri_index(k, l)];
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
    const std::size_t ij = impl_->tri_index(i, j);
    const std::size_t kl = impl_->tri_index(k, l);
    const double s0_ij = impl_->pairs_sqrt_d0[ij];
    const double s0_kl = impl_->pairs_sqrt_d0[kl];
    const double s1_ij = impl_->pair_max_sqrt_d1[ij];
    const double s1_kl = impl_->pair_max_sqrt_d1[kl];
    return std::max(s1_ij * s0_kl, s0_ij * s1_kl);
}

double SchwarzBounds::deriv2_pair_bound(int a, int b, int p_local, int q_local) const
{
    const double s = deriv2_pair_norm(a, b, p_local, q_local);
    return s * s;
}

double SchwarzBounds::deriv2_pair_norm(int a, int b, int p_local, int q_local) const
{
    impl_->check_deriv2_local(p_local, q_local);
    const std::size_t ij = pair_index(a, b);
    return impl_->pairs_sqrt_d2[ij][impl_->oriented_tri6_index(a, b, p_local, q_local)];
}

double SchwarzBounds::deriv2_block_bound(int i, int j, int k, int l, int p, int q) const
{
    if (impl_->max_deriv_order < 2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
    }
    if (p < 0 || p >= 12 || q < 0 || q >= 12) {
        throw std::out_of_range(
            "libaoint::SchwarzBounds::deriv2_block_bound: derivative index must be in 0..11");
    }
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    if (p > q) std::swap(p, q);
    const std::size_t ij = impl_->tri_index(i, j);
    const std::size_t kl = impl_->tri_index(k, l);
    if (q < 6) {
        return impl_->deriv2_pair_norm_unchecked(i, j, p, q) * impl_->pairs_sqrt_d0[kl];
    }
    if (p < 6) {
        return impl_->deriv1_local_norm_unchecked(i, j, p) *
               impl_->deriv1_local_norm_unchecked(k, l, q - 6);
    }
    return impl_->pairs_sqrt_d0[ij] *
           impl_->deriv2_pair_norm_unchecked(k, l, p - 6, q - 6);
}

double SchwarzBounds::max_quartet_bound_d2(int i, int j, int k, int l) const
{
    if (impl_->max_deriv_order < 2) {
        throw std::logic_error(
            "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
    }
    impl_->check_shell(i);
    impl_->check_shell(j);
    impl_->check_shell(k);
    impl_->check_shell(l);
    const std::size_t ij = impl_->tri_index(i, j);
    const std::size_t kl = impl_->tri_index(k, l);
    const double s0_ij = impl_->pairs_sqrt_d0[ij];
    const double s0_kl = impl_->pairs_sqrt_d0[kl];
    const double s1_ij = impl_->pair_max_sqrt_d1[ij];
    const double s1_kl = impl_->pair_max_sqrt_d1[kl];
    const double s2_ij = impl_->pair_max_sqrt_d2[ij];
    const double s2_kl = impl_->pair_max_sqrt_d2[kl];
    return std::max({s2_ij * s0_kl, s1_ij * s1_kl, s0_ij * s2_kl});
}

double SchwarzBounds::emax() const noexcept { return impl_->emax; }
double SchwarzBounds::dmax() const noexcept { return impl_->dmax; }
double SchwarzBounds::hmax() const noexcept { return impl_->hmax; }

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
            const double sn = impl_->pairs_sqrt_d0[impl_->tri_index(i, j)];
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
    const auto& b = bounds->impl();
    const int nsh = bounds->nshells();
    const int naux = bounds->aux_nshells();
    auto valid_main = [nsh](int s) noexcept { return s >= 0 && s < nsh; };
    auto valid_aux = [naux](int s) noexcept { return s >= 0 && s < naux; };

    auto eval_4c = [&](int i, int j, int k, int l) noexcept {
        if (!valid_main(i) || !valid_main(j) || !valid_main(k) || !valid_main(l)) return true;
        const std::size_t ij = b.tri_index(i, j);
        const std::size_t kl = b.tri_index(k, l);
        if (deriv_order == 0) {
            return (b.pairs_sqrt_d0[ij] * b.pairs_sqrt_d0[kl]) >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_deriv1()) {
            const double bnd = std::max(
                b.pair_max_sqrt_d1[ij] * b.pairs_sqrt_d0[kl],
                b.pairs_sqrt_d0[ij] * b.pair_max_sqrt_d1[kl]);
            return bnd >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_deriv2()) {
            const double bnd = std::max({
                b.pair_max_sqrt_d2[ij] * b.pairs_sqrt_d0[kl],
                b.pair_max_sqrt_d1[ij] * b.pair_max_sqrt_d1[kl],
                b.pairs_sqrt_d0[ij] * b.pair_max_sqrt_d2[kl],
            });
            return bnd >= cutoff;
        }
        return true;
    };

    auto eval_3c = [&](int p_aux, int i, int j) noexcept {
        if (!bounds->has_aux() || !valid_aux(p_aux) || !valid_main(i) || !valid_main(j)) {
            return true;
        }
        const auto sp = static_cast<std::size_t>(p_aux);
        const std::size_t ij = b.tri_index(i, j);
        if (deriv_order == 0) {
            return (b.aux_sqrt_d0[sp] * b.pairs_sqrt_d0[ij]) >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_deriv1() && bounds->has_aux_deriv1()) {
            const double bnd = std::max(
                b.aux_max_sqrt_d1[sp] * b.pairs_sqrt_d0[ij],
                b.aux_sqrt_d0[sp] * b.pair_max_sqrt_d1[ij]);
            return bnd >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_deriv2() && bounds->has_aux_deriv2()) {
            const double bnd = std::max({
                b.aux_max_sqrt_d2[sp] * b.pairs_sqrt_d0[ij],
                b.aux_max_sqrt_d1[sp] * b.pair_max_sqrt_d1[ij],
                b.aux_sqrt_d0[sp] * b.pair_max_sqrt_d2[ij],
            });
            return bnd >= cutoff;
        }
        return true;
    };

    auto eval_2c = [&](int p_aux, int q_aux) noexcept {
        if (!bounds->has_aux() || !valid_aux(p_aux) || !valid_aux(q_aux)) return true;
        const auto sp = static_cast<std::size_t>(p_aux);
        const auto sq = static_cast<std::size_t>(q_aux);
        if (deriv_order == 0) {
            return (b.aux_sqrt_d0[sp] * b.aux_sqrt_d0[sq]) >= cutoff;
        }
        if (deriv_order == 1 && bounds->has_aux_deriv1()) {
            const double bnd = std::max(
                b.aux_max_sqrt_d1[sp] * b.aux_sqrt_d0[sq],
                b.aux_sqrt_d0[sp] * b.aux_max_sqrt_d1[sq]);
            return bnd >= cutoff;
        }
        if (deriv_order == 2 && bounds->has_aux_deriv2()) {
            const double bnd = std::max({
                b.aux_max_sqrt_d2[sp] * b.aux_sqrt_d0[sq],
                b.aux_max_sqrt_d1[sp] * b.aux_max_sqrt_d1[sq],
                b.aux_sqrt_d0[sp] * b.aux_max_sqrt_d2[sq],
            });
            return bnd >= cutoff;
        }
        return true;
    };

    switch (braket) {
    case BraKet::xx_xx: return eval_4c(s0, s1, s2, s3);
    case BraKet::xs_xx: return eval_3c(s0, s2, s3);
    case BraKet::xx_xs: return eval_3c(s2, s0, s1);
    case BraKet::xs_xs: return eval_2c(s0, s2);
    default:            return true;
    }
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
    const double s_ij = b_impl.pairs_sqrt_d0[b_impl.tri_index(i, j)];
    const double s_kl = b_impl.pairs_sqrt_d0[b_impl.tri_index(k, l)];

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

void apply_deriv2_bound_screening(
    const SchwarzBounds& bounds,
    int i, int j, int k, int l,
    double threshold,
    double density_factor,
    QuartetAtomHessianPlan& plan) noexcept
{
    if (!bounds.has_deriv2() || plan.group_count <= 1 || !plan.any_active ||
        !(threshold > 0.0)) {
        return;
    }
    if (!(density_factor > 0.0)) {
        plan.active_row_mask.fill(0u);
        plan.any_active = false;
        return;
    }

    struct CandBlock {
        int p;
        int q;
        int g1;
        int ax1;
        int g2;
        int ax2;
        double wb;
    };
    std::array<CandBlock, 45> cands{};
    int n_cand = 0;

    const int ncoord = 3 * plan.group_count;
    for (int p = 0; p < ncoord; ++p) {
        const int g1 = p / 3;
        if (g1 == plan.skipped_group) continue;
        const int ax1 = p % 3;
        const std::uint8_t cm1 = plan.center_mask_of_group[static_cast<std::size_t>(g1)];
        for (int q = p; q < ncoord; ++q) {
            const int g2 = q / 3;
            if (g2 == plan.skipped_group) continue;
            if (!plan.is_block_active(p, q)) continue;
            const int ax2 = q % 3;
            const std::uint8_t cm2 = plan.center_mask_of_group[static_cast<std::size_t>(g2)];

            double b_sum = 0.0;
            for (int c1 = 0; c1 < 4; ++c1) {
                if ((cm1 & (1u << c1)) == 0u) continue;
                for (int c2 = 0; c2 < 4; ++c2) {
                    if ((cm2 & (1u << c2)) == 0u) continue;
                    b_sum += bounds.deriv2_block_bound(i, j, k, l, 3 * c1 + ax1, 3 * c2 + ax2);
                }
            }
            const double wb = b_sum * density_factor;
            if (wb < threshold) {
                cands[static_cast<std::size_t>(n_cand++)] = {p, q, g1, ax1, g2, ax2, wb};
            }
        }
    }

    if (n_cand == 0) return;

    std::sort(cands.begin(), cands.begin() + n_cand,
              [](const CandBlock& a, const CandBlock& b) { return a.wb < b.wb; });

    const bool has_skipped =
        (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count);
    double row_err[12][3]{};
    double ss_err[3][3]{};

    for (int idx = 0; idx < n_cand; ++idx) {
        const auto& c = cands[static_cast<std::size_t>(idx)];
        if (has_skipped) {
            const int u = std::min(c.ax1, c.ax2);
            const int v = std::max(c.ax1, c.ax2);
            const double ss_add = (c.p < c.q && c.ax1 == c.ax2) ? (2.0 * c.wb) : c.wb;
            if (ss_err[u][v] + ss_add >= threshold) continue;
            if (c.p == c.q) {
                if (row_err[c.p][c.ax1] + c.wb >= threshold) continue;
                row_err[c.p][c.ax1] += c.wb;
            } else {
                if (row_err[c.p][c.ax2] + c.wb >= threshold) continue;
                if (row_err[c.q][c.ax1] + c.wb >= threshold) continue;
                row_err[c.p][c.ax2] += c.wb;
                row_err[c.q][c.ax1] += c.wb;
            }
            ss_err[u][v] += ss_add;
        }
        plan.active_row_mask[static_cast<std::size_t>(c.p)] &=
            static_cast<std::uint16_t>(~(1u << (c.q - c.p)));
    }

    bool any = false;
    for (int p = 0; p < ncoord; ++p) {
        if (plan.active_row_mask[static_cast<std::size_t>(p)] != 0u) {
            any = true;
            break;
        }
    }
    plan.any_active = any;
}

}  // namespace detail

}  // namespace libaoint
