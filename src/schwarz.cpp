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
using ShellDeriv2Basis = std::array<std::vector<std::vector<SparseShiftTerm>>, 6>;

inline std::size_t tri3_index(int a, int b) noexcept
{
    if (a > b) std::swap(a, b);
    return static_cast<std::size_t>(a * (5 - a) / 2 + b);
}

inline std::size_t tri6_index(int p, int q) noexcept
{
    if (p > q) std::swap(p, q);
    return static_cast<std::size_t>(p * (11 - p) / 2 + q);
}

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

}  // namespace

struct SchwarzBounds::Impl {
    BasisContext basis;
    BasisContext aux_basis;
    Operator oper = Operator::coulomb;
    int max_deriv_order = 0;

    std::vector<PairBoundRecord> pairs;
    std::vector<double> pair_max_sqrt_d1;
    std::vector<std::array<double, 21>> pairs_d2;
    std::vector<std::array<double, 21>> pairs_sqrt_d2;
    std::vector<double> pair_max_sqrt_d2;
    std::vector<double> aux_eri;
    std::vector<double> aux_sqrt_eri;

    double emax = 0.0;
    double sqrt_emax = 0.0;
    double dmax = 0.0;
    double hmax = 0.0;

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

    void check_deriv2_local(int p_local, int q_local) const
    {
        if (max_deriv_order < 2) {
            throw std::logic_error(
                "libaoint::SchwarzBounds: 2nd-derivative bounds were not computed (max_deriv_order < 2)");
        }
        if (p_local < 0 || p_local >= 6 || q_local < 0 || q_local >= 6) {
            throw std::out_of_range(
                "libaoint::SchwarzBounds: local pair derivative index must be in 0..5");
        }
    }

    std::size_t oriented_tri6_index(int a, int b, int p_local, int q_local) const noexcept
    {
        if (a < b) {
            p_local = (p_local < 3) ? (p_local + 3) : (p_local - 3);
            q_local = (q_local < 3) ? (q_local + 3) : (q_local - 3);
        }
        return tri6_index(p_local, q_local);
    }

    double deriv1_local_norm_unchecked(int a, int b, int p_local) const noexcept
    {
        return (p_local < 3)
                   ? first_norm_unchecked(a, b, p_local)
                   : second_norm_unchecked(a, b, p_local - 3);
    }

    double deriv2_pair_norm_unchecked(int a, int b, int p_local, int q_local) const noexcept
    {
        return pairs_sqrt_d2[tri_index(a, b)][oriented_tri6_index(a, b, p_local, q_local)];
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
    if (max_deriv_order < 0 || max_deriv_order > 2) {
        throw std::invalid_argument(
            "libaoint::SchwarzBounds: max_deriv_order must be 0, 1, or 2");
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
            impl->pair_max_sqrt_d1.assign(npair, 0.0);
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
                        auto& rec = impl->pairs[ij];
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
                        double max_sd1 = 0.0;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto u = static_cast<std::size_t>(ax);
                            rec.sqrt_d_first[u] = std::sqrt(rec.d_first[u]);
                            rec.sqrt_d_second[u] = std::sqrt(rec.d_second[u]);
                            max_sd1 = std::max({max_sd1, rec.sqrt_d_first[u], rec.sqrt_d_second[u]});
                            impl->dmax = std::max({impl->dmax, rec.d_first[u], rec.d_second[u]});
                        }
                        impl->pair_max_sqrt_d1[ij] = max_sd1;
                    }
                }
            }

            if (max_deriv_order >= 2) {
                impl->pairs_d2.resize(npair);
                impl->pairs_sqrt_d2.resize(npair);
                impl->pair_max_sqrt_d2.assign(npair, 0.0);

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

                        auto& h = impl->pairs_d2[ij];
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
                            sh[t] = std::sqrt(h[t]);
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
    const std::size_t ij = impl_->tri_index(i, j);
    const std::size_t kl = impl_->tri_index(k, l);
    const double s0_ij = impl_->pairs[ij].sqrt_eri;
    const double s0_kl = impl_->pairs[kl].sqrt_eri;
    const double s1_ij = impl_->pair_max_sqrt_d1[ij];
    const double s1_kl = impl_->pair_max_sqrt_d1[kl];
    return std::max(s1_ij * s0_kl, s0_ij * s1_kl);
}

double SchwarzBounds::deriv2_pair_bound(int a, int b, int p_local, int q_local) const
{
    impl_->check_deriv2_local(p_local, q_local);
    const std::size_t ij = pair_index(a, b);
    return impl_->pairs_d2[ij][impl_->oriented_tri6_index(a, b, p_local, q_local)];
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
        return impl_->deriv2_pair_norm_unchecked(i, j, p, q) * impl_->pairs[kl].sqrt_eri;
    }
    if (p < 6) {
        return impl_->deriv1_local_norm_unchecked(i, j, p) *
               impl_->deriv1_local_norm_unchecked(k, l, q - 6);
    }
    return impl_->pairs[ij].sqrt_eri *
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
    const double s0_ij = impl_->pairs[ij].sqrt_eri;
    const double s0_kl = impl_->pairs[kl].sqrt_eri;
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
        if (deriv_order == 2 && braket == BraKet::xx_xx && bounds->has_deriv2()) {
            return bounds->max_quartet_bound_d2(s0, s1, s2, s3) >= cutoff;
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

// ---------------------------------------------------------------------------
// O(N_shell^2)-memory `Deriv1Screener` (Two-List Sorted Bilinear + BOUND)
// ---------------------------------------------------------------------------

struct Deriv1ScreenerScratch::Impl {
    std::vector<std::uint32_t> stamp;
    std::uint32_t epoch = 1;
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

}  // namespace

struct Deriv1Screener::Impl {
    explicit Impl(SchwarzBounds b) : bounds(std::move(b)) {}

    SchwarzBounds bounds;
    double threshold = 0.0;
    double max_density_factor = 1.0;

    int nshells = 0;
    std::size_t npair = 0;
    std::vector<int> first_shell;
    std::vector<int> second_shell;
    std::vector<int> shell_atom;

    std::vector<double> pair_e_norm;
    std::vector<double> pair_d_sum_max;
    std::vector<SortedPairNode> sorted_by_e;
    std::vector<SortedPairNode> sorted_by_d;
    double max_e_norm = 0.0;
    double max_d_sum = 0.0;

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
    double max_density_factor)
{
    if (!bounds.has_deriv1()) {
        throw std::invalid_argument(
            "libaoint::Deriv1Screener: SchwarzBounds must be built with max_deriv_order >= 1");
    }
    if (!(threshold > 0.0) || !std::isfinite(threshold)) {
        throw std::invalid_argument("libaoint::Deriv1Screener: threshold must be finite and > 0");
    }
    if (!(max_density_factor >= 0.0) || !std::isfinite(max_density_factor)) {
        throw std::invalid_argument(
            "libaoint::Deriv1Screener: max_density_factor must be finite and >= 0");
    }

    auto impl = std::make_shared<Impl>(bounds);
    impl->threshold = threshold;
    impl->max_density_factor = max_density_factor;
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

    impl_ = std::move(impl);
}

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
    if (!(impl_->max_density_factor > 0.0)) return;

    auto& scr = scratch.impl();
    const int i = impl_->first_shell[bra_pair_idx];
    const int j = impl_->second_shell[bra_pair_idx];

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

// ---------------------------------------------------------------------------
// O(N_shell^2)-memory `Deriv2Screener` (Three-List Sorted Bilinear mode)
// ---------------------------------------------------------------------------

struct Deriv2ScreenerScratch::Impl {
    std::vector<std::uint32_t> stamp;
    std::uint32_t epoch = 1;
    std::vector<std::size_t> touched_kl;
    std::vector<Deriv2QuartetCandidate> pending_row;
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

Deriv2ScreenerScratch::Deriv2ScreenerScratch() : impl_(std::make_unique<Impl>()) {}
Deriv2ScreenerScratch::~Deriv2ScreenerScratch() = default;
Deriv2ScreenerScratch::Deriv2ScreenerScratch(const Deriv2ScreenerScratch& other)
    : impl_(std::make_unique<Impl>(*other.impl_))
{
}
Deriv2ScreenerScratch::Deriv2ScreenerScratch(Deriv2ScreenerScratch&&) noexcept = default;
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(const Deriv2ScreenerScratch& other)
{
    if (this != &other) *impl_ = *other.impl_;
    return *this;
}
Deriv2ScreenerScratch& Deriv2ScreenerScratch::operator=(Deriv2ScreenerScratch&&) noexcept = default;

struct Deriv2Screener::Impl {
    explicit Impl(SchwarzBounds b) : bounds(std::move(b)) {}

    SchwarzBounds bounds;
    double threshold = 0.0;
    double max_density_factor = 1.0;
    bool skip_same_atom = false;

    int nshells = 0;
    std::size_t npair = 0;
    std::vector<int> first_shell;
    std::vector<int> second_shell;
    std::vector<int> shell_atom;

    std::vector<SortedPairNode> sorted_by_s0;
    std::vector<SortedPairNode> sorted_by_s1;
    std::vector<SortedPairNode> sorted_by_s2;
};

Deriv2Screener::Deriv2Screener(
    const SchwarzBounds& bounds,
    double threshold,
    double max_density_factor,
    bool skip_same_atom_quartets)
{
    if (!bounds.has_deriv2()) {
        throw std::invalid_argument(
            "libaoint::Deriv2Screener: SchwarzBounds must be built with max_deriv_order >= 2");
    }
    if (!(threshold > 0.0) || !std::isfinite(threshold)) {
        throw std::invalid_argument("libaoint::Deriv2Screener: threshold must be finite and > 0");
    }
    if (!(max_density_factor >= 0.0) || !std::isfinite(max_density_factor)) {
        throw std::invalid_argument(
            "libaoint::Deriv2Screener: max_density_factor must be finite and >= 0");
    }

    auto impl = std::make_shared<Impl>(bounds);
    impl->threshold = threshold;
    impl->max_density_factor = max_density_factor;
    impl->skip_same_atom = skip_same_atom_quartets;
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
    double max_s0 = 0.0, max_s1 = 0.0, max_s2 = 0.0;
    for (std::size_t ij = 0; ij < impl->npair; ++ij) {
        max_s0 = std::max(max_s0, b_impl.pairs[ij].sqrt_eri);
        max_s1 = std::max(max_s1, b_impl.pair_max_sqrt_d1[ij]);
        max_s2 = std::max(max_s2, b_impl.pair_max_sqrt_d2[ij]);
    }

    if (max_density_factor > 0.0) {
        const double tau_over_p = threshold / max_density_factor;
        const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

        if (max_s2 > 0.0) {
            const double min_s0 = (tau_over_p / max_s2) * guard;
            for (std::size_t ij = 0; ij < impl->npair; ++ij) {
                const double v = b_impl.pairs[ij].sqrt_eri;
                if (v >= min_s0) impl->sorted_by_s0.push_back({ij, v});
            }
        }
        if (max_s1 > 0.0) {
            const double min_s1 = (tau_over_p / max_s1) * guard;
            for (std::size_t ij = 0; ij < impl->npair; ++ij) {
                const double v = b_impl.pair_max_sqrt_d1[ij];
                if (v >= min_s1) impl->sorted_by_s1.push_back({ij, v});
            }
        }
        if (max_s0 > 0.0) {
            const double min_s2 = (tau_over_p / max_s0) * guard;
            for (std::size_t ij = 0; ij < impl->npair; ++ij) {
                const double v = b_impl.pair_max_sqrt_d2[ij];
                if (v >= min_s2) impl->sorted_by_s2.push_back({ij, v});
            }
        }

        auto desc = [](const SortedPairNode& a, const SortedPairNode& b) {
            if (a.key != b.key) return a.key > b.key;
            return a.pair_idx < b.pair_idx;
        };
        std::sort(impl->sorted_by_s0.begin(), impl->sorted_by_s0.end(), desc);
        std::sort(impl->sorted_by_s1.begin(), impl->sorted_by_s1.end(), desc);
        std::sort(impl->sorted_by_s2.begin(), impl->sorted_by_s2.end(), desc);
    }

    impl_ = std::move(impl);
}

double Deriv2Screener::threshold() const noexcept { return impl_->threshold; }
double Deriv2Screener::max_density_factor() const noexcept { return impl_->max_density_factor; }
bool Deriv2Screener::skip_same_atom_quartets() const noexcept { return impl_->skip_same_atom; }
std::size_t Deriv2Screener::num_bra_pairs() const noexcept { return impl_->npair; }

void Deriv2Screener::scan_bra_pair(
    std::size_t bra_pair_idx,
    Deriv2ScreenerScratch& scratch,
    std::vector<Deriv2QuartetCandidate>& out_row) const
{
    out_row.clear();
    if (bra_pair_idx >= impl_->npair) {
        throw std::out_of_range("libaoint::Deriv2Screener::scan_bra_pair: pair index out of range");
    }
    if (!(impl_->max_density_factor > 0.0)) return;

    auto& scr = scratch.impl();
    const auto& b_impl = impl_->bounds.impl();
    const int i = impl_->first_shell[bra_pair_idx];
    const int j = impl_->second_shell[bra_pair_idx];
    const int ai = impl_->shell_atom[static_cast<std::size_t>(i)];
    const int aj = impl_->shell_atom[static_cast<std::size_t>(j)];
    const bool bra_same_atom = (ai >= 0 && ai == aj);

    const double s0_bra = b_impl.pairs[bra_pair_idx].sqrt_eri;
    const double s1_bra = b_impl.pair_max_sqrt_d1[bra_pair_idx];
    const double s2_bra = b_impl.pair_max_sqrt_d2[bra_pair_idx];
    const double tau_over_p = impl_->threshold / impl_->max_density_factor;
    const double guard = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();

    scr.advance_epoch(impl_->npair);
    const std::uint32_t ep = scr.epoch;
    scr.touched_kl.clear();

    if (s2_bra > 0.0) {
        const double cut0 = (tau_over_p / s2_bra) * guard;
        for (const auto& node : impl_->sorted_by_s0) {
            if (node.key < cut0) break;
            if (node.pair_idx > bra_pair_idx) continue;
            scr.stamp[node.pair_idx] = ep;
            scr.touched_kl.push_back(node.pair_idx);
        }
    }
    if (s1_bra > 0.0) {
        const double cut1 = (tau_over_p / s1_bra) * guard;
        for (const auto& node : impl_->sorted_by_s1) {
            if (node.key < cut1) break;
            if (node.pair_idx > bra_pair_idx) continue;
            if (scr.stamp[node.pair_idx] != ep) {
                scr.stamp[node.pair_idx] = ep;
                scr.touched_kl.push_back(node.pair_idx);
            }
        }
    }
    if (s0_bra > 0.0) {
        const double cut2 = (tau_over_p / s0_bra) * guard;
        for (const auto& node : impl_->sorted_by_s2) {
            if (node.key < cut2) break;
            if (node.pair_idx > bra_pair_idx) continue;
            if (scr.stamp[node.pair_idx] != ep) {
                scr.stamp[node.pair_idx] = ep;
                scr.touched_kl.push_back(node.pair_idx);
            }
        }
    }

    std::sort(scr.touched_kl.begin(), scr.touched_kl.end());
    out_row.reserve(scr.touched_kl.size());
    for (const std::size_t kl : scr.touched_kl) {
        const int k = impl_->first_shell[kl];
        const int l = impl_->second_shell[kl];
        if (impl_->skip_same_atom && bra_same_atom) {
            const int ak = impl_->shell_atom[static_cast<std::size_t>(k)];
            const int al = impl_->shell_atom[static_cast<std::size_t>(l)];
            if (ak == ai && al == ai) continue;
        }
        const double bnd = std::max({
            s2_bra * b_impl.pairs[kl].sqrt_eri,
            s1_bra * b_impl.pair_max_sqrt_d1[kl],
            s0_bra * b_impl.pair_max_sqrt_d2[kl],
        });
        if (bnd * impl_->max_density_factor >= impl_->threshold) {
            out_row.push_back({i, j, k, l, bnd});
        }
    }
}

std::size_t Deriv2Screener::next_batch(
    std::size_t* inout_bra_pair_cursor,
    Deriv2ScreenerScratch& scratch,
    Deriv2QuartetCandidate* out,
    std::size_t max_out) const
{
    if (inout_bra_pair_cursor == nullptr) {
        throw std::invalid_argument("libaoint::Deriv2Screener::next_batch: null cursor");
    }
    if (max_out == 0) return 0;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Deriv2Screener::next_batch: null output buffer");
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
