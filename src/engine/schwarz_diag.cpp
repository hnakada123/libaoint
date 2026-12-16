// SPDX-License-Identifier: Apache-2.0
//
// Exact diagonal self-quartet Cauchy-Schwarz upper-bound evaluators over
// undifferentiated and derivative-shifted shells.

#include "schwarz_diag.hpp"

#include "axis_transform.hpp"
#include "derivative_shift.hpp"
#include "eri_quartet.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint::engine {

namespace {

constexpr int kNumShellAxisModes = 4;
constexpr int kMaxD1SourceL = kGeneralMaxL - 1;  // 6 (shifted l+1 <= 7)
constexpr int kMaxD2SourceL = kGeneralMaxL - 2;  // 5 (shifted l+2 <= 7)

inline std::size_t axis_mode_index(ShellAxisMode mode)
{
    const auto idx = static_cast<std::size_t>(mode);
    if (idx >= kNumShellAxisModes) [[unlikely]] {
        throw std::out_of_range("schwarz_diag: invalid ShellAxisMode");
    }
    return idx;
}

inline std::size_t tri3_upper_index(int a, int b) noexcept
{
    if (a > b) std::swap(a, b);
    return static_cast<std::size_t>(a * (5 - a) / 2 + b);
}

double target_axis_elem(
    const FusedTransformTables& ftab,
    int l,
    ShellAxisMode mode,
    int mu,
    int s) noexcept
{
    if (l <= 0 || mode == ShellAxisMode::uniform_cartesian ||
        (l == 1 && mode == ShellAxisMode::xl_cartesian)) {
        return (mu == s) ? 1.0 : 0.0;
    }
    if (mode == ShellAxisMode::xl_cartesian) {
        return (mu == s) ? ftab.inv_corr[static_cast<std::size_t>(l)][static_cast<std::size_t>(s)]
                         : 0.0;
    }
    if (mode == ShellAxisMode::pure_standard) {
        return ftab.csr_std_over_corr[static_cast<std::size_t>(l)].at(mu, s);
    }
    return ftab.csr_gauss_over_corr[static_cast<std::size_t>(l)].at(mu, s);
}

ShellDerivBasis build_shell_deriv_basis_once(int l, ShellAxisMode mode)
{
    const auto& ftab = fused_transform_tables();
    const int nc = ncart(l);
    const int nout = axis_output_dim(l, mode);
    const int nc_up = ncart(l + 1);
    const int nc_dn = (l > 0) ? ncart(l - 1) : 0;

    ShellDerivBasis out;
    std::array<double, ncart(kGeneralMaxL)> acc_up{};
    std::array<double, ncart(kGeneralMaxL)> acc_dn{};

    for (int ax = 0; ax < 3; ++ax) {
        const auto& st = derivative_shift_tables(l, ax);
        auto& by_mu = out[static_cast<std::size_t>(ax)];
        by_mu.resize(static_cast<std::size_t>(nout));

        for (int mu = 0; mu < nout; ++mu) {
            std::fill_n(acc_up.data(), nc_up, 0.0);
            if (nc_dn > 0) std::fill_n(acc_dn.data(), nc_dn, 0.0);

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

ShellDeriv2Basis build_shell_deriv2_basis_once(int l, ShellAxisMode mode)
{
    const auto& ftab = fused_transform_tables();
    const int nc = ncart(l);
    const int nout = axis_output_dim(l, mode);
    const int nc_pp = ncart(l + 2);
    const int nc_z0 = nc;
    const int nc_mm = (l >= 2) ? ncart(l - 2) : 0;

    ShellDeriv2Basis out;
    std::array<double, ncart(kGeneralMaxL)> acc_pp{};
    std::array<double, ncart(kGeneralMaxL)> acc_z0{};
    std::array<double, ncart(kGeneralMaxL)> acc_mm{};

    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const auto& st1 = derivative_shift_tables(l, ax1);
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            auto& by_mu = out[tri3_upper_index(ax1, ax2)];
            by_mu.resize(static_cast<std::size_t>(nout));

            for (int mu = 0; mu < nout; ++mu) {
                std::fill_n(acc_pp.data(), nc_pp, 0.0);
                std::fill_n(acc_z0.data(), nc_z0, 0.0);
                if (nc_mm > 0) std::fill_n(acc_mm.data(), nc_mm, 0.0);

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
                        const auto& st2 = derivative_shift_tables(l1, ax2);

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

}  // namespace

const ShellDerivBasis& shell_deriv_basis(int l, ShellAxisMode mode)
{
    if (l < 0 || l > kMaxD1SourceL) [[unlikely]] {
        throw am_limit_exceeded(
            "schwarz_diag: 1st-derivative shell angular momentum " + std::to_string(l) +
            " exceeds supported limit " + std::to_string(kMaxD1SourceL));
    }
    const std::size_t m = axis_mode_index(mode);
    static const auto tables = [] {
        std::array<std::array<ShellDerivBasis, kNumShellAxisModes>, kMaxD1SourceL + 1> t{};
        for (int lv = 0; lv <= kMaxD1SourceL; ++lv) {
            for (int mv = 0; mv < kNumShellAxisModes; ++mv) {
                t[static_cast<std::size_t>(lv)][static_cast<std::size_t>(mv)] =
                    build_shell_deriv_basis_once(lv, static_cast<ShellAxisMode>(mv));
            }
        }
        return t;
    }();
    return tables[static_cast<std::size_t>(l)][m];
}

const ShellDeriv2Basis& shell_deriv2_basis(int l, ShellAxisMode mode)
{
    if (l < 0 || l > kMaxD2SourceL) [[unlikely]] {
        throw am_limit_exceeded(
            "schwarz_diag: 2nd-derivative shell angular momentum " + std::to_string(l) +
            " exceeds supported limit " + std::to_string(kMaxD2SourceL));
    }
    const std::size_t m = axis_mode_index(mode);
    static const auto tables = [] {
        std::array<std::array<ShellDeriv2Basis, kNumShellAxisModes>, kMaxD2SourceL + 1> t{};
        for (int lv = 0; lv <= kMaxD2SourceL; ++lv) {
            for (int mv = 0; mv < kNumShellAxisModes; ++mv) {
                t[static_cast<std::size_t>(lv)][static_cast<std::size_t>(mv)] =
                    build_shell_deriv2_basis_once(lv, static_cast<ShellAxisMode>(mv));
            }
        }
        return t;
    }();
    return tables[static_cast<std::size_t>(l)][m];
}

double compute_self_quartet_max_diag(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    ShellAxisMode mode_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    std::vector<double>& work_buf)
{
    const auto na = static_cast<std::size_t>(axis_output_dim(sh_a.l, mode_a));
    const auto nb = static_cast<std::size_t>(axis_output_dim(sh_b.l, mode_b));
    const std::size_t n_ab = na * nb;
    if (work_buf.size() < n_ab * n_ab) {
        work_buf.resize(n_ab * n_ab);
    }

    QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {mode_a, mode_b, mode_a, mode_b};
    compute_quartet(cfg, sh_a, sh_b, sh_a, sh_b, work_buf.data());

    double max_diag = 0.0;
    for (std::size_t idx = 0; idx < n_ab; ++idx) {
        max_diag = std::max(max_diag, std::abs(work_buf[idx * n_ab + idx]));
    }
    return max_diag;
}

std::array<double, 3> compute_exact_single_deriv_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDerivBasis& basis_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    SinglePairDerivWork& work)
{
    const int la = sh_a.l;
    const int nb = axis_output_dim(sh_b.l, mode_b);
    const int nc_up = ncart(la + 1);
    const int nc_dn = (la > 0) ? ncart(la - 1) : 0;

    const md_eri::Shell& sh_up = get_or_make_shifted_shell(sh_a, 0, work.up);
    const md_eri::Shell* sh_dn =
        (la > 0) ? &get_or_make_shifted_shell(sh_a, 1, work.dn) : nullptr;

    QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {
        ShellAxisMode::uniform_cartesian,
        mode_b,
        ShellAxisMode::uniform_cartesian,
        mode_b,
    };

    const std::size_t row_up = static_cast<std::size_t>(nc_up * nb);
    const std::size_t row_dn = static_cast<std::size_t>(nc_dn * nb);

    work.m_uu.resize(row_up * row_up);
    compute_quartet(cfg, sh_up, sh_b, sh_up, sh_b, work.m_uu.data());

    if (la > 0) {
        work.m_ud.resize(row_up * row_dn);
        work.m_dd.resize(row_dn * row_dn);
        compute_quartet(cfg, sh_up, sh_b, *sh_dn, sh_b, work.m_ud.data());
        compute_quartet(cfg, *sh_dn, sh_b, *sh_dn, sh_b, work.m_dd.data());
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

std::array<double, 6> compute_exact_same_shell_deriv2_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDeriv2Basis& basis2_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    SameShellDeriv2PairWork& work)
{
    const int la = sh_a.l;
    const int nb = axis_output_dim(sh_b.l, mode_b);
    const std::array<int, 3> nc{{
        static_cast<int>(ncart(la + 2)),
        static_cast<int>(ncart(la)),
        (la >= 2) ? static_cast<int>(ncart(la - 2)) : 0,
    }};
    const int nkind = (la >= 2) ? 3 : 2;

    const md_eri::Shell& up1 = get_or_make_shifted_shell(sh_a, 0, work.up1_fallback);
    std::array<const md_eri::Shell*, 3> sh_ptrs{{
        &get_or_make_shifted_shell(up1, 0, work.sh_fallback[0]),
        &get_or_make_shifted_shell(up1, 1, work.sh_fallback[1]),
        nullptr,
    }};
    if (la >= 2) {
        const md_eri::Shell& dn1 = get_or_make_shifted_shell(sh_a, 1, work.dn1_fallback);
        sh_ptrs[2] = &get_or_make_shifted_shell(dn1, 1, work.sh_fallback[2]);
    }

    QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {
        ShellAxisMode::uniform_cartesian,
        mode_b,
        ShellAxisMode::uniform_cartesian,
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
            compute_quartet(
                cfg,
                *sh_ptrs[static_cast<std::size_t>(k1)],
                sh_b,
                *sh_ptrs[static_cast<std::size_t>(k2)],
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

std::array<double, 9> compute_exact_cross_deriv2_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDerivBasis& basis1_a,
    const md_eri::Shell& sh_b,
    const ShellDerivBasis& basis1_b,
    CrossShellDeriv2PairWork& work)
{
    const int la = sh_a.l;
    const int lb = sh_b.l;
    const int nka = (la > 0) ? 2 : 1;
    const int nkb = (lb > 0) ? 2 : 1;

    const std::array<const md_eri::Shell*, 2> sha_ptrs{{
        &get_or_make_shifted_shell(sh_a, 0, work.sha[0]),
        (la > 0) ? &get_or_make_shifted_shell(sh_a, 1, work.sha[1]) : nullptr,
    }};
    const std::array<const md_eri::Shell*, 2> shb_ptrs{{
        &get_or_make_shifted_shell(sh_b, 0, work.shb[0]),
        (lb > 0) ? &get_or_make_shifted_shell(sh_b, 1, work.shb[1]) : nullptr,
    }};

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

    QuartetConfig cfg = base_cfg;
    cfg.precision = 0.0;
    cfg.prescale = 1.0;
    cfg.axis_modes = {
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };

    for (std::size_t pk1 = 0; pk1 < 4; ++pk1) {
        if (!active[pk1]) continue;
        for (std::size_t pk2 = pk1; pk2 < 4; ++pk2) {
            if (!active[pk2]) continue;
            auto& buf = work.q[pk1][pk2];
            buf.resize(pair_dim[pk1] * pair_dim[pk2]);
            compute_quartet(
                cfg,
                *sha_ptrs[pk1 / 2],
                *shb_ptrs[pk1 % 2],
                *sha_ptrs[pk2 / 2],
                *shb_ptrs[pk2 % 2],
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

}  // namespace libaoint::engine
