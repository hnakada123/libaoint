// SPDX-License-Identifier: Apache-2.0

// Cartesian shell ordering, component-normalization tables, and Cartesian ->
// real solid harmonic transformation matrices shared by the internal integral
// engines and the public solid-harmonics API.

#include "math_tables.hpp"
#include "md_eri.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kSolidHarmonicMaxL = md_eri::kMaxShellL;  // 8

// Dense polynomial in x, y, z with total degree <= kSolidHarmonicMaxL.
struct Poly {
    static constexpr int D = kSolidHarmonicMaxL + 1;
    std::array<double, D * D * D> c{};
    double& at(int a, int b, int d) { return c[static_cast<std::size_t>((a * D + b) * D + d)]; }
    double at(int a, int b, int d) const { return c[static_cast<std::size_t>((a * D + b) * D + d)]; }
};

Poly multiply_poly(const Poly& p, const Poly& q, int max_degree)
{
    Poly r;
    for (int a = 0; a <= max_degree; ++a)
        for (int b = 0; a + b <= max_degree; ++b)
            for (int d = 0; a + b + d <= max_degree; ++d) {
                const double pv = p.at(a, b, d);
                if (pv == 0.0) continue;
                for (int a2 = 0; a + a2 <= max_degree; ++a2)
                    for (int b2 = 0; a + a2 + b + b2 <= max_degree; ++b2)
                        for (int d2 = 0; a + a2 + b + b2 + d + d2 <= max_degree; ++d2) {
                            const double qv = q.at(a2, b2, d2);
                            if (qv == 0.0) continue;
                            r.at(a + a2, b + b2, d + d2) += pv * qv;
                        }
            }
    return r;
}

double factorial_d(int n)
{
    double r = 1.0;
    for (int k = 2; k <= n; ++k) r *= k;
    return r;
}

double binomial_d(int n, int k)
{
    if (k < 0 || k > n) return 0.0;
    return factorial_d(n) / (factorial_d(k) * factorial_d(n - k));
}

// (n-1)!! for even n >= 0, 0 for odd n.
double even_overlap_factor(int n)
{
    if (n % 2 != 0) return 0.0;
    return odd_double_factorial_d(n / 2);
}

Poly solid_harmonic_poly(int l, int m)
{
    const int am = m < 0 ? -m : m;
    // A_m(x, y)
    Poly A;
    for (int k = 0; k <= am; ++k) {
        const double b = binomial_d(am, k);
        const int phase = k % 4;
        double re = 0.0, im = 0.0;
        if (phase == 0) re = b;
        if (phase == 1) im = b;
        if (phase == 2) re = -b;
        if (phase == 3) im = -b;
        const double v = (m >= 0) ? re : im;
        if (v != 0.0) A.at(am - k, k, 0) += v;
    }
    // Pi_l^m(z, r^2)
    Poly Pi;
    Poly r2;
    r2.at(2, 0, 0) = 1.0;
    r2.at(0, 2, 0) = 1.0;
    r2.at(0, 0, 2) = 1.0;
    for (int k = 0; 2 * k <= l - am; ++k) {
        const double coef = ((k % 2 == 0) ? 1.0 : -1.0) * binomial_d(l, k) *
                            binomial_d(2 * l - 2 * k, l) * factorial_d(l - 2 * k) /
                            factorial_d(l - 2 * k - am);
        Poly term;
        term.at(0, 0, l - 2 * k - am) = coef;
        for (int j = 0; j < k; ++j) term = multiply_poly(term, r2, l);
        for (std::size_t i = 0; i < Pi.c.size(); ++i) Pi.c[i] += term.c[i];
    }
    return multiply_poly(A, Pi, l);
}

std::vector<double> build_cart2pure(int l)
{
    const int nc = ncart(l);
    const int np = 2 * l + 1;
    std::vector<double> C(static_cast<std::size_t>(np * nc), 0.0);
    const auto& comps = md_eri::cartesian_components(l);
    const double norm_xl = even_overlap_factor(2 * l);
    for (int m = -l; m <= l; ++m) {
        const Poly S = solid_harmonic_poly(l, m);
        std::vector<double> coef(static_cast<std::size_t>(nc));
        for (int c = 0; c < nc; ++c) {
            const auto& cmp = comps[static_cast<std::size_t>(c)];
            coef[static_cast<std::size_t>(c)] = S.at(cmp.lx, cmp.ly, cmp.lz);
        }
        double norm2 = 0.0;
        for (int c = 0; c < nc; ++c) {
            const auto& cc = comps[static_cast<std::size_t>(c)];
            for (int d = 0; d < nc; ++d) {
                const auto& cd = comps[static_cast<std::size_t>(d)];
                norm2 += coef[static_cast<std::size_t>(c)] * coef[static_cast<std::size_t>(d)] *
                         even_overlap_factor(cc.lx + cd.lx) *
                         even_overlap_factor(cc.ly + cd.ly) *
                         even_overlap_factor(cc.lz + cd.lz) / norm_xl;
            }
        }
        const double scale = 1.0 / std::sqrt(norm2);
        for (int c = 0; c < nc; ++c) {
            C[static_cast<std::size_t>((m + l) * nc + c)] =
                coef[static_cast<std::size_t>(c)] * scale;
        }
    }
    return C;
}

}  // namespace

namespace md_eri {

const std::vector<AngularIndex>& cartesian_components(int l)
{
    static const auto table = [] {
        std::vector<std::vector<AngularIndex>> result(kMaxShellL + 1);
        for (int am = 0; am <= kMaxShellL; ++am) {
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    result[static_cast<std::size_t>(am)].push_back({lx, ly, am - lx - ly});
                }
            }
        }
        return result;
    }();

    if (l < 0 || l > kMaxShellL) {
        throw std::out_of_range("angular momentum out of range");
    }
    return table[static_cast<std::size_t>(l)];
}

}  // namespace md_eri

const double* cartesian_component_corrections(int l)
{
    static const auto table = [] {
        std::array<std::array<double, md_eri::kMaxShellCartesian>, md_eri::kMaxShellL + 1> t{};
        for (int ll = 0; ll < static_cast<int>(t.size()); ++ll) {
            const double num = odd_double_factorial_d(ll);
            std::size_t idx = 0;
            for (int lx = ll; lx >= 0; --lx) {
                for (int ly = ll - lx; ly >= 0; --ly) {
                    const int lz = ll - lx - ly;
                    const double corr =
                        (ll >= 2)
                            ? std::sqrt(num / (odd_double_factorial_d(lx) *
                                               odd_double_factorial_d(ly) *
                                               odd_double_factorial_d(lz)))
                            : 1.0;
                    t[static_cast<std::size_t>(ll)][idx++] = corr;
                }
            }
        }
        return t;
    }();
    if (l < 0 || l > md_eri::kMaxShellL) {
        throw std::out_of_range("libaoint: Cartesian corrections requested for unsupported l");
    }
    return table[static_cast<std::size_t>(l)].data();
}

const std::vector<double>& cart2pure_standard(int l)
{
    if (l < 0 || l > kSolidHarmonicMaxL) {
        throw std::out_of_range("libaoint: solid harmonics requested for unsupported l");
    }
    static std::array<std::vector<double>, kSolidHarmonicMaxL + 1> table;
    static std::array<std::once_flag, kSolidHarmonicMaxL + 1> once;
    std::call_once(once[static_cast<std::size_t>(l)],
                   [l] { table[static_cast<std::size_t>(l)] = build_cart2pure(l); });
    return table[static_cast<std::size_t>(l)];
}

}  // namespace libaoint::engine
