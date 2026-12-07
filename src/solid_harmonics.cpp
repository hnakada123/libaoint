// SPDX-License-Identifier: Apache-2.0
//
// Real solid harmonics expressed in Cartesian monomials.
//
// The polynomials are built explicitly:
//   S_lm(x, y, z) = A_m(x, y) * Pi_l^m(z, r^2)
//   A_m = Re (x + i y)^m (m >= 0),  Im (x + i y)^|m| (m < 0)
//   Pi_l^m = sum_k (-1)^k C(l,k) C(2l-2k,l) (l-2k)!/(l-2k-m)! z^(l-2k-m) r^(2k)
// (r^l P_l^m(cos theta) without the Condon-Shortley phase, up to a constant).
// Each S_lm is then normalized numerically against Cartesian Gaussians that
// all carry the x^l normalization (libint2's convention), using
//   <x^a y^b z^c | x^a' y^b' z^c'> / <x^l | x^l>
//     = (a+a'-1)!! (b+b'-1)!! (c+c'-1)!! / (2l-1)!!   (all sums even).

#include "gtoint/solidharmonics.h"

#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace gtoint::detail {

namespace {

constexpr int kMaxL = 8;

// polynomial in x, y, z with total degree <= kMaxL, dense storage
struct Poly {
    static constexpr int D = kMaxL + 1;
    std::array<double, D * D * D> c{};
    double& at(int a, int b, int d) { return c[static_cast<std::size_t>((a * D + b) * D + d)]; }
    double at(int a, int b, int d) const { return c[static_cast<std::size_t>((a * D + b) * D + d)]; }
};

Poly multiply(const Poly& p, const Poly& q, int max_degree)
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

double factorial(int n)
{
    double r = 1.0;
    for (int k = 2; k <= n; ++k) r *= k;
    return r;
}

double binomial(int n, int k)
{
    if (k < 0 || k > n) return 0.0;
    return factorial(n) / (factorial(k) * factorial(n - k));
}

// (n-1)!! for even n >= 0, 0 for odd n
double even_overlap_factor(int n)
{
    if (n % 2 != 0) return 0.0;
    double r = 1.0;
    for (int k = n - 1; k > 1; k -= 2) r *= k;
    return r;
}

Poly solid_harmonic(int l, int m)
{
    const int am = m < 0 ? -m : m;
    // A_m(x, y)
    Poly A;
    for (int k = 0; k <= am; ++k) {
        // term binom(m,k) x^(m-k) (i y)^k
        const double b = binomial(am, k);
        const int phase = k % 4;  // i^k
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
        const double coef = ((k % 2 == 0) ? 1.0 : -1.0) * binomial(l, k) *
                            binomial(2 * l - 2 * k, l) * factorial(l - 2 * k) /
                            factorial(l - 2 * k - am);
        Poly term;
        term.at(0, 0, l - 2 * k - am) = coef;
        for (int j = 0; j < k; ++j) term = multiply(term, r2, l);
        for (std::size_t i = 0; i < Pi.c.size(); ++i) Pi.c[i] += term.c[i];
    }
    return multiply(A, Pi, l);
}

std::vector<double> build(int l)
{
    const int nc = (l + 1) * (l + 2) / 2;
    const int np = 2 * l + 1;
    std::vector<double> C(static_cast<std::size_t>(np * nc), 0.0);
    // Cartesian components in CCA order
    std::vector<std::array<int, 3>> comps;
    for (int a = l; a >= 0; --a)
        for (int b = l - a; b >= 0; --b) comps.push_back({a, b, l - a - b});
    const double norm_xl = even_overlap_factor(2 * l);
    for (int m = -l; m <= l; ++m) {
        const Poly S = solid_harmonic(l, m);
        std::vector<double> coef(static_cast<std::size_t>(nc));
        for (int c = 0; c < nc; ++c) {
            coef[static_cast<std::size_t>(c)] = S.at(comps[c][0], comps[c][1], comps[c][2]);
        }
        double norm2 = 0.0;
        for (int c = 0; c < nc; ++c) {
            for (int d = 0; d < nc; ++d) {
                norm2 += coef[static_cast<std::size_t>(c)] * coef[static_cast<std::size_t>(d)] *
                         even_overlap_factor(comps[c][0] + comps[d][0]) *
                         even_overlap_factor(comps[c][1] + comps[d][1]) *
                         even_overlap_factor(comps[c][2] + comps[d][2]) / norm_xl;
            }
        }
        const double scale = 1.0 / std::sqrt(norm2);
        for (int c = 0; c < nc; ++c) {
            C[static_cast<std::size_t>((m + l) * nc + c)] = coef[static_cast<std::size_t>(c)] * scale;
        }
    }
    return C;
}

}  // namespace

const std::vector<double>& cart2pure(int l)
{
    if (l < 0 || l > kMaxL) {
        throw std::out_of_range("gtoint: solid harmonics requested for unsupported l");
    }
    static std::array<std::vector<double>, kMaxL + 1> table;
    static std::array<std::once_flag, kMaxL + 1> once;
    std::call_once(once[static_cast<std::size_t>(l)],
                   [l] { table[static_cast<std::size_t>(l)] = build(l); });
    return table[static_cast<std::size_t>(l)];
}

}  // namespace gtoint::detail
