// SPDX-License-Identifier: Apache-2.0
//
// Rys quadrature roots and weights (src/engine/rys_quad.cpp with the
// generated Chebyshev table): for every N = 1..13 and T on every sub-interval
// boundary (and its neighbouring doubles), the interval midpoints and extra
// points up to T = 1e6, check 0 < t^2 < 1 ascending, W > 0, and the moments
//     sum_a W_a (t_a^2)^m = F_m(T),  m = 0 .. 2N-1,
// against an independent long-double Boys function.  Run after regenerating
// the table (python3 tools/regenerate.py --rys).

#include "rys_quad.hpp"
#include "rys_cheb_coeffs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

// Independent Boys-function reference. At small T a positive-term series
// anchors downward recurrence; at large T upward recurrence starts at F_0.
std::vector<long double> boys(int max_m, long double t)
{
    std::vector<long double> f(max_m + 1);
    if (t == 0) {
        for (int m = 0; m <= max_m; ++m) f[m] = 1.0L / (2 * m + 1);
        return f;
    }
    const long double et = std::exp(-t);
    if (t > max_m + 2) {
        const long double pi = std::acos(-1.0L);
        f[0] = 0.5L * std::sqrt(pi / t) * std::erf(std::sqrt(t));
        for (int m = 1; m <= max_m; ++m)
            f[m] = ((2 * m - 1) * f[m - 1] - et) / (2 * t);
    } else {
        long double term = 1.0L / (2 * max_m + 1);
        long double sum = term;
        for (int k = 1; ; ++k) {
            term *= 2 * t / (2 * max_m + 2 * k + 1);
            sum += term;
            if (term <= std::numeric_limits<long double>::epsilon() * sum) break;
            if (k == 10000) throw std::runtime_error("Boys series did not converge");
        }
        f[max_m] = et * sum;
        for (int m = max_m; m >= 1; --m)
            f[m - 1] = (2 * t * f[m] + et) / (2 * m - 1);
    }
    return f;
}

std::set<double> sample_points(int n)
{
    namespace c = libaoint::engine::rys::cheb;
    std::set<double> points{0, 1e-16, 1e-12, 1e-8, 1e-4, 0.01, 0.1,
                            1, 10, 100, 1000, 1e4, 1e6};
    for (int a = 1; a <= n; ++a) {
        const double tm = c::tmax(n, a);
        for (int i = 0; i <= c::M_SUB; ++i) {
            const double t = tm * i / c::M_SUB;
            points.insert(t);
            if (t > 0) {
                points.insert(std::nextafter(t, 0.0));
                points.insert(std::nextafter(t, std::numeric_limits<double>::infinity()));
            }
            if (i < c::M_SUB) points.insert(tm * (i + 0.5) / c::M_SUB);
        }
    }
    return points;
}

}  // namespace

int main()
{
    constexpr long double tolerance = 5.0e-14L;
    long double worst = 0;
    std::size_t cases = 0;
    for (int n = 1; n <= libaoint::engine::rys::N_MAX; ++n) {
        for (const double t : sample_points(n)) {
            ++cases;
            std::array<double, libaoint::engine::rys::N_MAX> root{}, weight{};
            libaoint::engine::rys::roots_weights(n, t, root.data(), weight.data());
            for (int a = 0; a < n; ++a) {
                if (!(root[a] > 0 && root[a] < 1 && weight[a] > 0) ||
                    !std::isfinite(weight[a]) || (a > 0 && root[a] <= root[a - 1])) {
                    std::cerr << "Invalid Rys quadrature: N=" << n << " T="
                              << t << " alpha=" << a + 1 << '\n';
                    return 1;
                }
            }
            const auto reference = boys(2 * n - 1, t);
            std::array<long double, libaoint::engine::rys::N_MAX> powers{};
            powers.fill(1);
            for (int m = 0; m < 2 * n; ++m) {
                long double sum = 0;
                for (int a = 0; a < n; ++a) {
                    sum += static_cast<long double>(weight[a]) * powers[a];
                    powers[a] *= root[a];
                }
                const long double error = std::abs((sum - reference[m]) / reference[m]);
                if (!std::isfinite(error) || error > tolerance) {
                    std::cerr << std::setprecision(18) << "Rys moment mismatch: N="
                              << n << " T=" << t << " m=" << m
                              << " relative error=" << error << '\n';
                    return 1;
                }
                worst = std::max(worst, error);
            }
        }
    }
    std::cout << std::setprecision(8) << "Checked " << cases
              << " Rys parameter points, max relative moment error=" << worst << '\n';

    double dummy_t2[14]{1.0, 1.0}, dummy_w[14]{1.0, 1.0};
    bool threw_zero = false, threw_over = false;
    try {
        libaoint::engine::rys::roots_weights(0, 1.0, dummy_t2, dummy_w);
    } catch (const std::out_of_range&) {
        threw_zero = true;
    }
    try {
        libaoint::engine::rys::roots_weights(14, 1.0, dummy_t2, dummy_w);
    } catch (const std::out_of_range&) {
        threw_over = (dummy_t2[0] == 0.0 && dummy_w[0] == 0.0);
    }
    if (!threw_zero || !threw_over) {
        std::cerr << "Expected out_of_range for out-of-bounds Rys quadrature order\n";
        return 1;
    }
}
