// SPDX-License-Identifier: Apache-2.0
//
// Shared helpers for the libaoint tests.

#pragma once

#include <libaoint.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace libaoint_test {

struct ShellSpec {
    int l = 0;
    bool pure = false;
    std::vector<double> alpha;
    std::vector<double> coeff;
    std::array<double, 3> O{};
};

// Random contracted shell.  Coefficients are positive by default (like real
// segmented basis sets); `mixed_sign` alternates signs, which can produce
// nearly cancelling, ill-conditioned contractions that magnify round-off in
// any integral code.
inline ShellSpec random_shell(std::mt19937& rng, int l, bool pure, int nprim_max = 3,
                              bool mixed_sign = false)
{
    std::uniform_real_distribution<double> uexp(-1.2, 1.3);
    std::uniform_real_distribution<double> ucoef(0.2, 1.0);
    std::uniform_real_distribution<double> upos(-1.5, 1.5);
    std::uniform_int_distribution<int> unprim(1, nprim_max);
    ShellSpec s;
    s.l = l;
    s.pure = pure;
    const int np = unprim(rng);
    for (int p = 0; p < np; ++p) {
        s.alpha.push_back(std::pow(10.0, uexp(rng)));
        s.coeff.push_back(ucoef(rng) * ((mixed_sign && p % 2 == 1) ? -0.5 : 1.0));
    }
    for (auto& x : s.O) x = upos(rng);
    return s;
}

inline libaoint::Shell make_libaoint_shell(const ShellSpec& s)
{
    return libaoint::Shell{libaoint::svector<double>(s.alpha.begin(), s.alpha.end()),
                         {libaoint::Shell::Contraction{
                             s.l, s.pure,
                             libaoint::svector<double>(s.coeff.begin(), s.coeff.end())}},
                         s.O};
}

// Copy of the shell sets of one compute call, n values each.  A null first
// target says that the whole shell set was screened out (no primitive quartet
// reaches the precision of the engine): it reads as zeros.
template <typename Targets>
std::vector<std::vector<double>> copy_sets(const Targets& targets, std::size_t n)
{
    std::vector<std::vector<double>> out;
    const bool screened = !targets.empty() && targets[0] == nullptr;
    for (const double* p : targets) {
        if (screened || p == nullptr) {
            out.emplace_back(n, 0.0);
        } else {
            out.emplace_back(p, p + n);
        }
    }
    return out;
}

struct Stats {
    long long checked = 0;
    long long failed = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;

    // |a-b| <= atol + rtol*max(|a|,|b|)
    bool check(double a, double b, double atol, double rtol, const std::string& what)
    {
        ++checked;
        const double d = std::abs(a - b);
        max_abs = std::max(max_abs, d);
        const double scale = std::max(std::abs(a), std::abs(b));
        if (scale > 1e-6) max_rel = std::max(max_rel, d / scale);
        if (d > atol + rtol * scale) {
            if (failed < 20) {
                std::printf("  MISMATCH %s: %.15e vs %.15e (diff %.3e)\n",
                            what.c_str(), a, b, d);
            }
            ++failed;
            return false;
        }
        return true;
    }

    void report(const char* name) const
    {
        std::printf("%-44s checked %10lld  failed %6lld  max|diff| %.2e  max rel %.2e\n",
                    name, checked, failed, max_abs, max_rel);
    }
};

}  // namespace libaoint_test
