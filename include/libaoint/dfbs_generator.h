// SPDX-License-Identifier: Apache-2.0
//
// Automatic generation of a density-fitting basis for an atom from the
// products of its orbital basis functions, after S. Lehtola, J. Chem. Theory
// Comput. 17, 6886 (2021).  Same interface as libint2's
// <libint2/dfbs_generator.h>; needs Eigen.
//
// The candidates are one solid-harmonic primitive for every pair of
// primitives of the orbital basis and every angular momentum L the pair
// couples to, |l1 - l2| <= L <= l1 + l2, with the effective exponent
//     alpha_eff = [Gamma(L + 2) Gamma(l1 + l2 + 3/2) /
//                  (Gamma(L + 3/2) Gamma(l1 + l2 + 2))]^2 (alpha1 + alpha2).
// For each L, a pivoted Cholesky decomposition of the Coulomb metric of the
// candidates picks those that are not linearly dependent on the ones chosen
// before.

#pragma once

#include "libaoint/atom.h"
#include "libaoint/basis.h"
#include "libaoint/engine.h"
#include "libaoint/pivoted_cholesky.h"
#include "libaoint/shell.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace libaoint {

namespace detail {

struct ShellHash {
    static std::size_t hash_double(double v) noexcept
    {
        if (v == 0.0) v = 0.0;  // canonicalize -0.0 == +0.0 to match Shell::operator==
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return std::hash<std::uint64_t>{}(bits);
    }
    static void combine(std::size_t& seed, std::size_t h) noexcept
    {
        seed ^= h + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    }
    std::size_t operator()(const Shell& s) const noexcept
    {
        std::size_t h = 0;
        for (double x : s.O) combine(h, hash_double(x));
        combine(h, std::hash<std::size_t>{}(s.alpha.size()));
        for (double a : s.alpha) combine(h, hash_double(a));
        combine(h, std::hash<std::size_t>{}(s.contr.size()));
        for (const auto& c : s.contr) {
            combine(h, std::hash<int>{}(c.l));
            combine(h, std::hash<bool>{}(c.pure));
            combine(h, std::hash<std::size_t>{}(c.coeff.size()));
            for (double w : c.coeff) combine(h, hash_double(w));
        }
        return h;
    }
};

/// The primitives of `shells`, each as a shell of its own, without repeats.
inline std::vector<Shell> uncontract(const std::vector<Shell>& shells)
{
    std::vector<Shell> primitive_shells;
    std::unordered_set<Shell, ShellHash> seen;
    for (const auto& shell : shells) {
        for (std::size_t p = 0; p < shell.nprim(); ++p) {
            Shell primitive = shell.extract_primitive(p);
            if (seen.insert(primitive).second) {
                primitive_shells.push_back(std::move(primitive));
            }
        }
    }
    return primitive_shells;
}

inline double gamma_function(const double x) { return std::tgamma(x); }

/// The effective exponent (see above) of the product of two primitive
/// shells coupled to angular momentum L.
inline double alpha_eff(const Shell& shell1, const Shell& shell2, const int L)
{
    if (shell1.contr.empty() || shell2.contr.empty() ||
        shell1.alpha.empty() || shell2.alpha.empty()) {
        throw std::invalid_argument("libaoint::dfbs: shells must have at least one contraction and primitive");
    }
    const int l1 = shell1.contr[0].l;
    const int l2 = shell2.contr[0].l;
    if (l1 < 0 || l2 < 0 || L < 0 || l1 > 64 || l2 > 64 || L > 128) {
        throw std::invalid_argument("libaoint::dfbs: angular momentum out of range");
    }
    const double ratio = gamma_function(L + 2.0) * gamma_function(l1 + l2 + 1.5) /
                         (gamma_function(l1 + l2 + 2.0) * gamma_function(L + 1.5));
    return ratio * ratio * (shell1.alpha[0] + shell2.alpha[0]);
}

/// The candidate functions: for every pair of `primitive_shells` (which
/// must share one centre) and every L it couples to, the solid-harmonic
/// primitive with the effective exponent; without repeats.
inline std::vector<Shell> product_functions(const std::vector<Shell>& primitive_shells)
{
    for (const auto& s : primitive_shells) {
        if (s.contr.empty() || s.alpha.empty() || s.contr[0].l < 0 || s.contr[0].l > 64) {
            throw std::invalid_argument("libaoint::dfbs: invalid primitive shell");
        }
    }
    std::vector<Shell> products;
    std::unordered_set<Shell, ShellHash> seen;
    for (std::size_t i = 0; i < primitive_shells.size(); ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const int li = primitive_shells[i].contr[0].l;
            const int lj = primitive_shells[j].contr[0].l;
            for (int L = std::abs(li - lj); L <= li + lj; ++L) {
                const double alpha = alpha_eff(primitive_shells[i], primitive_shells[j], L);
                Shell product{{alpha}, {{L, true, {1.0}}}, primitive_shells[i].O};
                if (seen.insert(product).second) {
                    products.push_back(std::move(product));
                }
            }
        }
    }
    return products;
}

/// The index of the first function of each shell.
inline std::vector<std::size_t> map_shell_to_basis_function(const std::vector<Shell>& shells)
{
    std::vector<std::size_t> result;
    result.reserve(shells.size());
    std::size_t n = 0;
    for (const auto& shell : shells) {
        result.push_back(n);
        n += shell.size();
    }
    return result;
}

/// The Coulomb metric (a|1/r12|b) of the functions of `shells`.
inline Eigen::MatrixXd compute_coulomb_matrix(const std::vector<Shell>& shells)
{
    const auto first = map_shell_to_basis_function(shells);
    std::size_t nbf = 0;
    for (const auto& shell : shells) nbf += shell.size();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nbf),
                                                   static_cast<Eigen::Index>(nbf));
    if (shells.empty()) return result;
    Engine engine(Operator::coulomb, max_nprim(shells), max_l(shells), 0,
                  std::numeric_limits<double>::epsilon(), default_params(Operator::coulomb),
                  BraKet::xs_xs);
    const auto& buf = engine.results();
    for (std::size_t s1 = 0; s1 != shells.size(); ++s1) {
        const auto n1 = static_cast<Eigen::Index>(shells[s1].size());
        const auto bf1 = static_cast<Eigen::Index>(first[s1]);
        for (std::size_t s2 = 0; s2 <= s1; ++s2) {
            const auto n2 = static_cast<Eigen::Index>(shells[s2].size());
            const auto bf2 = static_cast<Eigen::Index>(first[s2]);
            engine.compute(shells[s1], shells[s2]);
            if (buf[0] == nullptr) continue;
            for (Eigen::Index f1 = 0; f1 < n1; ++f1) {
                for (Eigen::Index f2 = 0; f2 < n2; ++f2) {
                    const double value = buf[0][f1 * n2 + f2];
                    result(bf1 + f1, bf2 + f2) = value;
                    result(bf2 + f2, bf1 + f1) = value;
                }
            }
        }
    }
    return result;
}

/// `shells` sorted into one vector per angular momentum: element L holds
/// the shells with l = L, in their original order.
inline std::vector<std::vector<Shell>> split_by_L(const std::vector<Shell>& shells)
{
    constexpr int kMaxSplitL = 128;
    std::vector<std::vector<Shell>> result;
    for (const auto& shell : shells) {
        if (shell.contr.empty()) {
            throw std::invalid_argument("libaoint::dfbs::split_by_L: shell has no contractions");
        }
        const int l_raw = shell.contr[0].l;
        if (l_raw < 0 || l_raw > kMaxSplitL) {
            throw std::invalid_argument("libaoint::dfbs::split_by_L: angular momentum out of range");
        }
        const auto l = static_cast<std::size_t>(l_raw);
        if (result.size() <= l) result.resize(l + 1);
        result[l].push_back(shell);
    }
    return result;
}

/// The shells (all of one angular momentum) that a pivoted Cholesky
/// decomposition of their Coulomb metric selects, in the order of
/// selection.  Functions with equal diagonal elements are taken in the
/// order of increasing column sum of the metric.
inline std::vector<Shell> pivoted_cholesky_in_L(const std::vector<Shell>& shells,
                                                double cholesky_threshold)
{
    if (shells.empty()) return {};
    const Eigen::MatrixXd metric = compute_coulomb_matrix(shells);
    const auto nbf = static_cast<std::size_t>(metric.rows());
    // which shell each function belongs to
    std::vector<std::size_t> shell_of;
    shell_of.reserve(nbf);
    for (std::size_t s = 0; s < shells.size(); ++s) {
        for (std::size_t f = 0; f < shells[s].size(); ++f) shell_of.push_back(s);
    }
    std::vector<std::size_t> pivot(nbf);
    std::iota(pivot.begin(), pivot.end(), std::size_t(0));
    const Eigen::VectorXd column_sums = metric.colwise().sum();
    std::stable_sort(pivot.begin(), pivot.end(), [&column_sums](std::size_t a, std::size_t b) {
        const double sa = column_sums(static_cast<Eigen::Index>(a));
        const double sb = column_sums(static_cast<Eigen::Index>(b));
        const bool na = std::isnan(sa);
        const bool nb = std::isnan(sb);
        if (na != nb) return !na;
        return !na && sa < sb;
    });
    const auto selected = pivoted_cholesky(metric, cholesky_threshold, pivot);
    std::vector<Shell> reduced;
    std::unordered_set<Shell, ShellHash> seen;
    for (const std::size_t function : selected) {
        const Shell& shell = shells[shell_of[function]];
        if (seen.insert(shell).second) {
            reduced.push_back(shell);
        }
    }
    return reduced;
}

}  // namespace detail

class DFBasisSetGenerator {
public:
    /// The candidates are made from the basis set `obs_name` of `atom`.
    /// @param cholesky_threshold  the pivoted Cholesky decompositions stop
    ///        when no remaining diagonal element of the metric exceeds it
    DFBasisSetGenerator(std::string obs_name, const Atom& atom,
                        const double cholesky_threshold = 1e-7)
        : cholesky_threshold_(cholesky_threshold)
    {
        const BasisSet obs(std::move(obs_name), std::vector<Atom>{atom});
        candidate_shells_ = detail::product_functions(detail::uncontract(obs.shells()));
    }

    /// The candidates are made from `shells`, which must share one centre.
    DFBasisSetGenerator(const std::vector<Shell>& shells, const double cholesky_threshold = 1e-7)
        : cholesky_threshold_(cholesky_threshold)
    {
        candidate_shells_ = detail::product_functions(detail::uncontract(shells));
    }

    DFBasisSetGenerator() = default;
    ~DFBasisSetGenerator() = default;

    /// All candidates.
    std::vector<Shell> candidate_shells() { return candidate_shells_; }

    /// The candidates that survive the pivoted Cholesky decompositions, by
    /// increasing angular momentum and, within one, in the order of their
    /// selection.
    std::vector<Shell> reduced_shells()
    {
        if (!reduced_shells_computed_) {
            reduced_shells_.clear();
            for (const auto& shells_of_L : detail::split_by_L(candidate_shells_)) {
                const auto reduced = detail::pivoted_cholesky_in_L(shells_of_L, cholesky_threshold_);
                reduced_shells_.insert(reduced_shells_.end(), reduced.begin(), reduced.end());
            }
            reduced_shells_computed_ = true;
        }
        return reduced_shells_;
    }

    /// reduced_shells() as a BasisSet.
    const BasisSet reduced_basis() { return BasisSet(reduced_shells()); }

private:
    double cholesky_threshold_ = 1e-7;
    std::vector<Shell> candidate_shells_;
    std::vector<Shell> reduced_shells_;
    bool reduced_shells_computed_ = false;
};

}  // namespace libaoint
