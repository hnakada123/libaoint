// SPDX-License-Identifier: Apache-2.0
//
// Pivoted (incomplete) Cholesky decomposition of a symmetric positive
// semidefinite matrix: which rows and columns span it to a given accuracy.
// Same interface as libint2's <libint2/pivoted_cholesky.h>; needs Eigen.

#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace libaoint {

/// Selects pivots of the Cholesky decomposition of A, always the row with
/// the largest remaining diagonal element, until that element is no longer
/// above `tolerance`.
/// @param A          symmetric positive semidefinite matrix
/// @param tolerance  the decomposition stops when no remaining diagonal
///                   element exceeds it
/// @param pivot      the row indices 0..n-1 in the order that decides between
///                   rows with equal diagonal elements (the earlier one wins)
/// @return the indices of the selected pivots, in the order of selection
inline std::vector<std::size_t> pivoted_cholesky(const Eigen::MatrixXd& A,
                                                 const double& tolerance,
                                                 const std::vector<std::size_t>& pivot)
{
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("libaoint::pivoted_cholesky: matrix must be square");
    }
    const std::size_t n = static_cast<std::size_t>(A.rows());
    std::vector<std::size_t> order(pivot);
    if (order.size() != n) {
        order.resize(n);
        for (std::size_t i = 0; i < n; ++i) order[i] = i;
    } else {
        std::vector<unsigned char> seen(n, 0);
        for (const std::size_t idx : order) {
            if (idx >= n || seen[idx] != 0) {
                throw std::invalid_argument(
                    "libaoint::pivoted_cholesky: pivot must be a permutation of 0..n-1");
            }
            seen[idx] = 1;
        }
    }
    std::vector<double> diagonal(n);
    for (std::size_t i = 0; i < n; ++i) {
        diagonal[i] = A(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
    }
    // column m of L is the Cholesky vector of the m-th pivot
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(A.rows(), A.rows());
    std::size_t m = 0;
    while (m < n) {
        std::size_t best = m;
        for (std::size_t k = m + 1; k < n; ++k) {
            if (diagonal[order[k]] > diagonal[order[best]]) best = k;
        }
        if (!(diagonal[order[best]] > tolerance) || !(diagonal[order[best]] > 0.0)) break;
        // bring it to position m; the others keep their order
        std::rotate(order.begin() + static_cast<std::ptrdiff_t>(m),
                    order.begin() + static_cast<std::ptrdiff_t>(best),
                    order.begin() + static_cast<std::ptrdiff_t>(best) + 1);
        const auto p = static_cast<Eigen::Index>(order[m]);
        const auto col = static_cast<Eigen::Index>(m);
        const double root = std::sqrt(diagonal[order[m]]);
        L(p, col) = root;
        for (std::size_t k = m + 1; k < n; ++k) {
            const auto q = static_cast<Eigen::Index>(order[k]);
            double value = A(q, p);
            for (Eigen::Index j = 0; j < col; ++j) value -= L(q, j) * L(p, j);
            value /= root;
            L(q, col) = value;
            diagonal[order[k]] -= value * value;
        }
        ++m;
    }
    order.resize(m);
    return order;
}

}  // namespace libaoint
