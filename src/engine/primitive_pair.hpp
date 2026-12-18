// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified scalar and SIMD (`double`, `Vec4d`, `Vec8d`) Gaussian product-theorem
// primitive-pair kinematics (`PrimitivePairKinematics<Val>`) shared across 1e
// and 2e Hermite / overlap / moment evaluators.

#include "simd512.hpp"

#include <array>
#include <cmath>

namespace libaoint::engine {

template <class Val>
struct PrimitivePairKinematics {
    Val alpha{};
    Val beta{};
    Val zeta{};      // alpha + beta
    Val inv_zeta{};  // 1 / zeta
    Val sigma{};     // 1 / (2 * zeta)
    Val mu{};        // alpha * beta / zeta
    Val two_mu{};    // 2 * mu
    Val wa{};        // alpha / zeta
    Val wb{};        // beta / zeta
    Val P[3]{};      // (alpha * A + beta * B) / zeta
    Val PA[3]{};     // P - A = -wb * (A - B)
    Val PB[3]{};     // P - B = +wa * (A - B)
    Val gA[3]{};     // 2 * alpha * (P - A) = -2 * mu * (A - B)
    Val gB[3]{};     // 2 * beta  * (P - B) = +2 * mu * (A - B)

    static inline PrimitivePairKinematics build(
        Val alpha_in,
        Val beta_in,
        const std::array<double, 3>& A,
        const std::array<double, 3>& B) noexcept
    {
        PrimitivePairKinematics k{};
        k.alpha = alpha_in;
        k.beta = beta_in;
        k.zeta = alpha_in + beta_in;
        k.inv_zeta = Val(1.0) / k.zeta;
        k.sigma = Val(0.5) * k.inv_zeta;
        k.wa = alpha_in * k.inv_zeta;
        k.wb = beta_in * k.inv_zeta;
        k.mu = alpha_in * k.wb;
        k.two_mu = Val(2.0) * k.mu;
        for (int ax = 0; ax < 3; ++ax) {
            const auto u = static_cast<std::size_t>(ax);
            const double ab_d = A[u] - B[u];
            const Val ab(ab_d);
            k.P[ax] = (alpha_in * Val(A[u]) + beta_in * Val(B[u])) * k.inv_zeta;
            k.PA[ax] = -k.wb * ab;
            k.PB[ax] = k.wa * ab;
            k.gA[ax] = -k.two_mu * ab;
            k.gB[ax] = k.two_mu * ab;
        }
        return k;
    }
};

}  // namespace libaoint::engine
