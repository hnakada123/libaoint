// SPDX-License-Identifier: Apache-2.0

#pragma once

// Lightweight shared internal utilities for McMurchie-Davidson 1-electron
// kernels (`md_1e.cpp`, `md_1e_nuclear.cpp`, `md_1e_opvop.cpp`, and
// `grid_potential_1e.cpp`):
//   - shell / charge validation and Cartesian component normalization
//   - primary differentiated shell-center selection
//   - primitive-pair iteration and 1D Hermite expansion coefficients E^{ij}_t.
//
// Coulomb-specific Boys / Hermite R_tuv batch evaluators and 3-stage
// contractions live in `md_1e_coulomb_internal.hpp`.

#include "md_1e.hpp"

#include "math_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace libaoint::engine::md_1e::detail {

inline constexpr int kMaxAngularMomentum = md_eri::kMaxAngularMomentum;  // 6 (i shell)
inline constexpr int kMaxLTotal = 2 * kMaxAngularMomentum;               // 12
inline constexpr std::size_t kMaxShellPrimitives = 16384;

inline void apply_component_normalization(int la, int lb, double* values) noexcept
{
    if (la < 2 && lb < 2) return;
    const double* shape_a = cartesian_component_corrections(la);
    const double* shape_b = cartesian_component_corrections(lb);
    const int na = ncart(la);
    const int nb = ncart(lb);
    for (int ia = 0; ia < na; ++ia) {
        const double fa = shape_a[ia];
        double* row = values + static_cast<std::size_t>(ia) * nb;
        for (int ib = 0; ib < nb; ++ib) {
            row[ib] *= fa * shape_b[ib];
        }
    }
}

inline void validate_shell(const Shell& shell)
{
    if (shell.l < 0 || shell.l > kMaxAngularMomentum) {
        throw std::invalid_argument("md_1e: angular momentum out of range (max i=6)");
    }
    if (shell.primitives.empty()) {
        throw std::invalid_argument("md_1e: shell must contain at least one primitive");
    }
    if (shell.primitives.size() > kMaxShellPrimitives) {
        throw std::invalid_argument("md_1e: shell primitive count exceeds limit");
    }
    if (!std::isfinite(shell.center[0]) || !std::isfinite(shell.center[1]) ||
        !std::isfinite(shell.center[2])) {
        throw std::invalid_argument("md_1e: shell center coordinates must be finite");
    }
    for (const auto& p : shell.primitives) {
        if (!(p.exponent > 0.0) || !std::isfinite(p.exponent)) {
            throw std::invalid_argument("md_1e: primitive exponents must be positive and finite");
        }
        if (!std::isfinite(p.coefficient)) {
            throw std::invalid_argument("md_1e: primitive coefficients must be finite");
        }
    }
}

inline void validate_charges(const PointCharge* charges, std::size_t ncharges)
{
    if (ncharges > 0 && charges == nullptr) {
        throw std::invalid_argument("md_1e: charges pointer must not be null when ncharges > 0");
    }
    for (std::size_t i = 0; i < ncharges; ++i) {
        if (!std::isfinite(charges[i].charge) || !std::isfinite(charges[i].center[0]) ||
            !std::isfinite(charges[i].center[1]) || !std::isfinite(charges[i].center[2])) {
            throw std::invalid_argument("md_1e: point charges and coordinates must be finite");
        }
        if (std::isnan(charges[i].zeta) || charges[i].zeta < 0.0) {
            throw std::invalid_argument(
                "md_1e: Gaussian nuclear exponent zeta must be non-negative (0 or +inf for point charge)");
        }
    }
}

inline void validate_nuclear_deriv(
    const Shell& a,
    const Shell& b,
    int deriv_order,
    const PointCharge* charges,
    std::size_t ncharges)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);
    if (a.l + b.l + deriv_order > kMaxLTotal ||
        std::min(a.l, b.l) + deriv_order > kMaxAngularMomentum) {
        throw am_limit_exceeded(
            "md_1e: nuclear derivative exceeds supported angular momentum");
    }
}

inline double shell_max_exponent(const Shell& s) noexcept
{
    double mx = 0.0;
    for (const auto& p : s.primitives) {
        if (p.exponent > mx) mx = p.exponent;
    }
    return mx;
}

// Choose primary differentiated shell center X in {0, 1} so the higher-l /
// tighter-exponent shell is recovered via translational invariance.
inline int choose_1e_deriv_center(const Shell& a, const Shell& b, int deriv_order) noexcept
{
    if (a.l < b.l) return 0;
    if (a.l > b.l) return 1;
    if (deriv_order > 0 && a.center != b.center) {
        return (shell_max_exponent(a) <= shell_max_exponent(b)) ? 0 : 1;
    }
    return 0;
}

struct PrimitivePair {
    double zeta = 0.0;    // alpha + beta
    double alpha = 0.0;   // exponent of the left primitive
    double beta = 0.0;    // exponent of the right primitive
    double sigma = 0.0;   // 1 / (2 zeta)
    double scale = 0.0;   // exp(-mu |AB|^2) c_a N_a c_b N_b
    double wa_pos = 0.0;  // alpha / zeta
    double wb_pos = 0.0;  // beta / zeta
    std::array<double, 3> center{};  // P = (alpha A + beta B) / zeta
    std::array<double, 3> pa{};      // P - A
    std::array<double, 3> pb{};      // P - B
};

template <class Body>
inline void for_each_primitive_pair(const Shell& a, const Shell& b, Body&& body)
{
    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();

    const std::array<double, 3> ab{
        a.center[0] - b.center[0],
        a.center[1] - b.center[1],
        a.center[2] - b.center[2]};
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double alpha = a.primitives[ipa].exponent;
        const double ca = a.primitives[ipa].coefficient;
        if (ca == 0.0) continue;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b.primitives[ipb].coefficient;
            if (cb == 0.0) continue;
            const double beta = b.primitives[ipb].exponent;
            const double zeta = alpha + beta;
            const double cacb = ca * cb;
            if (!std::isfinite(zeta) || !std::isfinite(cacb)) {
                throw std::invalid_argument("md_1e: primitive pair overflowed");
            }
            const double inv_zeta = 1.0 / zeta;
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-alpha * beta * inv_zeta * ab2);
            const double scale = exp_ab * cacb;
            if (scale == 0.0) continue;

            PrimitivePair pair;
            pair.zeta = zeta;
            pair.alpha = alpha;
            pair.beta = beta;
            pair.sigma = 0.5 * inv_zeta;
            pair.scale = scale;
            const double wb_pos = beta * inv_zeta;
            const double wa_pos = alpha * inv_zeta;
            pair.wa_pos = wa_pos;
            pair.wb_pos = wb_pos;
            for (int axis = 0; axis < 3; ++axis) {
                const auto x = static_cast<std::size_t>(axis);
                pair.center[x] = (alpha * a.center[x] + beta * b.center[x]) * inv_zeta;
                pair.pa[x] = -wb_pos * ab[x];
                pair.pb[x] = wa_pos * ab[x];
            }
            body(pair);
        }
    }
}

// 1D Hermite expansion coefficients E^{ij}_t.
// Layout: E[(i * (jmax + 1) + j) * (imax + jmax + 1) + t].
inline void compute_e_coefficients(
    int imax, int jmax, double sigma,
    double XPA, double XPB, double* E) noexcept
{
    const int stride_j = imax + jmax + 1;
    const int stride_i = (jmax + 1) * stride_j;
    auto idx = [stride_i, stride_j](int i, int j, int t) {
        return i * stride_i + j * stride_j + t;
    };

    E[idx(0, 0, 0)] = 1.0;
    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double value = 0.0;
            if (t > 0) value += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) value += XPA * E[idx(i, 0, t)];
            if (t + 1 <= i) value += (t + 1.0) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = value;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                double value = 0.0;
                if (t > 0) value += sigma * E[idx(i, j, t - 1)];
                if (t <= i + j) value += XPB * E[idx(i, j, t)];
                if (t + 1 <= i + j) value += (t + 1.0) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = value;
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e::detail
