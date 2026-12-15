// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared internal primitives for McMurchie-Davidson 1-electron kernels
// (`md_1e.cpp`, `md_1e_nuclear.cpp`, and `grid_potential_1e.cpp`):
//   - shell / charge validation and Cartesian component normalization
//   - non-underflowing primitive-pair iteration
//   - 1D Hermite E^{ij}_t recursion and analytical 1D shell derivatives
//   - 4-lane / 8-lane SIMD Hermite Coulomb R_{tuv} evaluation

#include "md_1e.hpp"

#include "boys_eval.hpp"
#include "hermite.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace libaoint::engine::md_1e::detail {

inline constexpr int kMaxAngularMomentum = md_eri::kMaxAngularMomentum;  // 6 (i shell)

// Hermite expansion coefficients E^{ij}_t, i, j <= 6, t <= 12.
inline constexpr int kMaxESize =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) * (2 * kMaxAngularMomentum + 1);  // 637

// Hermite Coulomb integrals R_tuv with t + u + v <= la + lb (+ deriv_order <= 12).
inline constexpr int kMaxLTotal = 2 * kMaxAngularMomentum;               // 12

inline constexpr int num_hermite(int order) noexcept
{
    return num_tetrahedral_hermite(order);
}

inline constexpr int kMaxHermite = num_hermite(kMaxLTotal);              // 455
using HermiteTables = TetrahedralHermiteTables<kMaxLTotal, /*WithShifts=*/true>;

inline const HermiteTables& hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxLTotal, /*WithShifts=*/true>();
}

inline void apply_component_normalization(int la, int lb, double* values)
{
    if (la < 2 && lb < 2) return;  // all factors are 1 for s and p shells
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
        throw std::length_error(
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

struct PrimitivePair {
    double zeta = 0.0;    // alpha + beta
    double alpha = 0.0;   // exponent of the left primitive
    double beta = 0.0;    // exponent of the right primitive
    double sigma = 0.0;   // 1 / (2 zeta)
    double scale = 0.0;   // exp(-mu |AB|^2) c_a N_a c_b N_b (shell-common N)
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
            const double inv_zeta = 1.0 / zeta;
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-alpha * beta * inv_zeta * ab2);
            const double scale = exp_ab * ca * cb;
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
                pair.center[x] =
                    (alpha * a.center[x] + beta * b.center[x]) * inv_zeta;
                pair.pa[x] = -wb_pos * ab[x];
                pair.pb[x] = wa_pos * ab[x];
            }
            body(pair);
        }
    }
}

// Hermite expansion coefficients E^{ij}_t of the 1D Gaussian product
// x_A^i x_B^j exp(-alpha x_A^2) exp(-beta x_B^2), without exp(-mu X_AB^2).
// Layout: E[(i * (jmax + 1) + j) * (imax + jmax + 1) + t].
inline void compute_e_coefficients(
    int imax, int jmax, double sigma,
    double XPA, double XPB, double* E)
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

inline void build_1d_shell_deriv_e(
    int la, int lb, int X, int max_order, double alpha_X,
    int stride_i, int stride_j,
    const double* E, double* dE1, double* dE2,
    double two_mu)
{
    const double two_a = 2.0 * alpha_X;
    const double four_a2 = 4.0 * alpha_X * alpha_X;
    for (int ia = 0; ia <= la; ++ia) {
        for (int ib = 0; ib <= lb; ++ib) {
            const int base = ia * stride_i + ib * stride_j;
            const int lsum = ia + ib;
            if (X == 0) {
                const double* ep1 = E + (ia + 1) * stride_i + ib * stride_j;
                const double* em1 = (ia > 0) ? (E + (ia - 1) * stride_i + ib * stride_j) : nullptr;
                for (int t = 0; t <= lsum + 1; ++t) {
                    double v1 = two_a * ep1[t];
                    if (ia > 0 && t <= lsum - 1) v1 -= static_cast<double>(ia) * em1[t];
                    dE1[base + t] = v1;
                }
                if (max_order >= 2 && dE2 != nullptr) {
                    const double* ep2 = E + (ia + 2) * stride_i + ib * stride_j;
                    const double* e0 = E + base;
                    const double* em2 = (ia >= 2) ? (E + (ia - 2) * stride_i + ib * stride_j) : nullptr;
                    const double mid_c = two_a * static_cast<double>(2 * ia + 1);
                    const double low_c = static_cast<double>(ia * (ia - 1));
                    for (int t = 0; t <= lsum + 2; ++t) {
                        double v2 = four_a2 * ep2[t];
                        if (t <= lsum) v2 -= mid_c * e0[t];
                        if (ia >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                        dE2[base + t] = v2;
                    }
                }
            } else {
                const double* ep1 = E + ia * stride_i + (ib + 1) * stride_j;
                const double* em1 = (ib > 0) ? (E + ia * stride_i + (ib - 1) * stride_j) : nullptr;
                for (int t = 0; t <= lsum + 1; ++t) {
                    double v1 = two_a * ep1[t];
                    if (ib > 0 && t <= lsum - 1) v1 -= static_cast<double>(ib) * em1[t];
                    dE1[base + t] = v1;
                }
                if (max_order >= 2 && dE2 != nullptr) {
                    const double* ep2 = E + ia * stride_i + (ib + 2) * stride_j;
                    const double* e0 = E + base;
                    const double* em2 = (ib >= 2) ? (E + ia * stride_i + (ib - 2) * stride_j) : nullptr;
                    const double mid_c = two_a * static_cast<double>(2 * ib + 1);
                    const double low_c = static_cast<double>(ib * (ib - 1));
                    for (int t = 0; t <= lsum + 2; ++t) {
                        double v2 = four_a2 * ep2[t];
                        if (t <= lsum) v2 -= mid_c * e0[t];
                        if (ib >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                        dE2[base + t] = v2;
                    }
                }
            }
        }
    }
    if (max_order >= 2 && dE2 != nullptr) {
        dE2[0] = dE1[0] * dE1[0] - two_mu;
    }
}

// Hermite Coulomb integrals R^0_tuv (t + u + v <= L) of one primitive pair
// for Vec::size() point charges at once, one charge per SIMD lane, each scaled
// by minus its charge.
template <class Vec>
inline const Vec* compute_r_integrals_simd(
    int L,
    const PrimitivePair& pair,
    const std::array<double, 3>& A,
    const std::array<double, 3>& B,
    const PointCharge* charges,
    int nvalid,
    const Attenuation& v,
    Vec* __restrict__ r_buf_a,
    Vec* __restrict__ r_buf_b)
{
    constexpr int kW = static_cast<int>(Vec::size());
    const HermiteTables& H = hermite_tables();
    const double zeta = pair.zeta;
    const double wa = pair.wa_pos;
    const double wb = pair.wb_pos;

    const bool has_global_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double inv_omega2 = has_global_erf ? (1.0 / (v.omega * v.omega)) : 0.0;
    const double theta2 = has_global_erf ? 1.0 / (1.0 + zeta * inv_omega2) : 0.0;
    const bool with_erf = has_global_erf && (theta2 > 0.0);
    const bool with_full = v.full != 0.0;

    bool any_gauss = false;
    for (int lane = 0; lane < nvalid; ++lane) {
        if (charges[lane].zeta > 0.0 && std::isfinite(charges[lane].zeta)) {
            any_gauss = true;
            break;
        }
    }

    alignas(64) double pc[3][kW];
    alignas(64) double T_arr[kW];
    alignas(64) double mq_arr[kW];
    alignas(64) double tf2_arr[kW];
    alignas(64) double stf_arr[kW];
    alignas(64) double te2_arr[kW];
    alignas(64) double ste_arr[kW];

    for (int lane = 0; lane < kW; ++lane) {
        const PointCharge& c = charges[lane < nvalid ? lane : 0];
        const double x = wa * (A[0] - c.center[0]) + wb * (B[0] - c.center[0]);
        const double y = wa * (A[1] - c.center[1]) + wb * (B[1] - c.center[1]);
        const double z = wa * (A[2] - c.center[2]) + wb * (B[2] - c.center[2]);
        pc[0][lane] = x;
        pc[1][lane] = y;
        pc[2][lane] = z;
        T_arr[lane] = zeta * (x * x + y * y + z * z);
        mq_arr[lane] = lane < nvalid ? -c.charge : 0.0;

        if (any_gauss) {
            const bool is_g = (c.zeta > 0.0 && std::isfinite(c.zeta));
            const double inv_zc = is_g ? (1.0 / c.zeta) : 0.0;
            const double tf2 = is_g ? 1.0 / (1.0 + zeta * inv_zc) : 1.0;
            const double te2 = with_erf ? 1.0 / (1.0 + zeta * (inv_zc + inv_omega2)) : 0.0;
            tf2_arr[lane] = tf2;
            stf_arr[lane] = is_g ? std::sqrt(tf2) : 1.0;
            te2_arr[lane] = te2;
            ste_arr[lane] = with_erf ? std::sqrt(te2) : 0.0;
        }
    }

    const Vec pcv[3] = {Vec::load(pc[0]), Vec::load(pc[1]), Vec::load(pc[2])};
    const Vec Tv = Vec::load(T_arr);
    const Vec mqv = Vec::load(mq_arr);
    Vec r000_v[kMaxLTotal + 1];
    for (int m = 0; m <= L; ++m) r000_v[m] = Vec(0.0);
    Vec Fv[kBoysMaxM + 1];

    if (!any_gauss) {
        if (with_full) {
            boys_func_exact_simd(Tv, L, Fv);
            Vec factor = mqv * Vec(v.full);
            const Vec neg2z(-2.0 * zeta);
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(factor, Fv[m], r000_v[m]);
                factor *= neg2z;
            }
        }
        if (with_erf) {
            boys_func_exact_simd(Vec(theta2) * Tv, L, Fv);
            Vec factor = mqv * Vec(v.erf * std::sqrt(theta2));
            const Vec neg2z(-2.0 * zeta * theta2);
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(factor, Fv[m], r000_v[m]);
                factor *= neg2z;
            }
        }
    } else {
        if (with_full) {
            const Vec tf2v = Vec::load(tf2_arr);
            const Vec stfv = Vec::load(stf_arr);
            boys_func_exact_simd(tf2v * Tv, L, Fv);
            Vec factor = mqv * (Vec(v.full) * stfv);
            const Vec neg2zv = Vec(-2.0 * zeta) * tf2v;
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(factor, Fv[m], r000_v[m]);
                factor *= neg2zv;
            }
        }
        if (with_erf) {
            const Vec te2v = Vec::load(te2_arr);
            const Vec stev = Vec::load(ste_arr);
            boys_func_exact_simd(te2v * Tv, L, Fv);
            Vec factor = mqv * (Vec(v.erf) * stev);
            const Vec neg2zv = Vec(-2.0 * zeta) * te2v;
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(factor, Fv[m], r000_v[m]);
                factor *= neg2zv;
            }
        }
    }

    return eval_tetrahedral_hermite_r(L, H, r000_v, pcv, r_buf_a, r_buf_b);
}

}  // namespace libaoint::engine::md_1e::detail
