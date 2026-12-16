// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified range-separated Coulomb (RSH) operator normalizer (`NormalizedRshOp`)
// and SimdReal-generic Hermite Coulomb seed builder (`eval_rsh_boys_scaled`).
// Scalar / 4-lane exact Boys evaluation (`boys_func_exact_scalar`,
// `boys_func_exact_vec4`) and `SimdReal` math primitives live in `simd.hpp`
// and `boys_eval.hpp` (extended to `Vec8d` in `simd512.hpp`).

#include "boys_eval.hpp"
#include "engine_types.hpp"

namespace libaoint::engine {

// Pre-normalized range-separated Coulomb operator parameters:
//   full_scale / r + erf_scale * erf(sqrt(omega2) * r) / r
// handling negative, zero, infinite, and omega^2-overflowing omega once.
struct NormalizedRshOp {
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    bool has_full = true;
    bool has_lr = false;

    static NormalizedRshOp from_scales(double full_s, double erf_s, double omega) noexcept
    {
        NormalizedRshOp op{};
        op.omega2 = normalize_rsh_scales(full_s, erf_s, omega);
        op.full_scale = full_s;
        op.erf_scale = erf_s;
        op.has_full = (op.full_scale != 0.0);
        op.has_lr = (op.erf_scale != 0.0 && op.omega2 > 0.0);
        return op;
    }

    static NormalizedRshOp from_config(const QuartetConfig& cfg) noexcept
    {
        return from_scales(cfg.full_scale, cfg.erf_scale, cfg.omega);
    }

    constexpr bool is_zero() const noexcept { return !has_full && !has_lr; }
};

// Evaluates Hermite Coulomb seed vector across `double`, `Vec4d`, or `Vec8d`:
//   G_out[m] = pref_v * (full_scale * (-2 rho)^m F_m(T)
//                      + erf_scale * theta * (-2 rho theta^2)^m F_m(theta^2 T))
// for m = 0..L (L <= kBoysMaxM) with full double precision across all T >= 0.
template <SimdReal V>
inline void eval_rsh_boys_scaled(
    int L,
    V rho_v,
    V T_v,
    V pref_v,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    V* __restrict__ G_out) noexcept
{
    const V neg2r_v = V(-2.0) * rho_v;
    V F_v[kBoysMaxM + 1];

    if (has_full) {
        boys_func_exact_simd(T_v, L, F_v);
        V fac = pref_v * V(full_scale);
        for (int m = 0; m <= L; ++m) {
            G_out[m] = fac * F_v[m];
            fac *= neg2r_v;
        }
    } else {
        for (int m = 0; m <= L; ++m) G_out[m] = V(0.0);
    }
    if (has_lr) {
        const V omega2_v(omega2);
        const V theta2_v = omega2_v / (omega2_v + rho_v);
        boys_func_exact_simd(theta2_v * T_v, L, F_v);
        V fac = pref_v * V(erf_scale) * simd_sqrt(theta2_v);
        const V step_v = neg2r_v * theta2_v;
        for (int m = 0; m <= L; ++m) {
            G_out[m] = simd_fmadd(fac, F_v[m], G_out[m]);
            fac *= step_v;
        }
    }
}

template <SimdReal V>
inline void eval_rsh_boys_scaled(
    int L, V rho_v, V T_v, V pref_v, const NormalizedRshOp& op, V* __restrict__ G_out) noexcept
{
    eval_rsh_boys_scaled<V>(
        L, rho_v, T_v, pref_v,
        op.has_full, op.full_scale, op.has_lr, op.erf_scale, op.omega2, G_out);
}

inline void eval_rsh_boys_scaled_vec4(
    int L,
    Vec4d rho_v,
    Vec4d T_v,
    Vec4d pref_v,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    Vec4d* __restrict__ G_out) noexcept
{
    eval_rsh_boys_scaled<Vec4d>(
        L, rho_v, T_v, pref_v, has_full, full_scale, has_lr, erf_scale, omega2, G_out);
}

}  // namespace libaoint::engine
