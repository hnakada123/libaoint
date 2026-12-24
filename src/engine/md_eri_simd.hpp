// SPDX-License-Identifier: Apache-2.0

#pragma once
// Primitive-pair structs, range-separated / general-kernel Boys wrappers,
// thread-local scratch, PhRotation, and generated PH+MD ERI kernel declarations.
// Included by eri_quartet.cpp (and its PH/axis helpers) and by the generated
// kernel translation units (src/engine/generated/).

#include "boys_eval.hpp"
#include "engine_scratch.hpp"
#include "phmd_types.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace libaoint::engine {

template <SimdReal V>
inline void boys_func_maybe_lr_t(
    V T_v, V rho_v, int max_m, V* __restrict__ F_out, const PhmdCoreParams& core)
{
    if (!core.has_custom) [[likely]] {
        boys_func_exact_simd(T_v, max_m, F_out);
        return;
    }
    if (core.kernel != nullptr) {
        if constexpr (std::is_same_v<V, double>) {
            kernel_core_integrals(*core.kernel, rho_v, T_v, max_m, F_out);
        } else if constexpr (std::is_same_v<V, Vec4d>) {
            kernel_core_integrals_phmd4(*core.kernel, rho_v, T_v, max_m, F_out);
        } else {
            Vec4d F_lo[kBoysMaxM + 1];
            Vec4d F_hi[kBoysMaxM + 1];
            kernel_core_integrals_phmd4(*core.kernel, rho_v.lo(), T_v.lo(), max_m, F_lo);
            kernel_core_integrals_phmd4(*core.kernel, rho_v.hi(), T_v.hi(), max_m, F_hi);
            for (int m = 0; m <= max_m; ++m) F_out[m] = V::from_pair(F_lo[m], F_hi[m]);
        }
        return;
    }
    if (core.full_scale != 0.0) {
        boys_func_exact_simd(T_v, max_m, F_out);
        if (core.full_scale != 1.0) {
            const V fs(core.full_scale);
            for (int m = 0; m <= max_m; ++m) F_out[m] *= fs;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F_out[m] = V(0.0);
    }
    if (core.erf_scale != 0.0 && core.omega2 > 0.0) {
        const V w2(core.omega2);
        const V theta2 = w2 / (w2 + rho_v);
        V F_lr[kBoysMaxM + 1];
        boys_func_exact_simd(theta2 * T_v, max_m, F_lr);
        V s = V(core.erf_scale) * simd_sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] = simd_fmadd(s, F_lr[m], F_out[m]);
            s *= theta2;
        }
    }
}

inline void boys_func_maybe_lr_phmd(
    PhmdSimd T_v, PhmdSimd rho_v, int max_m, PhmdSimd* __restrict__ F_out,
    const PhmdCoreParams& core)
{
    boys_func_maybe_lr_t<PhmdSimd>(T_v, rho_v, max_m, F_out, core);
}

struct PhmdSimdPairD {
    PhmdSimd zeta;
    PhmdSimd inv_zeta;
    PhmdSimd exj_over_zeta;
    PhmdSimd scale_norm_over_zeta;
};

inline PhmdSimdPairD load_prim_pair_d_phmd4(const PrimPairD* p) noexcept
{
    return {
        phmd_make4(p[0].zeta, p[1].zeta, p[2].zeta, p[3].zeta),
        phmd_make4(p[0].inv_zeta, p[1].inv_zeta, p[2].inv_zeta, p[3].inv_zeta),
        phmd_make4(p[0].exj_over_zeta, p[1].exj_over_zeta, p[2].exj_over_zeta, p[3].exj_over_zeta),
        phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                   p[2].scale_norm_over_zeta, p[3].scale_norm_over_zeta),
    };
}

inline PhmdSimdPairD load_prim_pair_d_phmd_tail(const PrimPairD* p, int rem) noexcept
{
    const PrimPairD& p0 = p[0];
    const PrimPairD& p1 = p[1];
    if (rem == 2) {
        return {
            phmd_make4(p0.zeta, p1.zeta, p1.zeta, p1.zeta),
            phmd_make4(p0.inv_zeta, p1.inv_zeta, p1.inv_zeta, p1.inv_zeta),
            phmd_make4(p0.exj_over_zeta, p1.exj_over_zeta, p1.exj_over_zeta, p1.exj_over_zeta),
            phmd_make4(p0.scale_norm_over_zeta, p1.scale_norm_over_zeta, 0.0, 0.0),
        };
    }
    const PrimPairD& p2 = p[2];
    return {
        phmd_make4(p0.zeta, p1.zeta, p2.zeta, p2.zeta),
        phmd_make4(p0.inv_zeta, p1.inv_zeta, p2.inv_zeta, p2.inv_zeta),
        phmd_make4(p0.exj_over_zeta, p1.exj_over_zeta, p2.exj_over_zeta, p2.exj_over_zeta),
        phmd_make4(p0.scale_norm_over_zeta, p1.scale_norm_over_zeta, p2.scale_norm_over_zeta, 0.0),
    };
}

inline PhmdSimd load_scale_norm_phmd4(const PrimPairD* p) noexcept
{
    return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                      p[2].scale_norm_over_zeta, p[3].scale_norm_over_zeta);
}

inline PhmdSimd load_scale_norm_phmd_tail(const PrimPairD* p, int rem) noexcept
{
    if (rem == 2) {
        return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta, 0.0, 0.0);
    }
    return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                      p[2].scale_norm_over_zeta, 0.0);
}

// Lazily allocated, 64-byte-aligned scratch buffers (backed by `AlignedBuffer64`
// in `EngineScratch` slot `ScratchSlot::PhmdTn`) used by large generated
// `TN-UV-Hybrid` PH+MD kernels (`vw`, `w_tot`, `u`, `v`, `uc`, `vc`, `wc`) so
// they stay well under a 1 MB thread stack even on Windows / worker threads.
struct PhmdTnScratch {
    AlignedBuffer64<PhmdSimd> vw;
    AlignedBuffer64<PhmdSimd> u;
    AlignedBuffer64<PhmdSimd> v;
    AlignedBuffer64<PhmdSimd> uv_cube;
    AlignedBuffer64<double> u_s;
    AlignedBuffer64<double> v_s;
    AlignedBuffer64<double> uv_cube_s;
    AlignedBuffer64<double> w_tot;
    AlignedBuffer64<double> wc;

    PhmdSimd* vw_zero(std::size_t n)
    {
        vw.ensure(n);
        PhmdSimd* p = vw.data();
        std::fill_n(p, n, phmd_broadcast(0.0));
        return p;
    }
    template <typename Real = PhmdSimd>
    Real* u_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            u.ensure(n);
            return u.data();
        } else {
            u_s.ensure(n);
            return u_s.data();
        }
    }
    template <typename Real = PhmdSimd>
    Real* v_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            v.ensure(n);
            return v.data();
        } else {
            v_s.ensure(n);
            return v_s.data();
        }
    }
    template <typename Real = PhmdSimd>
    Real* uv_cube_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            uv_cube.ensure(n);
            return uv_cube.data();
        } else {
            uv_cube_s.ensure(n);
            return uv_cube_s.data();
        }
    }
    double* w_tot_zero(std::size_t n)
    {
        w_tot.ensure(n);
        double* p = w_tot.data();
        std::memset(p, 0, n * sizeof(double));
        return p;
    }
    double* wc_buf(std::size_t n)
    {
        wc.ensure(n);
        return wc.data();
    }
};

PhmdTnScratch& phmd_tn_scratch() noexcept;

}  // namespace libaoint::engine
