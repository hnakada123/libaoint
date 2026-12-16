// SPDX-License-Identifier: Apache-2.0

#pragma once
// Primitive-pair structs, range-separated / general-kernel Boys wrappers,
// thread-local scratch, PhRotation, and generated PH+MD ERI kernel declarations.
// Included by eri_quartet.cpp (and its PH/axis helpers) and by the generated
// kernel translation units (src/engine/generated/).

#include "boys_eval.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>

namespace libaoint::engine {

// Core-integral parameters for the PH+MD generated kernels, carried explicitly
// inside `PhRotation::core` (no thread-local global).  In the default state
// (`has_custom == false`), `boys_func_maybe_lr*` reduces directly to plain
// 1/r12 Coulomb Boys evaluation.  When `has_custom == true`, a single pass
// through any PH+MD kernel evaluates either:
//   * a general isotropic two-body kernel (`kernel != nullptr`), or
//   * a range-separated Coulomb combination
//       full_scale / r12 + erf_scale * erf(omega * r12) / r12.
struct PhmdCoreParams {
    bool has_custom = false;
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    const TwoBodyKernel* kernel = nullptr;
};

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

// Pople-Hehre (PH) primitive-pair struct. Holds precomputed scalar combinations
// of the primitive exponents (`exi` on center A, `exj` on center B) and the
// radial prefactor (`scale = ci * cj * exp(-ea)`, without the pi^2.5 factor
// applied once per quartet) so generated PH+MD kernels do not repeat divisions.
struct PrimPairD {
    double zeta;                  // exi + exj
    double inv_zeta;              // 1 / zeta
    double exj_over_zeta;         // exj / zeta
    double scale_norm_over_zeta;  // scale / zeta
};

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

// Lazily allocated, 64-byte-aligned scratch buffers (owned by `EngineScratch`
// slot `ScratchSlot::PhmdTn`) used by large generated `TN-UV-Hybrid` PH+MD
// kernels (`vw`, `w_tot`, `u`, `v`, `uc`, `vc`, `wc`) so they stay well under
// a 1 MB thread stack even on Windows / worker threads.
template <class T>
struct AlignedScratchBuf {
    static constexpr std::size_t kAlign = 64;
    static_assert(alignof(T) <= kAlign);
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(std::is_trivially_destructible_v<T>);

    T* data = nullptr;
    std::size_t cap = 0;

    AlignedScratchBuf() = default;
    AlignedScratchBuf(const AlignedScratchBuf&) = delete;
    AlignedScratchBuf& operator=(const AlignedScratchBuf&) = delete;
    ~AlignedScratchBuf() { release(); }

    void release() noexcept
    {
        if (data != nullptr) {
            ::operator delete(data, std::align_val_t{kAlign});
            data = nullptr;
            cap = 0;
        }
    }

    T* ensure(std::size_t n)
    {
        if (n > cap) [[unlikely]] {
            constexpr std::size_t kMaxElem =
                std::numeric_limits<std::size_t>::max() / sizeof(T);
            if (n > kMaxElem) {
                throw std::overflow_error(
                    "libaoint::engine::AlignedScratchBuf: allocation size overflow");
            }
            const std::size_t grown = (cap <= kMaxElem / 2u) ? (cap * 2u) : kMaxElem;
            const std::size_t new_cap = std::max(n, grown);
            void* fresh = ::operator new(new_cap * sizeof(T), std::align_val_t{kAlign});
            release();
            data = static_cast<T*>(fresh);
            cap = new_cap;
        }
        return data;
    }
};

struct PhmdTnScratch {
    AlignedScratchBuf<PhmdSimd> vw;
    AlignedScratchBuf<PhmdSimd> u;
    AlignedScratchBuf<PhmdSimd> v;
    AlignedScratchBuf<PhmdSimd> uv_cube;
    AlignedScratchBuf<double> u_s;
    AlignedScratchBuf<double> v_s;
    AlignedScratchBuf<double> uv_cube_s;
    AlignedScratchBuf<double> w_tot;
    AlignedScratchBuf<double> wc;

    PhmdSimd* vw_zero(std::size_t n)
    {
        PhmdSimd* p = vw.ensure(n);
        std::fill_n(p, n, phmd_broadcast(0.0));
        return p;
    }
    template <typename Real = PhmdSimd>
    Real* u_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            return u.ensure(n);
        } else {
            return u_s.ensure(n);
        }
    }
    template <typename Real = PhmdSimd>
    Real* v_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            return v.ensure(n);
        } else {
            return v_s.ensure(n);
        }
    }
    template <typename Real = PhmdSimd>
    Real* uv_cube_buf(std::size_t n)
    {
        if constexpr (std::is_same_v<Real, PhmdSimd>) {
            return uv_cube.ensure(n);
        } else {
            return uv_cube_s.ensure(n);
        }
    }
    double* w_tot_zero(std::size_t n)
    {
        double* p = w_tot.ensure(n);
        std::memset(p, 0, n * sizeof(double));
        return p;
    }
    double* wc_buf(std::size_t n) { return wc.ensure(n); }
};

PhmdTnScratch& phmd_tn_scratch() noexcept;

// PhRotation: per-quartet rotation data and core-integral parameters. Shell
// centers A (i-center) and C (k-center) are translated so A is at the origin
// of the rotated frame. In that frame: I = (0,0,0), J = (0,0,rij), K = xyzik,
// L = K + KL_rotated where KL_rotated = (xzkl[0], 0, xzkl[1]) since KL has no
// y-component by construction. `rot` is the global->rotated rotation matrix in
// row-major convention: its rows are the new x, y, z axes expressed in the
// global frame, so v_rotated[a] = sum_b rot[a][b] * v_global[b].
//
// To rotate integrals back to the global frame (and optionally contract to
// spherical harmonics), see apply_ph_transform_to_modes in axis_transform.hpp.
struct PhRotation {
    double rot[3][3];    // 3x3 global->rotated rotation (rows = new axes)
    double xyzik[3];     // I->K vector in rotated frame (xyzik[1] != 0 in general)
    double xzkl[2];      // KL in rotated frame: (rkl*sinph, rkl*cosph)
    double rij;          // |IJ|
    double rkl;          // |KL|
    PhmdCoreParams core{};
};

inline bool ph_is_coplanar(const PhRotation& ph) noexcept
{
    const double scale = 1.0 + std::abs(ph.rij) + std::abs(ph.rkl) +
                         std::abs(ph.xyzik[0]) + std::abs(ph.xyzik[2]);
    return std::abs(ph.xyzik[1]) <= 1.0e-15 * scale;
}

// Auto-generated PH+MD single, coplanar, and batched-pair declarations,
// `kPhmdMaxGeneratedQuartetSize`, and unified dispatchers
// (generated from tools/phmd_codegen/manifest.py).
#include "generated/phmd_coplanar_dispatch.inc"
#include "generated/phmd_single_dispatch.inc"
#include "generated/phmd_pair_dispatch.inc"

}  // namespace libaoint::engine
