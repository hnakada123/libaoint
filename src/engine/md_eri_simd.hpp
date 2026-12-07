// SPDX-License-Identifier: Apache-2.0

#pragma once
// Primitive-pair structs, range-separated / general-kernel Boys wrappers,
// thread-local scratch, PhRotation, and generated PH+MD ERI kernel declarations.
// Included by eri_quartet.cpp (and its PH/axis helpers) and by the generated
// kernel translation units (src/engine/generated/).

#include "boys_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>
#include <type_traits>

namespace gtoint::engine {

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

inline void boys_func_maybe_lr(
    double T, double rho, int max_m, double* F, const PhmdCoreParams& core)
{
    if (!core.has_custom) [[likely]] {
        boys_func_scalar(T, max_m, F);
        return;
    }
    if (core.kernel != nullptr) {
        kernel_core_integrals(*core.kernel, rho, T, max_m, F);
        return;
    }
    if (core.full_scale != 0.0) {
        boys_func_scalar(T, max_m, F);
        if (core.full_scale != 1.0) {
            for (int m = 0; m <= max_m; ++m) F[m] *= core.full_scale;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F[m] = 0.0;
    }
    if (core.erf_scale != 0.0 && core.omega2 > 0.0) {
        const double theta2 = core.omega2 / (core.omega2 + rho);
        double F_lr[kBoysMaxM + 1];
        boys_func_scalar(theta2 * T, max_m, F_lr);
        double s = core.erf_scale * std::sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F[m] += s * F_lr[m];
            s *= theta2;
        }
    }
}

inline void boys_func_maybe_lr_phmd(
    PhmdSimd T_v, PhmdSimd rho_v, int max_m, PhmdSimd* __restrict__ F_out,
    const PhmdCoreParams& core)
{
    if (!core.has_custom) [[likely]] {
        boys_func_vec4(T_v, max_m, F_out);
        return;
    }
    if (core.kernel != nullptr) {
        kernel_core_integrals_phmd4(*core.kernel, rho_v, T_v, max_m, F_out);
        return;
    }
    if (core.full_scale != 0.0) {
        boys_func_vec4(T_v, max_m, F_out);
        if (core.full_scale != 1.0) {
            const PhmdSimd fs = phmd_broadcast(core.full_scale);
            for (int m = 0; m <= max_m; ++m) F_out[m] *= fs;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F_out[m] = phmd_broadcast(0.0);
    }
    if (core.erf_scale != 0.0 && core.omega2 > 0.0) {
        const PhmdSimd w2 = phmd_broadcast(core.omega2);
        const PhmdSimd theta2 = w2 / (w2 + rho_v);
        PhmdSimd F_lr[kBoysMaxM + 1];
        boys_func_vec4(theta2 * T_v, max_m, F_lr);
        PhmdSimd s = core.erf_scale * phmd_sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] += s * F_lr[m];
            s *= theta2;
        }
    }
}

// Pople-Hehre (PH) primitive-pair struct. Holds only exponent/coefficient
// data; Hermite E coefficients are computed on the fly in the rotated frame
// inside the PH+MD kernel (paper Eq. 13/14), where many terms collapse to
// zero (bra x/y axes have PA=PB=0; ket y axis has QC=QD=0).
//
// `exi`, `exj` are the primitive exponents on shells 1 (bra/center A) and 2
// (bra/center B) respectively. `scale` = ci*cj*exp(-ea), no pi^2.5 factor
// (the kernel applies it once per quartet). `norm_ab_base` uses
// cart_norm_base, which is the same value for all Cartesian components of a
// given (a, b) primitive pair. The last three fields cache scalar values used
// in the PH+MD primitive loops so generated kernels do not repeat divisions.
struct PrimPairD {
    double zeta;                  // exi + exj
    double exi;                   // exponent on center A (shell 1)
    double exj;                   // exponent on center B (shell 2)
    double scale;                 // ci * cj * exp(-ea)
    double norm_ab_base;          // cart_norm_base(exi, la) * cart_norm_base(exj, lb)
    double inv_zeta;              // 1 / zeta
    double exj_over_zeta;         // exj / zeta
    double scale_norm_over_zeta;  // scale * norm_ab_base / zeta
};

inline void finalize_prim_pair_d(PrimPairD& pp) noexcept
{
    pp.inv_zeta = 1.0 / pp.zeta;
    pp.exj_over_zeta = pp.exj * pp.inv_zeta;
    pp.scale_norm_over_zeta = pp.scale * pp.norm_ab_base * pp.inv_zeta;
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

// Lazily allocated, 64-byte-aligned thread-local scratch used by large
// generated PH+MD kernels (TN-UV-Hybrid vw/w_tot/u/v/uc/vc/wc and large
// BM-CSE hc/hb/kc/kh) so they stay well under a 1 MB thread stack even on
// Windows / worker threads.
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
            const std::size_t new_cap = std::max(n, cap * 2);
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
    AlignedScratchBuf<double> w_tot;
    AlignedScratchBuf<double> wc;
    AlignedScratchBuf<double> bm;

    PhmdSimd* vw_zero(std::size_t n)
    {
        PhmdSimd* p = vw.ensure(n);
        std::fill_n(p, n, phmd_broadcast(0.0));
        return p;
    }
    PhmdSimd* u_buf(std::size_t n) { return u.ensure(n); }
    PhmdSimd* v_buf(std::size_t n) { return v.ensure(n); }
    PhmdSimd* uv_cube_buf(std::size_t n) { return uv_cube.ensure(n); }
    double* w_tot_zero(std::size_t n)
    {
        double* p = w_tot.ensure(n);
        std::memset(p, 0, n * sizeof(double));
        return p;
    }
    double* wc_buf(std::size_t n) { return wc.ensure(n); }
    double* bm_buf(std::size_t n) { return bm.ensure(n); }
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

// Largest output among currently generated PH+MD kernels. The derivative hot
// path includes (32|22), whose Cartesian size is 10 * 6 * 6 * 6 = 2160.
inline constexpr int kPhmdMaxGeneratedQuartetSize = 2160;
// Spherical counterpart for the same shell quartet: 7 * 5 * 5 * 5 = 875.
inline constexpr int kPhmdMaxGeneratedSphericalQuartetSize = 875;

// PH-rotated kernels generated by tools/gen_eri_kernels.py d_kern_ph_L<N>
// (output: src/engine/generated/md_d_kern_ph_L<N>.cpp). Output is in the
// rotated frame; the caller applies the inverse rotation to return to the
// global frame.
void compute_eri_0000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3021_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3030_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3300_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3130_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3310_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3311_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3320_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3122_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3131_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);

// Batched (raised+lowered) PH+MD pair declarations and unified dispatcher
// (auto-generated by tools/gen_eri_kernels.py pair_dispatch_header).
#include "generated/phmd_pair_dispatch.inc"
#include "generated/phmd_coplanar_dispatch.inc"

// True iff the canonical (la, lb, lc, ld) quartet has a fully-unrolled
// PH+MD kernel available. This includes all canonical ssss..dddd quartets
// and selected f-containing quartets through the derivative hot set; higher
// f quartets stay on the Rys+HRR path.
// Canonicalization (la>=lb, lc>=ld, (la+lb)>=(lc+ld), tie-break la>=lc) must
// have been applied by the caller before querying.
inline bool phmd_has_kernel(int la, int lb, int lc, int ld) noexcept
{
    if (la < 0 || la > 3 || lb < 0 || lb > 3 ||
        lc < 0 || lc > 3 || ld < 0 || ld > 3) {
        return false;
    }
    const int type = ((la*4+lb)*4+lc)*4+ld;
    switch (type) {
        // 21 canonical ssss..dddd types.
        case 0:   case 64:  case 68:  case 80:  case 84:  case 85:
        case 128: case 132: case 133: case 136:
        case 144: case 148: case 149: case 152: case 153:
        case 160: case 164: case 165: case 168: case 169: case 170:
            return true;
        // 19 selected canonical f-containing types, L_total <= 7.
        case 192:
        case 196: case 208:
        case 197: case 200: case 212: case 224:
        case 201: case 204: case 213: case 216: case 228: case 240:
        case 172: case 217: case 220: case 229: case 232: case 244:
        // Hot derivative f-containing types.
        case 233: case 236: case 245: case 248:
        case 218: case 221: case 234:
            return true;
        default:
            return false;
    }
}

inline void dispatch_kernel_d_ph(
    const PrimPairD* bra, int n_bra,
    const PrimPairD* ket, int n_ket,
    int la, int lb, int lc, int ld,
    const PhRotation& ph,
    double* result_rotated)
{
    if (ph_is_coplanar(ph)) {
        dispatch_kernel_d_ph_coplanar(bra, n_bra, ket, n_ket, la, lb, lc, ld, ph, result_rotated);
        return;
    }
    const int type = ((la*4+lb)*4+lc)*4+ld;
    switch (type) {
      case 0:   compute_eri_0000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 64:  compute_eri_1000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 68:  compute_eri_1010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 80:  compute_eri_1100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 84:  compute_eri_1110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 85:  compute_eri_1111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 128: compute_eri_2000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 132: compute_eri_2010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 133: compute_eri_2011_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 136: compute_eri_2020_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 144: compute_eri_2100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 148: compute_eri_2110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 149: compute_eri_2111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 152: compute_eri_2120_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 153: compute_eri_2121_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 160: compute_eri_2200_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 164: compute_eri_2210_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 165: compute_eri_2211_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 168: compute_eri_2220_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 169: compute_eri_2221_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 170: compute_eri_2222_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 192: compute_eri_3000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 196: compute_eri_3010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 208: compute_eri_3100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 197: compute_eri_3011_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 200: compute_eri_3020_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 212: compute_eri_3110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 224: compute_eri_3200_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 201: compute_eri_3021_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 204: compute_eri_3030_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 213: compute_eri_3111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 216: compute_eri_3120_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 228: compute_eri_3210_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 240: compute_eri_3300_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 172: compute_eri_2230_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 217: compute_eri_3121_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 220: compute_eri_3130_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 229: compute_eri_3211_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 232: compute_eri_3220_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 244: compute_eri_3310_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 233: compute_eri_3221_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 236: compute_eri_3230_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 245: compute_eri_3311_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 248: compute_eri_3320_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 218: compute_eri_3122_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 221: compute_eri_3131_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 234: compute_eri_3222_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      default: break;
    }
}

}  // namespace gtoint::engine
