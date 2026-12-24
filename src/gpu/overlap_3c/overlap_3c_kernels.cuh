// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for 3-centre 1-electron overlap integrals
// (`libaoint::gpu::compute_overlap_3c_block`, `d0`: `l <= 7`, `d1`: `l <= 6`,
// `d2`: `l <= 5`, and `contract_overlap_3c_*`):
//   - Origin-invariant relative Gaussian product displacements `(G - A, G - B, G - C)`
//   - Tight `< 1e-19` analytical primitive-triplet amplitude bound
//   - 1D 3-centre Obara-Saika recurrence (`imax, jmax, kmax <= 7`, max 512 doubles/axis)
//   - Unified serial / block-cooperative primitive-triplet traversal
//     (`for_each_overlap_3c_prim_1d_device`)
//   - Translational-invariance center omission (`1`, `6 -> 9`, `21 -> 45` sets)
//   - 3-axis `GpuAxisMode` transformation and `[nsets, n1, n2, n3]` scatter helpers.

#pragma once

#include "core/device_tables.cuh"
#include "core/ao_transform.cuh"
#include "core/fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kOverlap3cBlockThreads = 128;
inline constexpr int kOverlap3cFastSharedDoubles = 3360;  // 26.25 KB

// Chooses the center `Z in {0, 1, 2}` with largest angular momentum to omit
// by 3-centre translational invariance (`X < Y` are the two kept centers).
LIBAOINT_GPU_HOST_DEVICE inline void choose_ovlp3c_omitted_center_device(
    int la,
    int lb,
    int lc,
    int& Z_out,
    int& X_out,
    int& Y_out) noexcept
{
    int Z = 0;
    if (lb > la && lb >= lc) Z = 1;
    else if (lc > la && lc > lb) Z = 2;
    Z_out = Z;
    X_out = (Z == 0) ? 1 : 0;
    Y_out = (Z == 2) ? 1 : 2;
}

// Analytical upper bound factor for a primitive's 3D polynomial & derivative
// amplitude after splitting 1/16 of its Gaussian exponent (mirror of
// `prim_amp_bound` in `src/engine/overlap_3c.cpp`).
LIBAOINT_GPU_HOST_DEVICE inline double prim_amp_bound_3c_device(
    double coef,
    double alpha,
    int l,
    int deriv_order) noexcept
{
    const double ac = (coef < 0.0) ? -coef : coef;
    if (ac == 0.0) return 0.0;
    if (l == 0 && deriv_order == 0) return ac;
    if (l == 0 && deriv_order == 2) {
        const double ma = (alpha > 1.0) ? alpha : 1.0;
        return ac * ma * 32.0;
    }

    const double inv_sqrt_a = 1.0 / std::sqrt(alpha);
    double a_pow = 1.0;
    for (int k = 0; k < l; ++k) a_pow *= inv_sqrt_a;
    double d_factor = 1.0;
    if (deriv_order == 1) {
        const double t = alpha * inv_sqrt_a;
        d_factor = (t > 1.0) ? t : 1.0;
    } else if (deriv_order >= 2) {
        const double sqrt_a = alpha * inv_sqrt_a;
        const double m0 = (sqrt_a > alpha) ? sqrt_a : alpha;
        d_factor = (m0 > 1.0) ? m0 : 1.0;
    }
    constexpr double kTightConst[3][8] = {
        {1.0, 2.2, 7.5, 33.0, 175.0, 1050.0, 6800.0, 48500.0},
        {4.5, 16.0, 72.0, 380.0, 2250.0, 14800.0, 105000.0, 820000.0},
        {32.0, 145.0, 760.0, 4500.0, 29500.0, 210000.0, 1600000.0, 13500000.0},
    };
    return ac * a_pow * d_factor * kTightConst[deriv_order][l];
}

// 1D 3-centre Obara-Saika recurrence into `s` of shape `[imax + 1][jmax + 1][kmax + 1]`.
LIBAOINT_GPU_HOST_DEVICE inline void compute_overlap_3c_1d_device(
    int imax,
    int jmax,
    int kmax,
    double seed,
    double sigma,
    double ga,
    double gb,
    double gc,
    double* __restrict__ s) noexcept
{
    const int sj = kmax + 1;
    const int si = (jmax + 1) * sj;
    s[0] = seed;
    for (int i = 0; i < imax; ++i) {
        double v = ga * s[i * si];
        if (i > 0) v = std::fma(sigma * static_cast<double>(i), s[(i - 1) * si], v);
        s[(i + 1) * si] = v;
    }
    if (jmax > 0) {
        for (int i = 0; i <= imax; ++i) {
            double* si_cur = s + i * si;
            const double* si_prev = si_cur - si;
            const double fi = sigma * static_cast<double>(i);
            for (int j = 0; j < jmax; ++j) {
                double v = gb * si_cur[j * sj];
                if (i > 0) v = std::fma(fi, si_prev[j * sj], v);
                if (j > 0) v = std::fma(sigma * static_cast<double>(j), si_cur[(j - 1) * sj], v);
                si_cur[(j + 1) * sj] = v;
            }
        }
    }
    if (kmax > 0) {
        for (int i = 0; i <= imax; ++i) {
            double* si_cur = s + i * si;
            const double* si_prev = si_cur - si;
            const double fi = sigma * static_cast<double>(i);
            for (int j = 0; j <= jmax; ++j) {
                double* sij_cur = si_cur + j * sj;
                const double* sij_iprev = si_prev + j * sj;
                const double* sij_jprev = sij_cur - sj;
                const double fj = sigma * static_cast<double>(j);
                for (int k = 0; k < kmax; ++k) {
                    double v = gc * sij_cur[k];
                    if (i > 0) v = std::fma(fi, sij_iprev[k], v);
                    if (j > 0) v = std::fma(fj, sij_jprev[k], v);
                    if (k > 0) v = std::fma(sigma * static_cast<double>(k), sij_cur[k - 1], v);
                    sij_cur[k + 1] = v;
                }
            }
        }
    }
}

// Execution policies for `for_each_overlap_3c_prim_1d_device`.
struct Ovlp3cSerialExec {
    template <int Cap1D, typename AccumPolicy>
    LIBAOINT_GPU_HOST_DEVICE static inline void run_1d_and_accum(
        int imax,
        int jmax,
        int kmax,
        double pref,
        double sigma,
        double gamma,
        double inv_eta,
        const double (&ca_d)[3],
        const double (&cb_d)[3],
        const double (&beta_ba)[3],
        const double (&neg_alpha_ba)[3],
        const double (&num_gc)[3],
        double two_aX,
        double two_aY,
        double (* __restrict__ s_1d)[Cap1D],
        AccumPolicy& policy) noexcept
    {
        for (int ax = 0; ax < 3; ++ax) {
            const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
            const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
            const double gc = (kmax > 0) ? (num_gc[ax] * inv_eta) : 0.0;
            const double seed = (ax == 0) ? pref : 1.0;
            compute_overlap_3c_1d_device(
                imax, jmax, kmax, seed, sigma, ga, gb, gc, s_1d[ax]);
        }
        policy(s_1d[0], s_1d[1], s_1d[2], two_aX, two_aY);
    }
};

#if defined(__CUDACC__) || defined(__CUDA__)
struct Ovlp3cBlockExec {
    template <int Cap1D, typename AccumPolicy>
    __device__ static inline void run_1d_and_accum(
        int imax,
        int jmax,
        int kmax,
        double pref,
        double sigma,
        double gamma,
        double inv_eta,
        const double (&ca_d)[3],
        const double (&cb_d)[3],
        const double (&beta_ba)[3],
        const double (&neg_alpha_ba)[3],
        const double (&num_gc)[3],
        double two_aX,
        double two_aY,
        double (* __restrict__ s_1d)[Cap1D],
        AccumPolicy& policy) noexcept
    {
        if (threadIdx.x < 3u) {
            const int ax = static_cast<int>(threadIdx.x);
            const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
            const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
            const double gc = (kmax > 0) ? (num_gc[ax] * inv_eta) : 0.0;
            const double seed = (ax == 0) ? pref : 1.0;
            compute_overlap_3c_1d_device(
                imax, jmax, kmax, seed, sigma, ga, gb, gc, s_1d[ax]);
        }
        __syncthreads();
        policy(s_1d[0], s_1d[1], s_1d[2], two_aX, two_aY);
        __syncthreads();
    }
};
#endif

// Unified 3-centre primitive-triplet screening + 1D Obara-Saika traversal shared
// across all Tier-1 serial and Tier-2 block-cooperative 3c overlap kernels.
template <typename ExecPolicy, int Cap1D, typename AccumPolicy>
LIBAOINT_GPU_HOST_DEVICE inline void for_each_overlap_3c_prim_1d_device(
    int deriv_order,
    const GpuOneBodyShell& sa,
    const GpuOneBodyPrim* __restrict__ prims1,
    const GpuOneBodyShell& sb,
    const GpuOneBodyPrim* __restrict__ prims2,
    const GpuOneBodyShell& sc,
    const GpuOneBodyPrim* __restrict__ prims3,
    int imax,
    int jmax,
    int kmax,
    int X,
    int Y,
    double (* __restrict__ s_1d)[Cap1D],
    AccumPolicy& policy) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;

    const double ba[3] = {
        sb.center[0] - sa.center[0],
        sb.center[1] - sa.center[1],
        sb.center[2] - sa.center[2],
    };
    const double ca_d[3] = {
        sc.center[0] - sa.center[0],
        sc.center[1] - sa.center[1],
        sc.center[2] - sa.center[2],
    };
    const double cb_d[3] = {
        sc.center[0] - sb.center[0],
        sc.center[1] - sb.center[1],
        sc.center[2] - sb.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    const GpuOneBodyPrim* pa_list = prims1 + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims2 + sb.prim_offset;
    const GpuOneBodyPrim* pc_list = prims3 + sc.prim_offset;

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca_p = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cb_p = pb_list[ipb].coeff;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
            const double kab = (ca_p * cb_p) * exp_ab;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            for (int ipc = 0; ipc < sc.nprims; ++ipc) {
                const double gamma = pc_list[ipc].alpha;
                const double cc_p = pc_list[ipc].coeff;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, deriv_order);
                    const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, deriv_order);
                    const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, deriv_order);
                    const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       std::exp(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                const double kabc = kab * cc_p * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_eta = kGpuPi * inv_eta;
                const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double two_exps[3] = {2.0 * alpha, 2.0 * beta, 2.0 * gamma};

                ExecPolicy::template run_1d_and_accum<Cap1D>(
                    imax, jmax, kmax, pref, sigma, gamma, inv_eta,
                    ca_d, cb_d, beta_ba, neg_alpha_ba, num_gc,
                    two_exps[X], two_exps[Y], s_1d, policy);
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline double deriv1_1d_at_device(
    const double* __restrict__ s_base,
    int step,
    int pwr,
    double two_a) noexcept
{
    double v = two_a * s_base[step];
    if (pwr > 0) v = std::fma(-static_cast<double>(pwr), s_base[-step], v);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double deriv2_same_1d_at_device(
    const double* __restrict__ s_base,
    int step,
    int pwr,
    double two_a,
    double four_a2) noexcept
{
    double v = std::fma(-two_a * static_cast<double>(2 * pwr + 1), s_base[0],
                        four_a2 * s_base[2 * step]);
    if (pwr >= 2) {
        v = std::fma(static_cast<double>(pwr * (pwr - 1)), s_base[-2 * step], v);
    }
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double deriv2_cross_1d_at_device(
    const double* __restrict__ s_base,
    int step1,
    int pwr1,
    double two_a1,
    int step2,
    int pwr2,
    double two_a2,
    double four_a12) noexcept
{
    double v = four_a12 * s_base[step1 + step2];
    if (pwr2 > 0) v = std::fma(-two_a1 * static_cast<double>(pwr2), s_base[step1 - step2], v);
    if (pwr1 > 0) v = std::fma(-two_a2 * static_cast<double>(pwr1), s_base[-step1 + step2], v);
    if (pwr1 > 0 && pwr2 > 0) {
        v = std::fma(static_cast<double>(pwr1 * pwr2), s_base[-step1 - step2], v);
    }
    return v;
}

// Evaluates the 6 active `d1` scalars `[gX_x..z, gY_x..z]` for one Cartesian
// triplet `(ca, cb, cc)` from 1D Obara-Saika tables `(s_x, s_y, s_z)`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_ovlp3c_d1_6_from_1d_device(
    const GpuCcaComp& ca,
    const GpuCcaComp& cb,
    const GpuCcaComp& cc,
    int si_raw,
    int sj_raw,
    int X,
    int stepX,
    double two_aX,
    int Y,
    int stepY,
    double two_aY,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    double (&d6_out)[6]) noexcept
{
    const int ox = ca.lx * si_raw + cb.lx * sj_raw + cc.lx;
    const int oy = ca.ly * si_raw + cb.ly * sj_raw + cc.ly;
    const int oz = ca.lz * si_raw + cb.lz * sj_raw + cc.lz;

    const double sx = s_x[ox];
    const double sy = s_y[oy];
    const double sz = s_z[oz];

    const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
    const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
    const int pw_z[3] = {ca.lz, cb.lz, cc.lz};

    const double gx0 = deriv1_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX);
    const double gx1 = deriv1_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX);
    const double gx2 = deriv1_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX);
    const double gy0 = deriv1_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY);
    const double gy1 = deriv1_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY);
    const double gy2 = deriv1_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY);

    const double syz = sy * sz;
    const double sxz = sx * sz;
    const double sxy = sx * sy;

    d6_out[0] = gx0 * syz;
    d6_out[1] = gx1 * sxz;
    d6_out[2] = gx2 * sxy;
    d6_out[3] = gy0 * syz;
    d6_out[4] = gy1 * sxz;
    d6_out[5] = gy2 * sxy;
}

// Evaluates the 21 active `d2` scalars `[hXX(6), hYY(6), hXY(9)]` for one
// Cartesian triplet `(ca, cb, cc)` from 1D Obara-Saika tables `(s_x, s_y, s_z)`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_ovlp3c_d2_21_from_1d_device(
    const GpuCcaComp& ca,
    const GpuCcaComp& cb,
    const GpuCcaComp& cc,
    int si_raw,
    int sj_raw,
    int X,
    int stepX,
    double two_aX,
    int Y,
    int stepY,
    double two_aY,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    double (&d21_out)[21]) noexcept
{
    const int ox = ca.lx * si_raw + cb.lx * sj_raw + cc.lx;
    const int oy = ca.ly * si_raw + cb.ly * sj_raw + cc.ly;
    const int oz = ca.lz * si_raw + cb.lz * sj_raw + cc.lz;

    const double sx = s_x[ox];
    const double sy = s_y[oy];
    const double sz = s_z[oz];

    const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
    const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
    const int pw_z[3] = {ca.lz, cb.lz, cc.lz};

    const double gx0 = deriv1_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX);
    const double gx1 = deriv1_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX);
    const double gx2 = deriv1_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX);
    const double gy0 = deriv1_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY);
    const double gy1 = deriv1_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY);
    const double gy2 = deriv1_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY);

    const double four_aX2 = two_aX * two_aX;
    const double four_aY2 = two_aY * two_aY;
    const double four_aXY = two_aX * two_aY;

    const double d2xx0 = deriv2_same_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX, four_aX2);
    const double d2xx1 = deriv2_same_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX, four_aX2);
    const double d2xx2 = deriv2_same_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX, four_aX2);

    const double d2yy0 = deriv2_same_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY, four_aY2);
    const double d2yy1 = deriv2_same_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY, four_aY2);
    const double d2yy2 = deriv2_same_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY, four_aY2);

    const double d2xy0 = deriv2_cross_1d_at_device(
        s_x + ox, stepX, pw_x[X], two_aX, stepY, pw_x[Y], two_aY, four_aXY);
    const double d2xy1 = deriv2_cross_1d_at_device(
        s_y + oy, stepX, pw_y[X], two_aX, stepY, pw_y[Y], two_aY, four_aXY);
    const double d2xy2 = deriv2_cross_1d_at_device(
        s_z + oz, stepX, pw_z[X], two_aX, stepY, pw_z[Y], two_aY, four_aXY);

    const double syz = sy * sz;
    const double sxz = sx * sz;
    const double sxy = sx * sy;

    d21_out[0]  = d2xx0 * syz;
    d21_out[1]  = gx0 * gx1 * sz;
    d21_out[2]  = gx0 * sy * gx2;
    d21_out[3]  = d2xx1 * sxz;
    d21_out[4]  = sx * gx1 * gx2;
    d21_out[5]  = d2xx2 * sxy;

    d21_out[6]  = d2yy0 * syz;
    d21_out[7]  = gy0 * gy1 * sz;
    d21_out[8]  = gy0 * sy * gy2;
    d21_out[9]  = d2yy1 * sxz;
    d21_out[10] = sx * gy1 * gy2;
    d21_out[11] = d2yy2 * sxy;

    d21_out[12] = d2xy0 * syz;
    d21_out[13] = gx0 * gy1 * sz;
    d21_out[14] = gx0 * sy * gy2;
    d21_out[15] = gy0 * gx1 * sz;
    d21_out[16] = d2xy1 * sxz;
    d21_out[17] = sx * gx1 * gy2;
    d21_out[18] = gy0 * sy * gx2;
    d21_out[19] = sx * gy1 * gx2;
    d21_out[20] = d2xy2 * sxy;
}

// Accumulates the `1` (`d0`), `6` (`d1`), or `21` (`d2`) active Cartesian sets
// for element `elem` (`0 <= elem < na * nb * nc`) from 1D tables `s_x, s_y, s_z`.
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_overlap_3c_elem_from_1d_device(
    int deriv_order,
    int la,
    int lb,
    int lc,
    int nb,
    int nc,
    int si_raw,
    int sj_raw,
    int X,
    int Y,
    double two_aX,
    double two_aY,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    int ncart3,
    int elem,
    double* __restrict__ cart_acc) noexcept
{
    const int nb_nc = nb * nc;
    const int ia = elem / nb_nc;
    const int rem = elem % nb_nc;
    const int ib = rem / nc;
    const int ic = rem % nc;

    const GpuCcaComp ca = gpu_cca_component(la, ia);
    const GpuCcaComp cb = gpu_cca_component(lb, ib);
    const GpuCcaComp cc = gpu_cca_component(lc, ic);

    if (deriv_order == 0) {
        const int ox = ca.lx * si_raw + cb.lx * sj_raw + cc.lx;
        const int oy = ca.ly * si_raw + cb.ly * sj_raw + cc.ly;
        const int oz = ca.lz * si_raw + cb.lz * sj_raw + cc.lz;
        cart_acc[elem] = std::fma(s_x[ox] * s_y[oy], s_z[oz], cart_acc[elem]);
        return;
    }

    const int steps[3] = {si_raw, sj_raw, 1};
    const int stepX = steps[X];
    const int stepY = steps[Y];

    if (deriv_order == 1) {
        double d6[6];
        eval_ovlp3c_d1_6_from_1d_device(
            ca, cb, cc, si_raw, sj_raw, X, stepX, two_aX, Y, stepY, two_aY,
            s_x, s_y, s_z, d6);
        for (int s = 0; s < 6; ++s) {
            cart_acc[s * ncart3 + elem] += d6[s];
        }
        return;
    }

    double d21[21];
    eval_ovlp3c_d2_21_from_1d_device(
        ca, cb, cc, si_raw, sj_raw, X, stepX, two_aX, Y, stepY, two_aY,
        s_x, s_y, s_z, d21);
    for (int s = 0; s < 21; ++s) {
        cart_acc[s * ncart3 + elem] += d21[s];
    }
}

// Scatters element `idx` (`0 <= idx < dim1 * dim2 * dim3`) into `[n1, n2, n3]`
// plane `out_plane`, optionally mirroring `(s1, s2)` at `d0`.
LIBAOINT_GPU_HOST_DEVICE inline void scatter_overlap_3c_element_device(
    int dim2,
    int dim3,
    int r1,
    int r2,
    int r3,
    int mirror_r1,
    int mirror_r2,
    std::size_t n2,
    std::size_t n3,
    int idx,
    double val,
    double* __restrict__ out_plane) noexcept
{
    const int s23 = dim2 * dim3;
    const int a = idx / s23;
    const int rem = idx % s23;
    const int b = rem / dim3;
    const int c = rem % dim3;

    const std::size_t i1 = static_cast<std::size_t>(r1 + a);
    const std::size_t i2 = static_cast<std::size_t>(r2 + b);
    const std::size_t i3 = static_cast<std::size_t>(r3 + c);
    out_plane[(i1 * n2 + i2) * n3 + i3] = val;

    if (mirror_r1 >= 0) {
        const std::size_t m1 = static_cast<std::size_t>(mirror_r1 + b);
        const std::size_t m2 = static_cast<std::size_t>(mirror_r2 + a);
        out_plane[(m1 * n2 + m2) * n3 + i3] = val;
    }
}

// Reconstructs all 45 upper-triangle 2nd-derivative planes (`gpu_hess9_slot(P, Q)`)
// for a single transformed output element `idx` from the 21 active sets
// `[XX(6), YY(6), XY(9)]` over kept output centers `(slot_X, slot_Y)` and omitted
// output center `slot_Z`.
template <typename WriteFn>
LIBAOINT_GPU_HOST_DEVICE inline void reconstruct_and_scatter_3c_hess45_elem_device(
    const double* __restrict__ act21,
    int set_stride,
    int idx,
    int slot_X,
    int slot_Y,
    int slot_Z,
    WriteFn&& write_plane) noexcept
{
    double hxx[6];
    double hyy[6];
    double hxy[3][3];
    for (int k = 0; k < 6; ++k) {
        hxx[k] = act21[k * set_stride + idx];
        hyy[k] = act21[(6 + k) * set_stride + idx];
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxy[i][j] = act21[(12 + 3 * i + j) * set_stride + idx];
        }
    }

    auto sym3 = [](const double (&h6)[6], int i, int j) noexcept -> double {
        if (i > j) {
            const int tmp = i;
            i = j;
            j = tmp;
        }
        return h6[gpu_tri_index(3, i, j)];
    };

    double hxz[3][3];
    double hyz[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxz[i][j] = -(sym3(hxx, i, j) + hxy[i][j]);
            hyz[i][j] = -(hxy[j][i] + sym3(hyy, i, j));
        }
    }

    int k = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++k) {
            write_plane(gpu_hess9_slot(3 * slot_X + i, 3 * slot_X + j), hxx[k]);
            write_plane(gpu_hess9_slot(3 * slot_Y + i, 3 * slot_Y + j), hyy[k]);
            const double hzz_ij = -(hxz[i][j] + hyz[i][j]);
            write_plane(gpu_hess9_slot(3 * slot_Z + i, 3 * slot_Z + j), hzz_ij);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            write_plane(gpu_hess9_slot(3 * slot_X + i, 3 * slot_Y + j), hxy[i][j]);
            write_plane(gpu_hess9_slot(3 * slot_X + i, 3 * slot_Z + j), hxz[i][j]);
            write_plane(gpu_hess9_slot(3 * slot_Y + i, 3 * slot_Z + j), hyz[i][j]);
        }
    }
}

struct Ovlp3cBlockSerialAccumPolicy {
    int deriv_order;
    int la, lb, lc;
    int nb, nc;
    int si_raw, sj_raw;
    int X, Y;
    int ncart3;
    double* __restrict__ cart_acc;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double two_aX,
        double two_aY) noexcept
    {
        for (int elem = 0; elem < ncart3; ++elem) {
            accumulate_overlap_3c_elem_from_1d_device(
                deriv_order, la, lb, lc, nb, nc, si_raw, sj_raw,
                X, Y, two_aX, two_aY,
                s_x, s_y, s_z, ncart3, elem, cart_acc);
        }
    }
};

struct Ovlp3cHess45ScatterPolicy {
    int dim2, dim3;
    int r1, r2, r3;
    std::size_t n2, n3, set_vol;
    int idx;
    double* __restrict__ out_tensor;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(int plane, double val) const noexcept
    {
        scatter_overlap_3c_element_device(
            dim2, dim3, r1, r2, r3, -1, -1, n2, n3, idx, val,
            out_tensor + static_cast<std::size_t>(plane) * set_vol);
    }
};

// Serial / Tier-1 3-centre overlap triplet evaluator (`d0`, `d1`, `d2`).
// `cart_acc` must hold `(d0 ? 1 : (d1 ? 6 : 21)) * ncart3` doubles,
// and `xform_tmp` must hold `ncart3` doubles.
// `Cap1D = 64` suffices for Tier-1 (`L_tot <= 4`), avoiding 12 KB/thread stack spill.
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_overlap_3c_triplet_serial_device(
    int deriv_order,
    const Overlap3cTask& task,
    const GpuOneBodyShell* __restrict__ shells1,
    const GpuOneBodyPrim* __restrict__ prims1,
    const GpuOneBodyShell* __restrict__ shells2,
    const GpuOneBodyPrim* __restrict__ prims2,
    const GpuOneBodyShell* __restrict__ shells3,
    const GpuOneBodyPrim* __restrict__ prims3,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ cart_acc,
    double* __restrict__ xform_tmp,
    double* __restrict__ out_tensor) noexcept
{
    const GpuOneBodyShell sa = shells1[task.s1];
    const GpuOneBodyShell sb = shells2[task.s2];
    const GpuOneBodyShell sc = shells3[task.s3];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int ncart3 = na * nb * nc;
    const int n_active = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 6 : 21);

    for (int idx = 0; idx < n_active * ncart3; ++idx) cart_acc[idx] = 0.0;

    int Z = 0, X = 1, Y = 2;
    choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

    const int imax = la + (deriv_order > 0 && Z != 0 ? deriv_order : 0);
    const int jmax = lb + (deriv_order > 0 && Z != 1 ? deriv_order : 0);
    const int kmax = lc + (deriv_order > 0 && Z != 2 ? deriv_order : 0);
    const int sj_raw = kmax + 1;
    const int si_raw = (jmax + 1) * sj_raw;

    double s_1d[3][Cap1D];
    Ovlp3cBlockSerialAccumPolicy policy{
        deriv_order, la, lb, lc, nb, nc, si_raw, sj_raw, X, Y, ncart3, cart_acc};
    for_each_overlap_3c_prim_1d_device<Ovlp3cSerialExec, Cap1D>(
        deriv_order, sa, prims1, sb, prims2, sc, prims3,
        imax, jmax, kmax, X, Y, s_1d, policy);

    const GpuAxisMode ma = static_cast<GpuAxisMode>(sa.axis_mode);
    const GpuAxisMode mb = static_cast<GpuAxisMode>(sb.axis_mode);
    const GpuAxisMode mc = static_cast<GpuAxisMode>(sc.axis_mode);
    const int dim1 = sa.dim_out;
    const int dim2 = sb.dim_out;
    const int dim3 = sc.dim_out;
    const int total_out = dim1 * dim2 * dim3;

    for (int s = 0; s < n_active; ++s) {
        double* slot_buf = cart_acc + s * ncart3;
        const double* res = transform_3c_axes_serial_device(
            la, lb, lc, ma, mb, mc, prescale, *tables.fused_xform, slot_buf, xform_tmp);
        if (res != slot_buf) {
            for (int i = 0; i < total_out; ++i) slot_buf[i] = res[i];
        }
    }

    if (deriv_order == 0) {
        for (int idx = 0; idx < total_out; ++idx) {
            scatter_overlap_3c_element_device(
                dim2, dim3, task.r1, task.r2, task.r3, task.mirror_r1, task.mirror_r2,
                n2, n3, idx, cart_acc[idx], out_tensor);
        }
        return;
    }

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            const double* vX = cart_acc + (0 + ax) * ncart3;
            const double* vY = cart_acc + (3 + ax) * ncart3;
            double* dst_X = out_tensor + static_cast<std::size_t>(3 * X + ax) * set_vol;
            double* dst_Y = out_tensor + static_cast<std::size_t>(3 * Y + ax) * set_vol;
            double* dst_Z = out_tensor + static_cast<std::size_t>(3 * Z + ax) * set_vol;
            for (int idx = 0; idx < total_out; ++idx) {
                const double gX = vX[idx];
                const double gY = vY[idx];
                const double gZ = -(gX + gY);
                scatter_overlap_3c_element_device(
                    dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gX, dst_X);
                scatter_overlap_3c_element_device(
                    dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gY, dst_Y);
                scatter_overlap_3c_element_device(
                    dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gZ, dst_Z);
            }
        }
        return;
    }

    for (int idx = 0; idx < total_out; ++idx) {
        Ovlp3cHess45ScatterPolicy scatter{
            dim2, dim3, task.r1, task.r2, task.r3, n2, n3, set_vol, idx, out_tensor};
        reconstruct_and_scatter_3c_hess45_elem_device(
            cart_acc, ncart3, idx, X, Y, Z, scatter);
    }
}

}  // namespace libaoint::gpu::detail
