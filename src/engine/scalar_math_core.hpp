// SPDX-License-Identifier: Apache-2.0
//
// Single-source ISO C++17 host/device scalar mathematical evaluators shared by
// `libaoint::engine` (CPU scalar paths) and `libaoint::gpu` (CUDA kernels):
//   - Boys function (`boys_func_exact_table`, `boys_core_integrals_table`)
//   - Compensated exponential & Chebyshev `erfcx` (`fast_erfcx_table`)
//   - Overflow/underflow-free Yukawa BVP, 28-point Gauss-Legendre quadrature,
//     and 3-regime `yukawa_core_integrals_table`
//   - Unified 9-kind `eval_kernel_terms_core_table`
//   - Compact 3D tetrahedral Hermite recurrences (ping-pong & in-place)
//   - 154-interval Clenshaw Rys quadrature roots & weights (`rys_roots_weights_table`)
//   - 1-electron attenuated / Gaussian-charge Coulomb Hermite seeds

#pragma once

#include "pod_tables.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::engine::scalar_math {

template <typename T>
LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE T ro_load(const T* ptr) noexcept
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_ldexp(double x, int e) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::ldexp(x, e);
#else
    return std::ldexp(x, e);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_frexp(double x, int* e) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::frexp(x, e);
#else
    return std::frexp(x, e);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_rint(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::rint(x);
#else
    return std::rint(x);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_floor(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::floor(x);
#else
    return std::floor(x);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_hypot(double x, double y) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::hypot(x, y);
#else
    return std::hypot(x, y);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_erf(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::erf(x);
#else
    return std::erf(x);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double hd_erfc(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::erfc(x);
#else
    return std::erfc(x);
#endif
}

LIBAOINT_HOST_DEVICE LIBAOINT_FORCEINLINE double pow_uint_scalar(double base, int exp) noexcept
{
    double res = 1.0;
    int e = exp;
    double b = base;
    while (e > 0) {
        if ((e & 1) != 0) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

LIBAOINT_HOST_DEVICE inline double exp_compensated_scalar(double x_hi, double x_lo) noexcept
{
    if (!(x_hi > -745.2)) return std::isnan(x_hi) ? x_hi : 0.0;
    if (x_hi >= 709.782712893384) return 1.0 / 0.0;
    constexpr double kInvLn2 = 1.442695040888963407359924681001892137427;
    constexpr double kLn2Hi = 0.69314718055966295651160180568695068359375;
    constexpr double kLn2Lo = 2.8235290563031577122588448175013436025525e-13;
    const double n_d = hd_rint(x_hi * kInvLn2);
    const double r = ((x_hi - n_d * kLn2Hi) + x_lo) - n_d * kLn2Lo;
    return hd_ldexp(std::exp(r), static_cast<int>(n_d));
}

// ---------------------------------------------------------------------------
// Boys function F_m(T) backed by flattened `boys_grid_cheb[320 * 16 * 8]`
// ---------------------------------------------------------------------------
LIBAOINT_HOST_DEVICE inline void boys_func_exact_table(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_flat) noexcept
{
    if (!(T >= 1.0e-15)) {
        if (std::isnan(T)) {
            for (int m = 0; m <= max_m; ++m) F[m] = T;
            return;
        }
        for (int m = 0; m <= max_m; ++m) F[m] = 1.0 / static_cast<double>(2 * m + 1);
        return;
    }
    if (T >= kBoysExactMidRangeTMax) {
        F[0] = 0.5 * std::sqrt(kPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = F[m] * static_cast<double>(2 * m + 1) * inv2T;
        }
        return;
    }
    if (T >= kBoysTMax) {
        const double inv2T = 0.5 / T;
        const double exp_mT = std::exp(-T);
        F[0] = 0.5 * std::sqrt(kPi / T);
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = std::fma(static_cast<double>(2 * m + 1), F[m], -exp_mT) * inv2T;
        }
        return;
    }
    const double scaled = T * kBoysInvDelta;
    int ig = static_cast<int>(scaled);
    if (ig >= kBoysNGrid) ig = kBoysNGrid - 1;
    const double t = scaled - static_cast<double>(ig);
    const double* row_base = boys_grid_flat + ig * ((kBoysMaxM + 1) * (kBoysOrder + 1));
    for (int m = 0; m <= max_m; ++m) {
        const double* c = row_base + m * (kBoysOrder + 1);
        double s = ro_load(c + 7);
        s = std::fma(t, s, ro_load(c + 6));
        s = std::fma(t, s, ro_load(c + 5));
        s = std::fma(t, s, ro_load(c + 4));
        s = std::fma(t, s, ro_load(c + 3));
        s = std::fma(t, s, ro_load(c + 2));
        s = std::fma(t, s, ro_load(c + 1));
        s = std::fma(t, s, ro_load(c + 0));
        F[m] = s;
    }
}

LIBAOINT_HOST_DEVICE inline void boys_core_integrals_table(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_flat) noexcept
{
    if (max_m <= kBoysMaxM) {
        boys_func_exact_table(T, max_m, F, boys_grid_flat);
        return;
    }
    if (!(T >= 1.0e-15)) {
        if (std::isnan(T)) {
            for (int m = 0; m <= max_m; ++m) F[m] = T;
            return;
        }
        for (int m = 0; m <= max_m; ++m) F[m] = 1.0 / static_cast<double>(2 * m + 1);
        return;
    }
    if (T >= kBoysExactMidRangeTMax) {
        F[0] = 0.5 * std::sqrt(kPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = F[m] * static_cast<double>(2 * m + 1) * inv2T;
        }
        return;
    }
    const double expT = std::exp(-T);
    if (T > static_cast<double>(max_m) + 12.0) {
        const double st = std::sqrt(T);
        F[0] = 0.5 * kSqrtPi * hd_erf(st) / st;
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = std::fma(static_cast<double>(2 * m + 1), F[m], -expT) * inv2T;
        }
        return;
    }
    double denom = static_cast<double>(2 * max_m + 1);
    double term = 1.0 / denom;
    double sum = term;
    const double twoT = 2.0 * T;
    for (int k = 0; k < 100000; ++k) {
        denom += 2.0;
        term *= twoT / denom;
        sum += term;
        if (term < 1.0e-17 * sum) break;
    }
    F[max_m] = expT * sum;
    for (int m = max_m; m > 0; --m) {
        F[m - 1] = std::fma(twoT, F[m], expT) / static_cast<double>(2 * m - 1);
    }
}

// ---------------------------------------------------------------------------
// Fast Chebyshev `erfcx(x) = exp(x^2) erfc(x)` and Yukawa / Slater core
// ---------------------------------------------------------------------------
LIBAOINT_HOST_DEVICE inline double fast_erfcx_table(
    double x,
    const double* __restrict__ erfcx_grid_flat,
    const double* __restrict__ erfcx_asymp) noexcept
{
    if (x >= 0.0 && x < kErfcxMaxX) {
        const double scaled = x * kErfcxInvStep;
        int ig = static_cast<int>(scaled);
        if (ig >= kErfcxNGrid) ig = kErfcxNGrid - 1;
        const double u = scaled - static_cast<double>(ig);
        const double* c = erfcx_grid_flat + ig * (kErfcxGridOrder + 1);
        double s = ro_load(c + 7);
        s = std::fma(s, u, ro_load(c + 6));
        s = std::fma(s, u, ro_load(c + 5));
        s = std::fma(s, u, ro_load(c + 4));
        s = std::fma(s, u, ro_load(c + 3));
        s = std::fma(s, u, ro_load(c + 2));
        s = std::fma(s, u, ro_load(c + 1));
        s = std::fma(s, u, ro_load(c + 0));
        return s;
    }
    if (!(x >= 0.0)) {
        return std::isnan(x) ? x : (std::exp(x * x) * hd_erfc(x));
    }
    if (x > 1.0e150) return 0.0;
    const double inv_x = 1.0 / x;
    const double t = kErfcxMaxX * inv_x;
    const double z = t * t;
    const double* c = erfcx_asymp;
    double s = ro_load(c + 8);
    s = std::fma(s, z, ro_load(c + 7));
    s = std::fma(s, z, ro_load(c + 6));
    s = std::fma(s, z, ro_load(c + 5));
    s = std::fma(s, z, ro_load(c + 4));
    s = std::fma(s, z, ro_load(c + 3));
    s = std::fma(s, z, ro_load(c + 2));
    s = std::fma(s, z, ro_load(c + 1));
    s = std::fma(s, z, ro_load(c + 0));
    return s * inv_x;
}

// Positive-term backward projective BVP solver with O(1) stack footprint
// (`kmax <= MaxKeepOrder`, default 24) and dynamic power-of-2 exponent
// renormalization (`hd_ldexp`), unconditionally free of cancellation,
// overflow, and underflow across arbitrary `T, U > 0` up to `N = kmax + 20000`.
template <int MaxKeepOrder = kMaxHermiteOrder24>
LIBAOINT_HOST_DEVICE inline void solve_yukawa_bvp_rescaled(
    double T,
    double U,
    double expT,
    int k0,
    double twoU_lower,
    int kmax,
    double* __restrict__ G) noexcept
{
    if (k0 > kmax) return;
    if (T == 0.0) {
        double prev_2U = twoU_lower;
        for (int k = k0; k <= kmax; ++k) {
            const double gk = (1.0 - prev_2U) / static_cast<double>(2 * k + 1);
            G[k + 1] = gk;
            prev_2U = 2.0 * U * gk;
        }
        return;
    }
    if (expT == 0.0 && twoU_lower == 0.0) {
        for (int k = k0; k <= kmax; ++k) G[k + 1] = 0.0;
        return;
    }

    int N = kmax;
    if (T <= 30.0 && kmax <= MaxKeepOrder) {
        const int t_int = static_cast<int>(T) + 1;
        const int k_start = (kmax > t_int) ? kmax : t_int;
        N = k_start + 22 + static_cast<int>(9.0 * std::sqrt(T));
    } else {
        double damping = 1.0;
        const double inv2T = 0.5 / T;
        const double ratio = std::sqrt(U / T);
        while (damping < 1.0e18 && N < kmax + 20000) {
            ++N;
            const double c = static_cast<double>(2 * N + 1) * inv2T;
            const double half_c_r = 0.5 * c + ratio;
            const double r = (c > half_c_r) ? c : half_c_r;
            if (r > 1.0) damping *= r;
        }
    }

    const int target_exp = (T > 650.0) ? 512 : 0;
    const double fourTU = 4.0 * T * U;
    const double twoT = 2.0 * T;
    const double twoU = 2.0 * U;
    double Dk2 = 0.0;
    double Dk1 = hd_ldexp(1.0, target_exp);
    double Bk1 = 0.0;

    for (int k = N; k > kmax; --k) {
        const double Dk = std::fma(static_cast<double>(2 * k + 1), Dk1, fourTU * Dk2);
        const double Bk = std::fma(expT, Dk1, twoT * Bk1);
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
        if (Dk1 > 1.0e230) {
            Dk2 = hd_ldexp(Dk2, -256);
            Dk1 = hd_ldexp(Dk1, -256);
            Bk1 = hd_ldexp(Bk1, -256);
        }
    }

    int cur_exp = 0;
    (void)hd_frexp(Dk1, &cur_exp);
    const int shift_exp = target_exp - cur_exp;
    if (shift_exp != 0) {
        Dk2 = hd_ldexp(Dk2, shift_exp);
        Dk1 = hd_ldexp(Dk1, shift_exp);
        Bk1 = hd_ldexp(Bk1, shift_exp);
    }

    double D_keep[MaxKeepOrder + 3];
    double B_keep[MaxKeepOrder + 3];
    D_keep[kmax - k0 + 1] = Dk1;
    for (int k = kmax; k >= k0; --k) {
        const double Dk = std::fma(static_cast<double>(2 * k + 1), Dk1, fourTU * Dk2);
        const double Bk = std::fma(expT, Dk1, twoT * Bk1);
        D_keep[k - k0] = Dk;
        B_keep[k - k0] = Bk;
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
        if (Dk1 > 1.0e230) {
            for (int j = k - k0; j <= kmax - k0 + 1; ++j) {
                D_keep[j] = hd_ldexp(D_keep[j], -256);
                if (j <= kmax - k0) B_keep[j] = hd_ldexp(B_keep[j], -256);
            }
            Dk2 = hd_ldexp(Dk2, -256);
            Dk1 = hd_ldexp(Dk1, -256);
            Bk1 = hd_ldexp(Bk1, -256);
        }
    }

    double gk = std::fma(-D_keep[1], twoU_lower, B_keep[0]) / D_keep[0];
    G[k0 + 1] = gk;
    for (int k = k0 + 1; k <= kmax; ++k) {
        const int idx = k - k0;
        gk = std::fma(-twoU * D_keep[idx + 1], gk, B_keep[idx]) / D_keep[idx];
        G[k + 1] = gk;
    }
}

LIBAOINT_HOST_DEVICE inline void yukawa_quadrature_gl28_table(
    double T,
    double U,
    double expT,
    int K,
    const double* __restrict__ gl28_x,
    const double* __restrict__ gl28_w,
    double& GK,
    double& GK1) noexcept
{
    constexpr double cutoff = 46.0;
    const double Bq = (U - T + static_cast<double>(K)) - cutoff;
    const double disc = hd_hypot(Bq, 2.0 * std::sqrt(U) * std::sqrt(cutoff));
    const double wmax = (Bq >= 0.0) ? (2.0 * cutoff / (Bq + disc))
                                    : ((-Bq + disc) / (2.0 * U));
    const double sq1w = std::sqrt(1.0 + wmax);
    const double raw_smax = wmax / (sq1w * (1.0 + sq1w));
    const double smax = (raw_smax < 0.999999999) ? raw_smax : 0.999999999;

    double acc0 = 0.0;
    double acc1 = 0.0;
    for (int i = 0; i < 28; ++i) {
        const double s = smax * ro_load(gl28_x + i);
        const double wv = ro_load(gl28_w + i);
        const double s2 = s * (2.0 - s);
        const double t2 = 1.0 - s2;
        const double q = (U * s2) / t2 - T * s2;
        const double ex = std::exp(-q);
        const double tk = pow_uint_scalar(t2, K);
        const double f = wv * (tk * ex);
        acc0 += f;
        acc1 = std::fma(f, t2, acc1);
    }
    const double scale = expT * smax;
    GK = scale * acc0;
    GK1 = scale * acc1;
}

template <int MaxKeepOrder = kMaxHermiteOrder24>
LIBAOINT_HOST_DEVICE inline void yukawa_core_integrals_table(
    double T,
    double U,
    int mmax,
    const double* __restrict__ erfcx_grid_flat,
    const double* __restrict__ erfcx_asymp,
    const double* __restrict__ gl28_x,
    const double* __restrict__ gl28_w,
    double* __restrict__ G) noexcept
{
    if (!std::isfinite(T) || !std::isfinite(U) || !(T >= 0.0) || !(U > 0.0)) {
        for (int m = 0; m <= mmax + 1; ++m) G[m] = 0.0;
        return;
    }
    const double a = std::sqrt(T);
    const double b = std::sqrt(U);
    const double expT = std::exp(-T);

    double E1 = 0.0;
    if (b >= a) {
        E1 = expT * fast_erfcx_table(b - a, erfcx_grid_flat, erfcx_asymp);
    } else {
        const double p_hi = (-2.0 * a) * b;
        const double p_lo = std::fma(-2.0 * a, b, -p_hi);
        const double s_hi = U + p_hi;
        const double v_ts = s_hi - U;
        const double s_lo = (U - (s_hi - v_ts)) + (p_hi - v_ts);
        const double corr = (b / a) * std::fma(-a, a, T) +
                            (b > 0.0 ? (a / b) * std::fma(-b, b, U) : 0.0);
        E1 = std::fma(
            2.0,
            exp_compensated_scalar(s_hi, (s_lo + p_lo) - corr),
            -expT * fast_erfcx_table(a - b, erfcx_grid_flat, erfcx_asymp));
    }
    const double E2 = expT * fast_erfcx_table(a + b, erfcx_grid_flat, erfcx_asymp);
    const double E_sum = E1 + E2;
    G[0] = (0.25 * kSqrtPi / b) * E_sum;
    const double twoU_Gm1 = 0.5 * kSqrtPi * b * E_sum;
    if (mmax < 0) return;

    if (T - U >= static_cast<double>(mmax) + 12.0) {
        G[1] = (0.25 * kSqrtPi / a) * (E1 - E2);
        const double inv2T = 0.5 / T;
        if (mmax >= 1) G[2] = (G[1] + twoU_Gm1 - expT) * inv2T;
        for (int k = 1; k < mmax; ++k) {
            G[k + 2] =
                (static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * U * G[k] - expT) * inv2T;
        }
        return;
    }

    if (U - T <= 2.8) {
        solve_yukawa_bvp_rescaled<MaxKeepOrder>(T, U, expT, 0, twoU_Gm1, mmax, G);
        return;
    }

    const double k_est = hd_floor(U - T - 0.5);
    const int K = (k_est >= static_cast<double>(mmax))
                      ? mmax
                      : ((k_est <= 0.0) ? 0 : static_cast<int>(k_est));
    double GK = 0.0;
    double GK1 = 0.0;
    yukawa_quadrature_gl28_table(T, U, expT, K, gl28_x, gl28_w, GK, GK1);
    G[K + 1] = GK;
    double upper = GK1;
    const double inv2U = 0.5 / U;
    for (int k = K; k >= 1; --k) {
        const double below =
            (expT - static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * T * upper) * inv2U;
        upper = G[k + 1];
        G[k] = below;
    }
    if (K + 1 <= mmax) {
        G[K + 2] = GK1;
        solve_yukawa_bvp_rescaled<MaxKeepOrder>(T, U, expT, K + 2, 2.0 * U * GK1, mmax, G);
    }
}

template <int MaxOrder = kMaxHermiteOrder24>
LIBAOINT_HOST_DEVICE inline void eval_kernel_terms_core_table(
    const KernelTerm* __restrict__ terms,
    int nterms,
    double rho,
    double T,
    int nmax,
    double scale,
    bool apply_hermite_rho_powers,
    const double* __restrict__ boys_grid_flat,
    const double* __restrict__ erfcx_grid_flat,
    const double* __restrict__ erfcx_asymp,
    const double* __restrict__ gl28_x,
    const double* __restrict__ gl28_w,
    double* __restrict__ G_out) noexcept
{
    for (int n = 0; n <= nmax; ++n) G_out[n] = 0.0;
    if (nterms <= 0 || scale == 0.0) return;

    double F_buf[MaxOrder + 3];
    double Y_buf[MaxOrder + 3];
    const double inv_rho = 1.0 / rho;

    for (int it = 0; it < nterms; ++it) {
        double c = terms[it].coef;
        if (c == 0.0) continue;
        KernelKind kind = terms[it].kind;
        double param = terms[it].param;
        normalize_kernel_term(kind, c, param);

        switch (kind) {
        case KernelKind::coulomb: {
            boys_core_integrals_table(T, nmax, F_buf, boys_grid_flat);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(c, F_buf[n], G_out[n]);
            }
            break;
        }
        case KernelKind::erf_coulomb: {
            const double w2 = param * param;
            if (!(w2 > 0.0)) break;
            const double theta2 = w2 / (w2 + rho);
            boys_core_integrals_table(theta2 * T, nmax, F_buf, boys_grid_flat);
            double power = c * std::sqrt(theta2);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(power, F_buf[n], G_out[n]);
                power *= theta2;
            }
            break;
        }
        case KernelKind::gaussian: {
            if (param == 0.0) {
                G_out[0] += (c * 0.5 * kSqrtPi) * std::sqrt(inv_rho);
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double x = param * inv_sum;
            double value = ((c * 0.5 * kSqrtPi) * rho) *
                           (inv_sum * std::sqrt(inv_sum)) * std::exp(-(T * x));
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] += value;
                value *= x;
            }
            break;
        }
        case KernelKind::gaussian_coulomb: {
            if (param == 0.0) {
                boys_core_integrals_table(T, nmax, F_buf, boys_grid_flat);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, F_buf[n], G_out[n]);
                }
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double x = param * inv_sum;
            const double y = rho * inv_sum;
            boys_core_integrals_table(T * y, nmax, F_buf, boys_grid_flat);
            double power = 1.0;
            for (int k = 0; k <= nmax; ++k) {
                Y_buf[k] = power * F_buf[k];
                power *= y;
            }
            const double pref = c * y * std::exp(-(T * x));
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(pref, Y_buf[0], G_out[n]);
                for (int k = 0; k < nmax - n; ++k) {
                    Y_buf[k] = std::fma(x, Y_buf[k], Y_buf[k + 1]);
                }
            }
            break;
        }
        case KernelKind::r2_gaussian: {
            if (param == 0.0) {
                const double pref = (c * 0.5 * kSqrtPi) * inv_rho * std::sqrt(inv_rho);
                G_out[0] = std::fma(pref, T + 1.5, G_out[0]);
                if (nmax >= 1) G_out[1] -= pref;
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double inv_sum2 = inv_sum * inv_sum;
            const double x = param * inv_sum;
            const double y = rho * inv_sum;
            const double pref = ((c * 0.5 * kSqrtPi) * rho) *
                                (inv_sum2 * std::sqrt(inv_sum)) * std::exp(-(T * x));
            const double linear = std::fma(y, T, 1.5);
            double xn = 1.0;
            double xm = 0.0;
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(pref, std::fma(xn, linear, -(xm * y)), G_out[n]);
                xm = static_cast<double>(n + 1) * xn;
                xn *= x;
            }
            break;
        }
        case KernelKind::delta: {
            if (T <= 750.0) {
                const double value = (c / (2.0 * kPi)) * rho * std::exp(-T);
                for (int n = 0; n <= nmax; ++n) G_out[n] += value;
            }
            break;
        }
        case KernelKind::r12: {
            boys_core_integrals_table(T, nmax, F_buf, boys_grid_flat);
            const double sc = (c * 0.5) * inv_rho;
            const double exp_mT = std::exp(-T);
            G_out[0] = std::fma(sc, std::fma(T + T + 1.0, F_buf[0], exp_mT), G_out[0]);
            for (int n = 1; n <= nmax; ++n) {
                G_out[n] = std::fma(sc, F_buf[n] - F_buf[n - 1], G_out[n]);
            }
            break;
        }
        case KernelKind::yukawa: {
            const double U = (0.25 * param * param) * inv_rho;
            if (std::isinf(U)) break;
            if (U == 0.0) {
                boys_core_integrals_table(T, nmax, F_buf, boys_grid_flat);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, F_buf[n], G_out[n]);
                }
            } else {
                yukawa_core_integrals_table<MaxOrder>(
                    T, U, nmax, erfcx_grid_flat, erfcx_asymp, gl28_x, gl28_w, Y_buf);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, Y_buf[n + 1], G_out[n]);
                }
            }
            break;
        }
        case KernelKind::slater: {
            const double U = (0.25 * param * param) * inv_rho;
            if (std::isinf(U)) break;
            if (U == 0.0) {
                G_out[0] += c * 0.5 * kSqrtPi * std::sqrt(inv_rho);
            } else {
                yukawa_core_integrals_table<MaxOrder>(
                    T, U, nmax, erfcx_grid_flat, erfcx_asymp, gl28_x, gl28_w, Y_buf);
                const double sc = (0.5 * c * param) * inv_rho;
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(sc, Y_buf[n] - Y_buf[n + 1], G_out[n]);
                }
            }
            break;
        }
        }
    }

    if (apply_hermite_rho_powers) {
        double fac = scale;
        const double neg2rho = -2.0 * rho;
        for (int n = 0; n <= nmax; ++n) {
            G_out[n] *= fac;
            fac *= neg2rho;
        }
    } else if (scale != 1.0) {
        for (int n = 0; n <= nmax; ++n) G_out[n] *= scale;
    }
}

// ---------------------------------------------------------------------------
// Compact 3D tetrahedral Hermite recurrences (ping-pong & in-place)
// ---------------------------------------------------------------------------
template <typename Table>
LIBAOINT_HOST_DEVICE inline double* eval_tetrahedral_hermite_r_scalar(
    int L,
    const Table& H,
    const double* __restrict__ G,
    const double* __restrict__ PQ,
    double* __restrict__ buf_a,
    double* __restrict__ buf_b) noexcept
{
    const double px = PQ[0], py = PQ[1], pz = PQ[2];
    if (L <= 0) {
        buf_a[0] = G[0];
        return buf_a;
    }
    if (L == 1) {
        const double g1 = G[1];
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        return buf_a;
    }
    if (L == 2) {
        const double g1 = G[1], g2 = G[2];
        const double pxg2 = px * g2, pyg2 = py * g2, pzg2 = pz * g2;
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        buf_a[4] = std::fma(px, pxg2, g1);
        buf_a[5] = px * pyg2;
        buf_a[6] = px * pzg2;
        buf_a[7] = std::fma(py, pyg2, g1);
        buf_a[8] = py * pzg2;
        buf_a[9] = std::fma(pz, pzg2, g1);
        return buf_a;
    }
    if (L == 3) {
        const double g1 = G[1], g2 = G[2], g3 = G[3];
        const double px2g3 = (px * px) * g3;
        const double py2g3 = (py * py) * g3;
        const double pz2g3 = (pz * pz) * g3;
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        buf_a[4] = std::fma(px, px * g2, g1);
        buf_a[5] = (px * py) * g2;
        buf_a[6] = (px * pz) * g2;
        buf_a[7] = std::fma(py, py * g2, g1);
        buf_a[8] = (py * pz) * g2;
        buf_a[9] = std::fma(pz, pz * g2, g1);
        buf_a[10] = px * std::fma(3.0, g2, px2g3);
        buf_a[11] = py * (px2g3 + g2);
        buf_a[12] = pz * (px2g3 + g2);
        buf_a[13] = px * (py2g3 + g2);
        buf_a[14] = (px * py * pz) * g3;
        buf_a[15] = px * (pz2g3 + g2);
        buf_a[16] = py * std::fma(3.0, g2, py2g3);
        buf_a[17] = pz * (py2g3 + g2);
        buf_a[18] = py * (pz2g3 + g2);
        buf_a[19] = pz * std::fma(3.0, g2, pz2g3);
        return buf_a;
    }

    double* cur = buf_a;
    double* nxt = buf_b;
    cur[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = G[m];
        const int n = num_tetrahedral_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const int ax = static_cast<int>(H.axis[h]);
            const double cf = H.coef[h];
            if (cf != 0.0) {
                nxt[h] = std::fma(PQ[ax], cur[H.lower1[h]], cf * cur[H.lower2[h]]);
            } else {
                nxt[h] = PQ[ax] * cur[H.lower1[h]];
            }
        }
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    return cur;
}

template <typename Table>
LIBAOINT_HOST_DEVICE inline void eval_tetrahedral_hermite_r_inplace_scalar(
    int L,
    const Table& H,
    const double* __restrict__ G,
    const double PQ[3],
    double* __restrict__ R) noexcept
{
    const double px = PQ[0], py = PQ[1], pz = PQ[2];
    if (L <= 0) {
        R[0] = G[0];
        return;
    }
    if (L == 1) {
        const double g1 = G[1];
        R[0] = G[0];
        R[1] = px * g1;
        R[2] = py * g1;
        R[3] = pz * g1;
        return;
    }
    if (L == 2) {
        const double g1 = G[1], g2 = G[2];
        const double pxg2 = px * g2, pyg2 = py * g2, pzg2 = pz * g2;
        R[0] = G[0];
        R[1] = px * g1;
        R[2] = py * g1;
        R[3] = pz * g1;
        R[4] = std::fma(px, pxg2, g1);
        R[5] = px * pyg2;
        R[6] = px * pzg2;
        R[7] = std::fma(py, pyg2, g1);
        R[8] = py * pzg2;
        R[9] = std::fma(pz, pzg2, g1);
        return;
    }

    R[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
        const int n = num_tetrahedral_hermite(L - m);
        for (int h = n - 1; h >= 1; --h) {
            const int ax = static_cast<int>(H.axis[h]);
            const double cf = H.coef[h];
            if (cf != 0.0) {
                R[h] = std::fma(PQ[ax], R[H.lower1[h]], cf * R[H.lower2[h]]);
            } else {
                R[h] = PQ[ax] * R[H.lower1[h]];
            }
        }
        R[0] = G[m];
    }
}

// ---------------------------------------------------------------------------
// 1-electron attenuated / Gaussian-charge Coulomb seed R^m_{000} (L <= 12)
// ---------------------------------------------------------------------------
LIBAOINT_HOST_DEVICE inline void eval_coulomb_1e_r000_table(
    int L,
    double zeta,
    const double pc[3],
    double mq,
    double charge_zeta,
    bool is_gauss,
    const RshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ r000) noexcept
{
    const double d2 = std::fma(pc[0], pc[0], std::fma(pc[1], pc[1], pc[2] * pc[2]));
    const double T = zeta * d2;
    double F[kBoysMaxM + 1]{};

    const double theta2 = rsh.has_lr ? (rsh.omega2 / (rsh.omega2 + zeta)) : 0.0;
    const bool with_erf = rsh.has_lr && (theta2 > 0.0);
    const bool with_full = rsh.has_full;

    if (!is_gauss) {
        if (with_full) {
            const double fac0 = mq * rsh.full_scale;
            if (T >= kBoysExactMidRangeTMax) {
                const double invT = 1.0 / T;
                const double step = (-zeta) * invT;
                double rm = fac0 * (0.5 * std::sqrt(kPi * invT));
                r000[0] = rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * static_cast<double>(2 * m + 1)) * step;
                    r000[m + 1] = rm;
                }
            } else {
                boys_func_exact_table(T, L, F, boys_grid_flat);
                double fac = fac0;
                const double neg2z = -2.0 * zeta;
                for (int m = 0; m <= L; ++m) {
                    r000[m] = fac * F[m];
                    fac *= neg2z;
                }
            }
        } else {
            for (int m = 0; m <= L; ++m) r000[m] = 0.0;
        }

        if (with_erf) {
            const double Te = theta2 * T;
            const double fac0 = mq * (rsh.erf_scale * std::sqrt(theta2));
            if (Te >= kBoysExactMidRangeTMax) {
                const double invTe = 1.0 / Te;
                const double step = (-zeta * theta2) * invTe;
                double rm = fac0 * (0.5 * std::sqrt(kPi * invTe));
                r000[0] += rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * static_cast<double>(2 * m + 1)) * step;
                    r000[m + 1] += rm;
                }
            } else {
                boys_func_exact_table(Te, L, F, boys_grid_flat);
                double fac = fac0;
                const double neg2z = -2.0 * zeta * theta2;
                for (int m = 0; m <= L; ++m) {
                    r000[m] = std::fma(fac, F[m], r000[m]);
                    fac *= neg2z;
                }
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) r000[m] = 0.0;
        const double tf2 = charge_zeta / (charge_zeta + zeta);
        const double stf = std::sqrt(tf2);
        const double tf_t = (tf2 > 0.0) ? (tf2 * T) : 0.0;

        if (with_full) {
            boys_func_exact_table(tf_t, L, F, boys_grid_flat);
            double fac = mq * (rsh.full_scale * stf);
            const double neg2z = (-2.0 * zeta) * tf2;
            for (int m = 0; m <= L; ++m) {
                r000[m] = std::fma(fac, F[m], r000[m]);
                fac *= neg2z;
            }
        }
        if (with_erf) {
            const double te2 = tf2 * (rsh.omega2 / (rsh.omega2 + zeta * tf2));
            const double ste = std::sqrt(te2);
            const double te_t = (te2 > 0.0) ? (te2 * T) : 0.0;
            boys_func_exact_table(te_t, L, F, boys_grid_flat);
            double fac = mq * (rsh.erf_scale * ste);
            const double neg2z = (-2.0 * zeta) * te2;
            for (int m = 0; m <= L; ++m) {
                r000[m] = std::fma(fac, F[m], r000[m]);
                fac *= neg2z;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 154-interval Clenshaw Rys quadrature roots & weights (`N` in 1..13)
// ---------------------------------------------------------------------------
LIBAOINT_HOST_DEVICE inline double clenshaw_table(
    const double* __restrict__ C, int len, double Y) noexcept
{
    if (len <= 0) return 0.0;
    if (len == 1) return 0.5 * ro_load(C);
    double bk1 = 0.0, bk2 = 0.0;
    const double Y2 = 2.0 * Y;
    for (int k = len - 1; k >= 1; --k) {
        const double bk = std::fma(Y2, bk1, ro_load(C + k) - bk2);
        bk2 = bk1;
        bk1 = bk;
    }
    return std::fma(Y, bk1, 0.5 * ro_load(C) - bk2);
}

LIBAOINT_HOST_DEVICE inline void rys_eval_single_root_table(
    int N,
    int alpha_zero_based,
    double T,
    const int* __restrict__ rys_tmax,
    const double* __restrict__ rys_m_over_tmax,
    const double* __restrict__ rys_r2_hermite,
    const double* __restrict__ rys_w_hermite,
    const int* __restrict__ rys_off_u,
    const int* __restrict__ rys_off_w,
    const double* __restrict__ rys_dat_u,
    const double* __restrict__ rys_dat_w,
    double& t2_out,
    double& w_out) noexcept
{
    const int row = N * kRysNMax + alpha_zero_based;
    const double Tmax = static_cast<double>(ro_load(rys_tmax + row));
    if (!(T < Tmax)) {
        if (std::isnan(T)) {
            t2_out = T;
            w_out = T;
            return;
        }
        const double inv_T = 1.0 / T;
        t2_out = ro_load(rys_r2_hermite + row) * inv_T;
        w_out = ro_load(rys_w_hermite + row) * std::sqrt(inv_T);
        return;
    }
    const double clamped_T = (T > 0.0) ? T : 0.0;
    const double scaled = clamped_T * ro_load(rys_m_over_tmax + row);
    int i = static_cast<int>(scaled) + 1;
    if (i < 1) i = 1;
    if (i > kRysMSub) i = kRysMSub;
    const double Y = 2.0 * scaled - static_cast<double>(2 * i - 1);

    const int off_idx = row * kRysOffRow + (i - 1);
    const int u_begin = ro_load(rys_off_u + off_idx);
    const int u_end = ro_load(rys_off_u + off_idx + 1);
    const int w_begin = ro_load(rys_off_w + off_idx);
    const int w_end = ro_load(rys_off_w + off_idx + 1);

    const double u = clenshaw_table(rys_dat_u + u_begin, u_end - u_begin, Y);
    const double w = clenshaw_table(rys_dat_w + w_begin, w_end - w_begin, Y);
    t2_out = u / (1.0 + u);
    w_out = w;
}

}  // namespace libaoint::engine::scalar_math
