// SPDX-License-Identifier: Apache-2.0
//
// Device-resident constant math tables and host/device mathematical evaluators:
//   - Boys function (`boys_func_exact_device`) across [0, 40), [40, 72), [72, inf)
//   - Overflow-safe 1-electron attenuated Coulomb seed (`eval_coulomb_1e_grid_r_device`)
//   - Rys quadrature roots & weights (`rys_roots_weights_device`, `fill_rys_rsh_roots_device`)
//   - Compact 3D tetrahedral Hermite recurrence (`eval_tetrahedral_hermite_r_device`)
//   - CCA Cartesian indexing and 1/2/4-axis `GpuAxisMode` transformations.

#pragma once

#include "cuda_common.cuh"
#include "gpu_table_bridge.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace libaoint::gpu::detail {

inline constexpr double kGpuPi = 3.14159265358979323846;
inline constexpr double kGpuSqrtPi = 1.772453850905516027298167483341145182798;
inline constexpr double kGpuTwoPi52 = 34.98683665524973;  // 2 * pi^2.5

inline constexpr int kGpuMaxL = 6;
inline constexpr int kGpuGeneralMaxL = 8;
inline constexpr int kGpuMaxHermiteOrder = 24;
inline constexpr int kGpuMaxHermiteTerms = 2925;  // (24 + 1)*(24 + 2)*(24 + 3)/6
inline constexpr int kGpuBoysMaxM = 15;
inline constexpr int kGpuBoysOrder = 7;
inline constexpr int kGpuBoysNGrid = 320;
inline constexpr double kGpuBoysInvDelta = 8.0;
inline constexpr double kGpuBoysTMax = 40.0;
inline constexpr double kGpuBoysExactMidTMax = 72.0;

inline constexpr double kGpuErfcxMaxX = 8.0;
inline constexpr double kGpuErfcxInvStep = 16.0;
inline constexpr int kGpuErfcxNGrid = 128;
inline constexpr int kGpuErfcxGridOrder = 7;
inline constexpr int kGpuErfcxAsympOrder = 8;

inline constexpr int kGpuRysNMax = 13;
inline constexpr int kGpuRysMSub = 154;
inline constexpr int kGpuRysOffRow = kGpuRysMSub + 1;

// Matches `libaoint::engine::ShellAxisMode` values 0..3.
enum class GpuAxisMode : std::uint8_t {
    uniform_cartesian = 0,
    xl_cartesian = 1,
    pure_standard = 2,
    pure_gaussian = 3,
};

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_ncart(int l) noexcept
{
    return (l + 1) * (l + 2) / 2;
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_axis_output_dim(int l, GpuAxisMode mode) noexcept
{
    if (l <= 0) return 1;
    if (mode == GpuAxisMode::pure_standard || mode == GpuAxisMode::pure_gaussian) {
        return 2 * l + 1;
    }
    return gpu_ncart(l);
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_num_hermite(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_tri_index(int n, int p, int q) noexcept
{
    return p * n - p * (p - 1) / 2 + (q - p);
}

struct GpuCcaComp {
    std::uint8_t lx;
    std::uint8_t ly;
    std::uint8_t lz;
};

LIBAOINT_GPU_HOST_DEVICE constexpr GpuCcaComp gpu_cca_component(int l, int idx) noexcept
{
    int pos = 0;
    for (int lx = l; lx >= 0; --lx) {
        const int rem = l - lx;
        const int row_len = rem + 1;
        if (idx < pos + row_len) {
            const int off = idx - pos;
            const int ly = rem - off;
            return {
                static_cast<std::uint8_t>(lx),
                static_cast<std::uint8_t>(ly),
                static_cast<std::uint8_t>(l - lx - ly),
            };
        }
        pos += row_len;
    }
    return {0, 0, 0};
}

// Pre-normalized range-separated Coulomb operator parameters:
//   full_scale / r + erf_scale * erf(sqrt(omega2) * r) / r
struct GpuRshParams {
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    bool has_full = true;
    bool has_lr = false;

    LIBAOINT_GPU_HOST_DEVICE static GpuRshParams from_scales(
        double full_s, double erf_s, double omega) noexcept
    {
        if (omega < 0.0) {
            omega = -omega;
            erf_s = -erf_s;
        }
        if (omega == 0.0) erf_s = 0.0;
        double w2 = omega * omega;
        if (!std::isfinite(w2)) {
            full_s += erf_s;
            erf_s = 0.0;
            w2 = 0.0;
        } else if (erf_s == 0.0) {
            w2 = 0.0;
        }
        GpuRshParams op{};
        op.full_scale = full_s;
        op.erf_scale = erf_s;
        op.omega2 = w2;
        op.has_full = (op.full_scale != 0.0);
        op.has_lr = (op.erf_scale != 0.0 && op.omega2 > 0.0);
        return op;
    }

    LIBAOINT_GPU_HOST_DEVICE bool is_zero() const noexcept
    {
        return !has_full && !has_lr;
    }
};

// Lightweight value struct of device pointers passed to CUDA kernels.
struct GpuMathTablesView {
    const double* boys_grid_cheb = nullptr;  // [320 * 16 * 8]
    const int* rys_tmax = nullptr;           // [182]
    const double* rys_m_over_tmax = nullptr; // [182]
    const double* rys_r2_hermite = nullptr;  // [182]
    const double* rys_w_hermite = nullptr;   // [182]
    const int* rys_off_u = nullptr;          // [28210]
    const int* rys_off_w = nullptr;          // [28210]
    const double* rys_dat_u = nullptr;
    const double* rys_dat_w = nullptr;
    const ::libaoint::detail::GpuFusedTransformTables* fused_xform = nullptr;
    const ::libaoint::detail::GpuHermiteTables12* hermite12 = nullptr;
    const ::libaoint::detail::GpuSpheMultipoleCsr* sphe_multipole_csr = nullptr;
    const ::libaoint::detail::GpuHermiteTables24* hermite24 = nullptr;
    const double* erfcx_grid_cheb = nullptr;  // [128 * 8]
    const double* erfcx_asymp_cheb = nullptr; // [9]
    const double* gl28_x = nullptr;           // [28]
    const double* gl28_w = nullptr;           // [28]
};

#if defined(__CUDACC__) || defined(__CUDA__) || defined(LIBAOINT_USE_CUDA_RUNTIME)
/// Returns a shared handle holding the device-resident math tables on `device_id`
/// (uploaded once per device and shared across `gpu::Workspace` instances).
std::shared_ptr<const GpuMathTablesView> acquire_device_math_tables(int device_id);
#endif

// ---------------------------------------------------------------------------
// Boys function F_m(T) (0 <= m <= max_m <= 15) in full IEEE double precision
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void boys_func_exact_device(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_cheb) noexcept
{
    if (!(T >= 1.0e-15)) {
        if (std::isnan(T)) {
            for (int m = 0; m <= max_m; ++m) F[m] = T;
            return;
        }
        for (int m = 0; m <= max_m; ++m) F[m] = 1.0 / static_cast<double>(2 * m + 1);
        return;
    }
    if (T >= kGpuBoysExactMidTMax) {
        F[0] = 0.5 * std::sqrt(kGpuPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = F[m] * static_cast<double>(2 * m + 1) * inv2T;
        }
        return;
    }
    if (T >= kGpuBoysTMax) {
        const double inv2T = 0.5 / T;
        const double exp_mT = std::exp(-T);
        F[0] = 0.5 * std::sqrt(kGpuPi / T);
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = std::fma(static_cast<double>(2 * m + 1), F[m], -exp_mT) * inv2T;
        }
        return;
    }
    const double scaled = T * kGpuBoysInvDelta;
    int ig = static_cast<int>(scaled);
    if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
    const double t = scaled - static_cast<double>(ig);
    const double* row_base = boys_grid_cheb + ig * ((kGpuBoysMaxM + 1) * (kGpuBoysOrder + 1));
    for (int m = 0; m <= max_m; ++m) {
        const double* c = row_base + m * (kGpuBoysOrder + 1);
        double s = gpu_ldg(c + 7);
        s = std::fma(t, s, gpu_ldg(c + 6));
        s = std::fma(t, s, gpu_ldg(c + 5));
        s = std::fma(t, s, gpu_ldg(c + 4));
        s = std::fma(t, s, gpu_ldg(c + 3));
        s = std::fma(t, s, gpu_ldg(c + 2));
        s = std::fma(t, s, gpu_ldg(c + 1));
        s = std::fma(t, s, gpu_ldg(c + 0));
        F[m] = s;
    }
}

// General Boys function F_m(T) for arbitrary 0 <= max_m <= 24 (uses Chebyshev
// table for max_m <= 15 and exact upward / downward recurrence for 16 <= max_m <= 24,
// matching `libaoint::engine::boys_core_integrals`).
LIBAOINT_GPU_HOST_DEVICE inline void boys_core_integrals_device(
    double T,
    int max_m,
    double* __restrict__ F,
    const double* __restrict__ boys_grid_cheb) noexcept
{
    if (max_m <= kGpuBoysMaxM) {
        boys_func_exact_device(T, max_m, F, boys_grid_cheb);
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
    if (T >= kGpuBoysExactMidTMax) {
        F[0] = 0.5 * std::sqrt(kGpuPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) {
            F[m + 1] = F[m] * static_cast<double>(2 * m + 1) * inv2T;
        }
        return;
    }
    const double expT = std::exp(-T);
    if (T > static_cast<double>(max_m) + 12.0) {
        const double st = std::sqrt(T);
#if defined(__CUDA_ARCH__)
        const double erf_st = ::erf(st);
#else
        const double erf_st = std::erf(st);
#endif
        F[0] = 0.5 * kGpuSqrtPi * erf_st / st;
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
    for (int k = 0; k < 256; ++k) {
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
// Compensated exponential, Chebyshev `erfcx`, Yukawa / Slater 3-regime core
// integrals, and unified 9-kind `eval_kernel_terms_core_device` (`nmax <= 24`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double gpu_ldexp_d(double x, int e) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::ldexp(x, e);
#else
    return std::ldexp(x, e);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_frexp_d(double x, int* e) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::frexp(x, e);
#else
    return std::frexp(x, e);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_rint_d(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::rint(x);
#else
    return std::rint(x);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_floor_d(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::floor(x);
#else
    return std::floor(x);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_hypot_d(double x, double y) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::hypot(x, y);
#else
    return std::hypot(x, y);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_erfc_d(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::erfc(x);
#else
    return std::erfc(x);
#endif
}

LIBAOINT_GPU_HOST_DEVICE inline double exp_compensated_device(
    double x_hi,
    double x_lo) noexcept
{
    if (!(x_hi > -745.2)) return std::isnan(x_hi) ? x_hi : 0.0;
    if (x_hi >= 709.782712893384) return 1.0 / 0.0;
    constexpr double kInvLn2 = 1.442695040888963407359924681001892137427;
    constexpr double kLn2Hi = 0.69314718055966295651160180568695068359375;
    constexpr double kLn2Lo = 2.8235290563031577122588448175013436025525e-13;
    const double n_d = gpu_rint_d(x_hi * kInvLn2);
    const double r = ((x_hi - n_d * kLn2Hi) + x_lo) - n_d * kLn2Lo;
    return gpu_ldexp_d(std::exp(r), static_cast<int>(n_d));
}

LIBAOINT_GPU_HOST_DEVICE inline double fast_erfcx_device(
    double x,
    const double* __restrict__ erfcx_grid_cheb,
    const double* __restrict__ erfcx_asymp_cheb) noexcept
{
    if (x >= 0.0 && x < kGpuErfcxMaxX) {
        const double scaled = x * kGpuErfcxInvStep;
        int ig = static_cast<int>(scaled);
        if (ig >= kGpuErfcxNGrid) ig = kGpuErfcxNGrid - 1;
        const double u = scaled - static_cast<double>(ig);
        const double* c = erfcx_grid_cheb + ig * (kGpuErfcxGridOrder + 1);
        double s = gpu_ldg(c + 7);
        s = std::fma(s, u, gpu_ldg(c + 6));
        s = std::fma(s, u, gpu_ldg(c + 5));
        s = std::fma(s, u, gpu_ldg(c + 4));
        s = std::fma(s, u, gpu_ldg(c + 3));
        s = std::fma(s, u, gpu_ldg(c + 2));
        s = std::fma(s, u, gpu_ldg(c + 1));
        s = std::fma(s, u, gpu_ldg(c + 0));
        return s;
    }
    if (!(x >= 0.0)) {
        return std::isnan(x) ? x : (std::exp(x * x) * gpu_erfc_d(x));
    }
    if (x > 1.0e150) return 0.0;
    const double inv_x = 1.0 / x;
    const double t = kGpuErfcxMaxX * inv_x;
    const double z = t * t;
    const double* c = erfcx_asymp_cheb;
    double s = gpu_ldg(c + 8);
    s = std::fma(s, z, gpu_ldg(c + 7));
    s = std::fma(s, z, gpu_ldg(c + 6));
    s = std::fma(s, z, gpu_ldg(c + 5));
    s = std::fma(s, z, gpu_ldg(c + 4));
    s = std::fma(s, z, gpu_ldg(c + 3));
    s = std::fma(s, z, gpu_ldg(c + 2));
    s = std::fma(s, z, gpu_ldg(c + 1));
    s = std::fma(s, z, gpu_ldg(c + 0));
    return s * inv_x;
}

LIBAOINT_GPU_HOST_DEVICE inline double pow_uint_device(double base, int exp) noexcept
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

LIBAOINT_GPU_HOST_DEVICE inline void solve_yukawa_bvp_device(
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
    if (T <= 30.0 && kmax <= 24) {
        const int t_int = static_cast<int>(T) + 1;
        const int k_start = (kmax > t_int) ? kmax : t_int;
        N = k_start + 22 + static_cast<int>(9.0 * std::sqrt(T));
    } else {
        double damping = 1.0;
        const double inv2T = 0.5 / T;
        const double ratio = std::sqrt(U / T);
        while (damping < 1.0e18 && N < kmax + 8192) {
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
    double Dk1 = gpu_ldexp_d(1.0, target_exp);
    double Bk1 = 0.0;

    for (int k = N; k > kmax; --k) {
        const double Dk = std::fma(static_cast<double>(2 * k + 1), Dk1, fourTU * Dk2);
        const double Bk = std::fma(expT, Dk1, twoT * Bk1);
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
        if (Dk1 > 1.0e230) {
            Dk2 = gpu_ldexp_d(Dk2, -256);
            Dk1 = gpu_ldexp_d(Dk1, -256);
            Bk1 = gpu_ldexp_d(Bk1, -256);
        }
    }

    int cur_exp = 0;
    (void)gpu_frexp_d(Dk1, &cur_exp);
    const int shift_exp = target_exp - cur_exp;
    if (shift_exp != 0) {
        Dk2 = gpu_ldexp_d(Dk2, shift_exp);
        Dk1 = gpu_ldexp_d(Dk1, shift_exp);
        Bk1 = gpu_ldexp_d(Bk1, shift_exp);
    }

    double D_keep[kGpuMaxHermiteOrder + 3];
    double B_keep[kGpuMaxHermiteOrder + 3];
    D_keep[kmax - k0 + 1] = Dk1;
    for (int k = kmax; k >= k0; --k) {
        const double Dk = std::fma(static_cast<double>(2 * k + 1), Dk1, fourTU * Dk2);
        const double Bk = std::fma(expT, Dk1, twoT * Bk1);
        D_keep[k - k0] = Dk;
        B_keep[k - k0] = Bk;
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
    }

    double gk = std::fma(-D_keep[1], twoU_lower, B_keep[0]) / D_keep[0];
    G[k0 + 1] = gk;
    for (int k = k0 + 1; k <= kmax; ++k) {
        const int idx = k - k0;
        gk = std::fma(-twoU * D_keep[idx + 1], gk, B_keep[idx]) / D_keep[idx];
        G[k + 1] = gk;
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void yukawa_quadrature_device(
    double T,
    double U,
    double expT,
    int K,
    const GpuMathTablesView& tables,
    double& GK,
    double& GK1) noexcept
{
    constexpr double cutoff = 46.0;
    const double Bq = (U - T + static_cast<double>(K)) - cutoff;
    const double disc = gpu_hypot_d(Bq, 2.0 * std::sqrt(U) * std::sqrt(cutoff));
    const double wmax = (Bq >= 0.0) ? (2.0 * cutoff / (Bq + disc))
                                    : ((-Bq + disc) / (2.0 * U));
    const double sq1w = std::sqrt(1.0 + wmax);
    const double raw_smax = wmax / (sq1w * (1.0 + sq1w));
    const double smax = (raw_smax < 0.999999999) ? raw_smax : 0.999999999;

    double acc0 = 0.0;
    double acc1 = 0.0;
    for (int i = 0; i < 28; ++i) {
        const double s = smax * gpu_ldg(tables.gl28_x + i);
        const double wv = gpu_ldg(tables.gl28_w + i);
        const double s2 = s * (2.0 - s);
        const double t2 = 1.0 - s2;
        const double q = (U * s2) / t2 - T * s2;
        const double ex = std::exp(-q);
        const double tk = pow_uint_device(t2, K);
        const double f = wv * (tk * ex);
        acc0 += f;
        acc1 = std::fma(f, t2, acc1);
    }
    const double scale = expT * smax;
    GK = scale * acc0;
    GK1 = scale * acc1;
}

// Evaluates `G[m + 1] = G_m(T, U)` for `m = -1 .. mmax` (`-1 <= mmax <= 24`,
// `T >= 0, U > 0`), matching `libaoint::engine::yukawa_core_integrals`.
LIBAOINT_GPU_HOST_DEVICE inline void yukawa_core_integrals_device(
    double T,
    double U,
    int mmax,
    const GpuMathTablesView& tables,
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
        E1 = expT * fast_erfcx_device(b - a, tables.erfcx_grid_cheb, tables.erfcx_asymp_cheb);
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
            exp_compensated_device(s_hi, (s_lo + p_lo) - corr),
            -expT * fast_erfcx_device(a - b, tables.erfcx_grid_cheb, tables.erfcx_asymp_cheb));
    }
    const double E2 =
        expT * fast_erfcx_device(a + b, tables.erfcx_grid_cheb, tables.erfcx_asymp_cheb);
    const double E_sum = E1 + E2;
    G[0] = (0.25 * kGpuSqrtPi / b) * E_sum;
    const double twoU_Gm1 = 0.5 * kGpuSqrtPi * b * E_sum;
    if (mmax < 0) return;

    if (T - U >= static_cast<double>(mmax) + 12.0) {
        G[1] = (0.25 * kGpuSqrtPi / a) * (E1 - E2);
        const double inv2T = 0.5 / T;
        if (mmax >= 1) G[2] = (G[1] + twoU_Gm1 - expT) * inv2T;
        for (int k = 1; k < mmax; ++k) {
            G[k + 2] =
                (static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * U * G[k] - expT) * inv2T;
        }
        return;
    }

    if (U - T <= 2.8) {
        solve_yukawa_bvp_device(T, U, expT, 0, twoU_Gm1, mmax, G);
        return;
    }

    const double k_est = gpu_floor_d(U - T - 0.5);
    const int K = (k_est >= static_cast<double>(mmax))
                      ? mmax
                      : ((k_est <= 0.0) ? 0 : static_cast<int>(k_est));
    double GK = 0.0;
    double GK1 = 0.0;
    yukawa_quadrature_device(T, U, expT, K, tables, GK, GK1);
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
        solve_yukawa_bvp_device(T, U, expT, K + 2, 2.0 * U * GK1, mmax, G);
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void normalize_gpu_kernel_term_device(
    ::libaoint::detail::GpuKernelKind& kind,
    double& coef,
    double& param) noexcept
{
    using ::libaoint::detail::GpuKernelKind;
    if (kind == GpuKernelKind::erf_coulomb) {
        if (param < 0.0) {
            param = -param;
            coef = -coef;
        }
        if (!std::isnan(param) && !std::isfinite(param * param)) {
            kind = GpuKernelKind::coulomb;
            param = 0.0;
        }
    } else if (kind == GpuKernelKind::yukawa && 0.25 * param * param == 0.0) {
        kind = GpuKernelKind::coulomb;
        param = 0.0;
    } else if (kind == GpuKernelKind::slater && 0.25 * param * param == 0.0) {
        kind = GpuKernelKind::gaussian;
        param = 0.0;
    }
}

// Unified device evaluator for all 9 `GpuKernelKind`s (`0 <= nmax <= 24`),
// scaling the resulting `G_out[0 .. nmax]` by `scale * (-2 * rho)^n` when
// `apply_hermite_rho_powers == true` (directly ready for `eval_tetrahedral_hermite_r*`).
LIBAOINT_GPU_HOST_DEVICE inline void eval_kernel_terms_core_device(
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double rho,
    double T,
    int nmax,
    double scale,
    bool apply_hermite_rho_powers,
    const GpuMathTablesView& tables,
    double* __restrict__ G_out) noexcept
{
    using ::libaoint::detail::GpuKernelKind;

    for (int n = 0; n <= nmax; ++n) G_out[n] = 0.0;
    if (nterms <= 0 || scale == 0.0) return;

    double F_buf[kGpuMaxHermiteOrder + 3];
    double Y_buf[kGpuMaxHermiteOrder + 3];
    const double inv_rho = 1.0 / rho;

    for (int it = 0; it < nterms; ++it) {
        double c = terms[it].coef;
        if (c == 0.0) continue;
        GpuKernelKind kind = terms[it].kind;
        double param = terms[it].param;
        normalize_gpu_kernel_term_device(kind, c, param);

        switch (kind) {
        case GpuKernelKind::coulomb: {
            boys_core_integrals_device(T, nmax, F_buf, tables.boys_grid_cheb);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(c, F_buf[n], G_out[n]);
            }
            break;
        }
        case GpuKernelKind::erf_coulomb: {
            const double w2 = param * param;
            if (!(w2 > 0.0)) break;
            const double theta2 = w2 / (w2 + rho);
            boys_core_integrals_device(theta2 * T, nmax, F_buf, tables.boys_grid_cheb);
            double power = c * std::sqrt(theta2);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = std::fma(power, F_buf[n], G_out[n]);
                power *= theta2;
            }
            break;
        }
        case GpuKernelKind::gaussian: {
            if (param == 0.0) {
                G_out[0] += (c * 0.5 * kGpuSqrtPi) * std::sqrt(inv_rho);
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double x = param * inv_sum;
            double value = ((c * 0.5 * kGpuSqrtPi) * rho) *
                           (inv_sum * std::sqrt(inv_sum)) * std::exp(-(T * x));
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] += value;
                value *= x;
            }
            break;
        }
        case GpuKernelKind::gaussian_coulomb: {
            if (param == 0.0) {
                boys_core_integrals_device(T, nmax, F_buf, tables.boys_grid_cheb);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, F_buf[n], G_out[n]);
                }
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double x = param * inv_sum;
            const double y = rho * inv_sum;
            boys_core_integrals_device(T * y, nmax, F_buf, tables.boys_grid_cheb);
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
        case GpuKernelKind::r2_gaussian: {
            if (param == 0.0) {
                const double pref = (c * 0.5 * kGpuSqrtPi) * inv_rho * std::sqrt(inv_rho);
                G_out[0] = std::fma(pref, T + 1.5, G_out[0]);
                if (nmax >= 1) G_out[1] -= pref;
                break;
            }
            const double sum = rho + param;
            const double inv_sum = 1.0 / sum;
            const double inv_sum2 = inv_sum * inv_sum;
            const double x = param * inv_sum;
            const double y = rho * inv_sum;
            const double pref = ((c * 0.5 * kGpuSqrtPi) * rho) *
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
        case GpuKernelKind::delta: {
            if (T <= 750.0) {
                const double value = (c / (2.0 * kGpuPi)) * rho * std::exp(-T);
                for (int n = 0; n <= nmax; ++n) G_out[n] += value;
            }
            break;
        }
        case GpuKernelKind::r12: {
            boys_core_integrals_device(T, nmax, F_buf, tables.boys_grid_cheb);
            const double sc = (c * 0.5) * inv_rho;
            const double exp_mT = std::exp(-T);
            G_out[0] = std::fma(sc, std::fma(T + T + 1.0, F_buf[0], exp_mT), G_out[0]);
            for (int n = 1; n <= nmax; ++n) {
                G_out[n] = std::fma(sc, F_buf[n] - F_buf[n - 1], G_out[n]);
            }
            break;
        }
        case GpuKernelKind::yukawa: {
            const double U = (0.25 * param * param) * inv_rho;
            if (std::isinf(U)) break;
            if (U == 0.0) {
                boys_core_integrals_device(T, nmax, F_buf, tables.boys_grid_cheb);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, F_buf[n], G_out[n]);
                }
            } else {
                yukawa_core_integrals_device(T, U, nmax, tables, Y_buf);
                for (int n = 0; n <= nmax; ++n) {
                    G_out[n] = std::fma(c, Y_buf[n + 1], G_out[n]);
                }
            }
            break;
        }
        case GpuKernelKind::slater: {
            const double U = (0.25 * param * param) * inv_rho;
            if (std::isinf(U)) break;
            if (U == 0.0) {
                G_out[0] += c * 0.5 * kGpuSqrtPi * std::sqrt(inv_rho);
            } else {
                yukawa_core_integrals_device(T, U, nmax, tables, Y_buf);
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

// In-place single-buffer tetrahedral Hermite recurrence (`0 <= L <= 24`)
// exploiting `H.lower1[h] < h` and `H.lower2[h] < h` by sweeping `h` downward.
LIBAOINT_GPU_HOST_DEVICE inline void eval_tetrahedral_hermite_r_inplace_serial_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables24& H,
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
        const int n = gpu_num_hermite(L - m);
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
// Compact 3D tetrahedral Hermite integrals R^0_{tuv} (t + u + v <= L <= 12)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* eval_tetrahedral_hermite_r_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables12& H,
    const double* __restrict__ G,
    const double PQ[3],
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
        const int n = gpu_num_hermite(L - m);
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

LIBAOINT_GPU_HOST_DEVICE inline const double* eval_coulomb_1e_grid_r_device(
    int L,
    double zeta,
    double wa,
    double wb,
    const double ac[3],
    const double bc[3],
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r_buf_a,
    double* __restrict__ r_buf_b) noexcept
{
    const double pc[3] = {
        std::fma(wa, ac[0], wb * bc[0]),
        std::fma(wa, ac[1], wb * bc[1]),
        std::fma(wa, ac[2], wb * bc[2]),
    };
    const double d2 = std::fma(pc[0], pc[0], std::fma(pc[1], pc[1], pc[2] * pc[2]));
    const double T = zeta * d2;

    const double theta2 = rsh.has_lr ? (rsh.omega2 / (rsh.omega2 + zeta)) : 0.0;
    const bool with_erf = rsh.has_lr && (theta2 > 0.0);
    const bool with_full = rsh.has_full;

    double r000[13]{};
    double F[kGpuBoysMaxM + 1]{};

    if (with_full) {
        const double fac0 = rsh.full_scale;
        if (T >= kGpuBoysExactMidTMax) {
            const double invT = 1.0 / T;
            const double step = (-zeta) * invT;
            double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invT));
            r000[0] = rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                r000[m + 1] = rm;
            }
        } else {
            boys_func_exact_device(T, L, F, tables.boys_grid_cheb);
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
        const double fac0 = rsh.erf_scale * std::sqrt(theta2);
        if (Te >= kGpuBoysExactMidTMax) {
            const double invTe = 1.0 / Te;
            const double step = (-zeta * theta2) * invTe;
            double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invTe));
            r000[0] += rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                r000[m + 1] += rm;
            }
        } else {
            boys_func_exact_device(Te, L, F, tables.boys_grid_cheb);
            double fac = fac0;
            const double neg2z = -2.0 * zeta * theta2;
            for (int m = 0; m <= L; ++m) {
                r000[m] = std::fma(fac, F[m], r000[m]);
                fac *= neg2z;
            }
        }
    }

    return eval_tetrahedral_hermite_r_device(L, *tables.hermite12, r000, pc, r_buf_a, r_buf_b);
}

// ---------------------------------------------------------------------------
// 1-electron point-charge & finite-Gaussian nuclear Coulomb seed R^m_{000}
// and 3D Hermite R^0_{tuv} (`mq = -charge`, matching `md_1e_coulomb_internal.hpp`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_coulomb_1e_charge_r000_device(
    int L,
    double zeta,
    const double pc[3],
    double mq,
    double charge_zeta,
    bool is_gauss,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r000) noexcept
{
    const double d2 = std::fma(pc[0], pc[0], std::fma(pc[1], pc[1], pc[2] * pc[2]));
    const double T = zeta * d2;
    double F[kGpuBoysMaxM + 1]{};

    const double theta2 = rsh.has_lr ? (rsh.omega2 / (rsh.omega2 + zeta)) : 0.0;
    const bool with_erf = rsh.has_lr && (theta2 > 0.0);
    const bool with_full = rsh.has_full;

    if (!is_gauss) {
        if (with_full) {
            const double fac0 = mq * rsh.full_scale;
            if (T >= kGpuBoysExactMidTMax) {
                const double invT = 1.0 / T;
                const double step = (-zeta) * invT;
                double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invT));
                r000[0] = rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * static_cast<double>(2 * m + 1)) * step;
                    r000[m + 1] = rm;
                }
            } else {
                boys_func_exact_device(T, L, F, tables.boys_grid_cheb);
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
            if (Te >= kGpuBoysExactMidTMax) {
                const double invTe = 1.0 / Te;
                const double step = (-zeta * theta2) * invTe;
                double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invTe));
                r000[0] += rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * static_cast<double>(2 * m + 1)) * step;
                    r000[m + 1] += rm;
                }
            } else {
                boys_func_exact_device(Te, L, F, tables.boys_grid_cheb);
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
            boys_func_exact_device(tf_t, L, F, tables.boys_grid_cheb);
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
            boys_func_exact_device(te_t, L, F, tables.boys_grid_cheb);
            double fac = mq * (rsh.erf_scale * ste);
            const double neg2z = (-2.0 * zeta) * te2;
            for (int m = 0; m <= L; ++m) {
                r000[m] = std::fma(fac, F[m], r000[m]);
                fac *= neg2z;
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline const double* eval_coulomb_1e_charge_r_device(
    int L,
    double zeta,
    double wa,
    double wb,
    const double A[3],
    const double B[3],
    const double C[3],
    double mq,
    double charge_zeta,
    bool is_gauss,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ r_buf_a,
    double* __restrict__ r_buf_b) noexcept
{
    const double pc[3] = {
        std::fma(wa, A[0] - C[0], wb * (B[0] - C[0])),
        std::fma(wa, A[1] - C[1], wb * (B[1] - C[1])),
        std::fma(wa, A[2] - C[2], wb * (B[2] - C[2])),
    };
    double r000[13]{};
    eval_coulomb_1e_charge_r000_device(
        L, zeta, pc, mq, charge_zeta, is_gauss, rsh, tables, r000);
    return eval_tetrahedral_hermite_r_device(L, *tables.hermite12, r000, pc, r_buf_a, r_buf_b);
}

// ---------------------------------------------------------------------------
// Rys quadrature roots & weights (`N` in 1..13) via 154-interval Clenshaw
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double clenshaw_device(
    const double* __restrict__ C, int len, double Y) noexcept
{
    if (len <= 0) return 0.0;
    if (len == 1) return 0.5 * gpu_ldg(C);
    double bk1 = 0.0, bk2 = 0.0;
    const double Y2 = 2.0 * Y;
    for (int k = len - 1; k >= 1; --k) {
        const double bk = std::fma(Y2, bk1, gpu_ldg(C + k) - bk2);
        bk2 = bk1;
        bk1 = bk;
    }
    return std::fma(Y, bk1, 0.5 * gpu_ldg(C) - bk2);
}

LIBAOINT_GPU_HOST_DEVICE inline void rys_eval_single_root_device(
    int N,
    int alpha_zero_based,
    double T,
    const GpuMathTablesView& tables,
    double& t2_out,
    double& w_out) noexcept
{
    const int row = N * kGpuRysNMax + alpha_zero_based;
    const double Tmax = static_cast<double>(gpu_ldg(tables.rys_tmax + row));
    if (!(T < Tmax)) {
        if (std::isnan(T)) {
            t2_out = T;
            w_out = T;
            return;
        }
        const double inv_T = 1.0 / T;
        t2_out = gpu_ldg(tables.rys_r2_hermite + row) * inv_T;
        w_out = gpu_ldg(tables.rys_w_hermite + row) * std::sqrt(inv_T);
        return;
    }
    const double clamped_T = (T > 0.0) ? T : 0.0;
    const double scaled = clamped_T * gpu_ldg(tables.rys_m_over_tmax + row);
    int i = static_cast<int>(scaled) + 1;
    if (i < 1) i = 1;
    if (i > kGpuRysMSub) i = kGpuRysMSub;
    const double Y = 2.0 * scaled - static_cast<double>(2 * i - 1);

    const int off_idx = row * kGpuRysOffRow + (i - 1);
    const int u_begin = gpu_ldg(tables.rys_off_u + off_idx);
    const int u_end = gpu_ldg(tables.rys_off_u + off_idx + 1);
    const int w_begin = gpu_ldg(tables.rys_off_w + off_idx);
    const int w_end = gpu_ldg(tables.rys_off_w + off_idx + 1);

    const double u = clenshaw_device(tables.rys_dat_u + u_begin, u_end - u_begin, Y);
    const double w = clenshaw_device(tables.rys_dat_w + w_begin, w_end - w_begin, Y);
    t2_out = u / (1.0 + u);
    w_out = w;
}

LIBAOINT_GPU_HOST_DEVICE inline void rys_roots_weights_device(
    int N,
    double T,
    const GpuMathTablesView& tables,
    double* __restrict__ t2_out,
    double* __restrict__ w_out) noexcept
{
    for (int a = 0; a < N; ++a) {
        rys_eval_single_root_device(N, a, T, tables, t2_out[a], w_out[a]);
    }
}

LIBAOINT_GPU_HOST_DEVICE inline int fill_rys_rsh_roots_device(
    int nroots,
    double T,
    double rho,
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (rsh.has_full) {
        rys_roots_weights_device(nroots, T, tables, t2_out + total, prefW_out + total);
        const double fp = rsh.full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        rys_roots_weights_device(nroots, theta2 * T, tables, t2_out + total, prefW_out + total);
        const double lp = rsh.erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

// ---------------------------------------------------------------------------
// Single-axis `xl_cartesian` -> `GpuAxisMode` transformation helper
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void transform_xl_axis_serial_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_in * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int i = 0; i < total; ++i) dst[i] = src[i];
            }
        } else {
            for (int i = 0; i < total; ++i) dst[i] = scale * src[i];
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int o = 0; o < outer; ++o) {
            for (int c = 0; c < dim_in; ++c) {
                const double sc = scale * corr[c];
                const int base = (o * dim_in + c) * inner;
                for (int in = 0; in < inner; ++in) {
                    dst[base + in] = sc * src[base + in];
                }
            }
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int o = 0; o < outer; ++o) {
        const double* s_blk = src + o * dim_in * inner;
        double* d_blk = dst + o * dim_out * inner;
        for (int r = 0; r < dim_out; ++r) {
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            double* d_row = d_blk + r * inner;
            for (int in = 0; in < inner; ++in) {
                double sum = 0.0;
                for (int p = p0; p < p1; ++p) {
                    sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
                }
                d_row[in] = scale * sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Transposed single-axis `GpuAxisMode` (`dim_out`) -> `xl_cartesian` (`dim_in`)
// transformation helper (`dst = scale * (I_outer (x) T^T (x) I_inner) * src`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void transform_xl_axis_transpose_serial_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_cart = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_cart * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int i = 0; i < total; ++i) dst[i] = src[i];
            }
        } else {
            for (int i = 0; i < total; ++i) dst[i] = scale * src[i];
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int o = 0; o < outer; ++o) {
            for (int c = 0; c < dim_cart; ++c) {
                const double sc = scale * corr[c];
                const int base = (o * dim_cart + c) * inner;
                for (int in = 0; in < inner; ++in) {
                    dst[base + in] = sc * src[base + in];
                }
            }
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int o = 0; o < outer; ++o) {
        const double* s_blk = src + o * dim_out * inner;
        double* d_blk = dst + o * dim_cart * inner;
        for (int idx = 0; idx < dim_cart * inner; ++idx) {
            d_blk[idx] = 0.0;
        }
        for (int r = 0; r < dim_out; ++r) {
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            const double* s_row = s_blk + r * inner;
            for (int p = p0; p < p1; ++p) {
                const double sv = scale * csr.vals[p];
                double* d_col = d_blk + csr.cols[p] * inner;
                for (int in = 0; in < inner; ++in) {
                    d_col[in] = std::fma(sv, s_row[in], d_col[in]);
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
