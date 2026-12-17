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
inline constexpr double kGpuTwoPi52 = 34.98683665524973;  // 2 * pi^2.5

inline constexpr int kGpuMaxL = 6;
inline constexpr int kGpuGeneralMaxL = 8;
inline constexpr int kGpuBoysMaxM = 15;
inline constexpr int kGpuBoysOrder = 7;
inline constexpr int kGpuBoysNGrid = 320;
inline constexpr double kGpuBoysInvDelta = 8.0;
inline constexpr double kGpuBoysTMax = 40.0;
inline constexpr double kGpuBoysExactMidTMax = 72.0;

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
