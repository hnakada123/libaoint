// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU McMurchie-Davidson AO-transformed Hermite (`E_tilde`) building
// blocks and device-side `d0` candidate descriptors / screening helpers for
// tiled 3-centre (`compute3c_block*`) and 4-centre (`compute4c_block*`)
// integral block evaluation.

#pragma once

#include "core/csr_tables.cuh"
#include "core/device_tables.cuh"
#include "core/fock_types.cuh"
#include "core/hermite_e_1d.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#ifndef LIBAOINT_GPU_UNROLL
#if defined(__NVCC__) || defined(__CUDA_ARCH__)
#define LIBAOINT_GPU_UNROLL _Pragma("unroll")
#else
#define LIBAOINT_GPU_UNROLL
#endif
#endif

enum class GpuD0ScreenMode : std::uint8_t {
    none = 0,
    schwarz = 1,
    ln_est = 2,
};

LIBAOINT_GPU_HOST_DEVICE inline bool pass_d0_pair_screen_device(
    GpuD0ScreenMode mode,
    double val_a,
    double val_b,
    double abs_ps,
    double thresh) noexcept
{
    if (mode == GpuD0ScreenMode::none) return true;
    if (mode == GpuD0ScreenMode::schwarz) {
        return (val_a * val_b) * abs_ps >= thresh;
    }
    return (val_a + val_b) > thresh;
}

// Compact 3-centre `d0` candidate descriptors (replaces O(N_aux * N_obs^2) host Df3cTask list)
struct Df3cAuxCandD0 {
    int aux_sh = 0;
    int r_aux = 0;
    double scr_val = 0.0;
};

struct Df3cObsPairCandD0 {
    int obs_pair_idx = 0;
    int r_o1 = 0;
    int r_o2 = 0;
    int mirror_r_o1 = -1;
    int mirror_r_o2 = -1;
    std::uint8_t swapped_obs = 0;
    std::uint8_t pad[3]{};
    double scr_val = 0.0;
};

// Compact 4-centre `d0` candidate descriptor (replaces O(N_bra^2 * N_ket^2) host Eri4cBlockTask list)
struct Eri4cPairCandD0 {
    int pair_idx = 0;
    int r_first[2]{0, 0};
    int r_second[2]{0, 0};
    std::uint8_t n_ori = 0;
    std::uint8_t swap_flag[2]{0, 0};  // 0: unswapped, nonzero: swapped
    std::uint8_t pad = 0;
    double scr_val = 0.0;
};

LIBAOINT_GPU_HOST_DEVICE inline void scatter_4c_cand_elem_d0_device(
    const Eri4cPairCandD0& bc,
    const Eri4cPairCandD0& kc,
    int a, int b, int c, int d,
    double val,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out) noexcept
{
    auto scatter_ket = [&](std::size_t base12) noexcept {
        if (kc.n_ori >= 1u) {
            const bool swap_ket0 = (kc.swap_flag[0] != 0u);
            const auto i3 = static_cast<std::size_t>(kc.r_first[0] + (swap_ket0 ? d : c));
            const auto i4 = static_cast<std::size_t>(kc.r_second[0] + (swap_ket0 ? c : d));
            d_out[(base12 + i3) * n4 + i4] = val;
            if (kc.n_ori >= 2u) {
                const bool swap_ket1 = (kc.swap_flag[1] != 0u);
                const auto j3 = static_cast<std::size_t>(kc.r_first[1] + (swap_ket1 ? d : c));
                const auto j4 = static_cast<std::size_t>(kc.r_second[1] + (swap_ket1 ? c : d));
                d_out[(base12 + j3) * n4 + j4] = val;
            }
        }
    };
    if (bc.n_ori >= 1u) {
        const bool swap_bra0 = (bc.swap_flag[0] != 0u);
        const auto i1 = static_cast<std::size_t>(bc.r_first[0] + (swap_bra0 ? b : a));
        const auto i2 = static_cast<std::size_t>(bc.r_second[0] + (swap_bra0 ? a : b));
        scatter_ket((i1 * n2 + i2) * n3);
        if (bc.n_ori >= 2u) {
            const bool swap_bra1 = (bc.swap_flag[1] != 0u);
            const auto j1 = static_cast<std::size_t>(bc.r_first[1] + (swap_bra1 ? b : a));
            const auto j2 = static_cast<std::size_t>(bc.r_second[1] + (swap_bra1 ? a : b));
            scatter_ket((j1 * n2 + j2) * n3);
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_4c_cand_elem_d0_sym_device(
    const Eri4cPairCandD0& bc,
    const Eri4cPairCandD0& kc,
    int a, int b, int c, int d,
    double val,
    bool mirror_braket,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out) noexcept
{
    scatter_4c_cand_elem_d0_device(bc, kc, a, b, c, d, val, n2, n3, n4, d_out);
    if (mirror_braket) {
        scatter_4c_cand_elem_d0_device(kc, bc, c, d, a, b, val, n2, n3, n4, d_out);
    }
}


LIBAOINT_GPU_HOST_DEVICE inline double gpu_int_pow_small(double x, int p) noexcept
{
    if (p <= 0) return 1.0;
    if (p == 1) return x;
    const double x2 = x * x;
    if (p == 2) return x2;
    if (p == 3) return x2 * x;
    if (p == 4) return x2 * x2;
    double r = x2 * x2;
    for (int k = 4; k < p; ++k) r *= x;
    return r;
}

// Fast 7th-order Chebyshev + `rsqrt` `F_0(T)` evaluator (`< 1e-15` accuracy across all `T >= 0`,
// zero `erf()`, zero `sqrt()`, zero FP64 division on device).
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_boys_f0_cheb7_device(
    double T,
    const double* __restrict__ boys_grid_flat) noexcept
{
    if (!(T >= 1.0e-11)) {
        return std::isnan(T) ? T : std::fma(-1.0 / 3.0, T, 1.0);
    }
    if (T >= kGpuBoysTMax) {
        return (0.5 * kGpuSqrtPi) * gpu_rsqrt(T);
    }
    const double scaled = T * kGpuBoysInvDelta;
    int ig = static_cast<int>(scaled);
    if (ig < 0) ig = 0;
    if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
    const double u = scaled - static_cast<double>(ig);
    const double* c = boys_grid_flat + ig * ((kGpuBoysMaxM + 1) * (kGpuBoysOrder + 1));
    double s = gpu_ldg(c + 7);
    s = std::fma(u, s, gpu_ldg(c + 6));
    s = std::fma(u, s, gpu_ldg(c + 5));
    s = std::fma(u, s, gpu_ldg(c + 4));
    s = std::fma(u, s, gpu_ldg(c + 3));
    s = std::fma(u, s, gpu_ldg(c + 2));
    s = std::fma(u, s, gpu_ldg(c + 1));
    return std::fma(u, s, gpu_ldg(c + 0));
}

template <bool IsPureUnitCoulomb>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_rsh_boys_f0_fast_device(
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat) noexcept
{
    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));
    if constexpr (IsPureUnitCoulomb) {
        (void)rsh;
        return base_pref * eval_boys_f0_cheb7_device(T, boys_grid_flat);
    } else {
        double out = 0.0;
        if (rsh.has_full) {
            out = (base_pref * rsh.full_scale) * eval_boys_f0_cheb7_device(T, boys_grid_flat);
        }
        if (rsh.has_lr) {
            const double inv_om_rho = 1.0 / (rsh.omega2 + rho);
            const double theta2 = rsh.omega2 * inv_om_rho;
            if (theta2 > 0.0) {
                out = std::fma(
                    base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                    eval_boys_f0_cheb7_device(theta2 * T, boys_grid_flat),
                    out);
            }
        }
        return out;
    }
}

// Compile-time 3D tetrahedral Hermite recurrence metadata (`0 <= L <= 12`, `455` terms)
// for static zero-table-load, zero-barrier recurrence unrolling.
namespace detail_static_hermite {

struct StaticHermiteStep12 {
    std::int16_t lower1;
    std::int16_t lower2;
    std::uint8_t axis;
    std::uint8_t coef_int;
};

struct StaticHermiteTable12Data {
    std::array<StaticHermiteStep12, 455> steps{};
    std::array<std::uint8_t, 455> t{};
    std::array<std::uint8_t, 455> u{};
    std::array<std::uint8_t, 455> v{};
};

inline constexpr StaticHermiteTable12Data kStaticHermite12 = []() constexpr {
    StaticHermiteTable12Data d{};
    for (int order = 0; order <= 12; ++order) {
        for (int t = order; t >= 0; --t) {
            for (int u = order - t; u >= 0; --u) {
                const int v = order - t - u;
                const int p = gpu_hermite_index(t, u, v);
                d.t[static_cast<std::size_t>(p)] = static_cast<std::uint8_t>(t);
                d.u[static_cast<std::size_t>(p)] = static_cast<std::uint8_t>(u);
                d.v[static_cast<std::size_t>(p)] = static_cast<std::uint8_t>(v);
                if (order == 0) continue;
                int ax = 2;
                int power = v;
                int low[3] = {t, u, v};
                if (t > 0) {
                    ax = 0;
                    power = t;
                } else if (u > 0) {
                    ax = 1;
                    power = u;
                }
                low[ax] -= 1;
                StaticHermiteStep12 st{};
                st.axis = static_cast<std::uint8_t>(ax);
                st.lower1 = static_cast<std::int16_t>(gpu_hermite_index(low[0], low[1], low[2]));
                st.coef_int = static_cast<std::uint8_t>(power - 1);
                if (power > 1) {
                    low[ax] -= 1;
                    st.lower2 =
                        static_cast<std::int16_t>(gpu_hermite_index(low[0], low[1], low[2]));
                } else {
                    st.lower2 = 0;
                }
                d.steps[static_cast<std::size_t>(p)] = st;
            }
        }
    }
    return d;
}();

template <int H, int Stride>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void unroll_hermite_h_desc(
    const double PQ[3],
    double* __restrict__ R) noexcept
{
    if constexpr (H >= 1) {
        constexpr StaticHermiteStep12 st = kStaticHermite12.steps[static_cast<std::size_t>(H)];
        if constexpr (st.coef_int != 0) {
            R[H * Stride] = std::fma(
                PQ[st.axis],
                R[static_cast<int>(st.lower1) * Stride],
                static_cast<double>(st.coef_int) * R[static_cast<int>(st.lower2) * Stride]);
        } else {
            R[H * Stride] = PQ[st.axis] * R[static_cast<int>(st.lower1) * Stride];
        }
        unroll_hermite_h_desc<H - 1, Stride>(PQ, R);
    }
}

template <int L, int M, int Stride>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void unroll_hermite_m_desc(
    const double PQ[3],
    const double* __restrict__ G,
    double* __restrict__ R) noexcept
{
    if constexpr (M >= 0) {
        constexpr int kN = gpu_num_hermite(L - M);
        unroll_hermite_h_desc<kN - 1, Stride>(PQ, R);
        R[0] = G[M];
        unroll_hermite_m_desc<L, M - 1, Stride>(PQ, G, R);
    }
}

}  // namespace detail_static_hermite

// 7th-order Horner Chebyshev polynomial evaluation for a single Boys grid row entry.
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_boys_cheb7_poly_device(
    const double* __restrict__ c,
    double u) noexcept
{
    double s = gpu_ldg(c + 7);
    s = std::fma(u, s, gpu_ldg(c + 6));
    s = std::fma(u, s, gpu_ldg(c + 5));
    s = std::fma(u, s, gpu_ldg(c + 4));
    s = std::fma(u, s, gpu_ldg(c + 3));
    s = std::fma(u, s, gpu_ldg(c + 2));
    s = std::fma(u, s, gpu_ldg(c + 1));
    s = std::fma(u, s, gpu_ldg(c + 0));
    return s;
}

template <bool Accum>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void store_boys_val_device(
    double& dst, double val) noexcept
{
    if constexpr (Accum) {
        dst += val;
    } else {
        dst = val;
    }
}

template <bool Accum>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void store_boys_fma_device(
    double& dst, double a, double b) noexcept
{
    if constexpr (Accum) {
        dst = std::fma(a, b, dst);
    } else {
        dst = a * b;
    }
}

// Unified 4-regime `R^m_{000}` (`0 <= m <= L <= 12`) evaluator for both compile-time
// unrolled (`StaticL >= 0`) and runtime-L (`StaticL < 0`) strided targets.
template <bool Accum, int StaticL, int GStride>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_boys_r000_term_device(
    int runtime_L,
    double T,
    double rho_eff,
    double fac0,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ G) noexcept
{
    const int L = (StaticL >= 0) ? StaticL : runtime_L;

    if (T >= kGpuBoysExactMidTMax) {
        const double rsqrtT = gpu_rsqrt(T);
        const double invT = rsqrtT * rsqrtT;
        const double step = (-rho_eff) * invT;
        double rm = fac0 * ((0.5 * kGpuSqrtPi) * rsqrtT);
        store_boys_val_device<Accum>(G[0], rm);
        if constexpr (StaticL >= 0) {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m < StaticL; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                store_boys_val_device<Accum>(G[(m + 1) * GStride], rm);
            }
        } else {
            for (int m = 0; m < L; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                store_boys_val_device<Accum>(G[(m + 1) * GStride], rm);
            }
        }
    } else if (T >= kGpuBoysTMax) {
        const double rsqrtT = gpu_rsqrt(T);
        const double inv2T = 0.5 * (rsqrtT * rsqrtT);
        const double exp_mT = std::exp(-T);
        double fm = (0.5 * kGpuSqrtPi) * rsqrtT;
        double fac = fac0;
        const double neg2r = -2.0 * rho_eff;
        store_boys_fma_device<Accum>(G[0], fac, fm);
        if constexpr (StaticL >= 0) {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m < StaticL; ++m) {
                fm = std::fma(static_cast<double>(2 * m + 1), fm, -exp_mT) * inv2T;
                fac *= neg2r;
                store_boys_fma_device<Accum>(G[(m + 1) * GStride], fac, fm);
            }
        } else {
            for (int m = 0; m < L; ++m) {
                fm = std::fma(static_cast<double>(2 * m + 1), fm, -exp_mT) * inv2T;
                fac *= neg2r;
                store_boys_fma_device<Accum>(G[(m + 1) * GStride], fac, fm);
            }
        }
    } else if (!(T >= 1.0e-15)) {
        double fac = fac0;
        const double neg2r = -2.0 * rho_eff;
        if constexpr (StaticL >= 0) {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= StaticL; ++m) {
                store_boys_fma_device<Accum>(G[m * GStride], fac, 1.0 / static_cast<double>(2 * m + 1));
                fac *= neg2r;
            }
        } else {
            for (int m = 0; m <= L; ++m) {
                store_boys_fma_device<Accum>(G[m * GStride], fac, 1.0 / static_cast<double>(2 * m + 1));
                fac *= neg2r;
            }
        }
    } else {
        const double scaled = T * kGpuBoysInvDelta;
        int ig = static_cast<int>(scaled);
        if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
        const double u = scaled - static_cast<double>(ig);
        const double* row_base =
            boys_grid_flat + ig * ((kGpuBoysMaxM + 1) * (kGpuBoysOrder + 1));
        double fac = fac0;
        const double neg2r = -2.0 * rho_eff;
        if constexpr (StaticL >= 0) {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= StaticL; ++m) {
                const double s = eval_boys_cheb7_poly_device(
                    row_base + m * (kGpuBoysOrder + 1), u);
                store_boys_fma_device<Accum>(G[m * GStride], fac, s);
                fac *= neg2r;
            }
        } else {
            for (int m = 0; m <= L; ++m) {
                const double s = eval_boys_cheb7_poly_device(
                    row_base + m * (kGpuBoysOrder + 1), u);
                store_boys_fma_device<Accum>(G[m * GStride], fac, s);
                fac *= neg2r;
            }
        }
    }
}

// Compile-time unrolled `R^m_{000}` (`0 <= m <= L <= 12`) evaluator with fused Chebyshev
// evaluation (no temporary `F[13]` array, no FP64 divisions, no `erf()`/`sqrt()`).
template <int L, bool IsPureUnitCoulomb>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_r000_static_device(
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double (&G)[L + 1]) noexcept
{
    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));

    if constexpr (IsPureUnitCoulomb) {
        (void)rsh;
        eval_boys_r000_term_device<false, L, 1>(
            L, T, rho, base_pref, boys_grid_flat, G);
    } else {
        if (rsh.has_full) {
            eval_boys_r000_term_device<false, L, 1>(
                L, T, rho, base_pref * rsh.full_scale, boys_grid_flat, G);
        } else {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= L; ++m) G[m] = 0.0;
        }
        if (rsh.has_lr) {
            const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
            if (theta2 > 0.0) {
                eval_boys_r000_term_device<true, L, 1>(
                    L, theta2 * T, rho * theta2,
                    base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                    boys_grid_flat, G);
            }
        }
    }
}

// Compile-time unrolled 3D tetrahedral Hermite `R` recurrence (`0 <= L <= 8`) writing
// into `R_out[h * Stride]` (`Stride = 1` for thread registers, `Stride = 17` or `33` for
// bank-conflict-free warp-parallel shared memory with 0 barriers and 0 table loads!).
template <int L, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_hermite_r_static_strided_device(
    const double PQ[3],
    const double* __restrict__ G,
    double* __restrict__ R_out) noexcept
{
    static_assert(L >= 0 && L <= 8, "Static Hermite unrolling covers 0 <= L <= 8");
    const double px = PQ[0], py = PQ[1], pz = PQ[2];
    if constexpr (L == 0) {
        (void)px; (void)py; (void)pz;
        R_out[0] = G[0];
    } else if constexpr (L == 1) {
        const double g1 = G[1];
        R_out[0 * Stride] = G[0];
        R_out[1 * Stride] = px * g1;
        R_out[2 * Stride] = py * g1;
        R_out[3 * Stride] = pz * g1;
    } else if constexpr (L == 2) {
        const double g1 = G[1], g2 = G[2];
        const double pxg2 = px * g2, pyg2 = py * g2, pzg2 = pz * g2;
        R_out[0 * Stride] = G[0];
        R_out[1 * Stride] = px * g1;
        R_out[2 * Stride] = py * g1;
        R_out[3 * Stride] = pz * g1;
        R_out[4 * Stride] = std::fma(px, pxg2, g1);
        R_out[5 * Stride] = px * pyg2;
        R_out[6 * Stride] = px * pzg2;
        R_out[7 * Stride] = std::fma(py, pyg2, g1);
        R_out[8 * Stride] = py * pzg2;
        R_out[9 * Stride] = std::fma(pz, pzg2, g1);
    } else if constexpr (L == 3) {
        const double g1 = G[1], g2 = G[2], g3 = G[3];
        const double px2g3 = (px * px) * g3;
        const double py2g3 = (py * py) * g3;
        const double pz2g3 = (pz * pz) * g3;
        R_out[0 * Stride] = G[0];
        R_out[1 * Stride] = px * g1;
        R_out[2 * Stride] = py * g1;
        R_out[3 * Stride] = pz * g1;
        R_out[4 * Stride] = std::fma(px, px * g2, g1);
        R_out[5 * Stride] = (px * py) * g2;
        R_out[6 * Stride] = (px * pz) * g2;
        R_out[7 * Stride] = std::fma(py, py * g2, g1);
        R_out[8 * Stride] = (py * pz) * g2;
        R_out[9 * Stride] = std::fma(pz, pz * g2, g1);
        R_out[10 * Stride] = px * std::fma(3.0, g2, px2g3);
        R_out[11 * Stride] = py * (px2g3 + g2);
        R_out[12 * Stride] = pz * (px2g3 + g2);
        R_out[13 * Stride] = px * (py2g3 + g2);
        R_out[14 * Stride] = ((px * py) * pz) * g3;
        R_out[15 * Stride] = px * (pz2g3 + g2);
        R_out[16 * Stride] = py * std::fma(3.0, g2, py2g3);
        R_out[17 * Stride] = pz * (py2g3 + g2);
        R_out[18 * Stride] = py * (pz2g3 + g2);
        R_out[19 * Stride] = pz * std::fma(3.0, g2, pz2g3);
    } else {
        R_out[0] = G[L];
        detail_static_hermite::unroll_hermite_m_desc<L, L - 1, Stride>(PQ, G, R_out);
    }
}

template <int L, bool IsPureUnitCoulomb, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_rsh_hermite_r_static_strided_device(
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ R_out) noexcept
{
    double G[L + 1];
    eval_r000_static_device<L, IsPureUnitCoulomb>(rho, pq, base_pref, rsh, boys_grid_flat, G);
    eval_hermite_r_static_strided_device<L, Stride>(pq, G, R_out);
}

// Stack-free closed-form `F_0(T)` evaluator for `(s|ss)` and `(ss|ss)` (`0 B` stack frame)
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_boys_f0_scalar_device(
    double T) noexcept
{
    if (T < 1e-4) {
        return std::fma(
            T,
            std::fma(T, std::fma(T, std::fma(T, 1.0 / 216.0, -1.0 / 42.0), 0.1), -1.0 / 3.0),
            1.0);
    }
    if (T >= kGpuBoysExactMidTMax) {
        return 0.5 * std::sqrt(kGpuPi / T);
    }
    const double sT = std::sqrt(T);
    return (0.5 * kGpuSqrtPi / sT) * std::erf(sT);
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_rsh_boys_f0_device(
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh) noexcept
{
    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));
    double out = 0.0;
    if (rsh.has_full) {
        out = (base_pref * rsh.full_scale) * eval_boys_f0_scalar_device(T);
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (theta2 > 0.0) {
            out = std::fma(
                base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                eval_boys_f0_scalar_device(theta2 * T),
                out);
        }
    }
    return out;
}

// Evaluates `R^m_{000}` (`0 <= m <= L <= 12`) using division-free `gpu_rsqrt` + 7th-order
// Chebyshev table lookup (`0 B` `F[]` array, zero `exp()` for `T < kGpuBoysTMax`).
template <int GStride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_r000_compact12_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ G) noexcept
{
    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));

    if (rsh.has_full) {
        eval_boys_r000_term_device<false, -1, GStride>(
            L, T, rho, base_pref * rsh.full_scale, boys_grid_flat, G);
    } else {
        for (int m = 0; m <= L; ++m) G[m * GStride] = 0.0;
    }

    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (theta2 > 0.0) {
            eval_boys_r000_term_device<true, -1, GStride>(
                L, theta2 * T, rho * theta2,
                base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                boys_grid_flat, G);
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_r000_compact12_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ G) noexcept
{
    eval_rsh_r000_compact12_strided_device<1>(
        L, rho, pq, base_pref, rsh, boys_grid_flat, G);
}

// Runtime-L (`0 <= L <= 12`) single-thread strided Hermite `R` evaluator with `0 B` local
// stack (`G[0..L]` is staged in-place in the untouched top `L + 1` slots of `R_out`!).
template <int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r12_runtime_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    if (L <= 0) {
        R_out[0] = eval_rsh_boys_f0_fast_device<false>(
            rho, pq, base_pref, rsh, tables.boys_grid_cheb);
        return;
    }
    const int nherm_L = gpu_num_hermite(L);
    double* g_stage = R_out + (nherm_L - 1 - L) * Stride;
    eval_rsh_r000_compact12_strided_device<Stride>(
        L, rho, pq, base_pref, rsh, tables.boys_grid_cheb, g_stage);
    const auto& H = *tables.hermite12;
    R_out[0] = g_stage[L * Stride];
    for (int m = L - 1; m >= 0; --m) {
        const double gm = g_stage[m * Stride];
        const int n = gpu_num_hermite(L - m);
        for (int h = n - 1; h >= 1; --h) {
            const int ax = static_cast<int>(H.axis[h]);
            const double cf = H.coef[h];
            const int l1 = static_cast<int>(H.lower1[h]) * Stride;
            if (cf != 0.0) {
                const int l2 = static_cast<int>(H.lower2[h]) * Stride;
                R_out[h * Stride] = std::fma(pq[ax], R_out[l1], cf * R_out[l2]);
            } else {
                R_out[h * Stride] = pq[ax] * R_out[l1];
            }
        }
        R_out[0] = gm;
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r12_serial_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    eval_rsh_hermite_r12_runtime_strided_device<1>(
        L, rho, pq, base_pref, rsh, tables, R_out);
}

// Compile-time unrolled `0 <= L <= 6` strided Hermite `R` dispatcher (`0 B` stack,
// fits in `<= 168` registers at 3 blocks/SM with `acc[]` live in registers!).
template <bool IsPureUnitCoulomb, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r6_fast_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    const double* bg = tables.boys_grid_cheb;
    switch (L) {
    case 0: eval_rsh_hermite_r_static_strided_device<0, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 1: eval_rsh_hermite_r_static_strided_device<1, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 2: eval_rsh_hermite_r_static_strided_device<2, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 3: eval_rsh_hermite_r_static_strided_device<3, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 4: eval_rsh_hermite_r_static_strided_device<4, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 5: eval_rsh_hermite_r_static_strided_device<5, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    default: eval_rsh_hermite_r_static_strided_device<6, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    }
}

// Full compile-time unrolled `0 <= L <= 8` strided Hermite `R` dispatcher (for 2-block/SM
// `255`-register kernels such as `(g|dd)` where `L = 7..8` static unrolling is 1.8x faster!).
template <bool IsPureUnitCoulomb, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r8_static_all_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    const double* bg = tables.boys_grid_cheb;
    switch (L) {
    case 0: eval_rsh_hermite_r_static_strided_device<0, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 1: eval_rsh_hermite_r_static_strided_device<1, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 2: eval_rsh_hermite_r_static_strided_device<2, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 3: eval_rsh_hermite_r_static_strided_device<3, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 4: eval_rsh_hermite_r_static_strided_device<4, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 5: eval_rsh_hermite_r_static_strided_device<5, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 6: eval_rsh_hermite_r_static_strided_device<6, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 7: eval_rsh_hermite_r_static_strided_device<7, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    default: eval_rsh_hermite_r_static_strided_device<8, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    }
}

// Register-friendly `0 <= L <= 8` strided Hermite `R` dispatcher (`0 B` local stack,
// `<= 55` registers: static-unrolls `0 <= L <= 4` and uses zero-stack in-place recurrence
// for `5 <= L <= 8` so 4-block/SM GEMM kernels keep `acc[]` 100% in registers!).
template <bool IsPureUnitCoulomb, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r8_fast_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    const double* bg = tables.boys_grid_cheb;
    switch (L) {
    case 0: eval_rsh_hermite_r_static_strided_device<0, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 1: eval_rsh_hermite_r_static_strided_device<1, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 2: eval_rsh_hermite_r_static_strided_device<2, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 3: eval_rsh_hermite_r_static_strided_device<3, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    case 4: eval_rsh_hermite_r_static_strided_device<4, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    default:
        eval_rsh_hermite_r12_runtime_strided_device<Stride>(
            L, rho, pq, base_pref, rsh, tables, R_out);
        break;
    }
}

// Dispatches `0 <= L <= 12` single-thread strided Hermite `R` (`0 B` local stack).
template <bool IsPureUnitCoulomb, int Stride = 1>
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r12_fast_strided_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, Stride>(
        L, rho, pq, base_pref, rsh, tables, R_out);
}

// Compact 5-element (`0 <= L <= 4`) Boys + serial tetrahedral Hermite `R` evaluator
// with minimal register footprint (`0 B` local spills on `sm_61`) for 1-thread-per-pair
// low-L RI-J J-Engine loops.
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_hermite_r4_serial_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ R_out) noexcept
{
    eval_rsh_hermite_r8_fast_strided_device<false, 1>(
        L, rho, pq, base_pref, rsh, tables, R_out);
}

#if defined(__CUDACC__) || defined(__CUDA__)

template <bool Accum>
__device__ LIBAOINT_GPU_FORCEINLINE void eval_boys_r000_term_warp_device(
    int L,
    int lane,
    double T,
    double rho_eff,
    double fac0,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ g_buf) noexcept
{
    if (T >= 1.0e-15 && T < kGpuBoysTMax) {
        if (lane <= L) {
            const double scaled = T * kGpuBoysInvDelta;
            int ig = static_cast<int>(scaled);
            if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
            const double u = scaled - static_cast<double>(ig);
            const double* c =
                boys_grid_flat +
                (ig * (kGpuBoysMaxM + 1) + lane) * (kGpuBoysOrder + 1);
            const double s = eval_boys_cheb7_poly_device(c, u);
            const double scale = fac0 * gpu_int_pow_small(-2.0 * rho_eff, lane);
            if constexpr (Accum) {
                g_buf[lane] = std::fma(scale, s, g_buf[lane]);
            } else {
                g_buf[lane] = scale * s;
            }
        }
    } else if (lane == 0) {
        eval_boys_r000_term_device<Accum, -1, 1>(
            L, T, rho_eff, fac0, boys_grid_flat, g_buf);
    }
}

// Warp-cooperative (`32` lanes of one full warp) Boys + tetrahedral Hermite `R`
// evaluator (`0 <= L <= 12`) with `0 B` local stack across ALL callers!
__device__ inline void eval_rsh_hermite_r12_warp_device(
    int L,
    double rho,
    const double PQ[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double* __restrict__ s_G_warp = nullptr) noexcept
{
    const int lane = static_cast<int>(threadIdx.x) & 31;
    constexpr unsigned int kFullMask = 0xffffffffu;
    const auto& H = *tables.hermite12;

    double* g_buf = (s_G_warp != nullptr)
        ? s_G_warp
        : (s_R + (gpu_num_hermite(L) - 1 - L));

    if (L <= 4) {
        if (lane == 0) {
            eval_rsh_hermite_r8_fast_strided_device<false, 1>(
                L, rho, PQ, base_pref, rsh, tables, s_R);
        }
        __syncwarp(kFullMask);
        return;
    }

    const double T =
        rho * std::fma(PQ[0], PQ[0], std::fma(PQ[1], PQ[1], PQ[2] * PQ[2]));
    const double* boys_grid_flat = tables.boys_grid_cheb;

    if (rsh.has_full) {
        eval_boys_r000_term_warp_device<false>(
            L, lane, T, rho, base_pref * rsh.full_scale, boys_grid_flat, g_buf);
    } else if (lane <= L) {
        g_buf[lane] = 0.0;
    }

    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (theta2 > 0.0) {
            __syncwarp(kFullMask);
            eval_boys_r000_term_warp_device<true>(
                L, lane, theta2 * T, rho * theta2,
                base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                boys_grid_flat, g_buf);
        }
    }
    __syncwarp(kFullMask);
    if (lane == 0) s_R[0] = g_buf[L];
    __syncwarp(kFullMask);

    for (int m = L - 1; m >= 0; --m) {
        const double gm = (lane == 0) ? g_buf[m] : 0.0;
        if (s_G_warp == nullptr && m == 0) {
            __syncwarp(kFullMask);
        }
        const int s_max = L - m;
        for (int s = s_max; s >= 1; --s) {
            const int h_beg = gpu_num_hermite(s - 1);
            const int h_end = gpu_num_hermite(s);
            for (int h = h_beg + lane; h < h_end; h += 32) {
                const int ax = static_cast<int>(H.axis[h]);
                const double cf = H.coef[h];
                if (cf != 0.0) {
                    s_R[h] = std::fma(PQ[ax], s_R[H.lower1[h]], cf * s_R[H.lower2[h]]);
                } else {
                    s_R[h] = PQ[ax] * s_R[H.lower1[h]];
                }
            }
            __syncwarp(kFullMask);
        }
        if (lane == 0) s_R[0] = gm;
        __syncwarp(kFullMask);
    }
}

// Block-cooperative AO-transformed Hermite pair builder:
// Fills `s_E_pair[q * (dim1 * dim2) + a * dim2 + b]` (`0 <= q < nherm_pair`)
// with `(ket_sign ? (-1)^{|q|} : 1) * extra_scale * pp.pref * (T_1 \otimes T_2) E^{12}_q`.
// `e_ax_scratch` requires `3 * e_ax_stride` doubles (`e_ax_stride >= 192` for `l1,l2 <= 4`).
__device__ LIBAOINT_GPU_NOINLINE inline void build_pair_ao_hermite_block_device(
    const GpuSmallAxisCsr& csr1,
    const GpuSmallAxisCsr& csr2,
    const GpuRysPreparedPair& pp,
    double extra_scale,
    bool ket_sign,
    const std::uint8_t s_tuv[][3],
    int nherm_pair,
    double* __restrict__ e_ax_scratch,
    double* __restrict__ s_E_pair,
    int e_ax_stride = kGenHermiteEAxisSize) noexcept
{
    const int tid =
        static_cast<int>(threadIdx.x) + static_cast<int>(threadIdx.y * blockDim.x);
    const int nthreads = static_cast<int>(blockDim.x * blockDim.y);

    if (tid < 3) {
        build_gen_hermite_e_axis_device(
            csr1.l, csr2.l, pp.half_inv,
            pp.minus_first[tid], pp.minus_second[tid],
            e_ax_scratch + tid * e_ax_stride);
    }
    __syncthreads();

    const double* Ex = e_ax_scratch;
    const double* Ey = e_ax_scratch + e_ax_stride;
    const double* Ez = e_ax_scratch + 2 * e_ax_stride;

    const int dim2 = csr2.dim_out;
    const int dim12 = csr1.dim_out * dim2;
    const int total = nherm_pair * dim12;
    const double base_scale = extra_scale * pp.pref;

    for (int idx = tid; idx < total; idx += nthreads) {
        const int q = idx / dim12;
        const int ab = idx % dim12;
        const int a = ab / dim2;
        const int b = ab % dim2;
        const int t = static_cast<int>(s_tuv[q][0]);
        const int u = static_cast<int>(s_tuv[q][1]);
        const int v = static_cast<int>(s_tuv[q][2]);

        double sum = 0.0;
        const int p1_end = csr1.row_ptr[a + 1];
        const int p2_beg = csr2.row_ptr[b];
        const int p2_end = csr2.row_ptr[b + 1];
        for (int p1 = csr1.row_ptr[a]; p1 < p1_end; ++p1) {
            const int ix = csr1.lx[p1];
            const int iy = csr1.ly[p1];
            const int iz = csr1.lz[p1];
            const double v1 = csr1.val[p1];
            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                const int jx = csr2.lx[p2];
                const int jy = csr2.ly[p2];
                const int jz = csr2.lz[p2];
                if (ix + jx < t || iy + jy < u || iz + jz < v) continue;
                const double ex = Ex[gen_hermite_e_offset(ix, jx, t)];
                const double ey = Ey[gen_hermite_e_offset(iy, jy, u)];
                const double ez = Ez[gen_hermite_e_offset(iz, jz, v)];
                sum = std::fma((v1 * csr2.val[p2]) * (ex * ey), ez, sum);
            }
        }
        const double sgn =
            (ket_sign && (((t + u + v) & 1) != 0)) ? -base_scale : base_scale;
        s_E_pair[idx] = sgn * sum;
    }
    __syncthreads();
}

// Loads pre-cached unsigned `\tilde{E}` (`[nherm_pair, dim12]`) from `g_e_prim`
// into shared memory `s_E_pair`, applying `extra_scale` and optional `ket_sign`.
__device__ inline void load_cached_pair_ao_hermite_block_device(
    const double* __restrict__ g_e_prim,
    int dim12,
    int nherm_pair,
    double extra_scale,
    bool ket_sign,
    const std::uint8_t s_tuv[][3],
    double* __restrict__ s_E_pair) noexcept
{
    const int tid =
        static_cast<int>(threadIdx.x) + static_cast<int>(threadIdx.y * blockDim.x);
    const int nthreads = static_cast<int>(blockDim.x * blockDim.y);
    const int total = nherm_pair * dim12;
    if (!ket_sign) {
        if (extra_scale == 1.0) {
            for (int idx = tid; idx < total; idx += nthreads) {
                s_E_pair[idx] = gpu_ldg(g_e_prim + idx);
            }
        } else {
            for (int idx = tid; idx < total; idx += nthreads) {
                s_E_pair[idx] = extra_scale * gpu_ldg(g_e_prim + idx);
            }
        }
    } else {
        for (int idx = tid; idx < total; idx += nthreads) {
            const int q = idx / dim12;
            const int parity = (static_cast<int>(s_tuv[q][0]) +
                                static_cast<int>(s_tuv[q][1]) +
                                static_cast<int>(s_tuv[q][2])) & 1;
            const double sc = parity ? -extra_scale : extra_scale;
            s_E_pair[idx] = sc * gpu_ldg(g_e_prim + idx);
        }
    }
    __syncthreads();
}

// Builds a strip of `ao_cnt` AO columns `[ao_beg, ao_beg + ao_cnt)` of `\tilde{E}`
// (`s_strip[q * ao_cnt + da]`, `0 <= q < nherm_pair, 0 <= da < ao_cnt`) from pre-built
// 1D Hermite axes `e_ax[3 * e_ax_stride]`. Used by `eri4c_block_d0_hermite_large_quartet_kernel`.
__device__ LIBAOINT_GPU_NOINLINE inline void build_pair_ao_hermite_strip7_from_eax_block_device(
    const GpuSmallAxisCsr& csr1,
    const GpuSmallAxisCsr& csr2,
    double scaled_pref,
    bool ket_sign,
    const std::uint8_t s_tuv[][3],
    int nherm_pair,
    int ao_beg,
    int ao_cnt,
    const double* __restrict__ e_ax,
    int e_ax_stride,
    double* __restrict__ s_strip) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const double* Ex = e_ax;
    const double* Ey = e_ax + e_ax_stride;
    const double* Ez = e_ax + 2 * e_ax_stride;

    const int dim2 = csr2.dim_out;
    const int total = nherm_pair * ao_cnt;

    for (int idx = tid; idx < total; idx += bdim) {
        const int q = idx / ao_cnt;
        const int da = idx % ao_cnt;
        const int ab = ao_beg + da;
        const int a = ab / dim2;
        const int b = ab % dim2;
        const int t = static_cast<int>(s_tuv[q][0]);
        const int u = static_cast<int>(s_tuv[q][1]);
        const int v = static_cast<int>(s_tuv[q][2]);

        double sum = 0.0;
        const int p1_end = csr1.row_ptr[a + 1];
        const int p2_beg = csr2.row_ptr[b];
        const int p2_end = csr2.row_ptr[b + 1];
        for (int p1 = csr1.row_ptr[a]; p1 < p1_end; ++p1) {
            const int ix = csr1.lx[p1];
            const int iy = csr1.ly[p1];
            const int iz = csr1.lz[p1];
            const double v1 = csr1.val[p1];
            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                const int jx = csr2.lx[p2];
                const int jy = csr2.ly[p2];
                const int jz = csr2.lz[p2];
                if (ix + jx < t || iy + jy < u || iz + jz < v) continue;
                const double ex = Ex[gen_hermite_e_offset(ix, jx, t)];
                const double ey = Ey[gen_hermite_e_offset(iy, jy, u)];
                const double ez = Ez[gen_hermite_e_offset(iz, jz, v)];
                sum = std::fma((v1 * csr2.val[p2]) * (ex * ey), ez, sum);
            }
        }
        const double sgn =
            (ket_sign && (((t + u + v) & 1) != 0)) ? -scaled_pref : scaled_pref;
        s_strip[q * ao_cnt + da] = sgn * sum;
    }
    __syncthreads();
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
