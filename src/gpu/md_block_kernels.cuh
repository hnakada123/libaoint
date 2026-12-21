// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU McMurchie-Davidson AO-transformed Hermite (`E_tilde`) building
// blocks and device-side `d0` candidate descriptors / screening helpers for
// tiled 3-centre (`compute3c_block*`) and 4-centre (`compute4c_block*`)
// integral block evaluation.

#pragma once

#include "device_tables.cuh"
#include "fock_types.cuh"
#include "general_2body_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#if defined(__NVCC__) || defined(__CUDA_ARCH__)
#define LIBAOINT_GPU_UNROLL _Pragma("unroll")
#else
#define LIBAOINT_GPU_UNROLL
#endif

#if defined(__NVCC__) || defined(__CUDA_ARCH__)
#define LIBAOINT_GPU_NOINLINE __noinline__
#else
#define LIBAOINT_GPU_NOINLINE
#endif

// For `0 <= i <= 4, 0 <= j <= 4, 0 <= t <= 8`, `gen_hermite_e_offset(4, 4, 8) == 188 < 192`.
inline constexpr int kSmallHermiteEAxisStride4 = 192;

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

// Compact shared-memory CSR representation of a single shell axis transform
// `xl_cartesian -> GpuAxisMode` for `0 <= l <= 4` (`dim_out <= 15`, `nnz <= 48`).
struct GpuSmallAxisCsr {
    int l = 0;
    int dim_out = 1;
    int nnz = 1;
    std::uint8_t row_ptr[16]{};
    std::uint8_t lx[48]{};
    std::uint8_t ly[48]{};
    std::uint8_t lz[48]{};
    double val[48]{};
};

// Compact shared-memory sparse 1-centre auxiliary AO-Hermite table `\hat{E}^{(l_P, mode_P)}`
// at unit `half_inv = 1` (`0 <= l_P <= 4`, `dim_out <= 15`, `nnz <= 64`).
struct GpuAuxSparseEHat {
    int l = 0;
    int dim_out = 1;
    int nnz = 1;
    int pure_top_only = 1;
    std::uint8_t row_ptr[16]{};
    std::uint8_t t1[64]{};
    std::uint8_t u1[64]{};
    std::uint8_t v1[64]{};
    std::uint8_t sigma_pow[64]{};
    double val[64]{};
};

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_NOINLINE inline void init_small_axis_csr_serial_device(
    int l,
    GpuAxisMode mode,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    GpuSmallAxisCsr& out) noexcept
{
    out.l = l;
    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = 1.0;
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        const double* corr = ftab.corr[l].data();
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = corr[r];
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    out.dim_out = csr.dim_out;
    out.nnz = csr.nnz;
    for (int r = 0; r <= csr.dim_out; ++r) {
        out.row_ptr[r] = static_cast<std::uint8_t>(csr.row_ptr[static_cast<std::size_t>(r)]);
    }
    for (int p = 0; p < csr.nnz; ++p) {
        const int col = csr.cols[static_cast<std::size_t>(p)];
        const GpuCcaComp c = gpu_cca_component(l, col);
        out.lx[p] = c.lx;
        out.ly[p] = c.ly;
        out.lz[p] = c.lz;
        out.val[p] = csr.vals[static_cast<std::size_t>(p)];
    }
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_NOINLINE inline void init_aux_sparse_ehat_serial_device(
    const GpuSmallAxisCsr& csr,
    double* __restrict__ e1d_scratch,
    GpuAuxSparseEHat& out) noexcept
{
    const int l = csr.l;
    out.l = l;
    out.dim_out = csr.dim_out;
    build_gen_hermite_e_axis_device(l, 0, /*half_inv=*/1.0, 0.0, 0.0, e1d_scratch);

    int pos = 0;
    int top_only = 1;
    for (int a = 0; a < csr.dim_out; ++a) {
        out.row_ptr[a] = static_cast<std::uint8_t>(pos);
        const int p0 = csr.row_ptr[a];
        const int p1 = csr.row_ptr[a + 1];
        for (int ord = l; ord >= 0; ord -= 2) {
            const auto spow = static_cast<std::uint8_t>((l + ord) >> 1);
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    double sum = 0.0;
                    for (int p = p0; p < p1; ++p) {
                        const int ix = csr.lx[p];
                        const int iy = csr.ly[p];
                        const int iz = csr.lz[p];
                        if (ix < t || iy < u || iz < v) continue;
                        const double ex = e1d_scratch[gen_hermite_e_offset(ix, 0, t)];
                        const double ey = e1d_scratch[gen_hermite_e_offset(iy, 0, u)];
                        const double ez = e1d_scratch[gen_hermite_e_offset(iz, 0, v)];
                        sum = std::fma(csr.val[p] * ex, ey * ez, sum);
                    }
                    if (std::abs(sum) > 1e-14 && pos < 64) {
                        out.t1[pos] = static_cast<std::uint8_t>(t);
                        out.u1[pos] = static_cast<std::uint8_t>(u);
                        out.v1[pos] = static_cast<std::uint8_t>(v);
                        out.sigma_pow[pos] = spow;
                        out.val[pos] = sum;
                        if (ord != l) top_only = 0;
                        ++pos;
                    }
                }
            }
        }
    }
    out.row_ptr[csr.dim_out] = static_cast<std::uint8_t>(pos);
    out.nnz = pos;
    out.pure_top_only = top_only;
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

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double gpu_rsqrt(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::rsqrt(x);
#else
    return 1.0 / std::sqrt(x);
#endif
}

// Closed-form `O(1)` 3D tetrahedral Hermite flat index matching `TetrahedralHermiteTables::index[t][u][v]`
// (`0 <= t, u, v` with `s = t + u + v`) without touching global/L1 table memory.
LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_hermite_index(int t, int u, int v) noexcept
{
    const int s = t + u + v;
    const int uv = u + v;
    return (s * (s + 1) * (s + 2)) / 6 + ((uv * (uv + 1)) >> 1) + v;
}

// Fast 7th-order Chebyshev + `rsqrt` `F_0(T)` evaluator (`< 1e-15` accuracy across all `T >= 0`,
// zero `erf()`, zero `sqrt()`, zero FP64 division on device).
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double eval_boys_f0_cheb7_device(
    double T,
    const double* __restrict__ boys_grid_flat) noexcept
{
    if (T < 1.0e-11) {
        return std::fma(-1.0 / 3.0, T, 1.0);
    }
    if (T >= kGpuBoysTMax) {
        return (0.5 * kGpuSqrtPi) * gpu_rsqrt(T);
    }
    const double scaled = T * kGpuBoysInvDelta;
    int ig = static_cast<int>(scaled);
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

// Compile-time unrolled Stage-1 Hermite contraction dot product `sum_{q=0..Q} R(Q-P)_{p+q} * E_in[q, ai]`
// with `(-1)^{|p|}` parity applied at compile time so `R` is only ever indexed by compile-time constants!
template <int P, int Q>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double unroll_stage1_q_desc(
    const double* __restrict__ R,
    const double* __restrict__ e_in_ai,
    int dim_in) noexcept
{
    constexpr int kHPQ = gpu_hermite_index(
        static_cast<int>(kStaticHermite12.t[P]) + static_cast<int>(kStaticHermite12.t[Q]),
        static_cast<int>(kStaticHermite12.u[P]) + static_cast<int>(kStaticHermite12.u[Q]),
        static_cast<int>(kStaticHermite12.v[P]) + static_cast<int>(kStaticHermite12.v[Q]));
    if constexpr (Q == 0) {
        return R[kHPQ] * e_in_ai[0];
    } else {
        return std::fma(
            R[kHPQ],
            e_in_ai[Q * dim_in],
            unroll_stage1_q_desc<P, Q - 1>(R, e_in_ai, dim_in));
    }
}

template <int P>
LIBAOINT_GPU_HOST_DEVICE constexpr double static_hermite_parity_sign() noexcept
{
    constexpr int kOrd =
        static_cast<int>(kStaticHermite12.t[P]) +
        static_cast<int>(kStaticHermite12.u[P]) +
        static_cast<int>(kStaticHermite12.v[P]);
    return ((kOrd & 1) != 0) ? -1.0 : 1.0;
}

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

    auto eval_full_branch = [&](double fac0) noexcept {
        if (T >= kGpuBoysExactMidTMax) {
            const double rsqrtT = gpu_rsqrt(T);
            const double invT = rsqrtT * rsqrtT;
            const double step = (-rho) * invT;
            double rm = fac0 * ((0.5 * kGpuSqrtPi) * rsqrtT);
            G[0] = rm;
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m < L; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                G[m + 1] = rm;
            }
        } else if (T >= kGpuBoysTMax) {
            const double rsqrtT = gpu_rsqrt(T);
            const double inv2T = 0.5 * (rsqrtT * rsqrtT);
            const double exp_mT = std::exp(-T);
            double fm = (0.5 * kGpuSqrtPi) * rsqrtT;
            double fac = fac0;
            const double neg2r = -2.0 * rho;
            G[0] = fac * fm;
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m < L; ++m) {
                fm = std::fma(static_cast<double>(2 * m + 1), fm, -exp_mT) * inv2T;
                fac *= neg2r;
                G[m + 1] = fac * fm;
            }
        } else if (!(T >= 1.0e-15)) {
            double fac = fac0;
            const double neg2r = -2.0 * rho;
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= L; ++m) {
                G[m] = fac * (1.0 / static_cast<double>(2 * m + 1));
                fac *= neg2r;
            }
        } else {
            const double scaled = T * kGpuBoysInvDelta;
            int ig = static_cast<int>(scaled);
            if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
            const double u = scaled - static_cast<double>(ig);
            const double* row_base =
                boys_grid_flat + ig * ((kGpuBoysMaxM + 1) * (kGpuBoysOrder + 1));
            double fac = fac0;
            const double neg2r = -2.0 * rho;
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= L; ++m) {
                const double* c = row_base + m * (kGpuBoysOrder + 1);
                double s = gpu_ldg(c + 7);
                s = std::fma(u, s, gpu_ldg(c + 6));
                s = std::fma(u, s, gpu_ldg(c + 5));
                s = std::fma(u, s, gpu_ldg(c + 4));
                s = std::fma(u, s, gpu_ldg(c + 3));
                s = std::fma(u, s, gpu_ldg(c + 2));
                s = std::fma(u, s, gpu_ldg(c + 1));
                s = std::fma(u, s, gpu_ldg(c + 0));
                G[m] = fac * s;
                fac *= neg2r;
            }
        }
    };

    if constexpr (IsPureUnitCoulomb) {
        (void)rsh;
        eval_full_branch(base_pref);
    } else {
        if (rsh.has_full) {
            eval_full_branch(base_pref * rsh.full_scale);
        } else {
            LIBAOINT_GPU_UNROLL
            for (int m = 0; m <= L; ++m) G[m] = 0.0;
        }
        if (rsh.has_lr) {
            const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
            if (theta2 > 0.0) {
                const double Te = theta2 * T;
                const double fac0 = base_pref * (rsh.erf_scale * std::sqrt(theta2));
                if (Te >= kGpuBoysExactMidTMax) {
                    const double rsqrtTe = gpu_rsqrt(Te);
                    const double invTe = rsqrtTe * rsqrtTe;
                    const double step = (-rho * theta2) * invTe;
                    double rm = fac0 * ((0.5 * kGpuSqrtPi) * rsqrtTe);
                    G[0] += rm;
                    LIBAOINT_GPU_UNROLL
                    for (int m = 0; m < L; ++m) {
                        rm = (rm * static_cast<double>(2 * m + 1)) * step;
                        G[m + 1] += rm;
                    }
                } else if (Te >= kGpuBoysTMax) {
                    const double rsqrtTe = gpu_rsqrt(Te);
                    const double inv2Te = 0.5 * (rsqrtTe * rsqrtTe);
                    const double exp_mTe = std::exp(-Te);
                    double fm = (0.5 * kGpuSqrtPi) * rsqrtTe;
                    double fac = fac0;
                    const double neg2r = -2.0 * rho * theta2;
                    G[0] = std::fma(fac, fm, G[0]);
                    LIBAOINT_GPU_UNROLL
                    for (int m = 0; m < L; ++m) {
                        fm = std::fma(static_cast<double>(2 * m + 1), fm, -exp_mTe) * inv2Te;
                        fac *= neg2r;
                        G[m + 1] = std::fma(fac, fm, G[m + 1]);
                    }
                } else if (!(Te >= 1.0e-15)) {
                    double fac = fac0;
                    const double neg2r = -2.0 * rho * theta2;
                    LIBAOINT_GPU_UNROLL
                    for (int m = 0; m <= L; ++m) {
                        G[m] = std::fma(fac, 1.0 / static_cast<double>(2 * m + 1), G[m]);
                        fac *= neg2r;
                    }
                } else {
                    const double scaled = Te * kGpuBoysInvDelta;
                    int ig = static_cast<int>(scaled);
                    if (ig >= kGpuBoysNGrid) ig = kGpuBoysNGrid - 1;
                    const double u = scaled - static_cast<double>(ig);
                    const double* row_base =
                        boys_grid_flat + ig * ((kGpuBoysMaxM + 1) * (kGpuBoysOrder + 1));
                    double fac = fac0;
                    const double neg2r = -2.0 * rho * theta2;
                    LIBAOINT_GPU_UNROLL
                    for (int m = 0; m <= L; ++m) {
                        const double* c = row_base + m * (kGpuBoysOrder + 1);
                        double s = gpu_ldg(c + 7);
                        s = std::fma(u, s, gpu_ldg(c + 6));
                        s = std::fma(u, s, gpu_ldg(c + 5));
                        s = std::fma(u, s, gpu_ldg(c + 4));
                        s = std::fma(u, s, gpu_ldg(c + 3));
                        s = std::fma(u, s, gpu_ldg(c + 2));
                        s = std::fma(u, s, gpu_ldg(c + 1));
                        s = std::fma(u, s, gpu_ldg(c + 0));
                        G[m] = std::fma(fac, s, G[m]);
                        fac *= neg2r;
                    }
                }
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

// Evaluates `R^m_{000}` (`0 <= m <= L <= 12`) using compact 13-element `F`/`G` buffers
// instead of `F[kBoysMaxM + 1]` (`30` doubles), reducing stack usage on `sm_61`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_rsh_r000_compact12_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double (&G)[13]) noexcept
{
    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));
    double F[13];

    if (rsh.has_full) {
        const double fac0 = base_pref * rsh.full_scale;
        if (T >= kGpuBoysExactMidTMax) {
            const double invT = 1.0 / T;
            const double step = (-rho) * invT;
            double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invT));
            G[0] = rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * static_cast<double>(2 * m + 1)) * step;
                G[m + 1] = rm;
            }
        } else {
            boys_func_exact_device(T, L, F, boys_grid_flat);
            double fac = fac0;
            const double neg2r = -2.0 * rho;
            for (int m = 0; m <= L; ++m) {
                G[m] = fac * F[m];
                fac *= neg2r;
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) G[m] = 0.0;
    }

    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (theta2 > 0.0) {
            const double Te = theta2 * T;
            const double fac0 = base_pref * (rsh.erf_scale * std::sqrt(theta2));
            if (Te >= kGpuBoysExactMidTMax) {
                const double invTe = 1.0 / Te;
                const double step = (-rho * theta2) * invTe;
                double rm = fac0 * (0.5 * std::sqrt(kGpuPi * invTe));
                G[0] += rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * static_cast<double>(2 * m + 1)) * step;
                    G[m + 1] += rm;
                }
            } else {
                boys_func_exact_device(Te, L, F, boys_grid_flat);
                double fac = fac0;
                const double neg2r = -2.0 * rho * theta2;
                for (int m = 0; m <= L; ++m) {
                    G[m] = std::fma(fac, F[m], G[m]);
                    fac *= neg2r;
                }
            }
        }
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
    double G[13];
    eval_rsh_r000_compact12_device(L, rho, pq, base_pref, rsh, tables.boys_grid_cheb, G);
    ::libaoint::engine::scalar_math::eval_tetrahedral_hermite_r_inplace_scalar(
        L, *tables.hermite12, G, pq, R_out);
}

// Runtime-L (`0 <= L <= 12`) single-thread strided Hermite `R` evaluator (0 barriers;
// used for `L = 9..12` in parallel strided shared memory without I-cache bloat).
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
    double G[13];
    eval_rsh_r000_compact12_device(L, rho, pq, base_pref, rsh, tables.boys_grid_cheb, G);
    const auto& H = *tables.hermite12;
    R_out[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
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
        R_out[0] = G[m];
    }
}

// Dispatches `0 <= L <= 12` single-thread strided Hermite `R` to compile-time unrolled
// static evaluators for `L <= 8` and compact strided loop for `9 <= L <= 12`.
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
    case 8: eval_rsh_hermite_r_static_strided_device<8, IsPureUnitCoulomb, Stride>(rho, pq, base_pref, rsh, bg, R_out); break;
    default:
        eval_rsh_hermite_r12_runtime_strided_device<Stride>(
            L, rho, pq, base_pref, rsh, tables, R_out);
        break;
    }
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
    eval_rsh_hermite_r12_fast_strided_device<false, 1>(
        L, rho, pq, base_pref, rsh, tables, R_out);
}

#if defined(__CUDACC__) || defined(__CUDA__)

// Block-cooperative in-place tetrahedral Hermite recurrence `s_R[0 .. nherm(L)-1]`
// (`0 <= L <= 12`) using `H12` (`*tables.hermite12`).
__device__ inline void eval_tetrahedral_hermite_r12_inplace_block_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables12& H,
    const double* __restrict__ s_G,
    const double PQ[3],
    double* __restrict__ s_R) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    if (L <= 2) {
        if (tid == 0) {
            ::libaoint::engine::scalar_math::eval_tetrahedral_hermite_r_inplace_scalar(
                L, H, s_G, PQ, s_R);
        }
        __syncthreads();
        return;
    }

    if (tid == 0) s_R[0] = s_G[L];
    __syncthreads();

    for (int m = L - 1; m >= 0; --m) {
        const int s_max = L - m;
        for (int s = s_max; s >= 1; --s) {
            const int h_beg = gpu_num_hermite(s - 1);
            const int h_end = gpu_num_hermite(s);
            for (int h = h_beg + tid; h < h_end; h += bdim) {
                const int ax = static_cast<int>(H.axis[h]);
                const double cf = H.coef[h];
                if (cf != 0.0) {
                    s_R[h] = std::fma(PQ[ax], s_R[H.lower1[h]], cf * s_R[H.lower2[h]]);
                } else {
                    s_R[h] = PQ[ax] * s_R[H.lower1[h]];
                }
            }
            __syncthreads();
        }
        if (tid == 0) s_R[0] = s_G[m];
        __syncthreads();
    }
}

// Warp-cooperative (`32` lanes of one full warp) Boys + tetrahedral Hermite `R`
// evaluator (`0 <= L <= 12`). Uses `0 B` extra shared memory (`G[13]` stays in
// `lane == 0`'s registers), enabling all 4 warps of a 128-thread block to
// compute 4 independent `R` vectors simultaneously without `__syncthreads()`!
__device__ inline void eval_rsh_hermite_r12_warp_device(
    int L,
    double rho,
    const double PQ[3],
    double base_pref,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R) noexcept
{
    const int lane = static_cast<int>(threadIdx.x) & 31;
    constexpr unsigned int kFullMask = 0xffffffffu;
    const auto& H = *tables.hermite12;

    double g_loc[13];
    if (lane == 0) {
        if (L <= 4) {
            eval_rsh_hermite_r12_fast_strided_device<false, 1>(
                L, rho, PQ, base_pref, rsh, tables, s_R);
        } else {
            eval_rsh_r000_compact12_device(
                L, rho, PQ, base_pref, rsh, tables.boys_grid_cheb, g_loc);
            s_R[0] = g_loc[L];
        }
    }
    __syncwarp(kFullMask);
    if (L <= 4) return;

    for (int m = L - 1; m >= 0; --m) {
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
        if (lane == 0) s_R[0] = g_loc[m];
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

// Loads a strip of `ao_cnt` AO columns `[ao_beg, ao_beg + ao_cnt)` from pre-cached
// unsigned `g_e_prim` (`[nherm_pair, dim12]`) into `s_strip[q * ao_cnt + da]`.
__device__ inline void load_cached_pair_ao_hermite_strip_block_device(
    const double* __restrict__ g_e_prim,
    int dim12,
    int nherm_pair,
    int ao_beg,
    int ao_cnt,
    double extra_scale,
    bool ket_sign,
    const std::uint8_t s_tuv[][3],
    double* __restrict__ s_strip) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int total = nherm_pair * ao_cnt;
    if (!ket_sign) {
        if (extra_scale == 1.0) {
            for (int idx = tid; idx < total; idx += bdim) {
                const int q = idx / ao_cnt;
                const int da = idx % ao_cnt;
                s_strip[idx] = gpu_ldg(g_e_prim + q * dim12 + ao_beg + da);
            }
        } else {
            for (int idx = tid; idx < total; idx += bdim) {
                const int q = idx / ao_cnt;
                const int da = idx % ao_cnt;
                s_strip[idx] = extra_scale * gpu_ldg(g_e_prim + q * dim12 + ao_beg + da);
            }
        }
    } else {
        for (int idx = tid; idx < total; idx += bdim) {
            const int q = idx / ao_cnt;
            const int da = idx % ao_cnt;
            const int parity = (static_cast<int>(s_tuv[q][0]) +
                                static_cast<int>(s_tuv[q][1]) +
                                static_cast<int>(s_tuv[q][2])) & 1;
            const double sc = parity ? -extra_scale : extra_scale;
            s_strip[idx] = sc * gpu_ldg(g_e_prim + q * dim12 + ao_beg + da);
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
