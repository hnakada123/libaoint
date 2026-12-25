// SPDX-License-Identifier: Apache-2.0
//
// Unified 4-centre (`BraKet::xx_xx`) Rys VRR core shared across the Tier-1
// serial and Tier-2 block-cooperative CUDA kernels of `eri4c`: RSH Rys roots of
// a primitive quartet, 1D recursion coefficients and the three HRR-free 1D VRR
// tables per root. For each primitive-pair product `bp`, `kp` a kernel runs
//
//   Eri4cRysRecursion rec;
//   Eri4cRysSlopes slopes;
//   const int total_roots = fill_eri4c_rys_prim_quartet_device<Arith>(
//       bp, kp, nroots, rsh, tables, ctx, rec, slopes);
//   for (int r = 0; r < total_roots; ++r) {
//       build_eri4c_rys_axes_device(ctx, r, orders, bp, kp, rec, slopes);
//       ...  // accumulate Cartesian components from the axis tables of `ctx`
//   }
//
// The accumulation is written in the kernel, not passed to this core as a
// callback: nvcc merges the index arrays of an inlined callback with those of
// other inlined functions, which adds stack loads to the innermost loops.

#pragma once

#include "core/device_tables.cuh"
#include "core/fock_types.cuh"
#include "core/rys_vrr_1d.cuh"

#include <cmath>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Execution contexts: which thread evaluates the roots and the axis tables.
//   - `Eri4cRysSerialCtx`: host/device single-thread context.
//   - `Eri4cRysBlockCtx`: CUDA block-cooperative context (guarded for
//     `__CUDACC__` / `__CUDA__`). Thread 0 evaluates the roots and threads 0..2
//     build one axis each, with a barrier after either step, so all pointers
//     must address storage shared by the block.
//
// `vx`, `vy`, `vz` are the axis tables; `t2` and `pw` hold up to `2 * nroots`
// squared roots and weights (full- plus long-range part of the operator).
//   - `fill_roots(fill)` returns the root count given by `fill(t2, pw)`.
//   - `build_axes(r, build)` calls `build(ax, t2, seed, table)` for `ax` in
//     `0..2`; the weight of root `r` enters through the seed of the `y` table.
// ---------------------------------------------------------------------------
struct Eri4cRysSerialCtx {
    double* vx;
    double* vy;
    double* vz;
    double* t2;
    double* pw;

    template <typename FillRoots>
    LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE int fill_roots(
        const FillRoots& fill) const noexcept
    {
        return fill(t2, pw);
    }

    template <typename BuildAxis>
    LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void build_axes(
        int r, const BuildAxis& build) const noexcept
    {
        const double tr = t2[r];
        build(0, tr, 1.0, vx);
        build(1, tr, pw[r], vy);
        build(2, tr, 1.0, vz);
    }
};

#if defined(__CUDACC__) || defined(__CUDA__)
struct Eri4cRysBlockCtx {
    double* vx;
    double* vy;
    double* vz;
    double* t2;
    double* pw;
    int* total_roots;

    template <typename FillRoots>
    __device__ LIBAOINT_GPU_FORCEINLINE int fill_roots(const FillRoots& fill) const noexcept
    {
        if (threadIdx.x == 0u) {
            *total_roots = fill(t2, pw);
        }
        __syncthreads();
        return *total_roots;
    }

    template <typename BuildAxis>
    __device__ LIBAOINT_GPU_FORCEINLINE void build_axes(
        int r, const BuildAxis& build) const noexcept
    {
        if (threadIdx.x < 3u) {
            const int ax = static_cast<int>(threadIdx.x);
            const double tr = t2[r];
            const double seed = (ax == 1) ? pw[r] : 1.0;
            double* table = (ax == 0) ? vx : ((ax == 1) ? vy : vz);
            build(ax, tr, seed, table);
        }
        __syncthreads();
    }
};
#endif

// ---------------------------------------------------------------------------
// 1D recursion coefficients of one primitive quartet (`p = bp.zeta`,
// `q = kp.zeta`, `P` and `Q`: pair centres, `t2`: squared root)
// ---------------------------------------------------------------------------
struct Eri4cRysRecursion {
    double ex41h;  // 1 / (2 * (p + q))
    double b10t;   // p / (2 * q * (p + q))
    double bp01t;  // q / (2 * p * (p + q))
};

// Slopes in `t2` of the first-order coefficients, `Q - C + cx * t2` on the ket
// and `P - A - cpx * t2` on the bra. Kept apart from `Eri4cRysRecursion`: the
// block context indexes these arrays by thread ID, and nvcc then holds the
// whole enclosing object in stack memory.
struct Eri4cRysSlopes {
    double cx[3];   // p * (P - Q) / (p + q)
    double cpx[3];  // q * (P - Q) / (p + q)
};

// `pqx`, `pqy`, `pqz` are `P - Q` in the frame of the axis tables. The PH-CYL
// kernel builds its tables in a rotated frame with separate orders per axis, so
// it shares only this function and `eval_eri4c_rys_root_coeffs_device`.
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_eri4c_rys_recursion_device(
    const GpuRysPreparedPair& bp,
    const GpuRysPreparedPair& kp,
    double ex41,
    double pqx,
    double pqy,
    double pqz,
    Eri4cRysRecursion& rec,
    Eri4cRysSlopes& slopes) noexcept
{
    rec.ex41h = 0.5 * ex41;
    rec.b10t = bp.zeta * kp.half_inv * ex41;
    rec.bp01t = kp.zeta * bp.half_inv * ex41;
    slopes.cx[0] = bp.zeta * pqx * ex41;
    slopes.cx[1] = bp.zeta * pqy * ex41;
    slopes.cx[2] = bp.zeta * pqz * ex41;
    slopes.cpx[0] = kp.zeta * pqx * ex41;
    slopes.cpx[1] = kp.zeta * pqy * ex41;
    slopes.cpx[2] = kp.zeta * pqz * ex41;
}

struct Eri4cRysRootCoeffs {
    double b00;   // t2 / (2 * (p + q))
    double b10;   // (1 - t2 * p / (p + q)) / (2 * q)
    double bp01;  // (1 - t2 * q / (p + q)) / (2 * p)
};

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE Eri4cRysRootCoeffs
eval_eri4c_rys_root_coeffs_device(
    const GpuRysPreparedPair& bp,
    const GpuRysPreparedPair& kp,
    const Eri4cRysRecursion& rec,
    double t2) noexcept
{
    return {
        rec.ex41h * t2,
        std::fma(-rec.b10t, t2, kp.half_inv),
        std::fma(-rec.bp01t, t2, bp.half_inv),
    };
}

// ---------------------------------------------------------------------------
// Roots of one primitive quartet
// ---------------------------------------------------------------------------

// Evaluation of `1 / (p + q)`, `1 / sqrt(p + q)` and `|P - Q|^2`. The variants
// agree to rounding only, so a kernel that switches changes its last digits.
enum class Eri4cRysArith {
    kDivSqrt,  // one division and one square root
    kRsqrt,    // one reciprocal square root
};

// Fills the roots and weights of `ctx` and the recursion coefficients; returns
// the number of roots.
template <Eri4cRysArith Arith, typename ExecCtx>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE int fill_eri4c_rys_prim_quartet_device(
    const GpuRysPreparedPair& bp,
    const GpuRysPreparedPair& kp,
    int nroots,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    const ExecCtx& ctx,
    Eri4cRysRecursion& rec,
    Eri4cRysSlopes& slopes) noexcept
{
    const double pqx = bp.center[0] - kp.center[0];
    const double pqy = bp.center[1] - kp.center[1];
    const double pqz = bp.center[2] - kp.center[2];
    double ex41 = 0.0;
    int total_roots = 0;
    if constexpr (Arith == Eri4cRysArith::kRsqrt) {
        const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
        ex41 = rsqrt_s * rsqrt_s;
        const double rho = (bp.zeta * kp.zeta) * ex41;
        total_roots = ctx.fill_roots([&](double* t2, double* pw) noexcept {
            const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
            const double T = rho * std::fma(pqx, pqx, std::fma(pqy, pqy, pqz * pqz));
            return fill_rys_rsh_roots_device(nroots, T, rho, base_pref, rsh, tables, t2, pw);
        });
    } else {
        ex41 = 1.0 / (bp.zeta + kp.zeta);
        const double rho = bp.zeta * kp.zeta * ex41;
        total_roots = ctx.fill_roots([&](double* t2, double* pw) noexcept {
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
            return fill_rys_rsh_roots_device(nroots, T, rho, base_pref, rsh, tables, t2, pw);
        });
    }
    eval_eri4c_rys_recursion_device(bp, kp, ex41, pqx, pqy, pqz, rec, slopes);
    return total_roots;
}

// ---------------------------------------------------------------------------
// Axis tables of one root
// ---------------------------------------------------------------------------

// Orders of the 1D tables per centre, including derivative raises. Each table
// has shape `[ld + 1][lc + 1][lb + 1][la + 1]`.
struct Eri4cRysOrders {
    int la;
    int lb;
    int lc;
    int ld;
};

// Builds the three axis tables of `ctx` at root `r`.
template <typename ExecCtx>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void build_eri4c_rys_axes_device(
    const ExecCtx& ctx,
    int r,
    const Eri4cRysOrders& ord,
    const GpuRysPreparedPair& bp,
    const GpuRysPreparedPair& kp,
    const Eri4cRysRecursion& rec,
    const Eri4cRysSlopes& slopes) noexcept
{
    ctx.build_axes(r, [&](int ax, double tr, double seed, double* table) noexcept {
        const Eri4cRysRootCoeffs c = eval_eri4c_rys_root_coeffs_device(bp, kp, rec, tr);
        build_rys_vrr_1d_device(
            ord.la, ord.lb, ord.lc, ord.ld, seed,
            std::fma(slopes.cx[ax], tr, kp.minus_first[ax]),
            std::fma(slopes.cx[ax], tr, kp.minus_second[ax]),
            std::fma(-slopes.cpx[ax], tr, bp.minus_first[ax]),
            std::fma(-slopes.cpx[ax], tr, bp.minus_second[ax]),
            c.b10, c.b00, c.bp01, table);
    });
}

}  // namespace libaoint::gpu::detail
