// SPDX-License-Identifier: Apache-2.0
//
// Unified 2-centre Density-Fitting (`BraKet::xs_xs`, `d0..d2`) Rys VRR
// execution engine and element derivative evaluators shared across all Tier-1
// serial and Tier-2 block-cooperative CUDA kernels.

#pragma once

#include "core/device_tables.cuh"
#include "core/rys_vrr_1d.cuh"
#include "core/fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Execution contexts shared by both 2c (`VrrCap = 64`) and 3c (`VrrCap = 64`
// or `392`) Rys VRR loops:
//   - `DfRysSerialCtx<VrrCap, MaxRoots>`: host/device single-thread context.
//   - `DfRysBlockCtx<VrrCap>`: CUDA block-cooperative context using caller
//     `__shared__` buffers (guarded for `__CUDACC__` / `__CUDA__`).
// ---------------------------------------------------------------------------
template <int VrrCap, int MaxRoots = 20>
struct DfRysSerialCtx {
    static constexpr int kVrrCap = VrrCap;
    double vrr[3 * VrrCap];
    double t2[MaxRoots];
    double pw[MaxRoots];

    LIBAOINT_GPU_HOST_DEVICE inline int fill_roots(
        int nroots,
        double T,
        double rho,
        double base_pref,
        const GpuRshParams& rsh,
        const GpuMathTablesView& tables) noexcept
    {
        return fill_rys_rsh_roots_device(
            nroots, T, rho, base_pref, rsh, tables, t2, pw);
    }

    LIBAOINT_GPU_HOST_DEVICE inline double root_t2(int r) const noexcept { return t2[r]; }
    LIBAOINT_GPU_HOST_DEVICE inline double root_pw(int r) const noexcept { return pw[r]; }

    LIBAOINT_GPU_HOST_DEVICE inline void set_s_only(int r) noexcept
    {
        vrr[0] = 1.0;
        vrr[VrrCap] = pw[r];
        vrr[2 * VrrCap] = 1.0;
    }

    LIBAOINT_GPU_HOST_DEVICE inline void build_vrr_2c(
        int lp_ext,
        int lq_ext,
        int r,
        const double (&cx)[3],
        const double (&cpx)[3],
        double b10,
        double b00,
        double bp01) noexcept
    {
        const double tr = t2[r];
        for (int ax = 0; ax < 3; ++ax) {
            build_rys_vrr_1d_device(
                lp_ext, 0, lq_ext, 0,
                (ax == 1) ? pw[r] : 1.0,
                cx[ax] * tr, cx[ax] * tr,
                -cpx[ax] * tr, -cpx[ax] * tr,
                b10, b00, bp01,
                vrr + ax * VrrCap);
        }
    }

    LIBAOINT_GPU_HOST_DEVICE inline void build_vrr_3c(
        int lp_ext,
        int lhi_ext,
        int llo_ext,
        int r,
        const double (&cx)[3],
        const double (&cpx)[3],
        const double (&minus_first)[3],
        const double (&minus_second)[3],
        double b10,
        double b00,
        double bp01) noexcept
    {
        const double tr = t2[r];
        for (int ax = 0; ax < 3; ++ax) {
            build_rys_vrr_1d_device(
                lp_ext, 0, lhi_ext, llo_ext,
                (ax == 1) ? pw[r] : 1.0,
                std::fma(cx[ax], tr, minus_first[ax]),
                std::fma(cx[ax], tr, minus_second[ax]),
                -cpx[ax] * tr, -cpx[ax] * tr,
                b10, b00, bp01,
                vrr + ax * VrrCap);
        }
    }

    LIBAOINT_GPU_HOST_DEVICE inline const double* vx() const noexcept { return vrr; }
    LIBAOINT_GPU_HOST_DEVICE inline const double* vy() const noexcept { return vrr + VrrCap; }
    LIBAOINT_GPU_HOST_DEVICE inline const double* vz() const noexcept { return vrr + 2 * VrrCap; }
    LIBAOINT_GPU_HOST_DEVICE inline void after_root() const noexcept {}
};

#if defined(__CUDACC__) || defined(__CUDA__)
template <int VrrCap>
struct DfRysBlockCtx {
    static constexpr int kVrrCap = VrrCap;
    double* vrr;
    double* t2;
    double* pw;
    int* total_roots;

    __device__ inline int fill_roots(
        int nroots,
        double T,
        double rho,
        double base_pref,
        const GpuRshParams& rsh,
        const GpuMathTablesView& tables) noexcept
    {
        if (threadIdx.x == 0u) {
            *total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2, pw);
        }
        __syncthreads();
        return *total_roots;
    }

    __device__ inline double root_t2(int r) const noexcept { return t2[r]; }
    __device__ inline double root_pw(int r) const noexcept { return pw[r]; }

    __device__ inline void set_s_only(int r) noexcept
    {
        if (threadIdx.x == 0u) {
            vrr[0] = 1.0;
            vrr[VrrCap] = pw[r];
            vrr[2 * VrrCap] = 1.0;
        }
        __syncthreads();
    }

    __device__ inline void build_vrr_2c(
        int lp_ext,
        int lq_ext,
        int r,
        const double (&cx)[3],
        const double (&cpx)[3],
        double b10,
        double b00,
        double bp01) noexcept
    {
        const double tr = t2[r];
        if (threadIdx.x < 3u) {
            const int ax = static_cast<int>(threadIdx.x);
            build_rys_vrr_1d_device(
                lp_ext, 0, lq_ext, 0,
                (ax == 1) ? pw[r] : 1.0,
                cx[ax] * tr, cx[ax] * tr,
                -cpx[ax] * tr, -cpx[ax] * tr,
                b10, b00, bp01,
                vrr + ax * VrrCap);
        }
        __syncthreads();
    }

    __device__ inline void build_vrr_3c(
        int lp_ext,
        int lhi_ext,
        int llo_ext,
        int r,
        const double (&cx)[3],
        const double (&cpx)[3],
        const double (&minus_first)[3],
        const double (&minus_second)[3],
        double b10,
        double b00,
        double bp01) noexcept
    {
        const double tr = t2[r];
        if (threadIdx.x < 3u) {
            const int ax = static_cast<int>(threadIdx.x);
            build_rys_vrr_1d_device(
                lp_ext, 0, lhi_ext, llo_ext,
                (ax == 1) ? pw[r] : 1.0,
                std::fma(cx[ax], tr, minus_first[ax]),
                std::fma(cx[ax], tr, minus_second[ax]),
                -cpx[ax] * tr, -cpx[ax] * tr,
                b10, b00, bp01,
                vrr + ax * VrrCap);
        }
        __syncthreads();
    }

    __device__ inline const double* vx() const noexcept { return vrr; }
    __device__ inline const double* vy() const noexcept { return vrr + VrrCap; }
    __device__ inline const double* vz() const noexcept { return vrr + 2 * VrrCap; }
    __device__ inline void after_root() const noexcept { __syncthreads(); }
};
#endif

// ---------------------------------------------------------------------------
// 2-centre DF Rys metadata & unified primitive-pair / root traversal
// ---------------------------------------------------------------------------
struct Df2cRysMeta {
    int lp;
    int lq;
    int X;
    int lp_ext;
    int lq_ext;
    int nroots;
    int s_k;
    int step_x;
    double sign_p;
};

template <int DerivOrder>
LIBAOINT_GPU_HOST_DEVICE inline Df2cRysMeta make_df2c_rys_meta(int lp, int lq) noexcept
{
    Df2cRysMeta m{};
    m.lp = lp;
    m.lq = lq;
    if constexpr (DerivOrder == 0) {
        m.X = 0;
        m.lp_ext = lp;
        m.lq_ext = lq;
        m.nroots = (lp + lq) / 2 + 1;
        m.s_k = lp + 1;
        m.step_x = 1;
        m.sign_p = 1.0;
    } else {
        m.X = (lp <= lq) ? 0 : 1;
        m.lp_ext = lp + ((m.X == 0) ? DerivOrder : 0);
        m.lq_ext = lq + ((m.X == 1) ? DerivOrder : 0);
        m.nroots = (lp + lq + DerivOrder) / 2 + 1;
        m.s_k = m.lp_ext + 1;
        m.step_x = (m.X == 0) ? 1 : m.s_k;
        m.sign_p = (m.X == 0) ? 1.0 : -1.0;
    }
    return m;
}

template <int DerivOrder, typename ExecCtx, typename AccumPolicy>
LIBAOINT_GPU_HOST_DEVICE inline void for_each_df2c_rys_vrr_root_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry& sq,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const Df2cRysMeta& meta,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    ExecCtx& ctx,
    AccumPolicy& policy) noexcept
{
    const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;
            if constexpr (DerivOrder == 1) {
                if (meta.lp == 0 && meta.lq == 0 && d2 == 0.0) continue;
            }

            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const int total_roots =
                ctx.fill_roots(meta.nroots, rho * d2, rho, base_pref, rsh, tables);

            const double ex41h = 0.5 * ex41;
            const double b10t = bp.zeta * kp.half_inv * ex41;
            const double bp01t = kp.zeta * bp.half_inv * ex41;
            const double cx[3] = {
                bp.zeta * pqx * ex41,
                bp.zeta * pqy * ex41,
                bp.zeta * pqz * ex41,
            };
            const double cpx[3] = {
                kp.zeta * pqx * ex41,
                kp.zeta * pqy * ex41,
                kp.zeta * pqz * ex41,
            };
            const double two_aX = (meta.X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

            for (int r = 0; r < total_roots; ++r) {
                if constexpr (DerivOrder == 0) {
                    if (meta.lp == 0 && meta.lq == 0) {
                        ctx.set_s_only(r);
                        policy(ctx.vx(), ctx.vy(), ctx.vz(), two_aX);
                        ctx.after_root();
                        continue;
                    }
                }
                const double tr = ctx.root_t2(r);
                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                ctx.build_vrr_2c(meta.lp_ext, meta.lq_ext, r, cx, cpx, b10, b00, bp01);
                policy(ctx.vx(), ctx.vy(), ctx.vz(), two_aX);
                ctx.after_root();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2-centre DF `d1` and `d2` element evaluators from 1D Rys VRR tables.
// By 2-centre translational invariance (`d/dQ = -d/dP`), only the lower-`l`
// shell `X in {0, 1}` is differentiated.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_2c_d1_elem_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& cq,
    int s_k,
    int X,
    int step_x,
    double two_aX,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d1_out)[3]) noexcept
{
    const int bx = cq.lx * s_k + cp.lx;
    const int by = cq.ly * s_k + cp.ly;
    const int bz = cq.lz * s_k + cp.lz;
    const int px = static_cast<int>(X == 0 ? cp.lx : cq.lx);
    const int py = static_cast<int>(X == 0 ? cp.ly : cq.ly);
    const int pz = static_cast<int>(X == 0 ? cp.lz : cq.lz);

    const double vx0 = Ix[bx];
    const double vy0 = Iy[by];
    const double vz0 = Iz[bz];

    double vx1 = two_aX * Ix[bx + step_x];
    if (px > 0) vx1 -= static_cast<double>(px) * Ix[bx - step_x];
    double vy1 = two_aX * Iy[by + step_x];
    if (py > 0) vy1 -= static_cast<double>(py) * Iy[by - step_x];
    double vz1 = two_aX * Iz[bz + step_x];
    if (pz > 0) vz1 -= static_cast<double>(pz) * Iz[bz - step_x];

    d1_out[0] = vx1 * vy0 * vz0;
    d1_out[1] = vx0 * vy1 * vz0;
    d1_out[2] = vx0 * vy0 * vz1;
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_2c_d2_elem_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& cq,
    int s_k,
    int X,
    int step_x,
    double two_aX,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d2_out)[6]) noexcept
{
    const int bx = cq.lx * s_k + cp.lx;
    const int by = cq.ly * s_k + cp.ly;
    const int bz = cq.lz * s_k + cp.lz;
    const int px = static_cast<int>(X == 0 ? cp.lx : cq.lx);
    const int py = static_cast<int>(X == 0 ? cp.ly : cq.ly);
    const int pz = static_cast<int>(X == 0 ? cp.lz : cq.lz);
    const double four_aX2 = two_aX * two_aX;

    const double vx0 = Ix[bx];
    const double vy0 = Iy[by];
    const double vz0 = Iz[bz];

    double vx1 = two_aX * Ix[bx + step_x];
    if (px > 0) vx1 -= static_cast<double>(px) * Ix[bx - step_x];
    double vy1 = two_aX * Iy[by + step_x];
    if (py > 0) vy1 -= static_cast<double>(py) * Iy[by - step_x];
    double vz1 = two_aX * Iz[bz + step_x];
    if (pz > 0) vz1 -= static_cast<double>(pz) * Iz[bz - step_x];

    double vx2 = four_aX2 * Ix[bx + 2 * step_x] -
                 two_aX * static_cast<double>(2 * px + 1) * vx0;
    if (px >= 2) vx2 += static_cast<double>(px * (px - 1)) * Ix[bx - 2 * step_x];
    double vy2 = four_aX2 * Iy[by + 2 * step_x] -
                 two_aX * static_cast<double>(2 * py + 1) * vy0;
    if (py >= 2) vy2 += static_cast<double>(py * (py - 1)) * Iy[by - 2 * step_x];
    double vz2 = four_aX2 * Iz[bz + 2 * step_x] -
                 two_aX * static_cast<double>(2 * pz + 1) * vz0;
    if (pz >= 2) vz2 += static_cast<double>(pz * (pz - 1)) * Iz[bz - 2 * step_x];

    d2_out[0] = vx2 * vy0 * vz0;
    d2_out[1] = vx1 * vy1 * vz0;
    d2_out[2] = vx1 * vy0 * vz1;
    d2_out[3] = vx0 * vy2 * vz0;
    d2_out[4] = vx0 * vy1 * vz1;
    d2_out[5] = vx0 * vy0 * vz2;
}

}  // namespace libaoint::gpu::detail
