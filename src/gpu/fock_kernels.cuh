// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for `libaoint::gpu::contract_fock*`:
//   - Direct 4-index Obara-Saika Rys 1D VRR (`build_rys_vrr_1d_device`, zero
//     auxiliary stack scratch, valid for arbitrary AB/CD including zero)
//   - Density-weighted Cauchy-Schwarz (DSchwarz) quartet factor helpers
//     matching `libaoint::ShellBlockNorms::fock_quartet_factor`
//   - Register-resident Tier-1 quartet evaluator (`L_total <= 4`)
//   - Parallel 4-axis `GpuAxisMode` tensor transformer and 8-fold Fock
//     `J`/`K` scatter + folded symmetrization helpers.

#pragma once

#include "device_tables.cuh"
#include "fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Density-weighted Schwarz factors (exact mirror of `src/schwarz.cpp`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double gpu_fock_bra_bound(
    int i,
    int j,
    int nshells,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k) noexcept
{
    const double j_bnd = want_j ? global_l1_max : 0.0;
    double k_bnd = 0.0;
    if (want_k) {
        const double ri = gpu_ldg(row_l1_max + i);
        const double rj = gpu_ldg(row_l1_max + j);
        k_bnd = (ri > rj) ? ri : rj;
    }
    (void)nshells;
    return 4.0 * ((j_bnd > k_bnd) ? j_bnd : k_bnd);
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_fock_quartet_factor(
    int i,
    int j,
    int k,
    int l,
    int nshells,
    const double* __restrict__ pair_l1,
    bool want_j,
    bool want_k) noexcept
{
    double j_fac = 0.0;
    if (want_j) {
        const double pij = gpu_ldg(pair_l1 + i * nshells + j);
        const double pkl = gpu_ldg(pair_l1 + k * nshells + l);
        j_fac = (pij > pkl) ? pij : pkl;
    }
    double k_fac = 0.0;
    if (want_k) {
        const double pik = gpu_ldg(pair_l1 + i * nshells + k);
        const double pil = gpu_ldg(pair_l1 + i * nshells + l);
        const double pjk = gpu_ldg(pair_l1 + j * nshells + k);
        const double pjl = gpu_ldg(pair_l1 + j * nshells + l);
        const double m0 = (pik > pil) ? pik : pil;
        const double m1 = (pjk > pjl) ? pjk : pjl;
        k_fac = (m0 > m1) ? m0 : m1;
    }
    return 4.0 * ((j_fac > k_fac) ? j_fac : k_fac);
}

// ---------------------------------------------------------------------------
// In-place 4-center HRR-free Obara-Saika 1D Rys VRR
// Builds `buf` of shape `[ld + 1][lc + 1][lb + 1][la + 1]`
// (`la..ld <= kGpuGeneralMaxL == 8`) with zero temporary stack buffers.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void build_rys_vrr_1d_device(
    int la, int lb, int lc, int ld,
    double seed,
    double cC, double cD,
    double cA, double cB,
    double b10, double b00, double bp01,
    double* __restrict__ buf) noexcept
{
    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;

    const int max_ab = (la > lb) ? la : lb;
    const int max_cd = (lc > ld) ? lc : ld;

    double mb10[kGpuGeneralMaxL + 1];
    double mb00[kGpuGeneralMaxL + 1];
    double mbp01[kGpuGeneralMaxL + 1];
    mb10[0] = 0.0;
    mb00[0] = 0.0;
    for (int n = 1; n <= max_cd; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = 0.0;
    for (int m = 1; m <= max_ab; ++m) {
        mbp01[m] = mbp01[m - 1] + bp01;
    }

    for (int l = 0; l <= ld; ++l) {
        const double fl_b10 = mb10[l];
        const double fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            double* blk = buf + l * s_l + k * s_k;
            const double fk_b00 = mb00[k];

            double v0 = 0.0;
            if (k == 0) {
                if (l == 0) {
                    v0 = seed;
                } else if (l == 1) {
                    v0 = cD * (blk - s_l)[0];
                } else {
                    v0 = std::fma(cD, (blk - s_l)[0], mb10[l - 1] * (blk - 2 * s_l)[0]);
                }
            } else {
                v0 = cC * (blk - s_k)[0];
                if (k >= 2) v0 = std::fma(mb10[k - 1], (blk - 2 * s_k)[0], v0);
                if (l >= 1) v0 = std::fma(fl_b10, (blk - s_l - s_k)[0], v0);
            }
            blk[0] = v0;

            if (la >= 1) {
                double v_im2 = v0;
                double v_im1 = cA * v0;
                if (l > 0) v_im1 = std::fma(fl_b00, (blk - s_l)[0], v_im1);
                if (k > 0) v_im1 = std::fma(fk_b00, (blk - s_k)[0], v_im1);
                blk[1] = v_im1;
                for (int i = 2; i <= la; ++i) {
                    double v = std::fma(cA, v_im1, mbp01[i - 1] * v_im2);
                    if (k > 0) v = std::fma(fk_b00, (blk - s_k)[i - 1], v);
                    if (l > 0) v = std::fma(fl_b00, (blk - s_l)[i - 1], v);
                    blk[i] = v;
                    v_im2 = v_im1;
                    v_im1 = v;
                }
            }

            for (int j = 1; j <= lb; ++j) {
                double* row = blk + j * s_j;
                const double* row_jm1 = row - s_j;
                const double fj_bp01 = mbp01[j];

                double vj0 = cB * row_jm1[0];
                if (j >= 2) vj0 = std::fma(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                if (k > 0) vj0 = std::fma(fk_b00, (row_jm1 - s_k)[0], vj0);
                if (l > 0) vj0 = std::fma(fl_b00, (row_jm1 - s_l)[0], vj0);
                row[0] = vj0;

                if (la >= 1) {
                    double v_im2 = vj0;
                    double v_im1 = std::fma(cA, vj0, fj_bp01 * row_jm1[0]);
                    if (k > 0) v_im1 = std::fma(fk_b00, (row - s_k)[0], v_im1);
                    if (l > 0) v_im1 = std::fma(fl_b00, (row - s_l)[0], v_im1);
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        double v = std::fma(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = std::fma(mbp01[i - 1], v_im2, v);
                        if (k > 0) v = std::fma(fk_b00, (row - s_k)[i - 1], v);
                        if (l > 0) v = std::fma(fl_b00, (row - s_l)[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            }
        }
    }
}

// Extended 1D Rys VRR builder supporting Pople-Hehre merged cylindrical angular
// momenta `0 <= la, lb, lc, ld <= 16` (`la + lb <= 16`, `lc + ld <= 16`).
LIBAOINT_GPU_HOST_DEVICE inline void build_rys_vrr_1d_ph_device(
    int la, int lb, int lc, int ld,
    double seed,
    double cC, double cD,
    double cA, double cB,
    double b10, double b00, double bp01,
    double* __restrict__ buf) noexcept
{
    constexpr int kMaxPhAxisL = 16;
    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;

    const int max_ab = (la > lb) ? la : lb;
    const int max_cd = (lc > ld) ? lc : ld;

    double mb10[kMaxPhAxisL + 1];
    double mb00[kMaxPhAxisL + 1];
    double mbp01[kMaxPhAxisL + 1];
    mb10[0] = 0.0;
    mb00[0] = 0.0;
    for (int n = 1; n <= max_cd; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = 0.0;
    for (int m = 1; m <= max_ab; ++m) {
        mbp01[m] = mbp01[m - 1] + bp01;
    }

    for (int l = 0; l <= ld; ++l) {
        const double fl_b10 = mb10[l];
        const double fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            double* blk = buf + l * s_l + k * s_k;
            const double fk_b00 = mb00[k];

            double v0 = 0.0;
            if (k == 0) {
                if (l == 0) {
                    v0 = seed;
                } else if (l == 1) {
                    v0 = cD * (blk - s_l)[0];
                } else {
                    v0 = std::fma(cD, (blk - s_l)[0], mb10[l - 1] * (blk - 2 * s_l)[0]);
                }
            } else {
                v0 = cC * (blk - s_k)[0];
                if (k >= 2) v0 = std::fma(mb10[k - 1], (blk - 2 * s_k)[0], v0);
                if (l >= 1) v0 = std::fma(fl_b10, (blk - s_l - s_k)[0], v0);
            }
            blk[0] = v0;

            if (la >= 1) {
                double v_im2 = v0;
                double v_im1 = cA * v0;
                if (l > 0) v_im1 = std::fma(fl_b00, (blk - s_l)[0], v_im1);
                if (k > 0) v_im1 = std::fma(fk_b00, (blk - s_k)[0], v_im1);
                blk[1] = v_im1;
                for (int i = 2; i <= la; ++i) {
                    double v = std::fma(cA, v_im1, mbp01[i - 1] * v_im2);
                    if (k > 0) v = std::fma(fk_b00, (blk - s_k)[i - 1], v);
                    if (l > 0) v = std::fma(fl_b00, (blk - s_l)[i - 1], v);
                    blk[i] = v;
                    v_im2 = v_im1;
                    v_im1 = v;
                }
            }

            for (int j = 1; j <= lb; ++j) {
                double* row = blk + j * s_j;
                const double* row_jm1 = row - s_j;
                const double fj_bp01 = mbp01[j];

                double vj0 = cB * row_jm1[0];
                if (j >= 2) vj0 = std::fma(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                if (k > 0) vj0 = std::fma(fk_b00, (row_jm1 - s_k)[0], vj0);
                if (l > 0) vj0 = std::fma(fl_b00, (row_jm1 - s_l)[0], vj0);
                row[0] = vj0;

                if (la >= 1) {
                    double v_im2 = vj0;
                    double v_im1 = std::fma(cA, vj0, fj_bp01 * row_jm1[0]);
                    if (k > 0) v_im1 = std::fma(fk_b00, (row - s_k)[0], v_im1);
                    if (l > 0) v_im1 = std::fma(fl_b00, (row - s_l)[0], v_im1);
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        double v = std::fma(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = std::fma(mbp01[i - 1], v_im2, v);
                        if (k > 0) v = std::fma(fk_b00, (row - s_k)[i - 1], v);
                        if (l > 0) v = std::fma(fl_b00, (row - s_l)[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8-fold Fock scatter for one quartet element `(a, b, c, d)` with weight `g`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_fock_element_atomic_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    double g,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J,
    double* __restrict__ K,
    double* __restrict__ j_ij_accum_opt = nullptr) noexcept
{
    if (g == 0.0) return;

    if (J != nullptr) {
        const double d_ij_sum =
            d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                     : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
        const double d_kl_sum =
            d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                     : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
        if (j_ij_accum_opt != nullptr) {
            *j_ij_accum_opt = std::fma(g, d_kl_sum, *j_ij_accum_opt);
        } else {
            gpu_atomic_add_f64(J + mu * nbf + nu, g * d_kl_sum);
        }
        gpu_atomic_add_f64(J + kap * nbf + lam, g * d_ij_sum);
    }

    if (K != nullptr) {
        gpu_atomic_add_f64(K + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
        gpu_atomic_add_f64(K + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
        gpu_atomic_add_f64(K + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
        gpu_atomic_add_f64(K + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
        if (!d_is_sym) {
            gpu_atomic_add_f64(K + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
            gpu_atomic_add_f64(K + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
            gpu_atomic_add_f64(K + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
            gpu_atomic_add_f64(K + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
        }
    }
}

// ---------------------------------------------------------------------------
// Serial 4-axis `xl_cartesian` -> `GpuAxisMode` transformation for Tier-1
// low-L register quartets (`ncart_4 <= 81`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_quartet_4axis_small_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    int d0 = gpu_ncart(la);
    int d1 = gpu_ncart(lb);
    int d2 = gpu_ncart(lc);
    int d3 = gpu_ncart(ld);

    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4] = {d0, d1, d2, d3};

    double* cur = buf0;
    double* nxt = buf1;
    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        transform_xl_axis_serial_device(l, mode, outer, inner, 1.0, ftab, cur, nxt);
        dims[ax] = gpu_axis_output_dim(l, mode);
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Tier-1 single-thread quartet evaluation & Fock contraction (`L_total <= 4`):
//   max `prod(l + 1)` == 16, max `ncart_4` == 81.
// ---------------------------------------------------------------------------
template <int La, int Lb, int Lc, int Ld>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_scatter_tier1_quartet_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch) noexcept
{
    static_assert(La + Lb + Lc + Ld <= 4, "Tier-1 kernel requires L_total <= 4");
    constexpr int kNRoots = (La + Lb + Lc + Ld) / 2 + 1;  // <= 3
    constexpr int kProdL1 = (La + 1) * (Lb + 1) * (Lc + 1) * (Ld + 1);  // <= 16
    constexpr int kNa = gpu_ncart(La);
    constexpr int kNb = gpu_ncart(Lb);
    constexpr int kNc = gpu_ncart(Lc);
    constexpr int kNd = gpu_ncart(Ld);
    constexpr int kNCart4 = kNa * kNb * kNc * kNd;  // <= 81

    double eri0[kNCart4];
    for (int idx = 0; idx < kNCart4; ++idx) eri0[idx] = 0.0;

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    double t2_arr[2 * kNRoots];
    double prefW_arr[2 * kNRoots];
    double Ix[kProdL1];
    double Iy[kProdL1];
    double Iz[kProdL1];

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            if constexpr (La == 0 && Lb == 0 && Lc == 0 && Ld == 0) {
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                auto boys_f0 = [](double t) noexcept -> double {
                    if (t < 1e-4) {
                        return std::fma(
                            t,
                            std::fma(t, std::fma(t, std::fma(t, 1.0 / 216.0, -1.0 / 42.0), 0.1), -1.0 / 3.0),
                            1.0);
                    }
                    if (t >= kGpuBoysExactMidTMax) {
                        return 0.5 * std::sqrt(kGpuPi / t);
                    }
                    const double st = std::sqrt(t);
                    return (0.5 * kGpuSqrtPi / st) * std::erf(st);
                };
                if (rsh.has_full) {
                    eri0[0] = std::fma(base_pref * rsh.full_scale, boys_f0(T), eri0[0]);
                }
                if (rsh.has_lr) {
                    const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
                    if (theta2 > 0.0) {
                        eri0[0] = std::fma(
                            base_pref * (rsh.erf_scale * std::sqrt(theta2)),
                            boys_f0(theta2 * T),
                            eri0[0]);
                    }
                }
            } else {
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                const int total_roots = fill_rys_rsh_roots_device(
                    kNRoots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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

                for (int r = 0; r < total_roots; ++r) {
                    const double tr = t2_arr[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    build_rys_vrr_1d_device(
                        La, Lb, Lc, Ld, 1.0,
                        std::fma(cx[0], tr, kp.minus_first[0]),
                        std::fma(cx[0], tr, kp.minus_second[0]),
                        std::fma(-cpx[0], tr, bp.minus_first[0]),
                        std::fma(-cpx[0], tr, bp.minus_second[0]),
                        b10, b00, bp01, Ix);
                    build_rys_vrr_1d_device(
                        La, Lb, Lc, Ld, prefW_arr[r],
                        std::fma(cx[1], tr, kp.minus_first[1]),
                        std::fma(cx[1], tr, kp.minus_second[1]),
                        std::fma(-cpx[1], tr, bp.minus_first[1]),
                        std::fma(-cpx[1], tr, bp.minus_second[1]),
                        b10, b00, bp01, Iy);
                    build_rys_vrr_1d_device(
                        La, Lb, Lc, Ld, 1.0,
                        std::fma(cx[2], tr, kp.minus_first[2]),
                        std::fma(cx[2], tr, kp.minus_second[2]),
                        std::fma(-cpx[2], tr, bp.minus_first[2]),
                        std::fma(-cpx[2], tr, bp.minus_second[2]),
                        b10, b00, bp01, Iz);

                    constexpr int s_j = La + 1;
                    constexpr int s_k = (Lb + 1) * s_j;
                    constexpr int s_l = (Lc + 1) * s_k;
                    int out_idx = 0;
                    for (int ia = 0; ia < kNa; ++ia) {
                        const GpuCcaComp ca = gpu_cca_component(La, ia);
                        for (int ib_c = 0; ib_c < kNb; ++ib_c) {
                            const GpuCcaComp cb = gpu_cca_component(Lb, ib_c);
                            const int bx = cb.lx * s_j + ca.lx;
                            const int by = cb.ly * s_j + ca.ly;
                            const int bz = cb.lz * s_j + ca.lz;
                            for (int ic = 0; ic < kNc; ++ic) {
                                const GpuCcaComp cc = gpu_cca_component(Lc, ic);
                                for (int id = 0; id < kNd; ++id, ++out_idx) {
                                    const GpuCcaComp cd = gpu_cca_component(Ld, id);
                                    const double vx = Ix[cd.lx * s_l + cc.lx * s_k + bx];
                                    const double vy = Iy[cd.ly * s_l + cc.ly * s_k + by];
                                    const double vz = Iz[cd.lz * s_l + cc.lz * s_k + bz];
                                    eri0[out_idx] = std::fma(vx * vy, vz, eri0[out_idx]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;
    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    double eri1[kNCart4];
    const double* eri_out = transform_quartet_4axis_small_device(
        La, Lb, Lc, Ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        *tables.fused_xform, eri0, eri1);

    const double deg =
        ((i == j) ? 0.5 : 1.0) *
        ((k == l) ? 0.5 : 1.0) *
        ((i == k && j == l) ? 0.5 : 1.0);
    const double scale = deg * prescale;

    const auto off_i = static_cast<std::size_t>(si.bf_offset);
    const auto off_j = static_cast<std::size_t>(sj.bf_offset);
    const auto off_k = static_cast<std::size_t>(sk.bf_offset);
    const auto off_l = static_cast<std::size_t>(sl.bf_offset);
    const std::size_t mat_elems = nbf * nbf;

    const int d0 = si.dim_out;
    const int d1 = sj.dim_out;
    const int d2 = sk.dim_out;
    const int d3 = sl.dim_out;
    const int s_c = d3;
    const int s_b = d2 * d3;
    const int s_a = d1 * s_b;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
        double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

        // Zero-extra-storage coalesced J & K scatter: reduces software 64-bit CAS
        // atomicAdd count by 3x-7.7x vs element-by-element scatter on sm_61.
        if (J != nullptr) {
            for (int a = 0; a < d0; ++a) {
                const std::size_t mu = off_i + static_cast<std::size_t>(a);
                for (int b = 0; b < d1; ++b) {
                    const std::size_t nu = off_j + static_cast<std::size_t>(b);
                    const double* g_ab = eri_out + a * s_a + b * s_b;
                    double acc = 0.0;
                    for (int c = 0; c < d2; ++c) {
                        const std::size_t kap = off_k + static_cast<std::size_t>(c);
                        for (int d = 0; d < d3; ++d) {
                            const std::size_t lam = off_l + static_cast<std::size_t>(d);
                            const double d_kl = d_is_sym
                                ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                                : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                            acc = std::fma(g_ab[c * s_c + d], d_kl, acc);
                        }
                    }
                    const double val = scale * acc;
                    if (val != 0.0) gpu_atomic_add_f64(J + mu * nbf + nu, val);
                }
            }
            for (int c = 0; c < d2; ++c) {
                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                for (int d = 0; d < d3; ++d) {
                    const std::size_t lam = off_l + static_cast<std::size_t>(d);
                    const int cd_off = c * s_c + d;
                    double acc = 0.0;
                    for (int a = 0; a < d0; ++a) {
                        const std::size_t mu = off_i + static_cast<std::size_t>(a);
                        for (int b = 0; b < d1; ++b) {
                            const std::size_t nu = off_j + static_cast<std::size_t>(b);
                            const double d_ij = d_is_sym
                                ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                                : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                            acc = std::fma(eri_out[a * s_a + b * s_b + cd_off], d_ij, acc);
                        }
                    }
                    const double val = scale * acc;
                    if (val != 0.0) gpu_atomic_add_f64(J + kap * nbf + lam, val);
                }
            }
        }

        if (K != nullptr) {
            if (d_is_sym) {
                for (int a = 0; a < d0; ++a) {
                    const std::size_t mu = off_i + static_cast<std::size_t>(a);
                    const int a_off = a * s_a;
                    for (int c = 0; c < d2; ++c) {
                        const std::size_t kap = off_k + static_cast<std::size_t>(c);
                        const int ac_off = a_off + c * s_c;
                        double acc = 0.0;
                        for (int b = 0; b < d1; ++b) {
                            const std::size_t nu = off_j + static_cast<std::size_t>(b);
                            const double* g_abc = eri_out + ac_off + b * s_b;
                            for (int d = 0; d < d3; ++d) {
                                const std::size_t lam = off_l + static_cast<std::size_t>(d);
                                acc = std::fma(g_abc[d], gpu_ldg(D + nu * nbf + lam), acc);
                            }
                        }
                        const double val = scale * acc;
                        if (val != 0.0) gpu_atomic_add_f64(K + mu * nbf + kap, val);
                    }
                    for (int d = 0; d < d3; ++d) {
                        const std::size_t lam = off_l + static_cast<std::size_t>(d);
                        const int ad_off = a_off + d;
                        double acc = 0.0;
                        for (int b = 0; b < d1; ++b) {
                            const std::size_t nu = off_j + static_cast<std::size_t>(b);
                            const int abd_off = ad_off + b * s_b;
                            for (int c = 0; c < d2; ++c) {
                                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                                acc = std::fma(
                                    eri_out[abd_off + c * s_c], gpu_ldg(D + nu * nbf + kap), acc);
                            }
                        }
                        const double val = scale * acc;
                        if (val != 0.0) gpu_atomic_add_f64(K + mu * nbf + lam, val);
                    }
                }
                for (int b = 0; b < d1; ++b) {
                    const std::size_t nu = off_j + static_cast<std::size_t>(b);
                    const int b_off = b * s_b;
                    for (int c = 0; c < d2; ++c) {
                        const std::size_t kap = off_k + static_cast<std::size_t>(c);
                        const int bc_off = b_off + c * s_c;
                        double acc = 0.0;
                        for (int a = 0; a < d0; ++a) {
                            const std::size_t mu = off_i + static_cast<std::size_t>(a);
                            const double* g_abc = eri_out + a * s_a + bc_off;
                            for (int d = 0; d < d3; ++d) {
                                const std::size_t lam = off_l + static_cast<std::size_t>(d);
                                acc = std::fma(g_abc[d], gpu_ldg(D + mu * nbf + lam), acc);
                            }
                        }
                        const double val = scale * acc;
                        if (val != 0.0) gpu_atomic_add_f64(K + nu * nbf + kap, val);
                    }
                    for (int d = 0; d < d3; ++d) {
                        const std::size_t lam = off_l + static_cast<std::size_t>(d);
                        const int bd_off = b_off + d;
                        double acc = 0.0;
                        for (int a = 0; a < d0; ++a) {
                            const std::size_t mu = off_i + static_cast<std::size_t>(a);
                            const int abd_off = a * s_a + bd_off;
                            for (int c = 0; c < d2; ++c) {
                                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                                acc = std::fma(
                                    eri_out[abd_off + c * s_c], gpu_ldg(D + mu * nbf + kap), acc);
                            }
                        }
                        const double val = scale * acc;
                        if (val != 0.0) gpu_atomic_add_f64(K + nu * nbf + lam, val);
                    }
                }
            } else {
                for (int a = 0; a < d0; ++a) {
                    const std::size_t mu = off_i + static_cast<std::size_t>(a);
                    const int a_off = a * s_a;
                    for (int c = 0; c < d2; ++c) {
                        const std::size_t kap = off_k + static_cast<std::size_t>(c);
                        const int ac_off = a_off + c * s_c;
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int b = 0; b < d1; ++b) {
                            const std::size_t nu = off_j + static_cast<std::size_t>(b);
                            const double* g_abc = eri_out + ac_off + b * s_b;
                            for (int d = 0; d < d3; ++d) {
                                const std::size_t lam = off_l + static_cast<std::size_t>(d);
                                const double g = g_abc[d];
                                acc0 = std::fma(g, gpu_ldg(D + nu * nbf + lam), acc0);
                                acc1 = std::fma(g, gpu_ldg(D + lam * nbf + nu), acc1);
                            }
                        }
                        const double v0 = scale * acc0;
                        const double v1 = scale * acc1;
                        if (v0 != 0.0) gpu_atomic_add_f64(K + mu * nbf + kap, v0);
                        if (v1 != 0.0) gpu_atomic_add_f64(K + kap * nbf + mu, v1);
                    }
                    for (int d = 0; d < d3; ++d) {
                        const std::size_t lam = off_l + static_cast<std::size_t>(d);
                        const int ad_off = a_off + d;
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int b = 0; b < d1; ++b) {
                            const std::size_t nu = off_j + static_cast<std::size_t>(b);
                            const int abd_off = ad_off + b * s_b;
                            for (int c = 0; c < d2; ++c) {
                                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                                const double g = eri_out[abd_off + c * s_c];
                                acc0 = std::fma(g, gpu_ldg(D + nu * nbf + kap), acc0);
                                acc1 = std::fma(g, gpu_ldg(D + kap * nbf + nu), acc1);
                            }
                        }
                        const double v0 = scale * acc0;
                        const double v1 = scale * acc1;
                        if (v0 != 0.0) gpu_atomic_add_f64(K + mu * nbf + lam, v0);
                        if (v1 != 0.0) gpu_atomic_add_f64(K + lam * nbf + mu, v1);
                    }
                }
                for (int b = 0; b < d1; ++b) {
                    const std::size_t nu = off_j + static_cast<std::size_t>(b);
                    const int b_off = b * s_b;
                    for (int c = 0; c < d2; ++c) {
                        const std::size_t kap = off_k + static_cast<std::size_t>(c);
                        const int bc_off = b_off + c * s_c;
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int a = 0; a < d0; ++a) {
                            const std::size_t mu = off_i + static_cast<std::size_t>(a);
                            const double* g_abc = eri_out + a * s_a + bc_off;
                            for (int d = 0; d < d3; ++d) {
                                const std::size_t lam = off_l + static_cast<std::size_t>(d);
                                const double g = g_abc[d];
                                acc0 = std::fma(g, gpu_ldg(D + mu * nbf + lam), acc0);
                                acc1 = std::fma(g, gpu_ldg(D + lam * nbf + mu), acc1);
                            }
                        }
                        const double v0 = scale * acc0;
                        const double v1 = scale * acc1;
                        if (v0 != 0.0) gpu_atomic_add_f64(K + nu * nbf + kap, v0);
                        if (v1 != 0.0) gpu_atomic_add_f64(K + kap * nbf + nu, v1);
                    }
                    for (int d = 0; d < d3; ++d) {
                        const std::size_t lam = off_l + static_cast<std::size_t>(d);
                        const int bd_off = b_off + d;
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int a = 0; a < d0; ++a) {
                            const std::size_t mu = off_i + static_cast<std::size_t>(a);
                            const int abd_off = a * s_a + bd_off;
                            for (int c = 0; c < d2; ++c) {
                                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                                const double g = eri_out[abd_off + c * s_c];
                                acc0 = std::fma(g, gpu_ldg(D + mu * nbf + kap), acc0);
                                acc1 = std::fma(g, gpu_ldg(D + kap * nbf + mu), acc1);
                            }
                        }
                        const double v0 = scale * acc0;
                        const double v1 = scale * acc1;
                        if (v0 != 0.0) gpu_atomic_add_f64(K + nu * nbf + lam, v0);
                        if (v1 != 0.0) gpu_atomic_add_f64(K + lam * nbf + nu, v1);
                    }
                }
            }
        }
    }
}

template <int La, int Lb, int Lc, int Ld>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_scatter_tier1_quartet_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J,
    double* __restrict__ K) noexcept
{
    evaluate_and_scatter_tier1_quartet_device<La, Lb, Lc, Ld>(
        bp_entry, kp_entry, shells, prim_pairs, rsh, prescale, tables,
        nbf, 1u, D, nullptr, d_is_sym, J, K);
}

}  // namespace libaoint::gpu::detail
