// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for `libaoint::gpu::contract_2body_deriv2*`:
//   - Quartet atom grouping (including floating centers `atom < 0`) and
//     translational-invariance highest-cost group omission (`ext_pos = 2` on
//     kept centers, `0` on omitted centers)
//   - Branch-free group-level 1D/2D Rys derivative contraction directly
//     against transposed weight tensor `W_cart = prescale * (T^T W)` into at
//     most 45 upper-triangle scalar register accumulators (`6` for 2-group,
//     `21` for 3-group, `45` for 4-group quartets)
//   - Exact translational-invariance Hessian block recovery matching
//     `libaoint::engine::recover_skipped_atom_hess` and atomic accumulation
//     into `hess_out[(3 * natoms) * (3 * natoms)]`.

#pragma once

#include "deriv1_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kMaxDeriv2KeptTri = 45;     // 9 * 10 / 2 (`K <= 3` kept groups)
inline constexpr int kMaxDeriv2VrrAxis = 1715;   // (4+2+1)^3 * (4+1) for `l <= 4`

// ---------------------------------------------------------------------------
// Quartet atom-group plan for 2nd nuclear derivatives (`deriv_order == 2`)
// ---------------------------------------------------------------------------
struct GpuQuartetDeriv2Plan {
    int group_count = 0;
    int skipped_group = -1;
    int kept_group_count = 0;         // K = group_count - 1 in {0..3}
    int n_kept_tri = 0;               // 3*K*(3*K + 1)/2 in {0, 6, 21, 45}
    int atom_of_group[4]{-1, -1, -1, -1};
    int compact_slot_of_group[4]{-1, -1, -1, -1};
    int group_of_kept[3]{-1, -1, -1};
    int n_act_pos = 0;
    int act_pos[3]{0, 0, 0};          // active shell slots in 0..3 (`<= 3` slots)
    int act_slot[3]{0, 0, 0};         // kept group index `0..K-1` of `act_pos[m]`
    std::uint8_t ext_pos[4]{0, 0, 0, 0};  // 2 for kept slots, 0 for skipped slots
};

LIBAOINT_GPU_HOST_DEVICE inline GpuQuartetDeriv2Plan make_quartet_deriv2_plan_device(
    const int atoms[4],
    const int l_arr[4]) noexcept
{
    GpuQuartetDeriv2Plan plan{};
    int group_of_pos[4]{-1, -1, -1, -1};
    int score_of_group[4]{0, 0, 0, 0};

    for (int pos = 0; pos < 4; ++pos) {
        const int atom = atoms[pos];
        int g = -1;
        if (atom >= 0) {
            for (int idx = 0; idx < plan.group_count; ++idx) {
                if (plan.atom_of_group[idx] == atom) {
                    g = idx;
                    break;
                }
            }
        }
        if (g < 0) {
            g = plan.group_count++;
            plan.atom_of_group[g] = (atom >= 0) ? atom : (-1 - pos);
        }
        group_of_pos[pos] = g;
        const int l = l_arr[pos];
        score_of_group[g] += 24 + l * (l + 3) + ((atom < 0) ? 2 : 0);
    }

    if (plan.group_count <= 1) {
        plan.skipped_group = (plan.group_count == 1) ? 0 : -1;
        return plan;
    }

    int best_g = 0;
    int best_score = score_of_group[0];
    for (int g = 1; g < plan.group_count; ++g) {
        if (score_of_group[g] > best_score) {
            best_score = score_of_group[g];
            best_g = g;
        }
    }
    plan.skipped_group = best_g;

    int next_compact = 0;
    for (int g = 0; g < plan.group_count; ++g) {
        if (g == plan.skipped_group) {
            plan.compact_slot_of_group[g] = -1;
        } else {
            plan.group_of_kept[next_compact] = g;
            plan.compact_slot_of_group[g] = next_compact++;
        }
    }
    plan.kept_group_count = next_compact;
    const int ncoord_kept = 3 * next_compact;
    plan.n_kept_tri = ncoord_kept * (ncoord_kept + 1) / 2;

    for (int pos = 0; pos < 4; ++pos) {
        const int g = group_of_pos[pos];
        if (g != plan.skipped_group) {
            const int m = plan.n_act_pos++;
            plan.act_pos[m] = pos;
            plan.act_slot[m] = plan.compact_slot_of_group[g];
            plan.ext_pos[pos] = 2u;
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Evaluate 1D first (`g1[u]`) and second (`g2[u][v]`, `u <= v`) group
// derivatives along a single Cartesian axis at offset `e_ax` in `I_ax`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_1d_group_d1_d2_device(
    const GpuQuartetDeriv2Plan& plan,
    const double* __restrict__ I_ax,
    int e_ax,
    const int step_pos[4],
    const int pw[4],
    const double two_a[4],
    double (&g1)[3],
    double (&g2)[3][3]) noexcept
{
    const double i0 = I_ax[e_ax];
    for (int m = 0; m < plan.n_act_pos; ++m) {
        const int pos = plan.act_pos[m];
        const int u = plan.act_slot[m];
        const int st = step_pos[pos];
        const int p = pw[pos];
        const double ta = two_a[pos];

        double d1 = ta * I_ax[e_ax + st];
        if (p > 0) d1 -= static_cast<double>(p) * I_ax[e_ax - st];
        g1[u] += d1;

        double d2 = (ta * ta) * I_ax[e_ax + 2 * st] -
                    (ta * static_cast<double>(2 * p + 1)) * i0;
        if (p >= 2) {
            d2 += static_cast<double>(p * (p - 1)) * I_ax[e_ax - 2 * st];
        }
        g2[u][u] += d2;
    }

    for (int m1 = 0; m1 < plan.n_act_pos; ++m1) {
        const int pos1 = plan.act_pos[m1];
        const int u1 = plan.act_slot[m1];
        const int s1 = step_pos[pos1];
        const int p1 = pw[pos1];
        const double ta1 = two_a[pos1];

        for (int m2 = m1 + 1; m2 < plan.n_act_pos; ++m2) {
            const int pos2 = plan.act_pos[m2];
            const int u2 = plan.act_slot[m2];
            const int s2 = step_pos[pos2];
            const int p2 = pw[pos2];
            const double ta2 = two_a[pos2];

            double d11 = (ta1 * ta2) * I_ax[e_ax + s1 + s2];
            if (p2 > 0) {
                d11 -= (ta1 * static_cast<double>(p2)) * I_ax[e_ax + s1 - s2];
            }
            if (p1 > 0) {
                d11 -= (ta2 * static_cast<double>(p1)) * I_ax[e_ax - s1 + s2];
            }
            if (p1 > 0 && p2 > 0) {
                d11 += static_cast<double>(p1 * p2) * I_ax[e_ax - s1 - s2];
            }

            if (u1 == u2) {
                g2[u1][u1] += 2.0 * d11;
            } else if (u1 < u2) {
                g2[u1][u2] += d11;
            } else {
                g2[u2][u1] += d11;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Accumulate one Cartesian component `(ex, ey, ez)` weighted by `wv` into the
// block-packed upper-triangle accumulator `kept_hess[0 .. plan.n_kept_tri - 1]`.
// Note: `Iy` carries the Rys quadrature weight `prefW`, while `Ix` and `Iz`
// carry unit seed `1.0`, so every 3-axis product has `prefW` linearly once.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void accumulate_cart_deriv2_kept_hess_device(
    const GpuQuartetDeriv2Plan& plan,
    double wv,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    int ex,
    int ey,
    int ez,
    const int step_pos[4],
    const int pw_x[4],
    const int pw_y[4],
    const int pw_z[4],
    const double two_a[4],
    double* __restrict__ kept_hess) noexcept
{
    double g1_x[3]{0.0, 0.0, 0.0}, g2_x[3][3]{};
    double g1_y[3]{0.0, 0.0, 0.0}, g2_y[3][3]{};
    double g1_z[3]{0.0, 0.0, 0.0}, g2_z[3][3]{};

    eval_1d_group_d1_d2_device(plan, Ix, ex, step_pos, pw_x, two_a, g1_x, g2_x);
    eval_1d_group_d1_d2_device(plan, Iy, ey, step_pos, pw_y, two_a, g1_y, g2_y);
    eval_1d_group_d1_d2_device(plan, Iz, ez, step_pos, pw_z, two_a, g1_z, g2_z);

    const double ix0 = Ix[ex];
    const double iy0 = Iy[ey];
    const double iz0 = Iz[ez];

    int out = 0;
    for (int u = 0; u < plan.kept_group_count; ++u) {
        // Diagonal 3x3 upper triangle: (xx, xy, xz, yy, yz, zz)
        kept_hess[out + 0] = std::fma(wv, (g2_x[u][u] * iy0) * iz0, kept_hess[out + 0]);
        kept_hess[out + 1] = std::fma(wv, (g1_x[u] * g1_y[u]) * iz0, kept_hess[out + 1]);
        kept_hess[out + 2] = std::fma(wv, (g1_x[u] * iy0) * g1_z[u], kept_hess[out + 2]);
        kept_hess[out + 3] = std::fma(wv, (ix0 * g2_y[u][u]) * iz0, kept_hess[out + 3]);
        kept_hess[out + 4] = std::fma(wv, ix0 * (g1_y[u] * g1_z[u]), kept_hess[out + 4]);
        kept_hess[out + 5] = std::fma(wv, (ix0 * iy0) * g2_z[u][u], kept_hess[out + 5]);
        out += 6;

        // Off-diagonal 3x3 blocks `(u, v)` (`u < v`): 9 entries
        for (int v = u + 1; v < plan.kept_group_count; ++v) {
            kept_hess[out + 0] = std::fma(wv, (g2_x[u][v] * iy0) * iz0, kept_hess[out + 0]);
            kept_hess[out + 1] = std::fma(wv, (g1_x[u] * g1_y[v]) * iz0, kept_hess[out + 1]);
            kept_hess[out + 2] = std::fma(wv, (g1_x[u] * iy0) * g1_z[v], kept_hess[out + 2]);
            kept_hess[out + 3] = std::fma(wv, (g1_x[v] * g1_y[u]) * iz0, kept_hess[out + 3]);
            kept_hess[out + 4] = std::fma(wv, (ix0 * g2_y[u][v]) * iz0, kept_hess[out + 4]);
            kept_hess[out + 5] = std::fma(wv, ix0 * (g1_y[u] * g1_z[v]), kept_hess[out + 5]);
            kept_hess[out + 6] = std::fma(wv, (g1_x[v] * iy0) * g1_z[u], kept_hess[out + 6]);
            kept_hess[out + 7] = std::fma(wv, ix0 * (g1_y[v] * g1_z[u]), kept_hess[out + 7]);
            kept_hess[out + 8] = std::fma(wv, (ix0 * iy0) * g2_z[u][v], kept_hess[out + 8]);
            out += 9;
        }
    }
}

// ---------------------------------------------------------------------------
// Recover omitted atom-group Hessian rows/cols/diagonal via translational
// invariance (exact mirror of `libaoint::engine::recover_skipped_atom_hess`)
// and scatter nuclear atom blocks (`atom >= 0`) into `hess_out`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void recover_skipped_atom_hess_device(
    int group_count,
    int skipped_group,
    double (&h_grp)[12][12]) noexcept
{
    if (skipped_group < 0 || skipped_group >= group_count) return;
    const int ncoord = 3 * group_count;
    for (int p = 0; p < ncoord; ++p) {
        if ((p / 3) == skipped_group) continue;
        for (int ax2 = 0; ax2 < 3; ++ax2) {
            double s = 0.0;
            for (int g2 = 0; g2 < group_count; ++g2) {
                if (g2 != skipped_group) s += h_grp[p][3 * g2 + ax2];
            }
            const int s2 = 3 * skipped_group + ax2;
            h_grp[p][s2] = -s;
            h_grp[s2][p] = -s;
        }
    }
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const int s1 = 3 * skipped_group + ax1;
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const int s2 = 3 * skipped_group + ax2;
            double sum1 = 0.0;
            double sum2 = 0.0;
            for (int g1 = 0; g1 < group_count; ++g1) {
                if (g1 != skipped_group) {
                    sum1 += h_grp[3 * g1 + ax1][s2];
                    sum2 += h_grp[3 * g1 + ax2][s1];
                }
            }
            const double val = -0.5 * (sum1 + sum2);
            h_grp[s1][s2] = val;
            h_grp[s2][s1] = val;
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void finalize_and_scatter_quartet_deriv2_device(
    const GpuQuartetDeriv2Plan& plan,
    const double* __restrict__ kept_hess,
    int natoms,
    double* __restrict__ hess_out) noexcept
{
    double h_grp[12][12]{};

    int in = 0;
    for (int u = 0; u < plan.kept_group_count; ++u) {
        const int g1 = plan.group_of_kept[u];
        const int b1 = 3 * g1;
        const double hxx = kept_hess[in + 0];
        const double hxy = kept_hess[in + 1];
        const double hxz = kept_hess[in + 2];
        const double hyy = kept_hess[in + 3];
        const double hyz = kept_hess[in + 4];
        const double hzz = kept_hess[in + 5];
        in += 6;

        h_grp[b1 + 0][b1 + 0] = hxx;
        h_grp[b1 + 0][b1 + 1] = hxy;
        h_grp[b1 + 1][b1 + 0] = hxy;
        h_grp[b1 + 0][b1 + 2] = hxz;
        h_grp[b1 + 2][b1 + 0] = hxz;
        h_grp[b1 + 1][b1 + 1] = hyy;
        h_grp[b1 + 1][b1 + 2] = hyz;
        h_grp[b1 + 2][b1 + 1] = hyz;
        h_grp[b1 + 2][b1 + 2] = hzz;

        for (int v = u + 1; v < plan.kept_group_count; ++v) {
            const int g2 = plan.group_of_kept[v];
            const int b2 = 3 * g2;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    const double val = kept_hess[in + 3 * ax1 + ax2];
                    h_grp[b1 + ax1][b2 + ax2] = val;
                    h_grp[b2 + ax2][b1 + ax1] = val;
                }
            }
            in += 9;
        }
    }

    recover_skipped_atom_hess_device(plan.group_count, plan.skipped_group, h_grp);

    const std::size_t ncoord_tot = 3u * static_cast<std::size_t>(natoms);
    for (int g1 = 0; g1 < plan.group_count; ++g1) {
        const int a1 = plan.atom_of_group[g1];
        if (a1 < 0 || a1 >= natoms) continue;
        for (int g2 = 0; g2 < plan.group_count; ++g2) {
            const int a2 = plan.atom_of_group[g2];
            if (a2 < 0 || a2 >= natoms) continue;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                double* dst_row =
                    hess_out +
                    (3u * static_cast<std::size_t>(a1) + static_cast<std::size_t>(ax1)) *
                        ncoord_tot +
                    3u * static_cast<std::size_t>(a2);
                const double* src_row = h_grp[3 * g1 + ax1] + 3 * g2;
                if (src_row[0] != 0.0) gpu_atomic_add_f64(dst_row + 0, src_row[0]);
                if (src_row[1] != 0.0) gpu_atomic_add_f64(dst_row + 1, src_row[1]);
                if (src_row[2] != 0.0) gpu_atomic_add_f64(dst_row + 2, src_row[2]);
            }
        }
    }
}

// Exact upper bound on 1D VRR axis volume `(la_ext+1)*(lb_ext+1)*(lc_ext+1)*(ld_ext+1)`
// for `deriv_order == 2` where translational invariance always omits >= 1 shell center.
LIBAOINT_GPU_HOST_DEVICE constexpr int deriv2_max_vrr_vol(
    int la, int lb, int lc, int ld) noexcept
{
    int best = 1;
    const int l_arr[4] = {la, lb, lc, ld};
    for (int skip = 0; skip < 4; ++skip) {
        int vol = 1;
        for (int p = 0; p < 4; ++p) {
            vol *= (l_arr[p] + ((p == skip) ? 1 : 3));
        }
        if (vol > best) best = vol;
    }
    return best;
}

// Compile-time specialized 1-thread-per-quartet 4c 2nd-derivative Hessian contraction
// (`0 <= La + Lb + Lc + Ld <= 2`, `kNCart4 <= 9`, `kVrrCap <= 81`, `kNRoots <= 2`).
// For `L_total <= 1` (`kVrrCap <= 54`), all of `Ix, Iy, Iz` and `w_buf0` reside in
// on-chip shared memory; for `L_total == 2` (`kVrrCap <= 81`), `Ix, Iy` and `w_buf0`
// reside in shared memory (`<= 43.3 KB < 48 KB`) and `Iz` (`<= 648 B`) is local.
template <int La, int Lb, int Lc, int Ld>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv2_tier1_static_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ s_vrr_thr,
    double* __restrict__ s_iz_opt,
    double* __restrict__ s_w_thr,
    double* __restrict__ hess_out) noexcept
{
    static_assert(La + Lb + Lc + Ld <= 2,
                  "Tier-1 static deriv2 requires L_total <= 2");
    constexpr int kNa = gpu_ncart(La);
    constexpr int kNb = gpu_ncart(Lb);
    constexpr int kNc = gpu_ncart(Lc);
    constexpr int kNd = gpu_ncart(Ld);
    constexpr int kNCart4 = kNa * kNb * kNc * kNd;
    constexpr int kNRoots = (La + Lb + Lc + Ld + 2) / 2 + 1;
    constexpr int kVrrCap = deriv2_max_vrr_vol(La, Lb, Lc, Ld);
    static_assert(2 * kVrrCap >= kNCart4, "Shared VRR slot overlays w_buf1");

    if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;

    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    if (si.atom == sj.atom && si.atom == sk.atom && si.atom == sl.atom) {
        return;
    }

    const double mult = gpu_canonical_multiplicity(i, j, k, l);
    const double w_l1 = build_quartet_energy_weights_serial_device(
        nbf,
        si.dim_out, sj.dim_out, sk.dim_out, sl.dim_out,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        mult, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale, s_w_thr);
    if (!(w_l1 > 0.0)) return;

    const double* w_xform = transform_quartet_4axis_transpose_serial_device(
        La, Lb, Lc, Ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, s_w_thr, s_vrr_thr);
    if (w_xform != s_w_thr) {
        for (int m = 0; m < kNCart4; ++m) s_w_thr[m] = w_xform[m];
    }
    const double* w_cart = s_w_thr;

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    const int l_arr[4] = {La, Lb, Lc, Ld};
    const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0 || plan.n_kept_tri <= 0) return;

    const int la_ext = La + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = Lb + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = Lc + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = Ld + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double iz_local[(3 * kVrrCap + kNCart4 <= 188) ? 1 : kVrrCap];
    double* Ix = s_vrr_thr;
    double* Iy = s_vrr_thr + kVrrCap;
    double* Iz = (s_iz_opt != nullptr) ? s_iz_opt : iz_local;
    double t2_arr[2 * kNRoots];
    double prefW_arr[2 * kNRoots];
    double kept_hess[kMaxDeriv2KeptTri]{};

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[4] = {
                bp.two_alpha_a, bp.two_alpha_b,
                kp.two_alpha_a, kp.two_alpha_b,
            };

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
            const double ex41 = rsqrt_s * rsqrt_s;
            const double rho = (bp.zeta * kp.zeta) * ex41;
            const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
            const double T = rho * std::fma(pqx, pqx, std::fma(pqy, pqy, pqz * pqz));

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
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < kNa; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(La, ia);
                    for (int ib_c = 0; ib_c < kNb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(Lb, ib_c);
                        const int ab_x = cb.lx * s_j + ca.lx;
                        const int ab_y = cb.ly * s_j + ca.ly;
                        const int ab_z = cb.lz * s_j + ca.lz;
                        for (int ic = 0; ic < kNc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(Lc, ic);
                            const int abc_x = cc.lx * s_k + ab_x;
                            const int abc_y = cc.ly * s_k + ab_y;
                            const int abc_z = cc.lz * s_k + ab_z;
                            for (int id = 0; id < kNd; ++id, ++out_idx) {
                                const double wv = w_cart[out_idx];
                                if (wv == 0.0) continue;

                                const GpuCcaComp cd = gpu_cca_component(Ld, id);
                                const int ex = cd.lx * s_l + abc_x;
                                const int ey = cd.ly * s_l + abc_y;
                                const int ez = cd.lz * s_l + abc_z;
                                const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                                const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                                const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                                accumulate_cart_deriv2_kept_hess_device(
                                    plan, wv, Ix, Iy, Iz, ex, ey, ez,
                                    step_pos, pw_x, pw_y, pw_z, two_a, kept_hess);
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_and_scatter_quartet_deriv2_device(plan, kept_hess, natoms, hess_out);
}

// ---------------------------------------------------------------------------
// Host/device single-thread 4c 2nd-derivative quartet Hessian contraction
// (`w_buf0`, `w_buf1` each of capacity `ncart(la)*ncart(lb)*ncart(lc)*ncart(ld)`,
//  `vrr_buf` of capacity `3 * vrr_axis_vol`).
// Used directly by Tier-1 GPU threads (`L_total <= 2`, `ncart_4 <= 9`,
// `vrr_axis_vol <= 81`) and by host numerical verification across all `l <= 4`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv2_serial_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ vrr_buf,
    double* __restrict__ hess_out) noexcept
{
    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;

    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
        atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
        return;
    }

    const int l_arr[4] = {si.l, sj.l, sk.l, sl.l};
    const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0 || plan.n_kept_tri <= 0) return;

    const double mult = gpu_canonical_multiplicity(i, j, k, l);
    const double w_l1 = build_quartet_energy_weights_serial_device(
        nbf,
        si.dim_out, sj.dim_out, sk.dim_out, sl.dim_out,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        mult, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale, w_buf0);
    if (!(w_l1 > 0.0)) return;

    const double* w_cart = transform_quartet_4axis_transpose_serial_device(
        si.l, sj.l, sk.l, sl.l,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int la_ext = si.l + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = sj.l + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = sk.l + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = sl.l + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int vrr_vol = (ld_ext + 1) * s_l;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double* Ix = vrr_buf;
    double* Iy = vrr_buf + vrr_vol;
    double* Iz = vrr_buf + 2 * vrr_vol;

    const int na = gpu_ncart(si.l);
    const int nb = gpu_ncart(sj.l);
    const int nc = gpu_ncart(sk.l);
    const int nd = gpu_ncart(sl.l);
    const int nroots = (si.l + sj.l + sk.l + sl.l + 2) / 2 + 1;  // <= 10

    double t2_arr[2 * 10];
    double prefW_arr[2 * 10];
    double kept_hess[kMaxDeriv2KeptTri]{};

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[4] = {
                bp.two_alpha_a, bp.two_alpha_b,
                kp.two_alpha_a, kp.two_alpha_b,
            };

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            const int total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(si.l, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(sj.l, ib_c);
                        const int ab_x = cb.lx * s_j + ca.lx;
                        const int ab_y = cb.ly * s_j + ca.ly;
                        const int ab_z = cb.lz * s_j + ca.lz;
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(sk.l, ic);
                            const int abc_x = cc.lx * s_k + ab_x;
                            const int abc_y = cc.ly * s_k + ab_y;
                            const int abc_z = cc.lz * s_k + ab_z;
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const double wv = w_cart[out_idx];
                                if (wv == 0.0) continue;

                                const GpuCcaComp cd = gpu_cca_component(sl.l, id);
                                const int ex = cd.lx * s_l + abc_x;
                                const int ey = cd.ly * s_l + abc_y;
                                const int ez = cd.lz * s_l + abc_z;
                                const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                                const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                                const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                                accumulate_cart_deriv2_kept_hess_device(
                                    plan, wv, Ix, Iy, Iz, ex, ey, ez,
                                    step_pos, pw_x, pw_y, pw_z, two_a, kept_hess);
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_and_scatter_quartet_deriv2_device(plan, kept_hess, natoms, hess_out);
}

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv2_serial_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D,
    bool d_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ vrr_buf,
    double* __restrict__ hess_out) noexcept
{
    evaluate_and_contract_deriv2_serial_device(
        bp_entry, kp_entry, shells, prim_pairs, rsh, prescale, tables,
        nbf, natoms, D, d_is_sym, nullptr, true, j_scale, k_scale,
        w_buf0, w_buf1, vrr_buf, hess_out);
}

}  // namespace libaoint::gpu::detail
