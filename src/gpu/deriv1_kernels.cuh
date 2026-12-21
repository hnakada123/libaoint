// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for `libaoint::gpu::contract_2body_deriv1*`:
//   - Density-weighted 1st-derivative energy screening factors matching
//     `libaoint::ShellBlockNorms::{energy_bra_bound, energy_quartet_factor}`
//   - Quartet atom grouping (including floating centers `atom < 0`) and
//     translational-invariance highest-cost group omission & recovery
//   - Quartet energy weight tensor `W` builder + transposed 4-axis
//     `W -> W_cart = prescale * (T^T W)` transformation (1 Cartesian buffer)
//   - On-the-fly Direct Rys 1st-derivative contraction (`L_total <= 3` Tier-1
//     register routine + general host/device serial reference routine).

#pragma once

#include "device_tables.cuh"
#include "fock_kernels.cuh"
#include "fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#ifndef LIBAOINT_GPU_RSQRT_DEFINED
#define LIBAOINT_GPU_RSQRT_DEFINED
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double gpu_rsqrt(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::rsqrt(x);
#else
    return 1.0 / std::sqrt(x);
#endif
}
#endif

// ---------------------------------------------------------------------------
// Energy-contraction density bounds (exact mirror of `src/schwarz.cpp`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double gpu_canonical_multiplicity(
    int i, int j, int k, int l) noexcept
{
    const int p1 = (i >= j) ? i : j;
    const int q1 = (i >= j) ? j : i;
    const int p2 = (k >= l) ? k : l;
    const int q2 = (k >= l) ? l : k;
    return ((p1 == q1) ? 1.0 : 2.0) *
           ((p2 == q2) ? 1.0 : 2.0) *
           ((p1 == p2 && q1 == q2) ? 1.0 : 2.0);
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_energy_bra_bound(
    int i,
    int j,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    double abs_j_scale,
    double abs_k_scale) noexcept
{
    const double pij = gpu_ldg(pair_l1 + i * nshells + j);
    const double ri = gpu_ldg(row_l1_max + i);
    const double rj = gpu_ldg(row_l1_max + j);
    return 4.0 * (abs_j_scale * pij * global_l1_max + abs_k_scale * ri * rj);
}

LIBAOINT_GPU_HOST_DEVICE inline double gpu_energy_quartet_factor(
    int i,
    int j,
    int k,
    int l,
    int nshells,
    const double* __restrict__ pair_l1,
    double abs_j_scale,
    double abs_k_scale) noexcept
{
    const double mult = gpu_canonical_multiplicity(i, j, k, l);
    const double pij = gpu_ldg(pair_l1 + i * nshells + j);
    const double pkl = gpu_ldg(pair_l1 + k * nshells + l);
    const double pik = gpu_ldg(pair_l1 + i * nshells + k);
    const double pjl = gpu_ldg(pair_l1 + j * nshells + l);
    const double pil = gpu_ldg(pair_l1 + i * nshells + l);
    const double pjk = gpu_ldg(pair_l1 + j * nshells + k);
    return 0.5 * mult *
           (abs_j_scale * pij * pkl +
            0.5 * abs_k_scale * (pik * pjl + pil * pjk));
}

// ---------------------------------------------------------------------------
// Quartet atom grouping + translational-invariance center omission plan
// ---------------------------------------------------------------------------
struct GpuQuartetDeriv1Plan {
    int group_count = 0;
    int skipped_group = -1;
    int atom_of_group[4]{-1, -1, -1, -1};
    int compact_slot_of_group[4]{-1, -1, -1, -1};  // 0..2 for kept groups, -1 for skipped
    int n_act_pos = 0;
    int act_pos[3]{0, 0, 0};          // active shell slots in 0..3 (`<= 3` slots)
    int act_slot[3]{0, 0, 0};         // compact accumulator slot `0..2` of `act_pos[m]`
    std::uint8_t ext_pos[4]{0, 0, 0, 0};  // 1 if slot `pos` is differentiated
};

LIBAOINT_GPU_HOST_DEVICE inline GpuQuartetDeriv1Plan make_quartet_deriv1_plan_device(
    const int atoms[4],
    const int l_arr[4]) noexcept
{
    GpuQuartetDeriv1Plan plan{};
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
        // Prefer omitting multi-center groups, higher-L shells, or floating centers
        const int l = l_arr[pos];
        score_of_group[g] += 16 + l * (l + 2) + ((atom < 0) ? 2 : 0);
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
            plan.compact_slot_of_group[g] = next_compact++;
        }
    }

    for (int pos = 0; pos < 4; ++pos) {
        const int g = group_of_pos[pos];
        if (g != plan.skipped_group) {
            const int m = plan.n_act_pos++;
            plan.act_pos[m] = pos;
            plan.act_slot[m] = plan.compact_slot_of_group[g];
            plan.ext_pos[pos] = 1u;
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Single-element quartet energy weight `W[a, b, c, d]` evaluator
// Exact match with `libaoint::engine::build_quartet_energy_weights`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double compute_quartet_energy_weight_elem_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    const double* __restrict__ D,
    bool d_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k) noexcept
{
    double w = 0.0;
    if (has_j) {
        const double d_ij_sym =
            d_is_sym ? gpu_ldg(D + mu * nbf + nu)
                     : (0.5 * (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu)));
        const double d_kl_sym =
            d_is_sym ? gpu_ldg(D + kap * nbf + lam)
                     : (0.5 * (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap)));
        w += c_j * d_ij_sym * d_kl_sym;
    }
    if (has_k) {
        const double d_mu_kap = gpu_ldg(D + mu * nbf + kap);
        const double d_nu_lam = gpu_ldg(D + nu * nbf + lam);
        const double d_mu_lam = gpu_ldg(D + mu * nbf + lam);
        const double d_nu_kap = gpu_ldg(D + nu * nbf + kap);
        if (d_is_sym) {
            w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
        } else {
            const double d_kap_mu = gpu_ldg(D + kap * nbf + mu);
            const double d_lam_nu = gpu_ldg(D + lam * nbf + nu);
            const double d_lam_mu = gpu_ldg(D + lam * nbf + mu);
            const double d_kap_nu = gpu_ldg(D + kap * nbf + nu);
            w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                            d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
        }
    }
    return w;
}

LIBAOINT_GPU_HOST_DEVICE inline double compute_uhf_quartet_energy_weight_elem_device(
    std::size_t nbf,
    std::size_t mu,
    std::size_t nu,
    std::size_t kap,
    std::size_t lam,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k) noexcept
{
    if (D_beta == nullptr) {
        return compute_quartet_energy_weight_elem_device(
            nbf, mu, nu, kap, lam, D_alpha, da_is_sym,
            c_j, c_k_sym, c_k_gen, has_j, has_k);
    }
    double w = 0.0;
    if (has_j) {
        const double da_ij =
            da_is_sym ? gpu_ldg(D_alpha + mu * nbf + nu)
                      : (0.5 * (gpu_ldg(D_alpha + mu * nbf + nu) +
                                gpu_ldg(D_alpha + nu * nbf + mu)));
        const double db_ij =
            db_is_sym ? gpu_ldg(D_beta + mu * nbf + nu)
                      : (0.5 * (gpu_ldg(D_beta + mu * nbf + nu) +
                                gpu_ldg(D_beta + nu * nbf + mu)));
        const double da_kl =
            da_is_sym ? gpu_ldg(D_alpha + kap * nbf + lam)
                      : (0.5 * (gpu_ldg(D_alpha + kap * nbf + lam) +
                                gpu_ldg(D_alpha + lam * nbf + kap)));
        const double db_kl =
            db_is_sym ? gpu_ldg(D_beta + kap * nbf + lam)
                      : (0.5 * (gpu_ldg(D_beta + kap * nbf + lam) +
                                gpu_ldg(D_beta + lam * nbf + kap)));
        w += c_j * (da_ij + db_ij) * (da_kl + db_kl);
    }
    if (has_k) {
        {
            const double d_mu_kap = gpu_ldg(D_alpha + mu * nbf + kap);
            const double d_nu_lam = gpu_ldg(D_alpha + nu * nbf + lam);
            const double d_mu_lam = gpu_ldg(D_alpha + mu * nbf + lam);
            const double d_nu_kap = gpu_ldg(D_alpha + nu * nbf + kap);
            if (da_is_sym) {
                w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
            } else {
                const double d_kap_mu = gpu_ldg(D_alpha + kap * nbf + mu);
                const double d_lam_nu = gpu_ldg(D_alpha + lam * nbf + nu);
                const double d_lam_mu = gpu_ldg(D_alpha + lam * nbf + mu);
                const double d_kap_nu = gpu_ldg(D_alpha + kap * nbf + nu);
                w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                                d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
            }
        }
        {
            const double d_mu_kap = gpu_ldg(D_beta + mu * nbf + kap);
            const double d_nu_lam = gpu_ldg(D_beta + nu * nbf + lam);
            const double d_mu_lam = gpu_ldg(D_beta + mu * nbf + lam);
            const double d_nu_kap = gpu_ldg(D_beta + nu * nbf + kap);
            if (db_is_sym) {
                w += c_k_sym * (d_mu_kap * d_nu_lam + d_mu_lam * d_nu_kap);
            } else {
                const double d_kap_mu = gpu_ldg(D_beta + kap * nbf + mu);
                const double d_lam_nu = gpu_ldg(D_beta + lam * nbf + nu);
                const double d_lam_mu = gpu_ldg(D_beta + lam * nbf + mu);
                const double d_kap_nu = gpu_ldg(D_beta + kap * nbf + nu);
                w += c_k_gen * (d_mu_kap * d_nu_lam + d_kap_mu * d_lam_nu +
                                d_mu_lam * d_nu_kap + d_lam_mu * d_kap_nu);
            }
        }
    }
    return w;
}

LIBAOINT_GPU_HOST_DEVICE inline double build_quartet_energy_weights_serial_device(
    std::size_t nbf,
    int ni, int nj, int nk, int nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double mult,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ w_out) noexcept
{
    const double c_j = 0.5 * mult * j_scale;
    const double c_k_sym = -0.25 * mult * k_scale;
    const double c_k_gen = -0.125 * mult * k_scale;
    const bool has_j = (c_j != 0.0);
    const bool has_k = (k_scale != 0.0);

    double l1_sum = 0.0;
    int m = 0;
    for (int a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + static_cast<std::size_t>(a);
        for (int b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + static_cast<std::size_t>(b);
            for (int c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                for (int d = 0; d < nl; ++d, ++m) {
                    const std::size_t lam = off_l + static_cast<std::size_t>(d);
                    const double w = compute_uhf_quartet_energy_weight_elem_device(
                        nbf, mu, nu, kap, lam,
                        D_alpha, da_is_sym, D_beta, db_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k);
                    w_out[m] = w;
                    l1_sum += std::abs(w);
                }
            }
        }
    }
    return l1_sum;
}

LIBAOINT_GPU_HOST_DEVICE inline double build_quartet_energy_weights_serial_device(
    std::size_t nbf,
    int ni, int nj, int nk, int nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double mult,
    const double* __restrict__ D,
    bool d_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ w_out) noexcept
{
    const double c_j = 0.5 * mult * j_scale;
    const double c_k_sym = -0.25 * mult * k_scale;
    const double c_k_gen = -0.125 * mult * k_scale;
    const bool has_j = (c_j != 0.0);
    const bool has_k = (k_scale != 0.0);

    double l1_sum = 0.0;
    int m = 0;
    for (int a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + static_cast<std::size_t>(a);
        for (int b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + static_cast<std::size_t>(b);
            for (int c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                for (int d = 0; d < nl; ++d, ++m) {
                    const std::size_t lam = off_l + static_cast<std::size_t>(d);
                    const double w = compute_quartet_energy_weight_elem_device(
                        nbf, mu, nu, kap, lam, D, d_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k);
                    w_out[m] = w;
                    l1_sum += std::abs(w);
                }
            }
        }
    }
    return l1_sum;
}

// ---------------------------------------------------------------------------
// Serial transposed 4-axis transformation `W` (`[dim0..dim3]`) ->
// `W_cart = prescale * (T^T W)` (`[ncart0..ncart3]`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_quartet_4axis_transpose_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    int d0 = gpu_axis_output_dim(la, ma);
    int d1 = gpu_axis_output_dim(lb, mb);
    int d2 = gpu_axis_output_dim(lc, mc);
    int d3 = gpu_axis_output_dim(ld, md);

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    if (!(ld == 0 || md == GpuAxisMode::xl_cartesian ||
          (ld == 1 && md == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            ld, md, d0 * d1 * d2, 1, prescale, ftab, cur, nxt);
        d3 = gpu_ncart(ld);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(lc == 0 || mc == GpuAxisMode::xl_cartesian ||
          (lc == 1 && mc == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            lc, mc, d0 * d1, d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d2 = gpu_ncart(lc);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            lb, mb, d0, d2 * d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d1 = gpu_ncart(lb);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            la, ma, 1, d1 * d2 * d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d0 = gpu_ncart(la);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = d0 * d1 * d2 * d3;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Recover `skipped_group` gradient by translational invariance and scatter
// nuclear atom contributions (`atom >= 0`) into `grad_out[3 * natoms]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void finalize_and_scatter_quartet_deriv1_device(
    const GpuQuartetDeriv1Plan& plan,
    const double kept_acc[3][3],
    int natoms,
    double* __restrict__ grad_out) noexcept
{
    double g_grad[4][3]{};
    double sum_kept[3]{0.0, 0.0, 0.0};

    for (int g = 0; g < plan.group_count; ++g) {
        const int slot = plan.compact_slot_of_group[g];
        if (slot >= 0) {
            for (int ax = 0; ax < 3; ++ax) {
                const double v = kept_acc[slot][ax];
                g_grad[g][ax] = v;
                sum_kept[ax] += v;
            }
        }
    }
    if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
        for (int ax = 0; ax < 3; ++ax) {
            g_grad[plan.skipped_group][ax] = -sum_kept[ax];
        }
    }

    for (int g = 0; g < plan.group_count; ++g) {
        const int atom = plan.atom_of_group[g];
        if (atom >= 0 && atom < natoms) {
            double* dst = grad_out + 3 * atom;
            if (g_grad[g][0] != 0.0) gpu_atomic_add_f64(dst + 0, g_grad[g][0]);
            if (g_grad[g][1] != 0.0) gpu_atomic_add_f64(dst + 1, g_grad[g][1]);
            if (g_grad[g][2] != 0.0) gpu_atomic_add_f64(dst + 2, g_grad[g][2]);
        }
    }
}

// Exact upper bound on 1D VRR axis volume `(la_ext+1)*(lb_ext+1)*(lc_ext+1)*(ld_ext+1)`
// for `deriv_order == 1` where translational invariance always omits >= 1 shell center.
LIBAOINT_GPU_HOST_DEVICE constexpr int deriv1_max_vrr_vol(
    int la, int lb, int lc, int ld) noexcept
{
    int best = 1;
    const int l_arr[4] = {la, lb, lc, ld};
    for (int skip = 0; skip < 4; ++skip) {
        int vol = 1;
        for (int p = 0; p < 4; ++p) {
            vol *= (l_arr[p] + ((p == skip) ? 1 : 2));
        }
        if (vol > best) best = vol;
    }
    return best;
}

// Compile-time specialized 1-thread-per-quartet 4c 1st-derivative contraction
// (`1 <= La + Lb + Lc + Ld <= 4`, `kNCart4 <= 81`, `kVrrCap <= 54`, `kNRoots <= 3`).
// `s_vrr_thr` provides `3 * kVrrCap` doubles in on-chip shared memory (`>= kNCart4`),
// overlaying `w_buf1` during the 4-axis transpose and holding `Ix, Iy, Iz` during VRR.
// `s_w_opt` optionally provides `kNCart4` doubles in shared memory so `w_buf0` is
// also 100% on-chip (`0 B` local-memory stack).
template <int La, int Lb, int Lc, int Ld>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv1_tier1_static_device(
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
    double* __restrict__ s_w_opt,
    double* __restrict__ grad_out) noexcept
{
    static_assert(La + Lb + Lc + Ld >= 1 && La + Lb + Lc + Ld <= 4,
                  "Tier-1 static deriv1 requires 1 <= L_total <= 4");
    constexpr int kNa = gpu_ncart(La);
    constexpr int kNb = gpu_ncart(Lb);
    constexpr int kNc = gpu_ncart(Lc);
    constexpr int kNd = gpu_ncart(Ld);
    constexpr int kNCart4 = kNa * kNb * kNc * kNd;
    constexpr int kNRoots = (La + Lb + Lc + Ld + 1) / 2 + 1;
    constexpr int kVrrCap = deriv1_max_vrr_vol(La, Lb, Lc, Ld);
    static_assert(3 * kVrrCap >= kNCart4, "Shared VRR slot overlays w_buf1");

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

    double w_local[(kNCart4 + 3 * kVrrCap <= 188) ? 1 : kNCart4];
    double* w_buf0 = (s_w_opt != nullptr) ? s_w_opt : w_local;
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

    const double* w_xform = transform_quartet_4axis_transpose_serial_device(
        La, Lb, Lc, Ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, w_buf0, s_vrr_thr);
    if (w_xform != w_buf0) {
        for (int m = 0; m < kNCart4; ++m) w_buf0[m] = w_xform[m];
    }
    const double* w_cart = w_buf0;

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    const int l_arr[4] = {La, Lb, Lc, Ld};
    const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0) return;

    const int la_ext = La + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = Lb + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = Lc + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = Ld + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double* Ix = s_vrr_thr;
    double* Iy = s_vrr_thr + kVrrCap;
    double* Iz = s_vrr_thr + 2 * kVrrCap;
    double t2_arr[2 * kNRoots];
    double prefW_arr[2 * kNRoots];
    double kept_acc[3][3]{};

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

                                const double ix0 = Ix[ex];
                                const double iy0 = Iy[ey];
                                const double iz0 = Iz[ez];

                                for (int m = 0; m < plan.n_act_pos; ++m) {
                                    const int pos = plan.act_pos[m];
                                    const int slot = plan.act_slot[m];
                                    const int st = step_pos[pos];
                                    const double ta = two_a[pos];

                                    double dx = ta * Ix[ex + st];
                                    if (pw_x[pos] > 0) {
                                        dx -= static_cast<double>(pw_x[pos]) * Ix[ex - st];
                                    }
                                    double dy = ta * Iy[ey + st];
                                    if (pw_y[pos] > 0) {
                                        dy -= static_cast<double>(pw_y[pos]) * Iy[ey - st];
                                    }
                                    double dz = ta * Iz[ez + st];
                                    if (pw_z[pos] > 0) {
                                        dz -= static_cast<double>(pw_z[pos]) * Iz[ez - st];
                                    }

                                    kept_acc[slot][0] =
                                        std::fma(wv, (dx * iy0) * iz0, kept_acc[slot][0]);
                                    kept_acc[slot][1] =
                                        std::fma(wv, (ix0 * dy) * iz0, kept_acc[slot][1]);
                                    kept_acc[slot][2] =
                                        std::fma(wv, (ix0 * iy0) * dz, kept_acc[slot][2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_and_scatter_quartet_deriv1_device(plan, kept_acc, natoms, grad_out);
}

// ---------------------------------------------------------------------------
// Host/device single-thread 4c 1st-derivative quartet contraction
// (`w_buf0`, `w_buf1` each of capacity `ncart(la)*ncart(lb)*ncart(lc)*ncart(ld)`,
//  `vrr_buf` of capacity `3 * vrr_axis_vol`).
// Used directly by Tier-1 GPU threads (`L_total <= 3`, `ncart_4 <= 27`,
// `vrr_axis_vol <= 36`) and by host numerical verification across all `l <= 5`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv1_serial_device(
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
    double* __restrict__ grad_out) noexcept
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
    const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0) return;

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
    const int nroots = (si.l + sj.l + sk.l + sl.l + 1) / 2 + 1;  // <= 11

    double t2_arr[2 * 11];
    double prefW_arr[2 * 11];
    double kept_acc[3][3]{};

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

                                const double ix0 = Ix[ex];
                                const double iy0 = Iy[ey];
                                const double iz0 = Iz[ez];

                                for (int m = 0; m < plan.n_act_pos; ++m) {
                                    const int pos = plan.act_pos[m];
                                    const int slot = plan.act_slot[m];
                                    const int st = step_pos[pos];
                                    const double ta = two_a[pos];

                                    double dx = ta * Ix[ex + st];
                                    if (pw_x[pos] > 0) {
                                        dx -= static_cast<double>(pw_x[pos]) * Ix[ex - st];
                                    }
                                    double dy = ta * Iy[ey + st];
                                    if (pw_y[pos] > 0) {
                                        dy -= static_cast<double>(pw_y[pos]) * Iy[ey - st];
                                    }
                                    double dz = ta * Iz[ez + st];
                                    if (pw_z[pos] > 0) {
                                        dz -= static_cast<double>(pw_z[pos]) * Iz[ez - st];
                                    }

                                    kept_acc[slot][0] =
                                        std::fma(wv, (dx * iy0) * iz0, kept_acc[slot][0]);
                                    kept_acc[slot][1] =
                                        std::fma(wv, (ix0 * dy) * iz0, kept_acc[slot][1]);
                                    kept_acc[slot][2] =
                                        std::fma(wv, (ix0 * iy0) * dz, kept_acc[slot][2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_and_scatter_quartet_deriv1_device(plan, kept_acc, natoms, grad_out);
}

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv1_serial_device(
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
    double* __restrict__ grad_out) noexcept
{
    evaluate_and_contract_deriv1_serial_device(
        bp_entry, kp_entry, shells, prim_pairs, rsh, prescale, tables,
        nbf, natoms, D, d_is_sym, nullptr, true, j_scale, k_scale,
        w_buf0, w_buf1, vrr_buf, grad_out);
}

}  // namespace libaoint::gpu::detail
