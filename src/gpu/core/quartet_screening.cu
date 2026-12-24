// SPDX-License-Identifier: Apache-2.0
//
// Single-TU implementation of all 4-centre bucket-window DSchwarz screening
// CUDA kernels shared across Fock, nuclear d1/d2 energy derivatives, CPHF d1,
// CPHF VJP, and general two-body 4c fallback drivers.

#include "core/quartet_screening.hpp"

#include <cstdint>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

namespace {

inline constexpr unsigned int kQuartetScreenThreads = 256u;

LIBAOINT_GPU_HOST_DEVICE inline double max2_nan_prop_f64(double a, double b) noexcept
{
    return (std::isnan(a) || a > b) ? a : b;
}

LIBAOINT_GPU_HOST_DEVICE inline double max3_screen_f64(double a, double b, double c) noexcept
{
    const double ab = max2_nan_prop_f64(a, b);
    return max2_nan_prop_f64(ab, c);
}

// Density-weighted Schwarz factors (exact mirror of `src/schwarz.cpp`)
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
        k_bnd = max2_nan_prop_f64(ri, rj);
    }
    (void)nshells;
    return 4.0 * max2_nan_prop_f64(j_bnd, k_bnd);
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
    const auto ns = static_cast<std::size_t>(nshells);
    const auto iu = static_cast<std::size_t>(i);
    const auto ju = static_cast<std::size_t>(j);
    const auto ku = static_cast<std::size_t>(k);
    const auto lu = static_cast<std::size_t>(l);
    double j_fac = 0.0;
    if (want_j) {
        const double pij = gpu_ldg(pair_l1 + iu * ns + ju);
        const double pkl = gpu_ldg(pair_l1 + ku * ns + lu);
        j_fac = max2_nan_prop_f64(pij, pkl);
    }
    double k_fac = 0.0;
    if (want_k) {
        const double pik = gpu_ldg(pair_l1 + iu * ns + ku);
        const double pil = gpu_ldg(pair_l1 + iu * ns + lu);
        const double pjk = gpu_ldg(pair_l1 + ju * ns + ku);
        const double pjl = gpu_ldg(pair_l1 + ju * ns + lu);
        const double m0 = max2_nan_prop_f64(pik, pil);
        const double m1 = max2_nan_prop_f64(pjk, pjl);
        k_fac = max2_nan_prop_f64(m0, m1);
    }
    return 4.0 * max2_nan_prop_f64(j_fac, k_fac);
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
    const auto ns = static_cast<std::size_t>(nshells);
    const double pij = gpu_ldg(pair_l1 + static_cast<std::size_t>(i) * ns + static_cast<std::size_t>(j));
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
    const auto ns = static_cast<std::size_t>(nshells);
    const auto iu = static_cast<std::size_t>(i);
    const auto ju = static_cast<std::size_t>(j);
    const auto ku = static_cast<std::size_t>(k);
    const auto lu = static_cast<std::size_t>(l);
    const double mult = gpu_canonical_multiplicity(i, j, k, l);
    const double pij = gpu_ldg(pair_l1 + iu * ns + ju);
    const double pkl = gpu_ldg(pair_l1 + ku * ns + lu);
    const double pik = gpu_ldg(pair_l1 + iu * ns + ku);
    const double pjl = gpu_ldg(pair_l1 + ju * ns + lu);
    const double pil = gpu_ldg(pair_l1 + iu * ns + lu);
    const double pjk = gpu_ldg(pair_l1 + ju * ns + ku);
    return 0.5 * mult *
           (abs_j_scale * pij * pkl +
            0.5 * abs_k_scale * (pik * pjl + pil * pjk));
}

__global__ void screen_4c_fock_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    double host_global_l1_max,
    double bucket_max_prod_abs_ps,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    bool is_deriv1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? *d_global_l1_max_opt : host_global_l1_max;
    if (global_l1_max == 0.0) return;
    if (use_schwarz && !is_deriv1 && eff_cutoff > 0.0 && bucket_max_prod_abs_ps >= 0.0 &&
        (bucket_max_prod_abs_ps * (4.0 * global_l1_max) < eff_cutoff)) {
        return;
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    if (use_schwarz && !is_deriv1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (bra_d_max == 0.0) return;
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (dfac == 0.0) return;

    if (use_schwarz && eff_cutoff > 0.0) {
        if (!is_deriv1) {
            if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * dfac < eff_cutoff) return;
        } else {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            const double q_bnd = (c1 > c2) ? c1 : c2;
            if (q_bnd * abs_ps * dfac < (eff_cutoff / 3.0)) return;
        }
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ void screen_4c_energy_deriv_window_kernel(
    int deriv_order,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    double host_global_l1_max,
    double bkt_max_scaled_ps,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_deriv,
    double eff_cutoff,
    double scaled_abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    double ket_bucket_max_s2,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const bool has_bra_bounds = (row_l1_max != nullptr);
    double global_l1_max = 0.0;
    if (has_bra_bounds) {
        global_l1_max =
            (d_global_l1_max_opt != nullptr) ? *d_global_l1_max_opt : host_global_l1_max;
        if (global_l1_max == 0.0) return;
        if (use_schwarz_deriv && eff_cutoff > 0.0 && bkt_max_scaled_ps >= 0.0) {
            const double max_global_efac =
                4.0 * (abs_j_scale + abs_k_scale) * global_l1_max * global_l1_max;
            if (bkt_max_scaled_ps * max_global_efac < eff_cutoff) return;
        }
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    if (ai >= 0 &&
        ai == shells[bp.j].atom &&
        ai == shells[kp.i].atom &&
        ai == shells[kp.j].atom) {
        return;
    }

    if (has_bra_bounds && use_schwarz_deriv && eff_cutoff > 0.0) {
        const double bra_e_max = gpu_energy_bra_bound(
            bp.i, bp.j, nshells, pair_l1, row_l1_max, global_l1_max,
            abs_j_scale, abs_k_scale);
        if (bra_e_max == 0.0) return;
        double bra_max = 0.0;
        if (deriv_order == 1) {
            const double c1 = bp.max_d1_norm * ket_bucket_max_s0;
            const double c2 = bp.schwarz_norm * ket_bucket_max_s1;
            bra_max = (c1 > c2) ? c1 : c2;
        } else {
            bra_max = max3_screen_f64(
                bp.max_d2_norm * ket_bucket_max_s0,
                bp.max_d1_norm * ket_bucket_max_s1,
                bp.schwarz_norm * ket_bucket_max_s2);
        }
        if (bra_max * scaled_abs_ps * bra_e_max < eff_cutoff) return;
    }

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (l1_bnd == 0.0) return;

    if (use_schwarz_deriv && eff_cutoff > 0.0) {
        double q_bnd = 0.0;
        if (deriv_order == 1) {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
        } else {
            q_bnd = max3_screen_f64(
                bp.max_d2_norm * kp.schwarz_norm,
                bp.max_d1_norm * kp.max_d1_norm,
                bp.schwarz_norm * kp.max_d2_norm);
        }
        if (q_bnd * scaled_abs_ps * l1_bnd < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ void screen_4c_cphf_deriv1_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double third_eff_cutoff,
    double abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai >= 0 && ai == aj && ai == ak && ai == al) return;

    const int atoms[4] = {ai, aj, ak, al};
    bool any_in_win = false;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto c_lo = static_cast<std::size_t>(3 * a);
            const auto c_hi = c_lo + 3u;
            if (c_hi > sub_c0 && c_lo < sub_c1) {
                any_in_win = true;
                break;
            }
        }
    }
    if (!any_in_win) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (bra_d_max == 0.0) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * abs_ps * bra_d_max < third_eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (dfac == 0.0) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * abs_ps * dfac < third_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ void screen_4c_cphf_vjp_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double host_global_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    const double* __restrict__ d_v_env,
    const double* __restrict__ d_v_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double eff_cutoff,
    double abs_ps,
    double bucket_max_d1,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (global_l1_max == 0.0) return;
    const double v_max = *d_v_max;
    if (v_max == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0 && bucket_max_d1 >= 0.0) {
        if (bucket_max_d1 * (48.0 * v_max * global_l1_max) * abs_ps < eff_cutoff) {
            return;
        }
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai == aj && aj == ak && ak == al) return;
    if (ai < 0 && aj < 0 && ak < 0 && al < 0) return;

    const int atoms[4] = {ai, aj, ak, al};
    double v_quartet_l1 = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto base = static_cast<std::size_t>(3 * a);
            v_quartet_l1 += d_v_env[base + 0u] + d_v_env[base + 1u] + d_v_env[base + 2u];
        }
    }
    if (v_quartet_l1 == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (bra_d_max == 0.0) return;
        if (bucket_max_d1 >= 0.0) {
            const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
            const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
            const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
            if (bra_max_d1 * (12.0 * v_max) * abs_ps * bra_d_max < eff_cutoff) return;
        }
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (dfac == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * v_quartet_l1 * abs_ps * dfac < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

}  // namespace

void launch_screen_4c_fock_window(
    const GpuShellPairEntry* d_shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* d_pair_l1,
    const double* d_row_l1_max,
    const double* d_global_l1_max_opt,
    double host_global_l1_max,
    double bucket_max_prod_abs_ps,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    bool is_deriv1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* d_tasks_out,
    unsigned int* d_task_count,
    cudaStream_t stream)
{
    const int win_tot = bra_win_count * ket_win_count;
    if (win_tot <= 0) return;
    const unsigned int scr_blocks =
        (static_cast<unsigned int>(win_tot) + kQuartetScreenThreads - 1u) / kQuartetScreenThreads;
    screen_4c_fock_window_kernel<<<scr_blocks, kQuartetScreenThreads, 0, stream>>>(
        d_shell_pairs,
        bra_bucket_off, bra_win_begin, bra_win_count,
        ket_bucket_off, ket_win_begin, ket_win_count,
        bra_pair_begin, bra_pair_end,
        nshells,
        d_pair_l1, d_row_l1_max, d_global_l1_max_opt, host_global_l1_max,
        bucket_max_prod_abs_ps,
        want_j, want_k, use_schwarz, is_deriv1, eff_cutoff, abs_ps,
        d_tasks_out, d_task_count);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_screen_4c_energy_deriv_window(
    int deriv_order,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* d_pair_l1,
    const double* d_row_l1_max,
    const double* d_global_l1_max_opt,
    double host_global_l1_max,
    double bkt_max_scaled_ps,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_deriv,
    double eff_cutoff,
    double scaled_abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    double ket_bucket_max_s2,
    QuartetTask* d_tasks_out,
    unsigned int* d_task_count,
    cudaStream_t stream)
{
    const int win_tot = bra_win_count * ket_win_count;
    if (win_tot <= 0) return;
    const unsigned int scr_blocks =
        (static_cast<unsigned int>(win_tot) + kQuartetScreenThreads - 1u) / kQuartetScreenThreads;
    screen_4c_energy_deriv_window_kernel<<<scr_blocks, kQuartetScreenThreads, 0, stream>>>(
        deriv_order,
        d_shell_pairs, d_shells,
        bra_bucket_off, bra_win_begin, bra_win_count,
        ket_bucket_off, ket_win_begin, ket_win_count,
        bra_pair_begin, bra_pair_end,
        nshells,
        d_pair_l1, d_row_l1_max, d_global_l1_max_opt, host_global_l1_max,
        bkt_max_scaled_ps,
        abs_j_scale, abs_k_scale,
        use_schwarz_deriv, eff_cutoff, scaled_abs_ps,
        ket_bucket_max_s0, ket_bucket_max_s1, ket_bucket_max_s2,
        d_tasks_out, d_task_count);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_screen_4c_cphf_deriv1_window(
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int nshells,
    const double* d_pair_l1,
    const double* d_row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double third_eff_cutoff,
    double abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* d_tasks_out,
    unsigned int* d_task_count,
    cudaStream_t stream)
{
    const int win_tot = bra_win_count * ket_win_count;
    if (win_tot <= 0) return;
    const unsigned int scr_blocks =
        (static_cast<unsigned int>(win_tot) + kQuartetScreenThreads - 1u) / kQuartetScreenThreads;
    screen_4c_cphf_deriv1_window_kernel<<<scr_blocks, kQuartetScreenThreads, 0, stream>>>(
        d_shell_pairs, d_shells,
        bra_bucket_off, bra_win_begin, bra_win_count,
        ket_bucket_off, ket_win_begin, ket_win_count,
        sub_c0, sub_c1,
        nshells,
        d_pair_l1, d_row_l1_max, global_l1_max,
        want_j, want_k, use_schwarz_d1, third_eff_cutoff, abs_ps,
        ket_bucket_max_s0, ket_bucket_max_s1,
        d_tasks_out, d_task_count);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_screen_4c_cphf_vjp_window(
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    int nshells,
    const double* d_pair_l1,
    const double* d_row_l1_max,
    double host_global_l1_max,
    const double* d_global_l1_max_opt,
    const double* d_v_env,
    const double* d_v_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double eff_cutoff,
    double abs_ps,
    double bucket_max_d1,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* d_tasks_out,
    unsigned int* d_task_count,
    cudaStream_t stream)
{
    const int win_tot = bra_win_count * ket_win_count;
    if (win_tot <= 0) return;
    const unsigned int scr_blocks =
        (static_cast<unsigned int>(win_tot) + kQuartetScreenThreads - 1u) / kQuartetScreenThreads;
    screen_4c_cphf_vjp_window_kernel<<<scr_blocks, kQuartetScreenThreads, 0, stream>>>(
        d_shell_pairs, d_shells,
        bra_bucket_off, bra_win_begin, bra_win_count,
        ket_bucket_off, ket_win_begin, ket_win_count,
        nshells,
        d_pair_l1, d_row_l1_max, host_global_l1_max, d_global_l1_max_opt,
        d_v_env, d_v_max,
        want_j, want_k, use_schwarz_d1, eff_cutoff, abs_ps,
        bucket_max_d1, ket_bucket_max_s0, ket_bucket_max_s1,
        d_tasks_out, d_task_count);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
