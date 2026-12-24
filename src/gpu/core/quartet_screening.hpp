// SPDX-License-Identifier: Apache-2.0
//
// Unified 4-centre bucket-window DSchwarz screening kernel launchers shared
// across all 4c Coulomb/RSH and general-operator GPU contraction drivers
// (`fock.cu`, `deriv1.cu`, `deriv2.cu`, `cphf_deriv1.cu`, `cphf_deriv1_vjp.cu`,
// `general_2body_4c_fock_deriv.cu`, and `general_2body_4c_cphf.cu`).

#pragma once

#include "core/cuda_common.cuh"
#include "core/fock_types.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

// Screens a `(b_bra, b_ket)` window for 4c Fock (`is_deriv1 == false`) or
// 4c general-operator CPHF `d1` (`is_deriv1 == true`).
// Pass `bucket_max_prod_abs_ps < 0.0` to skip the optional bucket-level early exit.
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
    cudaStream_t stream);

// Screens a `(b_bra, b_ket)` window for 4c nuclear energy derivatives
// (`deriv_order` in `{1, 2}`) for both RSH and general two-body operators.
// Pass `d_row_l1_max == nullptr` to skip the optional bucket/bra early exits.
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
    cudaStream_t stream);

// Screens a `(b_bra, b_ket)` window for 4c CPHF `d1` skeleton Fock over
// nuclear coordinate sub-window `[sub_c0, sub_c1)`.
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
    cudaStream_t stream);

// Screens a `(b_bra, b_ket)` window for 4c CPHF `d1` directional VJP (shared
// by both RSH and general two-body operators).
// Pass `bucket_max_d1 < 0.0` to skip the optional bucket/bra early exits.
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
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
