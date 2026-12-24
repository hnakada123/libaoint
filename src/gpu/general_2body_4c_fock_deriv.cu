// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 4-centre (`BraKet::xx_xx`) direct Fock (`d0`) and RHF/UHF
// nuclear energy gradient (`d1`) / Hessian (`d2`) contraction kernels &
// drivers for general isotropic two-body operators.

#include "general_2body_kernels.cuh"

#include "ao_transform.cuh"
#include "deriv_driver_common.hpp"
#include "driver_common.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kGen4cBlockThreads = 128;

// ---------------------------------------------------------------------------
// 4c `contract_fock*` / `contract_fock_batch*` Screening & Evaluation Kernels
// ---------------------------------------------------------------------------
__global__ void gen_fock_screen_bucket_window_kernel(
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
    double host_global_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    bool is_deriv1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    if (use_schwarz && !is_deriv1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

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

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_batch_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld;
    const int zero4[4] = {0, 0, 0, 0};
    const std::size_t mat_elems = nbf * nbf;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la, lb, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                accumulate_general_4c_single_deriv_cart_block_device(
                    la, lb, lc, ld, zero4, zero4, zero4,
                    bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double* eri_ao = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            deg * prescale, *tables.fused_xform, cart0, cart1);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym = (d_sym_flags[dm] != 0u);
            double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
            double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                const int d_c = idx % dd;
                const int t2 = idx / dd;
                const int c_c = t2 % dc;
                const int t1 = t2 / dc;
                const int b_c = t1 % db;
                const int a_c = t1 / db;

                scatter_fock_element_atomic_device(
                    nbf,
                    off_i + static_cast<std::size_t>(a_c),
                    off_j + static_cast<std::size_t>(b_c),
                    off_k + static_cast<std::size_t>(c_c),
                    off_l + static_cast<std::size_t>(d_c),
                    eri_ao[idx], D, d_is_sym, J, K, nullptr);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_2body_deriv1*` & `contract_2body_deriv2*` (RHF / UHF) Kernels
// ---------------------------------------------------------------------------
__global__ void gen_energy_deriv_screen_bucket_window_kernel(
    const GpuShellData* __restrict__ shells,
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
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_deriv,
    int deriv_order,
    double half_eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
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

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (!(l1_bnd > 0.0)) return;

    if (use_schwarz_deriv && half_eff_cutoff > 0.0) {
        double q_bnd = 0.0;
        if (deriv_order == 1) {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
        } else {
            const double c1 = bp.max_d2_norm * kp.schwarz_norm;
            const double c2 = bp.max_d1_norm * kp.max_d1_norm;
            const double c3 = bp.schwarz_norm * kp.max_d2_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
            if (c3 > q_bnd) q_bnd = c3;
        }
        if (q_bnd * abs_ps * l1_bnd < half_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_deriv1_uhf_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_grad)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen4cBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = block_transform_4axis_transpose_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double slot_grad[3][3]{};
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int e_ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 1, lb + 1,
                    bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                    s_E_bra[e_ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int e_ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 1, ld + 1,
                        kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                        s_E_ket[e_ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int u = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        for (int idx = static_cast<int>(threadIdx.x);
                             idx < ncart4;
                             idx += kGen4cBlockThreads) {
                            deriv_cart[idx] = 0.0;
                        }
                        __syncthreads();

                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);

                        double partial = 0.0;
                        for (int idx = static_cast<int>(threadIdx.x);
                             idx < ncart4;
                             idx += kGen4cBlockThreads) {
                            partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
                        }
                        s_red[threadIdx.x] = partial;
                        __syncthreads();
                        for (int stride = kGen4cBlockThreads >> 1; stride > 0; stride >>= 1) {
                            if (static_cast<int>(threadIdx.x) < stride) {
                                s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                            }
                            __syncthreads();
                        }
                        if (threadIdx.x == 0) {
                            slot_grad[u][ax] += s_red[0];
                        }
                        __syncthreads();
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            double skip_g[3]{0.0, 0.0, 0.0};
            for (int g = 0; g < plan.group_count; ++g) {
                const int slot = plan.compact_slot_of_group[g];
                if (slot < 0) continue;
                const int atom = plan.atom_of_group[g];
                for (int ax = 0; ax < 3; ++ax) {
                    const double val = slot_grad[slot][ax];
                    skip_g[ax] -= val;
                    if (atom >= 0 && atom < natoms) {
                        gpu_atomic_add_f64(d_grad + 3 * atom + ax, val);
                    }
                }
            }
            if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
                const int skip_atom = plan.atom_of_group[plan.skipped_group];
                if (skip_atom >= 0 && skip_atom < natoms) {
                    for (int ax = 0; ax < 3; ++ax) {
                        gpu_atomic_add_f64(d_grad + 3 * skip_atom + ax, skip_g[ax]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_deriv2_uhf_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_hess)
{
    __shared__ double s_R[1330];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen4cBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 2, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 2;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = block_transform_4axis_transpose_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double h_kept_3x3[3][3][3][3]{};  // [u][v][ax1][ax2]
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int e_ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 2, lb + 2,
                    bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                    s_E_bra[e_ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int e_ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 2, ld + 2,
                        kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                        s_E_ket[e_ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m1 = 0; m1 < plan.n_act_pos; ++m1) {
                    const int pos1 = plan.act_pos[m1];
                    const int u1 = plan.act_slot[m1];
                    for (int m2 = m1; m2 < plan.n_act_pos; ++m2) {
                        const int pos2 = plan.act_pos[m2];
                        const int u2 = plan.act_slot[m2];
                        for (int ax1 = 0; ax1 < 3; ++ax1) {
                            const int ax2_start = (m1 == m2) ? ax1 : 0;
                            for (int ax2 = ax2_start; ax2 < 3; ++ax2) {
                                for (int idx = static_cast<int>(threadIdx.x);
                                     idx < ncart4;
                                     idx += kGen4cBlockThreads) {
                                    deriv_cart[idx] = 0.0;
                                }
                                __syncthreads();

                                int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                                if (ax1 == 0) ++dx[pos1];
                                else if (ax1 == 1) ++dy[pos1];
                                else ++dz[pos1];
                                if (ax2 == 0) ++dx[pos2];
                                else if (ax2 == 1) ++dy[pos2];
                                else ++dz[pos2];

                                accumulate_general_4c_single_deriv_cart_block_device(
                                    la, lb, lc, ld, dx, dy, dz,
                                    bp.two_alpha_a, bp.two_alpha_b,
                                    kp.two_alpha_a, kp.two_alpha_b,
                                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);

                                double partial = 0.0;
                                for (int idx = static_cast<int>(threadIdx.x);
                                     idx < ncart4;
                                     idx += kGen4cBlockThreads) {
                                    partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
                                }
                                s_red[threadIdx.x] = partial;
                                __syncthreads();
                                for (int stride = kGen4cBlockThreads >> 1;
                                     stride > 0;
                                     stride >>= 1) {
                                    if (static_cast<int>(threadIdx.x) < stride) {
                                        s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                                    }
                                    __syncthreads();
                                }
                                if (threadIdx.x == 0) {
                                    const double val = s_red[0];
                                    if (m1 == m2) {
                                        h_kept_3x3[u1][u1][ax1][ax2] += val;
                                        if (ax1 != ax2) h_kept_3x3[u1][u1][ax2][ax1] += val;
                                    } else if (u1 == u2) {
                                        h_kept_3x3[u1][u1][ax1][ax2] += val;
                                        h_kept_3x3[u1][u1][ax2][ax1] += val;
                                    } else if (u1 < u2) {
                                        h_kept_3x3[u1][u2][ax1][ax2] += val;
                                    } else {
                                        h_kept_3x3[u2][u1][ax2][ax1] += val;
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            double kept_hess[kMaxDeriv2KeptTri]{};
            int out = 0;
            for (int u = 0; u < plan.kept_group_count; ++u) {
                kept_hess[out + 0] = h_kept_3x3[u][u][0][0];
                kept_hess[out + 1] = h_kept_3x3[u][u][0][1];
                kept_hess[out + 2] = h_kept_3x3[u][u][0][2];
                kept_hess[out + 3] = h_kept_3x3[u][u][1][1];
                kept_hess[out + 4] = h_kept_3x3[u][u][1][2];
                kept_hess[out + 5] = h_kept_3x3[u][u][2][2];
                out += 6;
                for (int v = u + 1; v < plan.kept_group_count; ++v) {
                    for (int ax1 = 0; ax1 < 3; ++ax1) {
                        for (int ax2 = 0; ax2 < 3; ++ax2) {
                            kept_hess[out + 3 * ax1 + ax2] = h_kept_3x3[u][v][ax1][ax2];
                        }
                    }
                    out += 9;
                }
            }
            finalize_and_scatter_quartet_deriv2_device(plan, kept_hess, natoms, d_hess);
        }
        __syncthreads();
    }
}

}  // namespace

void launch_gen_fock_screen_bucket_window(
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
    double host_global_l1_max,
    const double* d_global_l1_max_opt,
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
    const unsigned int scr_blks = static_cast<unsigned int>((win_tot + 255) / 256);
    gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
        d_shell_pairs,
        bra_bucket_off, bra_win_begin, bra_win_count,
        ket_bucket_off, ket_win_begin, ket_win_count,
        bra_pair_begin, bra_pair_end,
        nshells,
        d_pair_l1, d_row_l1_max,
        host_global_l1_max, d_global_l1_max_opt,
        want_j, want_k,
        use_schwarz, is_deriv1,
        eff_cutoff, abs_ps,
        d_tasks_out, d_task_count);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const caller = "libaoint::gpu::contract_fock";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range(std::string(caller) + ": bra_pair range out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t batch_elems = checked_mul_size(ndens, mat_elems, caller);
    const bool want_j = (J_or_d_J != nullptr);
    const bool want_k = (K_or_d_K != nullptr);
    if (ndens == 0) return;
    if (batch_elems > 0 && (want_j || want_k) && D_or_d_D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (want_j && want_k && buffers_overlap(J_or_d_J, batch_elems, K_or_d_K, batch_elems)) {
        throw std::invalid_argument(std::string(caller) + ": J and K buffers overlap");
    }
    if ((want_j && buffers_overlap(D_or_d_D, batch_elems, J_or_d_J, batch_elems)) ||
        (want_k && buffers_overlap(D_or_d_D, batch_elems, K_or_d_K, batch_elems))) {
        throw std::invalid_argument(std::string(caller) + ": D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_host_finite(D_or_d_D, batch_elems, "D", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (batch_elems > 0) {
        if (io_is_device) {
            if (want_j) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_or_d_J, 0, batch_elems * sizeof(double), stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_or_d_K, 0, batch_elems * sizeof(double), stream));
            }
        } else {
            if (want_j) std::fill_n(J_or_d_J, batch_elems, 0.0);
            if (want_k) std::fill_n(K_or_d_K, batch_elems, 0.0);
        }
    }
    if (batch_elems == 0 || (!want_j && !want_k) || bra_pair_begin >= bra_pair_end) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);

    const double* d_D_ptr = D_or_d_D;
    double* d_J_ptr = J_or_d_J;
    double* d_K_ptr = K_or_d_K;
    std::uint8_t* d_sym_flags = nullptr;

    if (!io_is_device) {
        std::vector<std::uint8_t> h_sym_flags(ndens, 1u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym_flags[dm] =
                is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
        d_sym_flags = scope.upload(h_sym_flags.data(), ndens);
        d_D_ptr = scope.upload(D_or_d_D, batch_elems);
        if (want_j) d_J_ptr = scope.zero<double>(batch_elems);
        if (want_k) d_K_ptr = scope.zero<double>(batch_elems);
    } else {
        d_sym_flags = scope.alloc<std::uint8_t>(ndens);
        launch_detect_device_sym_flags(ndens, nbf, d_D_ptr, d_sym_flags, stream);
    }

    double host_global_l1_max = 0.0;
    const double* d_global_l1_max_opt = nullptr;
    bool have_host_global_l1 = true;
    const double* d_pair_max = nullptr;
    const double* d_row_max = nullptr;

    if (dnorms_envelope != nullptr) {
        host_global_l1_max = dnorms_envelope->global_l1_max;
        if (!(host_global_l1_max > 0.0)) return;
        d_pair_max = scope.upload(
            dnorms_envelope->pair_l1.data(), dnorms_envelope->pair_l1.size());
        d_row_max = scope.upload(
            dnorms_envelope->row_l1_max.data(), dnorms_envelope->row_l1_max.size());
    } else if (!io_is_device) {
        const ShellBlockNorms env = compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        host_global_l1_max = env.global_l1_max;
        if (!(host_global_l1_max > 0.0)) return;
        d_pair_max = scope.upload(env.pair_l1.data(), env.pair_l1.size());
        d_row_max = scope.upload(env.row_l1_max.data(), env.row_l1_max.size());
    } else {
        // Pure device-resident shell L1 norm reduction (zero host sync!)
        have_host_global_l1 = false;
        const int nsh = basis.nshells();
        const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
        if (n2 == 0) return;
        double* d_pm = scope.alloc<double>(n2);
        double* d_rm = scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
        d_pair_max = d_pm;
        d_row_max = d_rm;
        d_global_l1_max_opt = d_rm + nsh;
        launch_compute_device_shell_l1_norms(
            nsh, nbf, ndens, bcache.d_shells.data(), d_D_ptr, nullptr,
            d_pm, d_rm, d_rm + nsh, stream);
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);
    double* d_xform = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            if (use_schwarz && have_host_global_l1 &&
                bra_s0 * ket_s0 * abs_ps * (4.0 * host_global_l1_max) < eff_cutoff) {
                continue;
            }
            const int lc = b_ket / (kGpuMaxL + 1);
            const int ld = b_ket % (kGpuMaxL + 1);
            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int bw = 0; bw < n_bra; bw += bra_step) {
                const int bw_cnt = std::min(bra_step, n_bra - bw);
                for (int kw = 0; kw < n_ket; kw += ket_step) {
                    const int kw_cnt = std::min(ket_step, n_ket - kw);
                    scope.memset_zero(d_task_count, 1u);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        d_pair_max,
                        d_row_max,
                        host_global_l1_max,
                        d_global_l1_max_opt,
                        want_j, want_k,
                        use_schwarz, /*is_deriv1=*/false, eff_cutoff, abs_ps,
                        d_tasks,
                        d_task_count);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    gen_4c_fock_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                        d_tasks,
                        d_task_count,
                        la, lb, lc, ld,
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bcache.d_prim_pairs.data(),
                        ws_impl.d_kernel_terms.data(),
                        nterms,
                        ev.prescaled_by(),
                        *ws_impl.tables,
                        nbf, ndens,
                        d_D_ptr,
                        d_sym_flags,
                        d_vrr, max_y_stride,
                        d_cart, max_ncart4,
                        d_xform,
                        d_J_ptr, d_K_ptr);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    if (want_j) {
        launch_symmetrize_folded_fock_batch(ndens, nbf, d_J_ptr, nullptr, stream);
    }
    if (want_k) {
        launch_symmetrize_folded_fock_batch(ndens, nbf, d_K_ptr, d_sym_flags, stream);
    }

    if (!io_is_device) {
        if (want_j) scope.copy_d2h(J_or_d_J, d_J_ptr, batch_elems);
        if (want_k) scope.copy_d2h(K_or_d_K, d_K_ptr, batch_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

namespace {

void run_general_4c_energy_deriv_uhf_range(
    int deriv_order,
    const char* caller,
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff) || !std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(std::string(caller) + ": scales and cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range(std::string(caller) + ": bra_pair range out of bounds");
    }
    const int lim = max_am(deriv_order);
    if (basis.max_l() > lim) {
        const std::string task = "eri" + std::to_string(deriv_order);
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(lim + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_size(ncoords, ncoords, caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const bool has_beta = (Db_or_d_Db != nullptr);

    if (out_elems > 0 && out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (mat_elems > 0 && Da_or_d_Da == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (buffers_overlap(Da_or_d_Da, mat_elems, out_or_d_out, out_elems) ||
        (has_beta && buffers_overlap(Db_or_d_Db, mat_elems, out_or_d_out, out_elems))) {
        throw std::invalid_argument(std::string(caller) + ": D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_host_finite(Da_or_d_Da, mat_elems, "D", caller);
        if (has_beta) validate_host_finite(Db_or_d_Db, mat_elems, "D_beta", caller);
    }
    if (dnorms_alpha != nullptr) validate_shell_block_norms(*dnorms_alpha, basis, caller);
    if (has_beta && dnorms_beta != nullptr) {
        validate_shell_block_norms(*dnorms_beta, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || mat_elems == 0 || bra_pair_begin >= bra_pair_end ||
        (j_scale == 0.0 && k_scale == 0.0)) {
        return;
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? deriv_order : 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    Deriv4cEnergyInputs inputs{};
    if (!prepare_deriv4c_energy_inputs(
            basis, bcache, nbf, mat_elems,
            Da_or_d_Da, Db_or_d_Db, io_is_device,
            dnorms_alpha, dnorms_beta, caller, scope, inputs)) {
        return;
    }

    const std::uint8_t* d_sym_flags = inputs.d_sym_flags;
    if (d_sym_flags == nullptr) {
        const std::uint8_t sym2[2] = {
            static_cast<std::uint8_t>(inputs.host_da_sym ? 1u : 0u),
            static_cast<std::uint8_t>(inputs.host_db_sym ? 1u : 0u),
        };
        d_sym_flags = scope.upload(sym2, 2u);
    }
    double* d_out_ptr = io_is_device ? out_or_d_out : scope.zero<double>(out_elems);

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + deriv_order)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 3u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);
    double* d_xform = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz_deriv =
        bcache.cached_has_schwarz && (eff_cutoff > 0.0) &&
        ((deriv_order == 1) ? bcache.cached_has_deriv1_schwarz : bcache.cached_has_deriv2_schwarz);
    // Match `deriv1.cu` (`0.5 * eff_cutoff`) and `deriv2.cu` (`eff_cutoff / 16.0`)
    const double half_eff = (deriv_order == 1) ? (0.5 * eff_cutoff) : (eff_cutoff / 16.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const int lc = b_ket / (kGpuMaxL + 1);
            const int ld = b_ket % (kGpuMaxL + 1);

            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];
            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int bw = 0; bw < n_bra; bw += bra_step) {
                const int bw_cnt = std::min(bra_step, n_bra - bw);
                for (int kw = 0; kw < n_ket; kw += ket_step) {
                    const int kw_cnt = std::min(ket_step, n_ket - kw);
                    scope.memset_zero(d_task_count, 1u);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_energy_deriv_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        inputs.d_pair_max,
                        abs_j, abs_k,
                        use_schwarz_deriv, deriv_order, half_eff, abs_ps,
                        d_tasks,
                        d_task_count);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    if (deriv_order == 1) {
                        gen_4c_deriv1_uhf_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            d_sym_flags,
                            j_scale, k_scale,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_out_ptr);
                    } else {
                        gen_4c_deriv2_uhf_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            d_sym_flags,
                            j_scale, k_scale,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_out_ptr);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    if (!io_is_device) {
        scope.copy_d2h(out_or_d_out, d_out_ptr, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace

void general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        1, "libaoint::gpu::contract_2body_deriv1",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, grad_or_d_grad, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        2, "libaoint::gpu::contract_2body_deriv2",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, hess_or_d_hess, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

}  // namespace libaoint::gpu::detail
