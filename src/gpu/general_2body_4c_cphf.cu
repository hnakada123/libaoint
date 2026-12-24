// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 4-centre (`BraKet::xx_xx`, `d1`) CPHF skeleton Fock
// derivative & directional VJP contraction kernels & drivers for general
// isotropic two-body operators.

#include "general_2body_kernels.cuh"

#include "ao_transform.cuh"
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
inline constexpr std::size_t kMaxGen4cChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

// ---------------------------------------------------------------------------
// 4c `contract_fock_deriv1*` & `contract_fock_deriv1_batch*` General Kernel
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_deriv1_batch_kernel(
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
    std::size_t sub_c0,
    std::size_t sub_c1,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ J_sub_batch,            // [ndens, sub_nc, nbf, nbf]
    double* __restrict__ K_sub_batch)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart_kept =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* ao_skip = xform_tmp + cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const std::size_t sub_nc = sub_c1 - sub_c0;
    const std::size_t mat_elems = nbf * nbf;
    const std::size_t dens_out_stride = sub_nc * mat_elems;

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
        if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
            atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
            continue;
        }
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool need_skip[3]{false, false, false};
        bool scatter_kept[3][3]{};
        bool need_ao_kept[3][3]{};
        bool any_needed = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (skip_atom >= 0) {
                const auto xs = static_cast<std::size_t>(3 * skip_atom + ax);
                need_skip[ax] = (xs >= sub_c0 && xs < sub_c1);
            }
            for (int s = 0; s < n_kept; ++s) {
                if (atom_of_slot[s] >= 0) {
                    const auto xk = static_cast<std::size_t>(3 * atom_of_slot[s] + ax);
                    scatter_kept[s][ax] = (xk >= sub_c0 && xk < sub_c1);
                }
                need_ao_kept[s][ax] = scatter_kept[s][ax] || need_skip[ax];
                if (need_ao_kept[s][ax]) any_needed = true;
            }
        }
        if (!any_needed) continue;

        for (int idx = static_cast<int>(threadIdx.x);
             idx < 3 * n_kept * ncart4;
             idx += kGen4cBlockThreads) {
            cart_kept[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + static_cast<int>(plan.ext_pos[0]),
                    lb + static_cast<int>(plan.ext_pos[1]),
                    bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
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
                        lc + static_cast<int>(plan.ext_pos[2]),
                        ld + static_cast<int>(plan.ext_pos[3]),
                        kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int s = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        if (!need_ao_kept[s][ax]) continue;
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart_kept + (3 * s + ax) * ncart4);
                    }
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        auto scatter_plane_all_dens = [&](std::size_t rel_x, const double* eri_ao) {
            for (std::size_t dm = 0; dm < ndens; ++dm) {
                const double* D = D_batch + dm * mat_elems;
                const bool d_is_sym = (d_sym_flags[dm] != 0u);
                double* J = (J_sub_batch != nullptr)
                                ? (J_sub_batch + dm * dens_out_stride + rel_x * mat_elems)
                                : nullptr;
                double* K = (K_sub_batch != nullptr)
                                ? (K_sub_batch + dm * dens_out_stride + rel_x * mat_elems)
                                : nullptr;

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
        };

        for (int ax = 0; ax < 3; ++ax) {
            if (need_skip[ax]) {
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                    ao_skip[idx] = 0.0;
                }
                __syncthreads();
            }
            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;
                const double* ao = block_transform_4axis_scaled_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(si.axis_mode),
                    static_cast<GpuAxisMode>(sj.axis_mode),
                    static_cast<GpuAxisMode>(sk.axis_mode),
                    static_cast<GpuAxisMode>(sl.axis_mode),
                    deg * prescale, *tables.fused_xform,
                    cart_kept + (3 * s + ax) * ncart4, xform_tmp);
                if (scatter_kept[s][ax]) {
                    scatter_plane_all_dens(
                        static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0, ao);
                }
                if (need_skip[ax]) {
                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ao_sz;
                         idx += kGen4cBlockThreads) {
                        ao_skip[idx] -= ao[idx];
                    }
                    __syncthreads();
                }
            }
            if (need_skip[ax]) {
                scatter_plane_all_dens(
                    static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0, ao_skip);
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_fock_deriv1_vjp*` General Non-RSH Screening & Evaluation Kernels
// Static shared memory <= 35,288 B (34.46 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ void gen_fock_deriv1_vjp_screen_bucket_window_kernel(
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
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    const double v_max = *d_v_max;
    if (v_max == 0.0) return;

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
        if (!(bra_d_max > 0.0)) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bnd = (c1 > c2) ? c1 : c2;
        if (q_bnd * v_quartet_l1 * abs_ps * dfac < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_deriv1_vjp_batch_kernel(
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
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ J_vjp_batch,            // [ndens, nbf, nbf]
    double* __restrict__ K_vjp_batch)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart_kept =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* dir_cart = xform_tmp + cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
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

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool need_cart_kept[3][3]{};
        bool any_needed = false;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    if (vs != vskip) {
                        need_cart_kept[s][ax] = true;
                        any_needed = true;
                    }
                }
            }
        }
        if (!any_needed) continue;

        for (int idx = static_cast<int>(threadIdx.x);
             idx < 3 * n_kept * ncart4;
             idx += kGen4cBlockThreads) {
            cart_kept[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + static_cast<int>(plan.ext_pos[0]),
                    lb + static_cast<int>(plan.ext_pos[1]),
                    bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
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
                        lc + static_cast<int>(plan.ext_pos[2]),
                        ld + static_cast<int>(plan.ext_pos[3]),
                        kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int s = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        if (!need_cart_kept[s][ax]) continue;
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart_kept + (3 * s + ax) * ncart4);
                    }
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            double w[3][3]{};
            bool dm_active = false;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    w[s][ax] = vs - vskip;
                    if (w[s][ax] != 0.0) dm_active = true;
                }
            }
            if (!dm_active) continue;

            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
                double acc = 0.0;
                for (int s = 0; s < n_kept; ++s) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const double ws = w[s][ax];
                        if (ws != 0.0) {
                            acc = std::fma(ws, cart_kept[(3 * s + ax) * ncart4 + idx], acc);
                        }
                    }
                }
                dir_cart[idx] = acc;
            }
            __syncthreads();

            const double* ao = block_transform_4axis_scaled_device(
                la, lb, lc, ld,
                static_cast<GpuAxisMode>(si.axis_mode),
                static_cast<GpuAxisMode>(sj.axis_mode),
                static_cast<GpuAxisMode>(sk.axis_mode),
                static_cast<GpuAxisMode>(sl.axis_mode),
                deg * prescale, *tables.fused_xform,
                dir_cart, xform_tmp);

            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym = (d_sym_flags[dm] != 0u);
            double* J = (J_vjp_batch != nullptr) ? (J_vjp_batch + dm * mat_elems) : nullptr;
            double* K = (K_vjp_batch != nullptr) ? (K_vjp_batch + dm * mat_elems) : nullptr;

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
                    ao[idx], D, d_is_sym, J, K, nullptr);
            }
            __syncthreads();
        }
    }
}

}  // namespace

void general_contract_fock_deriv1_batch_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const kCaller = "libaoint::gpu::contract_fock_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (basis.max_l() > max_am(1)) {
        throw lmax_exceeded(
            "eri1",
            static_cast<std::size_t>(max_am(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t d_elems = checked_mul_size(ndens, mat_elems, kCaller);
    const std::size_t per_dens_out = checked_mul_size(sub_nc, mat_elems, kCaller);
    const std::size_t out_elems = checked_mul_size(ndens, per_dens_out, kCaller);
    const bool want_j = (J_deriv_batch_out != nullptr);
    const bool want_k = (K_deriv_batch_out != nullptr);

    if (ndens == 0) return;
    if (out_elems > 0 && !want_j && !want_k) {
        throw std::invalid_argument(
            std::string(kCaller) + ": at least one of J_deriv_out or K_deriv_out must be non-null");
    }
    if (d_elems > 0 && D_batch == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (want_j && want_k &&
        buffers_overlap(J_deriv_batch_out, out_elems, K_deriv_batch_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": J and K output buffers overlap");
    }
    if ((want_j && buffers_overlap(D_batch, d_elems, J_deriv_batch_out, out_elems)) ||
        (want_k && buffers_overlap(D_batch, d_elems, K_deriv_batch_out, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": D overlaps output buffer");
    }
    validate_host_finite(D_batch, d_elems, "D", kCaller);
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, kCaller);
    }

    if (out_elems > 0) {
        if (want_j) std::fill_n(J_deriv_batch_out, out_elems, 0.0);
        if (want_k) std::fill_n(K_deriv_batch_out, out_elems, 0.0);
    }
    if (out_elems == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms& env =
        (dnorms_envelope != nullptr)
            ? *dnorms_envelope
            : (local_env = compute_batch_shell_block_norms(basis, ndens, D_batch));
    if (!(env.global_l1_max > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? 1 : 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    std::vector<std::uint8_t> h_sym(ndens, 1u);
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        h_sym[dm] = is_exact_symmetric_host_matrix(D_batch + dm * mat_elems, nbf) ? 1u : 0u;
    }
    const std::uint8_t* d_sym_flags = scope.upload(h_sym.data(), ndens);
    const double* d_D = scope.upload(D_batch, d_elems);
    const double* d_pair_max = scope.upload(env.pair_l1.data(), env.pair_l1.size());
    const double* d_row_max = scope.upload(env.row_l1_max.data(), env.row_l1_max.size());

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + 1)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 11u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 9u * max_ncart4);
    double* d_xform =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const std::size_t num_pairs = ev.num_bra_pairs();

    const std::size_t max_coords_per_win = std::max<std::size_t>(
        1u, kMaxGen4cChunkDoubles / std::max<std::size_t>(1u, ndens * mat_elems));
    const std::size_t max_win_tot = ndens * std::min(sub_nc, max_coords_per_win) * mat_elems;
    double* d_J = want_j ? scope.alloc<double>(max_win_tot) : nullptr;
    double* d_K = want_k ? scope.alloc<double>(max_win_tot) : nullptr;

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += max_coords_per_win) {
        const std::size_t c1 = std::min(coord_end, c0 + max_coords_per_win);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_tot = ndens * win_nc * mat_elems;
        if (want_j) scope.memset_zero(d_J, win_tot);
        if (want_k) scope.memset_zero(d_K, win_tot);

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
                        launch_gen_fock_screen_bucket_window(
                            bcache.d_shell_pairs.data(),
                            bra_off, bw, bw_cnt,
                            ket_off, kw, kw_cnt,
                            0u, num_pairs,
                            bcache.nshells,
                            d_pair_max,
                            d_row_max,
                            env.global_l1_max,
                            nullptr,
                            want_j, want_k,
                            use_schwarz_d1, /*is_deriv1=*/true,
                            eff_cutoff, abs_ps,
                            d_tasks,
                            d_task_count,
                            stream);

                        gen_4c_fock_deriv1_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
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
                            nbf, ndens, c0, c1,
                            d_D,
                            d_sym_flags,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_J,
                            d_K);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (want_j) {
            launch_symmetrize_folded_fock_batch(
                ndens * win_nc, nbf, d_J, nullptr, stream);
        }
        if (want_k) {
            for (std::size_t dm = 0; dm < ndens; ++dm) {
                if (h_sym[dm] != 0u) {
                    launch_symmetrize_folded_fock_batch(
                        win_nc, nbf, d_K + dm * win_nc * mat_elems, nullptr, stream);
                }
            }
        }

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const std::size_t dst_off = dm * per_dens_out + (c0 - coord_begin) * mat_elems;
            const std::size_t src_off = dm * win_nc * mat_elems;
            const std::size_t copy_len = win_nc * mat_elems;
            if (want_j) {
                scope.copy_d2h(J_deriv_batch_out + dst_off, d_J + src_off, copy_len);
            }
            if (want_k) {
                scope.copy_d2h(K_deriv_batch_out + dst_off, d_K + src_off, copy_len);
            }
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_fock_deriv1_vjp_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    const double* v_coords_or_d_v,
    double* J_vjp_or_d_J,
    double* K_vjp_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(caller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (basis.max_l() > max_am(1)) {
        throw lmax_exceeded(
            "eri1",
            static_cast<std::size_t>(max_am(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_size(ndens, mat_elems, caller);
    const std::size_t v_elems = checked_mul_size(ndens, ncoords, caller);
    const bool want_j = (J_vjp_or_d_J != nullptr);
    const bool want_k = (K_vjp_or_d_K != nullptr);

    if (d_elems > 0) {
        if (!want_j && !want_k) {
            throw std::invalid_argument(
                std::string(caller) + ": at least one of J_vjp_out or K_vjp_out must be non-null");
        }
        if (D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null density matrix D");
        }
    }
    if (v_elems > 0 && v_coords_or_d_v == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null v_coords buffer");
    }
    if (d_elems > 0) {
        if ((want_j && buffers_overlap(D_or_d_D, d_elems, J_vjp_or_d_J, d_elems)) ||
            (want_k && buffers_overlap(D_or_d_D, d_elems, K_vjp_or_d_K, d_elems)) ||
            (want_j && want_k && buffers_overlap(J_vjp_or_d_J, d_elems, K_vjp_or_d_K, d_elems)) ||
            (v_elems > 0 && want_j && buffers_overlap(v_coords_or_d_v, v_elems, J_vjp_or_d_J, d_elems)) ||
            (v_elems > 0 && want_k && buffers_overlap(v_coords_or_d_v, v_elems, K_vjp_or_d_K, d_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    }
    if (!io_is_device) {
        if (d_elems > 0) validate_host_finite(D_or_d_D, d_elems, "D", caller);
        if (v_elems > 0) validate_host_finite(v_coords_or_d_v, v_elems, "v_coords", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (d_elems > 0) {
        if (io_is_device) {
            if (want_j) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_vjp_or_d_J, 0, d_elems * sizeof(double), stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_vjp_or_d_K, 0, d_elems * sizeof(double), stream));
            }
        } else {
            if (want_j) std::fill_n(J_vjp_or_d_J, d_elems, 0.0);
            if (want_k) std::fill_n(K_vjp_or_d_K, d_elems, 0.0);
        }
    }
    if (d_elems == 0 || v_elems == 0) return;

    const double abs_ps = std::abs(ev.prescaled_by());
    if (!(abs_ps > 0.0)) return;

    if (!io_is_device) {
        double host_v_max = 0.0;
        for (std::size_t i = 0; i < v_elems; ++i) {
            host_v_max = std::max(host_v_max, std::abs(v_coords_or_d_v[i]));
        }
        if (!(host_v_max > 0.0)) return;
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* env_ptr = dnorms_envelope;
    if (env_ptr == nullptr && !io_is_device) {
        local_env = compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        env_ptr = &local_env;
    }
    if (env_ptr != nullptr && !(env_ptr->global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? 1 : 0, &ev);
    if (bcache.nshells == 0) return;

    std::vector<std::uint8_t> h_sym;
    if (!io_is_device) {
        h_sym.assign(ndens, 1u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym[dm] = is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
    }

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);

    const double* d_pair_max_all = nullptr;
    const double* d_row_max_all = nullptr;
    double host_global_l1_max = 0.0;
    const bool have_host_norms = (env_ptr != nullptr);
    if (have_host_norms) {
        host_global_l1_max = env_ptr->global_l1_max;
        d_pair_max_all = driver_scope.upload(env_ptr->pair_l1.data(), env_ptr->pair_l1.size());
        d_row_max_all = driver_scope.upload(env_ptr->row_l1_max.data(), env_ptr->row_l1_max.size());
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + 1)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 11u * max_ncart4);
    double* d_vrr = driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 9u * max_ncart4);
    double* d_xform =
        driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);

    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxGen4cChunkDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        const std::size_t chunk_mat_elems = cur_nd * mat_elems;
        const std::size_t chunk_v_elems = cur_nd * ncoords;

        GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);

        const double* d_D_sub = nullptr;
        const double* d_v_sub = nullptr;
        double* d_J_sub = nullptr;
        double* d_K_sub = nullptr;
        std::uint8_t* d_sym_flags = nullptr;

        if (io_is_device) {
            d_D_sub = D_or_d_D + d0 * mat_elems;
            d_v_sub = v_coords_or_d_v + d0 * ncoords;
            d_J_sub = want_j ? (J_vjp_or_d_J + d0 * mat_elems) : nullptr;
            d_K_sub = want_k ? (K_vjp_or_d_K + d0 * mat_elems) : nullptr;
            d_sym_flags = dens_scope.alloc<std::uint8_t>(cur_nd);
            launch_detect_device_sym_flags(cur_nd, nbf, d_D_sub, d_sym_flags, stream);
        } else {
            d_D_sub = dens_scope.upload(D_or_d_D + d0 * mat_elems, chunk_mat_elems);
            d_v_sub = dens_scope.upload(v_coords_or_d_v + d0 * ncoords, chunk_v_elems);
            d_J_sub = want_j ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_K_sub = want_k ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_sym_flags = dens_scope.upload(h_sym.data() + d0, cur_nd);
        }

        const double* d_pair_max = d_pair_max_all;
        const double* d_row_max = d_row_max_all;
        const double* d_global_l1_max_opt = nullptr;
        if (!have_host_norms) {
            const int nsh = bcache.nshells;
            const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
            double* d_pm = dens_scope.alloc<double>(n2);
            double* d_rm = dens_scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
            d_pair_max = d_pm;
            d_row_max = d_rm;
            d_global_l1_max_opt = d_rm + nsh;
            launch_compute_device_shell_l1_norms(
                nsh, nbf, cur_nd, bcache.d_shells.data(), d_D_sub, nullptr,
                d_pm, d_rm, d_rm + nsh, stream);
        }

        double* d_v_env = dens_scope.alloc<double>(ncoords);
        double* d_v_max = dens_scope.alloc<double>(1u);
        launch_build_vjp_coord_envelope(
            cur_nd, ncoords, d_v_sub, d_v_env, d_v_max, stream);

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
                        dens_scope.memset_zero(d_task_count, 1u);
                        const int win_pairs = bw_cnt * kw_cnt;
                        const unsigned int scr_blks =
                            static_cast<unsigned int>((win_pairs + 255) / 256);

                        gen_fock_deriv1_vjp_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bra_off, bw, bw_cnt,
                            ket_off, kw, kw_cnt,
                            bcache.nshells,
                            d_pair_max,
                            d_row_max,
                            host_global_l1_max,
                            d_global_l1_max_opt,
                            d_v_env,
                            d_v_max,
                            want_j, want_k,
                            use_schwarz_d1,
                            eff_cutoff,
                            abs_ps,
                            d_tasks,
                            d_task_count);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        gen_4c_fock_deriv1_vjp_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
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
                            nbf, ncoords, cur_nd,
                            d_D_sub,
                            d_v_sub,
                            d_sym_flags,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_J_sub,
                            d_K_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (want_j) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_J_sub, nullptr, stream);
        }
        if (want_k) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_K_sub, d_sym_flags, stream);
        }
        if (!io_is_device) {
            if (want_j) dens_scope.copy_d2h(J_vjp_or_d_J + d0 * mat_elems, d_J_sub, chunk_mat_elems);
            if (want_k) dens_scope.copy_d2h(K_vjp_or_d_K + d0 * mat_elems, d_K_sub, chunk_mat_elems);
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu::detail
