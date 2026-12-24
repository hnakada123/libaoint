// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for directional 1st nuclear derivative (VJP) 4-centre
// 2-electron Coulomb and Exchange contraction (`gpu::contract_fock_deriv1_vjp*`,
// `BraKet::xx_xx`, `deriv_order == 1`, `l <= 5`), plus shared
// `launch_build_vjp_coord_envelope` helper reused by general non-RSH drivers.

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "cphf_deriv1_kernels.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

__global__ void build_vjp_coord_envelope_kernel(
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ d_v_batch,
    double* __restrict__ d_v_env,
    double* __restrict__ d_v_max)
{
    __shared__ double s_max[256];
    const int tid = static_cast<int>(threadIdx.x);
    double local_max = 0.0;
    for (std::size_t x = static_cast<std::size_t>(tid); x < ncoords; x += 256u) {
        double m = 0.0;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double val = std::abs(d_v_batch[dm * ncoords + x]);
            if (!std::isfinite(val) || val > m) m = val;
        }
        d_v_env[x] = m;
        if (!std::isfinite(m) || m > local_max) local_max = m;
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double a = s_max[tid];
            const double b = s_max[tid + stride];
            if (!std::isfinite(b) || b > a) s_max[tid] = b;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_v_max = s_max[0];
    }
}

__global__ void fock_deriv1_vjp_screen_bucket_window_kernel(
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
    if (!(global_l1_max > 0.0)) return;
    const double v_max = *d_v_max;
    if (v_max == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        if (bucket_max_d1 * (48.0 * v_max * global_l1_max) * abs_ps < eff_cutoff) {
            return;
        }
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int b_rel = idx / ket_win_count;
    const int k_rel = idx % ket_win_count;
    const int bp_idx = bra_bucket_off + bra_win_begin + b_rel;
    const int kp_idx = ket_bucket_off + ket_win_begin + k_rel;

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
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * (12.0 * v_max) * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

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

__global__ void fock_deriv1_vjp_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    double cart_loc[9 * 9];
    double xform_loc[2 * 9];
    double vrr_loc[3 * 24];

    const QuartetTask task = tasks[tid];
    eval_and_scatter_fock_deriv1_vjp_quartet_batch_serial_device(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, ncoords,
        ndens, D_batch, v_coords_batch, d_sym_flags, single_d_is_sym,
        cart_loc, xform_loc, vrr_loc,
        J_vjp_out, K_vjp_out);
}

__global__ __launch_bounds__(kCphfFockTier2Threads) void fock_deriv1_vjp_tier2_kernel(
    int la, int lb, int lc, int ld,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out,
    std::size_t block_cart_stride,
    std::size_t block_xform_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch)
{
    __shared__ double s_vrr[3 * kCphfFockSharedVrrMaxAxis];
    __shared__ double s_t2[2 * 11];
    __shared__ double s_pw[2 * 11];
    __shared__ int s_total_roots;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int ncart_4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const std::size_t mat_elems = nbf * nbf;

    double* block_cart =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* block_xform =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_xform_stride;
    double* xform_tmp = block_xform;
    double* dir_cart = block_xform + ncart_4;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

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

        bool any_nonzero_v = false;
        for (std::size_t dm = 0; dm < ndens && !any_nonzero_v; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            for (int s = 0; s < n_kept && !any_nonzero_v; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    if (vs != vskip) {
                        any_nonzero_v = true;
                        break;
                    }
                }
            }
        }
        if (!any_nonzero_v) continue;

        eval_quartet_deriv1_cart_tier2_128_device(
            la, lb, lc, ld, bp_entry, kp_entry, plan, prim_pairs, rsh, tables,
            s_vrr, s_t2, s_pw, &s_total_roots, global_vrr_scratch, block_cart);

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };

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

            for (int m = static_cast<int>(threadIdx.x);
                 m < ncart_4;
                 m += kCphfFockTier2Threads) {
                double acc = 0.0;
                for (int s = 0; s < n_kept; ++s) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const double ws = w[s][ax];
                        if (ws != 0.0) {
                            acc = std::fma(ws, block_cart[(3 * s + ax) * ncart_4 + m], acc);
                        }
                    }
                }
                dir_cart[m] = acc;
            }
            __syncthreads();

            const double* cur = block_transform_naxis_scaled_device<4>(
                l_arr, m_arr, 1.0, *tables.fused_xform, dir_cart, xform_tmp);

            const double* D_dm = D_batch + dm * mat_elems;
            const bool sym_dm =
                (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
            scatter_fock_deriv1_ao_block_128_device(
                si, sj, sk, sl, scale, nbf, cur, D_dm, sym_dm, s_vrr,
                (J_vjp_out != nullptr) ? (J_vjp_out + dm * mat_elems) : nullptr,
                (K_vjp_out != nullptr) ? (K_vjp_out + dm * mat_elems) : nullptr);
        }
    }
}

__global__ __launch_bounds__(128, 2) void fock_deriv1_vjp_hermite_block_kernel(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out)
{
    __shared__ double s_S[kCphfHermiteBufCap];
    __shared__ double s_scratch[kCphfHermiteScratchCap];
    __shared__ double s_T[900];
    __shared__ double s_K[900];
    __shared__ double s_e_row[225];
    __shared__ double s_J_acc[450];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_G[20];
    __shared__ double s_red8[8];
    __shared__ CphfCoordTarget s_cm_tgt[2][3];
    __shared__ CphfCoordTarget s_d1_tgt[2][3];

    run_fock_deriv1_hermite_block_body_device<true>(
        max_pair_ord1, tasks, d_num_tasks, shell_pairs, shells, prim_pairs,
        pair_e_offsets, d_e_tilde, rsh, prescale, tables,
        nbf, /*sub_c0=*/0u, ncoords, ndens, D_batch, v_coords_batch,
        d_sym_flags, single_d_is_sym, J_vjp_out, K_vjp_out,
        s_S, s_scratch, s_T, s_K, s_e_row, s_J_acc, s_csr1, s_csr2,
        s_tuv, s_G, s_red8, s_cm_tgt, s_d1_tgt);
}

}  // namespace

void launch_build_vjp_coord_envelope(
    std::size_t ndens,
    std::size_t ncoords,
    const double* d_v_batch,
    double* d_v_env,
    double* d_v_max,
    cudaStream_t stream)
{
    build_vjp_coord_envelope_kernel<<<1u, 256u, 0, stream>>>(
        ndens, ncoords, d_v_batch, d_v_env, d_v_max);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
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
    const bool zero_op = ev.is_zero_operator();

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

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords =
        checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t total_d_elems = checked_mul_size(ndens, mat_elems, caller);
    const std::size_t total_v_elems = checked_mul_size(ndens, ncoords, caller);
    const bool want_J = (J_vjp_or_d_J != nullptr);
    const bool want_K = (K_vjp_or_d_K != nullptr);

    if (total_d_elems > 0) {
        if (!want_J && !want_K) {
            throw std::invalid_argument(
                std::string(caller) + ": at least one of J_vjp_out or K_vjp_out must be non-null");
        }
        if (D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null density matrix D");
        }
    }
    if (total_v_elems > 0 && v_coords_or_d_v == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null v_coords buffer");
    }
    if (total_d_elems > 0) {
        if ((want_J && buffers_overlap(D_or_d_D, total_d_elems, J_vjp_or_d_J, total_d_elems)) ||
            (want_K && buffers_overlap(D_or_d_D, total_d_elems, K_vjp_or_d_K, total_d_elems)) ||
            (want_J && want_K &&
             buffers_overlap(J_vjp_or_d_J, total_d_elems, K_vjp_or_d_K, total_d_elems)) ||
            (total_v_elems > 0 && want_J &&
             buffers_overlap(v_coords_or_d_v, total_v_elems, J_vjp_or_d_J, total_d_elems)) ||
            (total_v_elems > 0 && want_K &&
             buffers_overlap(v_coords_or_d_v, total_v_elems, K_vjp_or_d_K, total_d_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    }
    if (!io_is_device) {
        if (total_d_elems > 0) validate_host_finite(D_or_d_D, total_d_elems, "D", caller);
        if (total_v_elems > 0) validate_host_finite(v_coords_or_d_v, total_v_elems, "v_coords", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }
    if (basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_fock_deriv1_vjp_batch_gpu(
            ev, ndens, D_or_d_D, v_coords_or_d_v,
            J_vjp_or_d_J, K_vjp_or_d_K,
            io_is_device, ws, cutoff, dnorms_envelope, caller);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (total_d_elems > 0) {
        if (io_is_device) {
            if (want_J) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_vjp_or_d_J, 0, total_d_elems * sizeof(double), stream));
            }
            if (want_K) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_vjp_or_d_K, 0, total_d_elems * sizeof(double), stream));
            }
        } else {
            if (want_J) std::fill_n(J_vjp_or_d_J, total_d_elems, 0.0);
            if (want_K) std::fill_n(K_vjp_or_d_K, total_d_elems, 0.0);
        }
    }

    if (total_d_elems == 0 || total_v_elems == 0 || zero_op) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    double host_v_max = 0.0;
    if (!io_is_device) {
        for (std::size_t i = 0; i < total_v_elems; ++i) {
            host_v_max = std::max(host_v_max, std::abs(v_coords_or_d_v[i]));
        }
        if (!(host_v_max > 0.0)) return;
    }

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr == nullptr && !io_is_device) {
        local_dn = (ndens == 1u)
            ? compute_shell_block_norms(basis, D_or_d_D)
            : compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        dn_ptr = &local_dn;
    }
    if (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0)) return;

    std::vector<std::uint8_t> h_sym_flags;
    if (!io_is_device) {
        h_sym_flags.assign(ndens, 0u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym_flags[dm] =
                is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));
    if (bcache.nshells == 0) return;

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);

    const double* d_pair_max_all = nullptr;
    const double* d_row_max_all = nullptr;
    double host_global_l1_max = 0.0;
    bool have_host_norms = (dn_ptr != nullptr);
    if (have_host_norms) {
        host_global_l1_max = dn_ptr->global_l1_max;
        d_pair_max_all = driver_scope.upload(dn_ptr->pair_l1.data(), dn_ptr->pair_l1.size());
        d_row_max_all = driver_scope.upload(dn_ptr->row_l1_max.data(), dn_ptr->row_l1_max.size());
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    constexpr std::size_t kMaxTier2CartScratchDoubles = 16u * 1024u * 1024u;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);
    const unsigned int max_hermite_blocks =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    double* d_vrr_scr = nullptr;
    const bool need_rys_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > kCphfFockSharedVrrMaxAxis) {
            d_vrr_scr = driver_scope.alloc<double>(
                static_cast<std::size_t>(max_sm_blocks) * 3u * 2058u);
        }
    }

    const AmBucketStats bkt_stats = compute_am_bucket_stats(bcache);
    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);

    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxDeviceOutDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        const std::size_t chunk_mat_elems = cur_nd * mat_elems;
        const std::size_t chunk_v_elems = cur_nd * ncoords;

        GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);

        const double* d_D_sub = nullptr;
        const double* d_v_sub = nullptr;
        double* d_J_sub = nullptr;
        double* d_K_sub = nullptr;
        std::uint8_t* d_sym_buf = nullptr;

        if (io_is_device) {
            d_D_sub = D_or_d_D + d0 * mat_elems;
            d_v_sub = v_coords_or_d_v + d0 * ncoords;
            d_J_sub = want_J ? (J_vjp_or_d_J + d0 * mat_elems) : nullptr;
            d_K_sub = want_K ? (K_vjp_or_d_K + d0 * mat_elems) : nullptr;
            d_sym_buf = dens_scope.alloc<std::uint8_t>(cur_nd);
            launch_detect_device_sym_flags(cur_nd, nbf, d_D_sub, d_sym_buf, stream);
        } else {
            d_D_sub = dens_scope.upload(D_or_d_D + d0 * mat_elems, chunk_mat_elems);
            d_v_sub = dens_scope.upload(v_coords_or_d_v + d0 * ncoords, chunk_v_elems);
            d_J_sub = want_J ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_K_sub = want_K ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_sym_buf = dens_scope.upload(h_sym_flags.data() + d0, cur_nd);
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
        launch_build_vjp_coord_envelope(cur_nd, ncoords, d_v_sub, d_v_env, d_v_max, stream);

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);
            const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
            const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                if (bkt_stats.min_tri[static_cast<std::size_t>(b_ket)] >
                    bkt_stats.max_tri[static_cast<std::size_t>(b_bra)]) {
                    continue;
                }
                const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];
                const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);

                if (use_schwarz_d1 && !io_is_device && have_host_norms) {
                    if (bkt_max_d1 * (48.0 * host_v_max * host_global_l1_max) * abs_ps <
                        eff_cutoff) {
                        continue;
                    }
                }

                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;
                const int max_l4 = std::max({la, lb, lc, ld});
                const bool use_hermite_bkt = have_e_tilde && (max_l4 <= 4) && (l_total > 2);

                GpuScratchScope bkt_scope(ws_impl.scratch_arena, stream);
                std::size_t bkt_cart_stride = 0;
                std::size_t bkt_xform_stride = 0;
                double* d_bkt_cart = nullptr;
                double* d_bkt_xform = nullptr;
                unsigned int max_bkt_blocks = max_sm_blocks;
                if (!use_hermite_bkt && l_total > 2) {
                    const std::size_t ncart_4 =
                        static_cast<std::size_t>(gpu_ncart(la)) *
                        static_cast<std::size_t>(gpu_ncart(lb)) *
                        static_cast<std::size_t>(gpu_ncart(lc)) *
                        static_cast<std::size_t>(gpu_ncart(ld));
                    bkt_cart_stride = 9u * ncart_4;
                    bkt_xform_stride = 2u * ncart_4;
                    const std::size_t mem_blocks =
                        std::max<std::size_t>(4u, kMaxTier2CartScratchDoubles / bkt_cart_stride);
                    if (mem_blocks < max_bkt_blocks) {
                        max_bkt_blocks = static_cast<unsigned int>(mem_blocks);
                    }
                    d_bkt_cart = bkt_scope.alloc<double>(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_cart_stride);
                    d_bkt_xform = bkt_scope.alloc<double>(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_xform_stride);
                }

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

                const int ket_step = std::min(n_ket, 4096);
                const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                    const int k_cnt = std::min(ket_step, n_ket - k_win);
                    for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                        const int b_cnt = std::min(bra_step, n_bra - b_win);
                        const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                        bkt_scope.memset_zero(d_task_count, 1u);
                        {
                            constexpr unsigned int kScrThreads = 256u;
                            const unsigned int scr_blocks =
                                (window_pairs + kScrThreads - 1u) / kScrThreads;
                            fock_deriv1_vjp_screen_bucket_window_kernel<<<
                                scr_blocks, kScrThreads, 0, stream>>>(
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bra_off, b_win, b_cnt,
                                ket_off, k_win, k_cnt,
                                bcache.nshells,
                                d_pair_max,
                                d_row_max,
                                host_global_l1_max,
                                d_global_l1_max_opt,
                                d_v_env,
                                d_v_max,
                                want_J, want_K,
                                use_schwarz_d1,
                                eff_cutoff,
                                abs_ps,
                                bkt_max_d1,
                                ket_s0, ket_s1,
                                d_tasks,
                                d_task_count);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (use_hermite_bkt) {
                            const int max_pair_ord1 = std::max(la + lb, lc + ld) + 1;
                            const unsigned int blocks =
                                std::min(window_pairs, max_hermite_blocks);
                            if (blocks > 0) {
                                fock_deriv1_vjp_hermite_block_kernel<<<
                                    blocks, 128u, 0, stream>>>(
                                    max_pair_ord1,
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    bcache.d_pair_e_offsets.data(),
                                    bcache.d_e_tilde.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (l_total <= 2) {
                            constexpr unsigned int kT1Threads = 128u;
                            const unsigned int t1_blocks =
                                (window_pairs + kT1Threads - 1u) / kT1Threads;
                            if (t1_blocks > 0) {
                                fock_deriv1_vjp_tier1_kernel<<<
                                    t1_blocks, kT1Threads, 0, stream>>>(
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else {
                            const unsigned int blocks = std::min(window_pairs, max_bkt_blocks);
                            if (blocks > 0) {
                                fock_deriv1_vjp_tier2_kernel<<<
                                    blocks, kCphfFockTier2Threads, 0, stream>>>(
                                    la, lb, lc, ld,
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub,
                                    bkt_cart_stride,
                                    bkt_xform_stride,
                                    d_bkt_cart,
                                    d_bkt_xform,
                                    d_vrr_scr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    }
                }
            }
        }

        if (want_J) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_J_sub, nullptr, stream);
        }
        if (want_K) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_K_sub, d_sym_buf, stream);
        }
        if (!io_is_device) {
            if (want_J) dens_scope.copy_d2h(J_vjp_or_d_J + d0 * mat_elems, d_J_sub, chunk_mat_elems);
            if (want_K) dens_scope.copy_d2h(K_vjp_or_d_K + d0 * mat_elems, d_K_sub, chunk_mat_elems);
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace detail

void contract_fock_deriv1_vjp(
    const Evaluator& ev,
    const double* D,
    const double* v_coords,
    double* J_vjp_out,
    double* K_vjp_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        /*ndens=*/1u,
        D, v_coords,
        J_vjp_out, K_vjp_out,
        /*io_is_device=*/false,
        ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_deriv1_vjp");
}

void contract_fock_deriv1_vjp_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    const double* v_coords_batch,
    double* J_vjp_batch_out,
    double* K_vjp_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        ndens,
        D_batch, v_coords_batch,
        J_vjp_batch_out, K_vjp_batch_out,
        /*io_is_device=*/false,
        ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_deriv1_vjp_batch");
}

}  // namespace libaoint::gpu
