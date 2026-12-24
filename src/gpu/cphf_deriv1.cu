// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for CPHF / CPKS 4-centre 2-electron skeleton Coulomb and
// Exchange 1st nuclear derivative AO matrices (`gpu::contract_fock_deriv1*`,
// `BraKet::xx_xx`, `deriv_order == 1`, `l <= 5`).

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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 1: DSchwarz-`d1` + coordinate-window quartet screening
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_screen_bucket_window_kernel(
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
        if (!(bra_d_max > 0.0)) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * abs_ps * bra_d_max < third_eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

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

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 2: Tier-1 (`L_total <= 2`, 1 thread = 1 quartet, 0 B smem)
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    double cart_loc[9 * 9];
    double xform_loc[2 * 9];
    double vrr_loc[3 * 24];

    const QuartetTask task = tasks[tid];
    eval_and_scatter_fock_deriv1_quartet_batch_serial_device(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, sub_c0, sub_c1,
        ndens, D_batch, d_sym_flags, single_d_is_sym,
        cart_loc, xform_loc, vrr_loc,
        J_sub_out, K_sub_out);
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 3: Tier-2 (`L_total > 2, l <= 5`, 1 block = 1 quartet)
// Static shared memory: `3 * 1365 * 8 + 44 * 8 + 4` = 33,116 B (32.34 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kCphfFockTier2Threads) void fock_deriv1_tier2_kernel(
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
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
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
    if (n_tasks == 0) return;

    const int ncart_4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const std::size_t mat_elems = nbf * nbf;

    double* block_cart =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* block_xform =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_xform_stride;
    double* xform_tmp = block_xform;
    double* ao_skip = block_xform + ncart_4;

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
        bool any_axis_needed = false;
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
                if (need_ao_kept[s][ax]) any_axis_needed = true;
            }
        }
        if (!any_axis_needed) continue;

        eval_quartet_deriv1_cart_tier2_128_device(
            la, lb, lc, ld, bp_entry, kp_entry, plan, prim_pairs, rsh, tables,
            s_vrr, s_t2, s_pw, &s_total_roots, global_vrr_scratch, block_cart);

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const int total_out = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };

        for (int ax = 0; ax < 3; ++ax) {
            if (need_skip[ax]) {
                for (int m = static_cast<int>(threadIdx.x);
                     m < total_out;
                     m += kCphfFockTier2Threads) {
                    ao_skip[m] = 0.0;
                }
                __syncthreads();
            }

            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;

                const double* cur = block_transform_naxis_scaled_device<4>(
                    l_arr, m_arr, 1.0, *tables.fused_xform,
                    block_cart + (3 * s + ax) * ncart_4, xform_tmp);

                if (scatter_kept[s][ax]) {
                    const std::size_t rel_x =
                        static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0;
                    const std::size_t sub_nc = sub_c1 - sub_c0;
                    for (std::size_t dm = 0; dm < ndens; ++dm) {
                        const double* D_dm = D_batch + dm * mat_elems;
                        const bool sym_dm =
                            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
                        const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                        scatter_fock_deriv1_ao_block_128_device(
                            si, sj, sk, sl, scale, nbf, cur, D_dm, sym_dm, s_vrr,
                            (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                            (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
                    }
                }
                if (need_skip[ax]) {
                    for (int m = static_cast<int>(threadIdx.x);
                         m < total_out;
                         m += kCphfFockTier2Threads) {
                        ao_skip[m] -= cur[m];
                    }
                    __syncthreads();
                }
            }

            if (need_skip[ax]) {
                const std::size_t rel_x =
                    static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0;
                const std::size_t sub_nc = sub_c1 - sub_c0;
                for (std::size_t dm = 0; dm < ndens; ++dm) {
                    const double* D_dm = D_batch + dm * mat_elems;
                    const bool sym_dm =
                        (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
                    const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                    scatter_fock_deriv1_ao_block_128_device(
                        si, sj, sk, sl, scale, nbf, ao_skip, D_dm, sym_dm, s_vrr,
                        (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                        (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 4: 128-thread block-cooperative AO-Hermite `fock_deriv1`
// (`la, lb, lc, ld <= 4`, `0 B` global DRAM scratch, `< 47.2 KB` static smem).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2) void fock_deriv1_hermite_block_kernel(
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
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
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

    run_fock_deriv1_hermite_block_body_device<false>(
        max_pair_ord1, tasks, d_num_tasks, shell_pairs, shells, prim_pairs,
        pair_e_offsets, d_e_tilde, rsh, prescale, tables,
        nbf, sub_c0, sub_c1, ndens, D_batch, nullptr, d_sym_flags, single_d_is_sym,
        J_sub_out, K_sub_out,
        s_S, s_scratch, s_T, s_K, s_e_row, s_J_acc, s_csr1, s_csr2,
        s_tuv, s_G, s_red8, s_cm_tgt, s_d1_tgt);
}

}  // namespace

}  // namespace detail

namespace {

void contract_fock_deriv1_batch_coord_range_common(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* kCaller)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(kCaller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const int natoms = basis.natoms();
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(std::max(0, natoms)), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t per_dens_out_elems = detail::checked_mul_size(ncoords_sub, mat_elems, kCaller);
    const std::size_t total_out_elems = detail::checked_mul_size(ndens, per_dens_out_elems, kCaller);
    const std::size_t total_d_elems = detail::checked_mul_size(ndens, mat_elems, kCaller);
    const bool want_J = (J_deriv_batch_out != nullptr);
    const bool want_K = (K_deriv_batch_out != nullptr);

    if (total_out_elems > 0) {
        if (!want_J && !want_K) {
            throw std::invalid_argument(
                std::string(kCaller) + ": at least one of J_deriv_out or K_deriv_out must be non-null");
        }
        if (D_batch == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null density matrix D");
        }
        if ((want_J && detail::buffers_overlap(
                           D_batch, total_d_elems, J_deriv_batch_out, total_out_elems)) ||
            (want_K && detail::buffers_overlap(
                           D_batch, total_d_elems, K_deriv_batch_out, total_out_elems)) ||
            (want_J && want_K &&
             detail::buffers_overlap(
                 J_deriv_batch_out, total_out_elems, K_deriv_batch_out, total_out_elems))) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D, J_deriv_out, and K_deriv_out buffers must not overlap");
        }
        detail::validate_host_finite(D_batch, total_d_elems, "D", kCaller);
    }

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr != nullptr) {
        detail::validate_shell_block_norms(*dn_ptr, basis, kCaller);
    }

    if (total_out_elems > 0) {
        if (want_J) std::fill_n(J_deriv_batch_out, total_out_elems, 0.0);
        if (want_K) std::fill_n(K_deriv_batch_out, total_out_elems, 0.0);
    }

    if (basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_fock_deriv1_batch_coord_range_gpu(
            ev, coord_begin, coord_end, ndens, D_batch,
            J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope);
        return;
    }

    if (total_out_elems == 0 || zero_op) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    if (dn_ptr == nullptr) {
        local_dn = (ndens == 1u)
            ? compute_shell_block_norms(basis, D_batch)
            : compute_batch_shell_block_norms(basis, ndens, D_batch);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    std::vector<std::uint8_t> h_sym_flags(ndens, 0u);
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        h_sym_flags[dm] =
            detail::is_exact_symmetric_host_matrix(D_batch + dm * mat_elems, nbf) ? 1u : 0u;
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));

    detail::GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);
    double* d_pair_max = driver_scope.upload(dn.pair_l1.data(), dn.pair_l1.size());
    double* d_row_max = driver_scope.upload(dn.row_l1_max.data(), dn.row_l1_max.size());

    constexpr int kMaxTaskChunk = 262144;
    detail::QuartetTask* d_tasks =
        driver_scope.alloc<detail::QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    constexpr std::size_t kMaxTier2CartScratchDoubles = 16u * 1024u * 1024u;

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);
    const unsigned int max_hermite_blocks =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    double* d_vrr_scr = nullptr;
    const bool need_rys_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > detail::kCphfFockSharedVrrMaxAxis) {
            d_vrr_scr = driver_scope.alloc<double>(
                static_cast<std::size_t>(max_sm_blocks) * 3u * 2058u);
        }
    }

    const detail::AmBucketStats bkt_stats = detail::compute_am_bucket_stats(bcache);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double third_eff_cutoff = eff_cutoff / 3.0;
    const double max_global_fock_fac = 4.0 * dn.global_l1_max;

    // Bounded 256 MB VRAM windowing across `(ndens, ncoords_sub)`
    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxDeviceOutDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        detail::GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);
        double* d_D_sub = dens_scope.upload(D_batch + d0 * mat_elems, cur_nd * mat_elems);
        std::uint8_t* d_sym_buf = dens_scope.upload(h_sym_flags.data() + d0, cur_nd);
        const bool single_sym = (h_sym_flags[d0] != 0u);
        const std::uint8_t* d_sym_ptr = (cur_nd > 1u) ? d_sym_buf : nullptr;

        const std::size_t coords_per_win =
            std::max<std::size_t>(1u, kMaxDeviceOutDoubles / (cur_nd * mat_elems));

        for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
            const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
            const std::size_t sub_nc = sub_c1 - sub_c0;
            const std::size_t per_d_win_elems = sub_nc * mat_elems;
            const std::size_t win_elems = cur_nd * per_d_win_elems;

            detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
            double* d_J_win = want_J ? win_scope.zero<double>(win_elems) : nullptr;
            double* d_K_win = want_K ? win_scope.zero<double>(win_elems) : nullptr;

            for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
                const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
                if (n_bra <= 0) continue;
                const int la = b_bra / (detail::kGpuMaxL + 1);
                const int lb = b_bra % (detail::kGpuMaxL + 1);
                const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
                const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

                for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
                    const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                    if (n_ket <= 0) continue;
                    if (bkt_stats.min_tri[static_cast<std::size_t>(b_ket)] >
                        bkt_stats.max_tri[static_cast<std::size_t>(b_bra)]) {
                        continue;
                    }
                    const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                    const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];

                    if (use_schwarz_d1) {
                        const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);
                        if (bkt_max_d1 * abs_ps * max_global_fock_fac < third_eff_cutoff) {
                            continue;
                        }
                    }

                    const int lc = b_ket / (detail::kGpuMaxL + 1);
                    const int ld = b_ket % (detail::kGpuMaxL + 1);
                    const int l_total = la + lb + lc + ld;
                    const int max_l4 = std::max({la, lb, lc, ld});
                    const bool use_hermite_bkt = have_e_tilde && (max_l4 <= 4) && (l_total > 2);

                    detail::GpuScratchScope bkt_scope(ws_impl.scratch_arena, stream);
                    std::size_t bkt_cart_stride = 0;
                    std::size_t bkt_xform_stride = 0;
                    double* d_bkt_cart = nullptr;
                    double* d_bkt_xform = nullptr;
                    unsigned int max_bkt_blocks = max_sm_blocks;
                    if (!use_hermite_bkt && l_total > 2) {
                        const std::size_t ncart_4 =
                            static_cast<std::size_t>(detail::gpu_ncart(la)) *
                            static_cast<std::size_t>(detail::gpu_ncart(lb)) *
                            static_cast<std::size_t>(detail::gpu_ncart(lc)) *
                            static_cast<std::size_t>(detail::gpu_ncart(ld));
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
                                detail::fock_deriv1_screen_bucket_window_kernel<<<
                                    scr_blocks, kScrThreads, 0, stream>>>(
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bra_off, b_win, b_cnt,
                                    ket_off, k_win, k_cnt,
                                    sub_c0, sub_c1,
                                    bcache.nshells,
                                    d_pair_max,
                                    d_row_max,
                                    dn.global_l1_max,
                                    want_J, want_K,
                                    use_schwarz_d1,
                                    third_eff_cutoff,
                                    abs_ps,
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
                                    detail::fock_deriv1_hermite_block_kernel<<<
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
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win);
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                            } else if (l_total <= 2) {
                                constexpr unsigned int kT1Threads = 128u;
                                const unsigned int t1_blocks =
                                    (window_pairs + kT1Threads - 1u) / kT1Threads;
                                if (t1_blocks > 0) {
                                    detail::fock_deriv1_tier1_kernel<<<
                                        t1_blocks, kT1Threads, 0, stream>>>(
                                        d_tasks,
                                        d_task_count,
                                        bcache.d_shell_pairs.data(),
                                        bcache.d_shells.data(),
                                        bcache.d_prim_pairs.data(),
                                        rsh, prescale, tables_view,
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win);
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                            } else {
                                const unsigned int blocks = std::min(window_pairs, max_bkt_blocks);
                                if (blocks > 0) {
                                    detail::fock_deriv1_tier2_kernel<<<
                                        blocks, detail::kCphfFockTier2Threads, 0, stream>>>(
                                        la, lb, lc, ld,
                                        d_tasks,
                                        d_task_count,
                                        bcache.d_shell_pairs.data(),
                                        bcache.d_shells.data(),
                                        bcache.d_prim_pairs.data(),
                                        rsh, prescale, tables_view,
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win,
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
                detail::launch_symmetrize_folded_fock_batch(
                    cur_nd * sub_nc, nbf, d_J_win, nullptr, stream);
                for (std::size_t dm = 0; dm < cur_nd; ++dm) {
                    win_scope.copy_d2h(
                        J_deriv_batch_out +
                            ((d0 + dm) * ncoords_sub + (sub_c0 - coord_begin)) * mat_elems,
                        d_J_win + dm * per_d_win_elems,
                        per_d_win_elems);
                }
            }
            if (want_K) {
                for (std::size_t dm = 0; dm < cur_nd; ++dm) {
                    if (h_sym_flags[d0 + dm] != 0u) {
                        detail::launch_symmetrize_folded_fock_batch(
                            sub_nc, nbf, d_K_win + dm * per_d_win_elems, nullptr, stream);
                    }
                    win_scope.copy_d2h(
                        K_deriv_batch_out +
                            ((d0 + dm) * ncoords_sub + (sub_c0 - coord_begin)) * mat_elems,
                        d_K_win + dm * per_d_win_elems,
                        per_d_win_elems);
                }
            }
        }
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

void contract_fock_deriv1(
    const Evaluator& ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    contract_fock_deriv1_coord_range(
        ev, 0u, ncoords, D, J_deriv_out, K_deriv_out, ws, cutoff, dnorms);
}

void contract_fock_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_fock_deriv1_batch_coord_range_common(
        ev, coord_begin, coord_end, 1u, D, J_deriv_out, K_deriv_out, ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_deriv1_coord_range");
}

void contract_fock_deriv1_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    contract_fock_deriv1_batch_coord_range(
        ev, 0u, ncoords, ndens, D_batch,
        J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope);
}

void contract_fock_deriv1_batch_coord_range(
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
    contract_fock_deriv1_batch_coord_range_common(
        ev, coord_begin, coord_end, ndens, D_batch,
        J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_deriv1_batch_coord_range");
}

}  // namespace libaoint::gpu
