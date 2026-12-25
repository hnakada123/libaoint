// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 3-centre DF CPHF 1st nuclear derivative skeleton
// contractions (`deriv1_to_aux` / `deriv1_from_aux`) for general isotropic
// two-body operators.

#include "general_2body/general_2body_3c_common.cuh"

namespace libaoint::gpu::detail {

namespace {

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv1_to_from_aux_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    bool mode_to_aux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t naux,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_in,   // `D [nbf,nbf]` if `mode_to_aux`, else `c_aux [naux]`
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_out)        // `[sub_nc, naux]` or `[sub_nc, nbf, nbf]`
{
    __shared__ double s_R[1140];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(6, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms[0] >= 0 && atoms[0] == atoms[1] && atoms[0] == atoms[2]) continue;

        bool any_active = false;
        for (int c = 0; c < 3; ++c) {
            if (atoms[c] >= 0 && atoms[c] < natoms) {
                for (int ax = 0; ax < 3; ++ax) {
                    const auto x = static_cast<std::size_t>(3 * atoms[c] + ax);
                    if (x >= sub_c0 && x < sub_c1) any_active = true;
                }
            }
        }
        if (!any_active) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao9 = x_buf + ncart3;
        eval_gen_3c_d1_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao9);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const int ao_sz = dp * d12;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const auto x = static_cast<std::size_t>(3 * atom + (s % 3));
            if (x < sub_c0 || x >= sub_c1) continue;
            const std::size_t rel_x = x - sub_c0;
            const double* blk = ao9 + s * ao_sz;

            if (mode_to_aux) {
                double* dst = d_out + rel_x * naux;
                for (int ap = static_cast<int>(threadIdx.x); ap < dp; ap += kGen3cBlockThreads) {
                    const double* ao_p = blk + ap * d12;
                    double acc = 0.0;
                    for (int a1 = 0; a1 < d1; ++a1) {
                        const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                        for (int a2 = 0; a2 < d2; ++a2) {
                            const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                            const double d_val = same_ij
                                ? d_in[mu * nbf + nu]
                                : (d_in[mu * nbf + nu] + d_in[nu * nbf + mu]);
                            acc = std::fma(ao_p[a1 * d2 + a2], d_val, acc);
                        }
                    }
                    if (acc != 0.0) {
                        gpu_atomic_add_f64(dst + off_p + static_cast<std::size_t>(ap), acc);
                    }
                }
            } else {
                double* J = d_out + rel_x * (nbf * nbf);
                for (int ij = static_cast<int>(threadIdx.x); ij < d12; ij += kGen3cBlockThreads) {
                    const int a1 = ij / d2;
                    const int a2 = ij % d2;
                    double acc = 0.0;
                    for (int ap = 0; ap < dp; ++ap) {
                        acc = std::fma(
                            d_in[off_p + static_cast<std::size_t>(ap)], blk[ap * d12 + ij], acc);
                    }
                    if (acc != 0.0) {
                        const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                        const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                        gpu_atomic_add_f64(J + mu * nbf + nu, acc);
                        if (!same_ij) {
                            gpu_atomic_add_f64(J + nu * nbf + mu, acc);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

static void run_general_3c_deriv1_to_from_aux_coord_range(
    bool mode_to_aux,
    const char* caller,
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* in_buf,
    double* out_buf,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(caller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t in_elems = mode_to_aux ? mat_elems : naux;
    const std::size_t plane_out = mode_to_aux ? naux : mat_elems;
    const std::size_t out_elems = checked_mul_size(sub_nc, plane_out, caller);

    if (in_elems > 0 && in_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (buffers_overlap(in_buf, in_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input and output overlap");
    }
    validate_host_finite(in_buf, in_elems, mode_to_aux ? "D" : "c_aux", caller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (mode_to_aux) {
        if (dn_ptr != nullptr) {
            validate_shell_block_norms(*dn_ptr, obs_basis, caller);
        } else if (nbf > 0) {
            local_dn = compute_shell_block_norms(obs_basis, in_buf);
            dn_ptr = &local_dn;
        }
    }

    if (out_elems > 0) std::fill_n(out_buf, out_elems, 0.0);
    if (out_elems == 0 || in_elems == 0 ||
        (mode_to_aux && dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> aux_vec_l1;
    if (!mode_to_aux) {
        aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, 1u, in_buf);
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0,
        mode_to_aux ? dn_ptr : nullptr,
        nullptr,
        mode_to_aux ? nullptr : aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());
    const double* d_in = scratch.upload(in_buf, in_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
    double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

    const std::size_t win_cap =
        std::max<std::size_t>(1u, kMaxGen3cChunkDoubles / std::max<std::size_t>(1u, plane_out));
    double* d_win_out = scratch.alloc<double>(std::min(sub_nc, win_cap) * plane_out);
    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + win_cap);
        const std::size_t win_elems = (c1 - c0) * plane_out;
        scratch.memset_zero(d_win_out, win_elems);

        gen_3c_deriv1_to_from_aux_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            mode_to_aux,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, naux, c0, c1, natoms,
            d_in,
            d_vrr, max_y_stride,
            d_cart, c_stride,
            d_xform, x_stride,
            d_win_out);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        scratch.copy_d2h(out_buf + (c0 - coord_begin) * plane_out, d_win_out, win_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    run_general_3c_deriv1_to_from_aux_coord_range(
        /*mode_to_aux=*/true,
        "libaoint::gpu::contract_3c_deriv1_to_aux",
        ev, coord_begin, coord_end, D, v_aux_deriv_out, ws, cutoff, dnorms);
}

void general_contract_3c_deriv1_from_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_deriv1_to_from_aux_coord_range(
        /*mode_to_aux=*/false,
        "libaoint::gpu::contract_3c_deriv1_from_aux",
        ev, coord_begin, coord_end, c_aux, J_3c_deriv_out, ws, cutoff, nullptr);
}

}  // namespace libaoint::gpu::detail
