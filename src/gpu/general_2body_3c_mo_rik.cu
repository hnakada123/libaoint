// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 3-centre DF (`d0`) MO half/full transformations and
// symmetric / asymmetric RI-K exchange kernels & drivers for general
// isotropic two-body operators.

#include "general_2body_3c_common.cuh"
#include "linalg.cuh"

namespace libaoint::gpu::detail {

namespace {

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_half_transform_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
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
    std::size_t sub_nmo,
    const double* __restrict__ d_C_sub,   // [nbf, sub_nmo]
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_B_out,         // [sub_naux, nbf, nmo_out_ld]
    std::size_t mo_col_off,
    std::size_t nmo_out_ld)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const double* ao = eval_gen_3c_d0_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, cart0, cart1);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const bool same_ij = (op.i == op.j);
        const std::size_t p_rel0 = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        // `B[P_rel, mu, m] += sum_nu (P | mu nu) C[nu, m]`
        const std::size_t work1 = static_cast<std::size_t>(dp * d1) * sub_nmo;
        for (std::size_t w = threadIdx.x; w < work1; w += kGen3cBlockThreads) {
            const std::size_t m = w % sub_nmo;
            const int pa1 = static_cast<int>(w / sub_nmo);
            const int ap = pa1 / d1;
            const int a1 = pa1 % d1;

            double acc = 0.0;
            const double* row = ao + ap * d12 + a1 * d2;
            for (int a2 = 0; a2 < d2; ++a2) {
                acc = std::fma(
                    row[a2], d_C_sub[(off_2 + static_cast<std::size_t>(a2)) * sub_nmo + m], acc);
            }
            if (acc != 0.0) {
                const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                gpu_atomic_add_f64(
                    d_B_out + (P_rel * nbf + mu) * nmo_out_ld + mo_col_off + m, acc);
            }
        }
        if (!same_ij) {
            const std::size_t work2 = static_cast<std::size_t>(dp * d2) * sub_nmo;
            for (std::size_t w = threadIdx.x; w < work2; w += kGen3cBlockThreads) {
                const std::size_t m = w % sub_nmo;
                const int pa2 = static_cast<int>(w / sub_nmo);
                const int ap = pa2 / d2;
                const int a2 = pa2 % d2;

                double acc2 = 0.0;
                const double* ao_p = ao + ap * d12 + a2;
                for (int a1 = 0; a1 < d1; ++a1) {
                    acc2 = std::fma(
                        ao_p[a1 * d2],
                        d_C_sub[(off_1 + static_cast<std::size_t>(a1)) * sub_nmo + m],
                        acc2);
                }
                if (acc2 != 0.0) {
                    const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                    const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                    gpu_atomic_add_f64(
                        d_B_out + (P_rel * nbf + nu) * nmo_out_ld + mo_col_off + m, acc2);
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_half_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_size(
        naux_sub, checked_mul_size(nbf, nmo, kCaller), kCaller);

    if (c_elems > 0 && C_mo_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems == 0) return;
    if (B_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_out buffer");
    }
    if (buffers_overlap(C_mo_or_d, c_elems, B_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo and B_out overlap");
    }
    if (!io_is_device) {
        validate_host_finite(C_mo_or_d, c_elems, "C_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(B_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(B_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> c_shell_l1;
    if (!io_is_device) {
        c_shell_l1 = compute_shell_mo_col_l1_max(obs_basis, C_mo_or_d, nmo, 0u, nmo);
        double max_l1 = 0.0;
        for (const double v : c_shell_l1) max_l1 = std::max(max_l1, v);
        if (!(max_l1 > 0.0)) return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff =
        io_is_device ? 0.0 : ((cutoff >= 0.0) ? cutoff : ev.precision());
    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);

    if (io_is_device) {
        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, aux_sh_begin, aux_sh_end, /*relative_aux_idx=*/false,
            ocache, definite_sign, /*eff_cutoff=*/0.0, nullptr);
        if (tasks.empty()) return;
        GpuScratchScope scratch(ws_impl.scratch_arena, stream);
        const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + 2u * max_ncart3);
        double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
        double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);
        double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);

        const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(aux_sh_begin)];
        gen_3c_half_transform_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            aux_bf0,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, nmo, C_mo_or_d,
            d_vrr, max_y_stride,
            d_cart, max_ncart3,
            d_xform,
            B_out_or_d, 0u, nmo);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Host I/O path with bounded-VRAM auxiliary-shell chunking
    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_C_mo = scratch.upload(C_mo_or_d, c_elems);

    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    const std::size_t row_ld = nbf * nmo;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGen3cChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }
        const std::size_t chunk_elems = chunk_naux * row_ld;
        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, eff_cutoff,
            /*obs_dnorms=*/nullptr, c_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            double* d_chunk_out = chunk_scope.zero<double>(chunk_elems);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + 2u * max_ncart3);
            double* d_vrr =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);
            double* d_xform =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            gen_3c_half_transform_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                d_tasks, static_cast<int>(tasks.size()),
                aux_bf0,
                ws_impl.aux_cache_a.d_shells.data(),
                ws_impl.aux_cache_a.d_prim_pairs.data(),
                ocache.d_shells.data(),
                ocache.d_shell_pairs.data(),
                ocache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                nbf, nmo, d_C_mo,
                d_vrr, max_y_stride,
                d_cart, max_ncart3,
                d_xform,
                d_chunk_out, 0u, nmo);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
            chunk_scope.copy_d2h(B_out_or_d + aux_cursor * row_ld, d_chunk_out, chunk_elems);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_mo_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_or_d,
    std::size_t nmo_bra,
    const double* C_ket_or_d,
    std::size_t nmo_ket,
    double* B_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_mo_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, kCaller);
    const std::size_t out_elems = checked_mul_size(naux_sub, mo_pair, kCaller);

    if ((cb_elems > 0 && C_bra_or_d == nullptr) || (ck_elems > 0 && C_ket_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems == 0) return;
    if (B_mo_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_out buffer");
    }
    if (buffers_overlap(C_bra_or_d, cb_elems, B_mo_out_or_d, out_elems) ||
        buffers_overlap(C_ket_or_d, ck_elems, B_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_out");
    }
    if (!io_is_device) {
        validate_host_finite(C_bra_or_d, cb_elems, "C_bra_mo", kCaller);
        validate_host_finite(C_ket_or_d, ck_elems, "C_ket_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(B_mo_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(B_mo_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0 || nbf == 0) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb_ptr = C_bra_or_d;
    const double* d_ck_ptr = C_ket_or_d;
    if (!io_is_device) {
        d_cb_ptr = scratch.upload(C_bra_or_d, cb_elems);
        d_ck_ptr = scratch.upload(C_ket_or_d, ck_elems);
    }

    const std::size_t half_row_ld = nbf * nmo_ket;
    std::size_t max_chunk_naux = 0;
    {
        int t0 = aux_sh_begin;
        while (t0 < aux_sh_end) {
            int t1 = t0;
            std::size_t cn = 0;
            while (t1 < aux_sh_end) {
                const std::size_t sz = aux_basis.shell_size(t1);
                if (t1 > t0 && (cn + sz) * std::max(half_row_ld, mo_pair) > kMaxGen3cChunkDoubles) {
                    break;
                }
                cn += sz;
                ++t1;
            }
            if (cn > max_chunk_naux) max_chunk_naux = cn;
            t0 = t1;
        }
    }
    double* d_B_half = scratch.alloc<double>(max_chunk_naux * half_row_ld);
    double* d_mo_chunk =
        io_is_device ? nullptr : scratch.alloc<double>(max_chunk_naux * mo_pair);

    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * std::max(half_row_ld, mo_pair) > kMaxGen3cChunkDoubles) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        general_contract_3c_half_transform_aux_range_gpu(
            ev, p0, p1, d_ck_ptr, nmo_ket, d_B_half, /*io_is_device=*/true, ws, cutoff);

        const std::size_t chunk_mo_elems = chunk_naux * mo_pair;
        double* d_mo_dst = io_is_device
            ? (B_mo_out_or_d + aux_cursor * mo_pair)
            : d_mo_chunk;

        // `B_mo[pl, p, q] = sum_mu C_bra[mu, p] * B_half[pl, mu, q]` (`C_bra^T * B_half[pl]`)
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/true, /*trans_b=*/false,
            /*M=*/nmo_bra, /*N=*/nmo_ket, /*K=*/nbf,
            /*alpha=*/1.0,
            d_cb_ptr, nmo_bra, /*stride_a=*/0u,
            d_B_half, nmo_ket, /*stride_b=*/half_row_ld,
            /*beta=*/0.0,
            d_mo_dst, nmo_ket, /*stride_c=*/mo_pair,
            /*batch_count=*/chunk_naux,
            stream);

        if (!io_is_device) {
            scratch.copy_d2h(B_mo_out_or_d + aux_cursor * mo_pair, d_mo_chunk, chunk_mo_elems);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_or_d,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange_asymmetric";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t cl_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t cr_elems = checked_mul_size(nvecs, cl_elems, kCaller);
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t out_elems = checked_mul_size(nvecs, nbf2, kCaller);

    if (nvecs == 0) return;
    if (out_elems > 0 && K_batch_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_out buffer");
    }
    if (nbf > 0 && nmo > 0 && naux > 0) {
        if (metric_inv_or_d == nullptr || C_left_or_d == nullptr || C_right_batch_or_d == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
        }
    }
    if ((metric_inv_or_d != nullptr &&
         buffers_overlap(metric_inv_or_d, m_elems, K_batch_out_or_d, out_elems)) ||
        (C_left_or_d != nullptr &&
         buffers_overlap(C_left_or_d, cl_elems, K_batch_out_or_d, out_elems)) ||
        (C_right_batch_or_d != nullptr &&
         buffers_overlap(C_right_batch_or_d, cr_elems, K_batch_out_or_d, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_out");
    }
    if (!io_is_device) {
        if (metric_inv_or_d != nullptr) {
            validate_host_finite(metric_inv_or_d, m_elems, "metric_inv_aux", kCaller);
        }
        if (C_left_or_d != nullptr) {
            validate_host_finite(C_left_or_d, cl_elems, "C_left_mo", kCaller);
        }
        if (C_right_batch_or_d != nullptr) {
            validate_host_finite(C_right_batch_or_d, cr_elems, "C_right_mo", kCaller);
        }
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_out_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(K_batch_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || nmo == 0 || naux == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_m_ptr = metric_inv_or_d;
    double* d_K_ptr = K_batch_out_or_d;
    if (!io_is_device) {
        d_m_ptr = scratch.upload(metric_inv_or_d, m_elems);
        d_K_ptr = scratch.zero<double>(out_elems);
    }

    // Window over MO columns `[m0, m1)` so `naux * nbf * sub_nmo <= 8M` doubles (64 MB)
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, naux * nbf)));
    const int naux_sh = aux_basis.nshells();

    bool need_right_buf = false;
    for (std::size_t v = 0; v < nvecs; ++v) {
        if (C_right_batch_or_d + v * cl_elems != C_left_or_d) {
            need_right_buf = true;
            break;
        }
    }

    const std::size_t max_b_elems = naux * nbf * mo_step;
    double* d_C_sub = scratch.alloc<double>(nbf * mo_step);
    double* d_B_left = scratch.alloc<double>(max_b_elems);
    double* d_Bt_left = scratch.alloc<double>(max_b_elems);
    double* d_B_right = need_right_buf ? scratch.alloc<double>(max_b_elems) : nullptr;

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
        const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
        const std::size_t cols = nbf * sub_nmo;

        slice_matrix_cols_to_device_ptr(
            C_left_or_d, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
        general_contract_3c_half_transform_aux_range_gpu(
            ev, 0, naux_sh, d_C_sub, sub_nmo, d_B_left,
            /*io_is_device=*/true, ws, cutoff);

        // `B_tilde_left[Q, mu, m] = sum_P metric_inv[P, Q] * B_left[P, mu, m]` (`M^T * B_left`)
        launch_gpu_dgemm(
            /*trans_a=*/true, /*trans_b=*/false,
            /*M=*/naux, /*N=*/cols, /*K=*/naux,
            /*alpha=*/1.0,
            d_m_ptr, naux,
            d_B_left, cols,
            /*beta=*/0.0,
            d_Bt_left, cols,
            stream);

        for (std::size_t v = 0; v < nvecs; ++v) {
            const double* cr_src = C_right_batch_or_d + v * cl_elems;
            if (cr_src == C_left_or_d) {
                launch_gpu_rik_outer_accum(
                    1u, naux, nbf,
                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                    1.0, /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left, d_B_left,
                    d_K_ptr + v * nbf2, stream);
            } else {
                slice_matrix_cols_to_device_ptr(
                    cr_src, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
                general_contract_3c_half_transform_aux_range_gpu(
                    ev, 0, naux_sh, d_C_sub, sub_nmo, d_B_right,
                    /*io_is_device=*/true, ws, cutoff);

                launch_gpu_rik_outer_accum(
                    1u, naux, nbf,
                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                    1.0, /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left, d_B_right,
                    d_K_ptr + v * nbf2, stream);
            }
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            K_batch_out_or_d, d_K_ptr, out_elems * sizeof(double),
            cudaMemcpyDeviceToHost, stream));
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange";
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    if (nsets == 0) return;
    if (C_mo_sets == nullptr || nmo_per_set == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO set array");
    }

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t out_elems = checked_mul_size(nsets, nbf2, kCaller);

    if (out_elems > 0 && K_batch_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_out buffer");
    }
    std::size_t total_nmo = 0;
    for (std::size_t s = 0; s < nsets; ++s) {
        const std::size_t c_elems = checked_mul_size(nbf, nmo_per_set[s], kCaller);
        if (c_elems > 0 && C_mo_sets[s] == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null C_mo set pointer");
        }
        if (C_mo_sets[s] != nullptr &&
            buffers_overlap(C_mo_sets[s], c_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps K_out");
        }
        if (!io_is_device && c_elems > 0) {
            validate_host_finite(C_mo_sets[s], c_elems, "C_mo", kCaller);
        }
        total_nmo += nmo_per_set[s];
    }
    if (total_nmo > 0 && nbf > 0 && naux > 0) {
        if (metric_inv_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null metric_inv_aux buffer");
        }
        if (buffers_overlap(metric_inv_aux, m_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": metric_inv_aux overlaps K_out");
        }
        if (!io_is_device) {
            validate_host_finite(metric_inv_aux, m_elems, "metric_inv_aux", kCaller);
        }
    }

    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_out, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(K_batch_out, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || total_nmo == 0 || naux == 0) return;

    for (std::size_t s = 0; s < nsets; ++s) {
        if (nmo_per_set[s] == 0) continue;
        general_contract_3c_ri_exchange_asymmetric_batch_gpu(
            ev, metric_inv_aux,
            C_mo_sets[s], nmo_per_set[s], 1u, C_mo_sets[s],
            K_batch_out + s * nbf2, io_is_device, ws, cutoff);
    }
}

}  // namespace libaoint::gpu::detail
