// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 3-centre (`BraKet::xs_xx` / `xx_xs`, `d0..d2`) shell-slice
// block evaluation kernel & driver for general isotropic two-body operators.

#include "general_2body/general_2body_3c_common.cuh"

namespace libaoint::gpu::detail {

namespace {

struct Gen3cBlockTask {
    int aux_sh = 0;
    int obs_pair_idx = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    std::uint8_t swapped_obs = 0;
    std::uint8_t pad[3]{};
};

// ---------------------------------------------------------------------------
// 3c CUDA Kernels (`<= 30.7 KB < 48 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_block_kernel(
    const Gen3cBlockTask* __restrict__ tasks,
    int num_tasks,
    bool p_on_bra,
    int deriv_order,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen3cBlockTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;

        // Canonical center `0` is `P`, `1` is `hi`, `2` is `lo`.
        int out_center_of_can[3];
        if (p_on_bra) {
            out_center_of_can[0] = 0;
            out_center_of_can[1] = task.swapped_obs ? 2 : 1;
            out_center_of_can[2] = task.swapped_obs ? 1 : 2;
        } else {
            out_center_of_can[0] = 2;
            out_center_of_can[1] = task.swapped_obs ? 1 : 0;
            out_center_of_can[2] = task.swapped_obs ? 0 : 1;
        }

        auto scatter_3c_set = [&](int out_set, const double* ao_src) {
            double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                const int a_lo = idx % d2;
                const int tmp = idx / d2;
                const int a_hi = tmp % d1;
                const int a_p = tmp / d1;

                const int a_o1 = task.swapped_obs ? a_lo : a_hi;
                const int a_o2 = task.swapped_obs ? a_hi : a_lo;
                std::size_t o1 = 0, o2 = 0, o3 = 0;
                if (p_on_bra) {
                    o1 = static_cast<std::size_t>(task.r1 + a_p);
                    o2 = static_cast<std::size_t>(task.r2 + a_o1);
                    o3 = static_cast<std::size_t>(task.r3 + a_o2);
                } else {
                    o1 = static_cast<std::size_t>(task.r1 + a_o1);
                    o2 = static_cast<std::size_t>(task.r2 + a_o2);
                    o3 = static_cast<std::size_t>(task.r3 + a_p);
                }
                plane[(o1 * n2 + o2) * n3 + o3] = ao_src[idx];
            }
        };

        if (deriv_order == 0) {
            const double* ao = eval_gen_3c_d0_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, x_buf);
            scatter_3c_set(0, ao);
        } else if (deriv_order == 1) {
            const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
            double* xform_tmp = x_buf;
            double* ao9 = x_buf + ncart3;
            eval_gen_3c_d1_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, xform_tmp, ao9);
            for (int c_can = 0; c_can < 3; ++c_can) {
                const int c_out = out_center_of_can[c_can];
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_3c_set(3 * c_out + ax, ao9 + (3 * c_can + ax) * ao_sz);
                }
            }
        } else {
            const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
            double* xform_tmp = x_buf;
            double* ao45 = x_buf + ncart3;
            eval_gen_3c_d2_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, xform_tmp, ao45);
            for (int p = 0; p < 9; ++p) {
                const int out_p = 3 * out_center_of_can[p / 3] + (p % 3);
                for (int q = p; q < 9; ++q) {
                    const int out_q = 3 * out_center_of_can[q / 3] + (q % 3);
                    const int lo = (out_p < out_q) ? out_p : out_q;
                    const int hi = (out_p < out_q) ? out_q : out_p;
                    scatter_3c_set(gpu_tri_index(9, lo, hi), ao45 + gpu_tri_index(9, p, q) * ao_sz);
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::compute3c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const BasisContext& b1 = p_on_bra ? aux_basis : obs_basis;
    const BasisContext& b2 = obs_basis;
    const BasisContext& b3 = p_on_bra ? obs_basis : aux_basis;
    if (s1_begin < 0 || s1_end < s1_begin || s1_end > b1.nshells() ||
        s2_begin < 0 || s2_end < s2_begin || s2_end > b2.nshells() ||
        s3_begin < 0 || s3_end < s3_begin || s3_end > b3.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": shell slice out of range");
    }
    check_3c_am_limits(aux_basis, obs_basis, d_ord);

    const std::size_t nsets = ev.nshellsets();
    const std::size_t n1 = b1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = b2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = b3.shell_range_nbf(s3_begin, s3_end);
    const std::size_t set_vol = checked_mul_size(
        n1, checked_mul_size(n2, n3, kCaller), kCaller);
    const std::size_t total_elems = checked_mul_size(nsets, set_vol, kCaller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    if (sb == nullptr && d_ord == 0 && eff_cutoff > 0.0 && definite_sign) {
        auto_sb = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
            ev, obs_basis, aux_basis, 0);
        sb = auto_sb.get();
    }
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln =
        (sb == nullptr) && (eff_cutoff > 0.0) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_mult = (d_ord == 0) ? 1u : ((d_ord == 1) ? 6u : 21u);
    const std::size_t x_mult = (d_ord == 0) ? 1u : ((d_ord == 1) ? 10u : 46u);

    const auto& sh2bf_1 = b1.shell2bf();
    const auto& sh2bf_2 = b2.shell2bf();
    const auto& sh2bf_3 = b3.shell2bf();
    const std::size_t bf2_0 = (s2_begin < s2_end) ? sh2bf_2[static_cast<std::size_t>(s2_begin)] : 0u;
    const std::size_t bf3_0 = (s3_begin < s3_end) ? sh2bf_3[static_cast<std::size_t>(s3_begin)] : 0u;

    auto run_s1_chunk = [&](int a0, int a1, double* d_target, std::size_t sub_n1) {
        const std::size_t sub_vol = sub_n1 * n2 * n3;
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(d_target, 0, nsets * sub_vol * sizeof(double), stream));
        const std::size_t bf1_0 = sh2bf_1[static_cast<std::size_t>(a0)];

        std::vector<Gen3cBlockTask> tasks;
        for (int s1 = a0; s1 < a1; ++s1) {
            for (int s2 = s2_begin; s2 < s2_end; ++s2) {
                for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                    const int p_sh = p_on_bra ? s1 : s3;
                    const int o1_sh = p_on_bra ? s2 : s1;
                    const int o2_sh = p_on_bra ? s3 : s2;
                    const int hi = (o1_sh >= o2_sh) ? o1_sh : o2_sh;
                    const int lo = (o1_sh >= o2_sh) ? o2_sh : o1_sh;
                    const std::size_t tri =
                        static_cast<std::size_t>(hi) * (static_cast<std::size_t>(hi) + 1u) / 2u +
                        static_cast<std::size_t>(lo);
                    const int op_idx = ocache.host_tri_to_pair_idx[tri];
                    if (op_idx < 0) continue;

                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                            const double bnd = sb->triplet_bound_d0(p_sh, o1_sh, o2_sh) * abs_ps;
                            if (bnd < eff_cutoff) continue;
                        } else if (use_ln) {
                            const double aux_e = estimate_unit_ln_scr(
                                aux_basis.shells()[static_cast<std::size_t>(p_sh)], scr_method);
                            const double obs_e = estimate_pair_ln_scr(
                                obs_basis.shells()[static_cast<std::size_t>(o1_sh)],
                                obs_basis.shells()[static_cast<std::size_t>(o2_sh)],
                                scr_method);
                            if (!pass_ln_pair(aux_e, obs_e, ln_cut)) continue;
                        }
                    }

                    Gen3cBlockTask t{};
                    t.aux_sh = p_sh;
                    t.obs_pair_idx = op_idx;
                    t.r1 = static_cast<int>(sh2bf_1[static_cast<std::size_t>(s1)] - bf1_0);
                    t.r2 = static_cast<int>(sh2bf_2[static_cast<std::size_t>(s2)] - bf2_0);
                    t.r3 = static_cast<int>(sh2bf_3[static_cast<std::size_t>(s3)] - bf3_0);
                    t.swapped_obs = (o1_sh < o2_sh) ? 1u : 0u;
                    tasks.push_back(t);
                }
            }
        }
        if (tasks.empty()) return;

        GpuScratchScope scratch(ws_impl.scratch_arena, stream);
        const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

        const std::size_t c_stride = c_mult * max_ncart3;
        const std::size_t x_stride = x_mult * max_ncart3;
        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + c_stride + x_stride);
        double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
        double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
        double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

        gen_3c_block_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            p_on_bra, d_ord,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            n2, n3, sub_vol,
            d_vrr, max_y_stride,
            d_cart, c_stride,
            d_xform, x_stride,
            d_target);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    };

    if (out_is_device) {
        run_s1_chunk(s1_begin, s1_end, out_or_d_out, n1);
        return;
    }

    if (total_elems <= kMaxGen3cChunkDoubles) {
        GpuScratchScope out_scope(ws_impl.scratch_arena, stream);
        double* d_out = out_scope.alloc<double>(total_elems);
        run_s1_chunk(s1_begin, s1_end, d_out, n1);
        out_scope.copy_d2h(out_or_d_out, d_out, total_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    int a0 = s1_begin;
    std::size_t n1_cursor = 0;
    const std::size_t n23 = n2 * n3;
    while (a0 < s1_end) {
        int a1 = a0;
        std::size_t sub_n1 = 0;
        while (a1 < s1_end) {
            const std::size_t sz = b1.shell_size(a1);
            if (a1 > a0 && nsets * (sub_n1 + sz) * n23 > kMaxGen3cChunkDoubles) break;
            sub_n1 += sz;
            ++a1;
        }
        const std::size_t sub_vol = sub_n1 * n23;
        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_out = chunk_scope.alloc<double>(nsets * sub_vol);
        run_s1_chunk(a0, a1, d_out, sub_n1);
        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * set_vol + n1_cursor * n23,
                d_out + s * sub_vol,
                sub_vol * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n1_cursor += sub_n1;
        a0 = a1;
    }
}

}  // namespace libaoint::gpu::detail
