// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 3-centre DF MO-space 1st/2nd nuclear derivative
// contractions, MO half/full `d1` transformations, and RI-K `d1` skeleton
// exchange matrices for general isotropic two-body operators.

#include "general_2body/general_2body_3c_common.cuh"
#include "core/scatter_3c_deriv.cuh"
#include "core/linalg.cuh"

namespace libaoint::gpu::detail {

namespace {

struct Gen2cPairTask {
    int p = 0;
    int q = 0;
};

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_half_transform_deriv1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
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
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_C_sub,   // [nbf, sub_nmo]
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_B_deriv_out)   // [sub_nc, sub_naux, nbf, sub_nmo]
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

    const std::size_t coord_stride = sub_naux * nbf * sub_nmo;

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
        const std::size_t p_rel0 = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const auto x = static_cast<std::size_t>(3 * atom + (s % 3));
            if (x < sub_c0 || x >= sub_c1) continue;
            double* B_x = d_B_deriv_out + (x - sub_c0) * coord_stride;
            const double* blk = ao9 + s * ao_sz;

            const std::size_t work1 = static_cast<std::size_t>(dp * d1) * sub_nmo;
            for (std::size_t w = threadIdx.x; w < work1; w += kGen3cBlockThreads) {
                const std::size_t m = w % sub_nmo;
                const int pa1 = static_cast<int>(w / sub_nmo);
                const int ap = pa1 / d1;
                const int a1 = pa1 % d1;
                const double* row = blk + ap * d12 + a1 * d2;
                double acc = 0.0;
                for (int a2 = 0; a2 < d2; ++a2) {
                    acc = std::fma(
                        row[a2], d_C_sub[(off_2 + static_cast<std::size_t>(a2)) * sub_nmo + m], acc);
                }
                if (acc != 0.0) {
                    const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                    const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                    gpu_atomic_add_f64(B_x + (P_rel * nbf + mu) * sub_nmo + m, acc);
                }
            }
            if (!same_ij) {
                const std::size_t work2 = static_cast<std::size_t>(dp * d2) * sub_nmo;
                for (std::size_t w = threadIdx.x; w < work2; w += kGen3cBlockThreads) {
                    const std::size_t m = w % sub_nmo;
                    const int pa2 = static_cast<int>(w / sub_nmo);
                    const int ap = pa2 / d2;
                    const int a2 = pa2 % d2;
                    const double* ao_p = blk + ap * d12 + a2;
                    double acc2 = 0.0;
                    for (int a1 = 0; a1 < d1; ++a1) {
                        acc2 = std::fma(
                            ao_p[a1 * d2],
                            d_C_sub[(off_1 + static_cast<std::size_t>(a1)) * sub_nmo + m],
                            acc2);
                    }
                    if (acc2 != 0.0) {
                        const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                        const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                        gpu_atomic_add_f64(B_x + (P_rel * nbf + nu) * sub_nmo + m, acc2);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 2c metric derivative contraction for `contract_3c_ri_exchange_deriv1`:
// `- sum_{R,S,m} B_tilde_L[R, mu, m] * V^{(x)}[R, S] * B_tilde_R[S, nu, m]`
// When `d_U_L == nullptr` (symmetric metric: `B_tilde_L == B_tilde_R`), only `d_U_R` is
// accumulated, cutting atomic traffic and temporary device memory in half.
__global__ void gen_rik_2c_deriv1_build_u_kernel(
    const Gen2cPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t naux,
    std::size_t cols,                    // nbf * sub_nmo
    const double* __restrict__ d_Bt_L,   // [naux, cols]
    const double* __restrict__ d_Bt_R,   // [naux, cols]
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_U_L,          // [3, naux, cols] or nullptr when symmetric
    double* __restrict__ d_U_R)          // [3, naux, cols]
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[784];
    __shared__ double s_cart1[784];
    __shared__ double s_Ep_ax[kGenHermiteEAxisSize];
    __shared__ double s_Eq_ax[kGenHermiteEAxisSize];
    __shared__ double s_G[kGpuMaxHermiteOrder + 1];

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 3360u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (3u * 784u);
    const std::size_t u_plane = naux * cols;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cPairTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.atom == sq.atom) continue;

        const int dp = sp.dim_out;
        const int dq = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dp) * dq;

        eval_general_2c_pair_blocks_block_device(
            sp.l, sq.l,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
            prims + sp.prim_pair_offset, sp.nprim_pairs,
            prims + sq.prim_pair_offset, sq.nprim_pairs,
            d_terms, nterms, /*deriv_order=*/1, prescale, tables,
            s_R, s_Ep_ax, s_Eq_ax, s_G, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        for (int ax = 0; ax < 3; ++ax) {
            const double* blk = ao_buf + static_cast<std::size_t>(ax) * ao_sz;
            double* ul_ax =
                (d_U_L != nullptr) ? (d_U_L + static_cast<std::size_t>(ax) * u_plane) : nullptr;
            double* ur_ax = d_U_R + static_cast<std::size_t>(ax) * u_plane;

            for (std::size_t c = threadIdx.x; c < cols; c += blockDim.x) {
                for (int a = 0; a < dp; ++a) {
                    const std::size_t P = off_p + static_cast<std::size_t>(a);
                    double acc_r_p = 0.0;
                    double acc_l_p = 0.0;
                    for (int b = 0; b < dq; ++b) {
                        const std::size_t Q = off_q + static_cast<std::size_t>(b);
                        const double v = blk[a * dq + b];
                        acc_r_p = std::fma(v, d_Bt_R[Q * cols + c], acc_r_p);
                        if (ul_ax != nullptr) {
                            acc_l_p = std::fma(v, d_Bt_L[Q * cols + c], acc_l_p);
                        }
                    }
                    if (acc_r_p != 0.0) gpu_atomic_add_f64(ur_ax + P * cols + c, acc_r_p);
                    if (ul_ax != nullptr && acc_l_p != 0.0) {
                        gpu_atomic_add_f64(ul_ax + P * cols + c, acc_l_p);
                    }
                }
                if (task.p != task.q) {
                    for (int b = 0; b < dq; ++b) {
                        const std::size_t Q = off_q + static_cast<std::size_t>(b);
                        double acc_r_q = 0.0;
                        double acc_l_q = 0.0;
                        for (int a = 0; a < dp; ++a) {
                            const std::size_t P = off_p + static_cast<std::size_t>(a);
                            const double v = -blk[a * dq + b];
                            acc_r_q = std::fma(v, d_Bt_R[P * cols + c], acc_r_q);
                            if (ul_ax != nullptr) {
                                acc_l_q = std::fma(v, d_Bt_L[P * cols + c], acc_l_q);
                            }
                        }
                        if (acc_r_q != 0.0) gpu_atomic_add_f64(ur_ax + Q * cols + c, acc_r_q);
                        if (ul_ax != nullptr && acc_l_q != 0.0) {
                            gpu_atomic_add_f64(ul_ax + Q * cols + c, acc_l_q);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void gen_rik_2c_deriv1_accum_k_kernel(
    int naux_shells,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    std::size_t naux,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_Bt_L,  // [naux, nbf, sub_nmo]
    const double* __restrict__ d_Bt_R,  // [naux, nbf, sub_nmo]
    const double* __restrict__ d_U_L,   // [3, naux, nbf, sub_nmo]
    const double* __restrict__ d_U_R,   // [3, naux, nbf, sub_nmo]
    double* __restrict__ d_K_win)       // [win_nc, nbf, nbf]
{
    const std::size_t nbf2 = nbf * nbf;
    const std::size_t win_nc = sub_c1 - sub_c0;
    const std::size_t total = win_nc * nbf2;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t rc = gid / nbf2;
    const std::size_t mn = gid % nbf2;
    const std::size_t mu = mn / nbf;
    const std::size_t nu = mn % nbf;

    const std::size_t x = sub_c0 + rc;
    const int target_atom = static_cast<int>(x / 3u);
    const int ax = static_cast<int>(x % 3u);
    if (target_atom < 0 || target_atom >= natoms) return;

    const std::size_t cols = nbf * sub_nmo;
    const double* ul_ax = d_U_L + static_cast<std::size_t>(ax) * (naux * cols);
    const double* ur_ax = d_U_R + static_cast<std::size_t>(ax) * (naux * cols);

    double acc = 0.0;
    for (int sh = 0; sh < naux_shells; ++sh) {
        const GpuAuxShellEntry sp = aux_shells[sh];
        if (sp.atom != target_atom) continue;
        const std::size_t p0 = static_cast<std::size_t>(sp.bf_offset);
        for (int a = 0; a < sp.dim_out; ++a) {
            const std::size_t R = p0 + static_cast<std::size_t>(a);
            const double* btl = d_Bt_L + R * cols + mu * sub_nmo;
            const double* ur = ur_ax + R * cols + nu * sub_nmo;
            const double* ul = ul_ax + R * cols + mu * sub_nmo;
            const double* btr = d_Bt_R + R * cols + nu * sub_nmo;
            for (std::size_t m = 0; m < sub_nmo; ++m) {
                acc = std::fma(btl[m], ur[m], acc);
                acc = std::fma(ul[m], btr[m], acc);
            }
        }
    }
    if (acc != 0.0) {
        d_K_win[gid] -= acc;
    }
}

}  // namespace

static void run_general_3c_mo_deriv_aux_range(
    int deriv_order,
    const char* caller,
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* out_buf,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(caller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, deriv_order);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_size(ncoords, ncoords, caller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, caller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, caller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, caller);
    const std::size_t g_elems = checked_mul_size(naux_sub, mo_pair, caller);

    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if ((cb_elems > 0 && C_bra_mo == nullptr) ||
        (ck_elems > 0 && C_ket_mo == nullptr) ||
        (g_elems > 0 && Gamma_mo == nullptr)) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (buffers_overlap(C_bra_mo, cb_elems, out_buf, out_elems) ||
        buffers_overlap(C_ket_mo, ck_elems, out_buf, out_elems) ||
        buffers_overlap(Gamma_mo, g_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input overlaps output");
    }
    // Host finiteness of `C_bra_mo` / `C_ket_mo` / `Gamma_mo` is pre-validated by `df_mo_deriv.cu`.

    if (out_elems > 0) std::fill_n(out_buf, out_elems, 0.0);
    if (out_elems == 0 || g_elems == 0 || nbf == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb = scratch.upload(C_bra_mo, cb_elems);
    const double* d_ck = scratch.upload(C_ket_mo, ck_elems);
    double* d_acc = scratch.zero<double>(out_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = ((deriv_order == 1) ? 6u : 21u) * max_ncart3;
    const std::size_t x_stride = ((deriv_order == 1) ? 10u : 46u) * max_ncart3;

    const std::size_t nbf2 = nbf * nbf;
    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 &&
                (chunk_naux + sz) * std::max({mo_pair, nbf * nmo_ket, nbf2}) >
                    (8u * 1024u * 1024u)) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        const double* d_G_chunk =
            chunk_scope.upload(Gamma_mo + aux_cursor * mo_pair, chunk_naux * mo_pair);
        double* d_T_chunk = chunk_scope.alloc<double>(chunk_naux * nbf * nmo_ket);
        double* d_Deff = chunk_scope.alloc<double>(chunk_naux * nbf2);

        // Stage 1: `T[P, mu, q] = sum_p C_bra[mu, p] * Gamma[P, p, q]`
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/false, /*trans_b=*/false,
            /*M=*/nbf, /*N=*/nmo_ket, /*K=*/nmo_bra,
            /*alpha=*/1.0,
            d_cb, nmo_bra, /*stride_a=*/0u,
            d_G_chunk, nmo_ket, /*stride_b=*/mo_pair,
            /*beta=*/0.0,
            d_T_chunk, nmo_ket, /*stride_c=*/nbf * nmo_ket,
            /*batch_count=*/chunk_naux,
            stream);

        // Stage 2: `D_eff[P, mu, nu] = sum_q T[P, mu, q] * C_ket[nu, q]` (`T[P] * C_ket^T`)
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/false, /*trans_b=*/true,
            /*M=*/nbf, /*N=*/nbf, /*K=*/nmo_ket,
            /*alpha=*/1.0,
            d_T_chunk, nmo_ket, /*stride_a=*/nbf * nmo_ket,
            d_ck, nmo_ket, /*stride_b=*/0u,
            /*beta=*/0.0,
            d_Deff, nbf, /*stride_c=*/nbf2,
            /*batch_count=*/chunk_naux,
            stream);

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr);
        if (!tasks.empty()) {
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            double* d_vrr =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
            double* d_xform =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            launch_gen_3c_deriv_contract(
                deriv_order, blocks,
                d_tasks, static_cast<int>(tasks.size()),
                0, aux_bf0,
                ws_impl.aux_cache_a.d_shells.data(),
                ws_impl.aux_cache_a.d_prim_pairs.data(),
                ocache.d_shells.data(),
                ocache.d_shell_pairs.data(),
                ocache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                nbf, natoms,
                nullptr, d_Deff,
                d_vrr, max_y_stride,
                d_cart, c_stride,
                d_xform, x_stride,
                d_acc, stream);
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }

    scratch.copy_d2h(out_buf, d_acc, out_elems);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_3c_mo_deriv1_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_mo_deriv_aux_range(
        1, "libaoint::gpu::contract_3c_mo_deriv1",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo,
        grad_out, ws, cutoff);
}

void general_contract_3c_mo_deriv2_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_mo_deriv_aux_range(
        2, "libaoint::gpu::contract_3c_mo_deriv2",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo,
        hess_out, ws, cutoff);
}

void general_contract_3c_half_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_half_transform_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t row_ld = c_elems;
    const std::size_t coord_plane = checked_mul_size(naux, row_ld, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, coord_plane, kCaller);

    if (c_elems > 0 && C_mo == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems > 0 && B_half_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_half_deriv_out buffer");
    }
    if (buffers_overlap(C_mo, c_elems, B_half_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps B_half_deriv_out");
    }
    // Host finiteness of `C_mo` is pre-validated by `df_rik_deriv1.cu`.

    if (out_elems > 0) std::fill_n(B_half_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || c_elems == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto c_shell_l1 = compute_shell_mo_col_l1_max(obs_basis, C_mo, nmo, 0u, nmo);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_C_mo = scratch.upload(C_mo, c_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;

    const int naux_sh = aux_basis.nshells();
    int p0 = 0;
    std::size_t aux_cursor = 0;
    while (p0 < naux_sh) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < naux_sh) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGen3cChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr, c_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            double* d_vrr =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
            double* d_xform =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, kMaxGen3cChunkDoubles / std::max<std::size_t>(1u, chunk_naux * row_ld));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            double* d_win_out = chunk_scope.alloc<double>(
                std::min(sub_nc, step_nc) * chunk_naux * row_ld);

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t win_plane = chunk_naux * row_ld;
                chunk_scope.memset_zero(d_win_out, win_nc * win_plane);

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo, c0, c1, natoms,
                    d_C_mo,
                    d_vrr, max_y_stride,
                    d_cart, c_stride,
                    d_xform, x_stride,
                    d_win_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_half_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_plane + aux_cursor * row_ld,
                        d_win_out + rc * win_plane,
                        win_plane * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_mo_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_mo_transform_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, kCaller);
    const std::size_t coord_mo_plane = checked_mul_size(naux, mo_pair, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, coord_mo_plane, kCaller);

    if ((cb_elems > 0 && C_bra_mo == nullptr) || (ck_elems > 0 && C_ket_mo == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems > 0 && B_mo_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_deriv_out buffer");
    }
    if (buffers_overlap(C_bra_mo, cb_elems, B_mo_deriv_out, out_elems) ||
        buffers_overlap(C_ket_mo, ck_elems, B_mo_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_deriv_out");
    }
    // Host finiteness of `C_bra_mo` / `C_ket_mo` is pre-validated by `df_mo_deriv.cu`.

    if (out_elems > 0) std::fill_n(B_mo_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || nbf == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto ck_shell_l1 =
        compute_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, 0u, nmo_ket);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb = scratch.upload(C_bra_mo, cb_elems);
    const double* d_ck = scratch.upload(C_ket_mo, ck_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;

    const std::size_t half_ld = nbf * nmo_ket;
    const int naux_sh = aux_basis.nshells();
    int p0 = 0;
    std::size_t aux_cursor = 0;
    while (p0 < naux_sh) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < naux_sh) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 &&
                (chunk_naux + sz) * std::max(half_ld, mo_pair) > (8u * 1024u * 1024u)) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr, ck_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            double* d_vrr =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
            double* d_xform =
                chunk_scope.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, (8u * 1024u * 1024u) /
                        std::max<std::size_t>(1u, chunk_naux * std::max(half_ld, mo_pair)));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            const std::size_t max_win_nc = std::min(sub_nc, step_nc);
            double* d_B_half = chunk_scope.alloc<double>(max_win_nc * chunk_naux * half_ld);
            double* d_B_mo = chunk_scope.alloc<double>(max_win_nc * chunk_naux * mo_pair);

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t nplanes = win_nc * chunk_naux;
                chunk_scope.memset_zero(d_B_half, nplanes * half_ld);

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo_ket, c0, c1, natoms,
                    d_ck,
                    d_vrr, max_y_stride,
                    d_cart, c_stride,
                    d_xform, x_stride,
                    d_B_half);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                launch_gpu_dgemm_strided_batched(
                    /*trans_a=*/true, /*trans_b=*/false,
                    /*M=*/nmo_bra, /*N=*/nmo_ket, /*K=*/nbf,
                    /*alpha=*/1.0,
                    d_cb, nmo_bra, /*stride_a=*/0u,
                    d_B_half, nmo_ket, /*stride_b=*/half_ld,
                    /*beta=*/0.0,
                    d_B_mo, nmo_ket, /*stride_c=*/mo_pair,
                    /*batch_count=*/nplanes,
                    stream);

                const std::size_t win_mo_plane = chunk_naux * mo_pair;
                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_mo_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_mo_plane + aux_cursor * mo_pair,
                        d_B_mo + rc * win_mo_plane,
                        win_mo_plane * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_ri_exchange_deriv1_coord_range_gpu(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);

    bool p_on_bra_0 = true;
    const BasisContext* aux0_ptr = nullptr;
    const BasisContext* obs0_ptr = nullptr;
    decompose_3c_bases(ev_3c_d0, kCaller, p_on_bra_0, aux0_ptr, obs0_ptr);
    (void)p_on_bra_0;

    bool p_on_bra_1 = true;
    const BasisContext* aux1_ptr = nullptr;
    const BasisContext* obs1_ptr = nullptr;
    decompose_3c_bases(ev_3c_d1, kCaller, p_on_bra_1, aux1_ptr, obs1_ptr);
    (void)p_on_bra_1;

    const BasisContext& aux_basis = *aux0_ptr;
    const BasisContext& obs_basis = *obs0_ptr;

    if (ev_3c_d0.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": ev_3c_d0 must have deriv_order == 0");
    }
    if (ev_3c_d1.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": ev_3c_d1 must have deriv_order == 1");
    }
    if (!aux_basis.same_shells(*aux1_ptr) ||
        aux_basis.shell2atom() != aux1_ptr->shell2atom() ||
        !obs_basis.same_shells(*obs1_ptr) ||
        obs_basis.shell2atom() != obs1_ptr->shell2atom()) {
        throw std::invalid_argument(
            std::string(kCaller) + ": ev_3c_d0 and ev_3c_d1 bases must match");
    }
    if (ev_2c_d1 != nullptr) {
        if (ev_2c_d1->braket() != BraKet::xs_xs) {
            throw std::logic_error(std::string(kCaller) + ": ev_2c_d1 must have BraKet::xs_xs");
        }
        if (ev_2c_d1->deriv_order() != 1) {
            throw std::logic_error(std::string(kCaller) + ": ev_2c_d1 must have deriv_order == 1");
        }
        if (!aux_basis.same_shells(ev_2c_d1->bra_basis()) ||
            !aux_basis.same_shells(ev_2c_d1->ket_basis()) ||
            aux_basis.shell2atom() != ev_2c_d1->bra_basis().shell2atom() ||
            aux_basis.shell2atom() != ev_2c_d1->ket_basis().shell2atom()) {
            throw std::invalid_argument(
                std::string(kCaller) + ": ev_2c_d1 basis must match auxiliary basis");
        }
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);
    check_3c_am_limits(aux_basis, obs_basis, 1);
    if (ev_2c_d1 != nullptr && aux_basis.max_l() > max_am_fitting(1)) {
        throw lmax_exceeded(
            "2eri1",
            static_cast<std::size_t>(max_am_fitting(1) + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, nbf2, kCaller);

    if (out_elems > 0 && K_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_deriv_out buffer");
    }
    if (nbf > 0 && nmo > 0 && naux > 0) {
        if (metric_inv_aux == nullptr || C_mo == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
        }
        if (buffers_overlap(metric_inv_aux, m_elems, K_deriv_out, out_elems) ||
            buffers_overlap(C_mo, c_elems, K_deriv_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_deriv_out");
        }
        // Host finiteness of `metric_inv_aux` / `C_mo` is pre-validated by `df_rik_deriv1.cu`.
    }

    if (out_elems > 0) std::fill_n(K_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || nmo == 0 || naux == 0 || ev_3c_d0.is_zero_operator()) return;

    const bool need_3c_1 = !ev_3c_d1.is_zero_operator();
    const bool need_2c_1 = (ev_2c_d1 != nullptr && !ev_2c_d1->is_zero_operator());
    if (!need_3c_1 && !need_2c_1) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    // Validate all involved evaluators have valid kernel terms up front
    {
        bool ds = false;
        (void)upload_evaluator_kernel_terms(ev_3c_d0, ws_impl, ds, kCaller);
        (void)upload_evaluator_kernel_terms(ev_3c_d1, ws_impl, ds, kCaller);
        if (ev_2c_d1 != nullptr) {
            (void)upload_evaluator_kernel_terms(*ev_2c_d1, ws_impl, ds, kCaller);
        }
    }

    const bool sym_metric = is_exact_symmetric_host_matrix(metric_inv_aux, naux);
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, (4u * 1024u * 1024u) / std::max<std::size_t>(1u, naux * nbf)));
    const std::size_t coord_win_cap = std::max<std::size_t>(
        1u, std::min(sub_nc, (16u * 1024u * 1024u) / std::max<std::size_t>(1u, nbf2)));
    const int naux_sh = aux_basis.nshells();

    std::vector<Gen2cPairTask> tasks_2c;
    if (need_2c_1) {
        for (int p = 0; p < naux_sh; ++p) {
            for (int q = 0; q < p; ++q) {
                if (aux_basis.shell_atom(p) == aux_basis.shell_atom(q)) continue;
                tasks_2c.push_back({p, q});
            }
        }
    }

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_metric = scratch.upload(metric_inv_aux, m_elems);
    const Gen2cPairTask* d_tasks_2c =
        tasks_2c.empty() ? nullptr : scratch.upload(tasks_2c.data(), tasks_2c.size());

    const std::size_t max_b_elems =
        checked_mul_size(checked_mul_size(naux, nbf, kCaller), mo_step, kCaller);
    const std::size_t max_u_elems =
        (!tasks_2c.empty()) ? checked_mul_size(3u, max_b_elems, kCaller) : 0u;
    double* d_C_sub = scratch.alloc<double>(nbf * mo_step);
    double* d_B0 = scratch.alloc<double>(max_b_elems);
    double* d_Bt_R = scratch.alloc<double>(max_b_elems);
    double* d_Bt_L = sym_metric ? nullptr : scratch.alloc<double>(max_b_elems);
    double* d_U_R = (!tasks_2c.empty()) ? scratch.alloc<double>(max_u_elems) : nullptr;
    double* d_U_L =
        (!tasks_2c.empty() && !sym_metric) ? scratch.alloc<double>(max_u_elems) : nullptr;
    double* d_K_win = scratch.alloc<double>(coord_win_cap * nbf2);

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += coord_win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + coord_win_cap);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_k_elems = win_nc * nbf2;
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(d_K_win, 0, win_k_elems * sizeof(double), stream));

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
            const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
            const std::size_t cols = nbf * sub_nmo;
            const std::size_t b_elems = naux * cols;

            const auto c_shell_l1 =
                compute_shell_mo_col_l1_max(obs_basis, C_mo, nmo, m0, m0 + sub_nmo);

            slice_matrix_cols_to_device_ptr(
                C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, d_C_sub, stream);

            general_contract_3c_half_transform_aux_range_gpu(
                ev_3c_d0, 0, naux_sh, d_C_sub, sub_nmo, d_B0,
                /*io_is_device=*/true, ws, cutoff);

            // `B_tilde_R = M * B0`, `B_tilde_L = M^T * B0`
            launch_gpu_dgemm(
                /*trans_a=*/false, /*trans_b=*/false,
                /*M=*/naux, /*N=*/cols, /*K=*/naux,
                /*alpha=*/1.0,
                d_metric, naux,
                d_B0, cols,
                /*beta=*/0.0,
                d_Bt_R, cols,
                stream);

            double* d_btl_ptr = d_Bt_R;
            if (!sym_metric) {
                launch_gpu_dgemm(
                    /*trans_a=*/true, /*trans_b=*/false,
                    /*M=*/naux, /*N=*/cols, /*K=*/naux,
                    /*alpha=*/1.0,
                    d_metric, naux,
                    d_B0, cols,
                    /*beta=*/0.0,
                    d_Bt_L, cols,
                    stream);
                d_btl_ptr = d_Bt_L;
            }

            // Term 1: 3c `d1` half-transform slices `[p0, p1)` x `[sc0, sc1)`
            // Use `aux_cache_b`/`basis_cache_b` so `ev_3c_d1` (`precision == 0`) does
            // not thrash `ev_3c_d0`'s cached primitive pairs in `aux_cache_a`/`basis_cache`.
            if (need_3c_1) {
                bool def1 = false;
                const int nterms1 = upload_evaluator_kernel_terms(ev_3c_d1, ws_impl, def1, kCaller);
                auto& acache1 = ws_impl.aux_cache_b;
                acache1.prepare(
                    aux_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(), stream);
                auto& ocache1 = ws_impl.basis_cache_b;
                ocache1.prepare(
                    obs_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(),
                    /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr,
                    0.0, 0.0, 0.0, stream, 0, &ev_3c_d1);

                const int max_nc_p = gpu_ncart(std::max(0, acache1.max_l));
                const int max_nc_o = gpu_ncart(std::max(0, ocache1.max_l));
                const std::size_t max_ncart3 =
                    static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
                const std::size_t max_y_stride =
                    static_cast<std::size_t>(
                        gpu_num_hermite(std::max(0, acache1.max_l))) *
                    static_cast<std::size_t>(max_nc_o * max_nc_o);
                const std::size_t c_stride = 6u * max_ncart3;
                const std::size_t x_stride = 10u * max_ncart3;

                int p0 = 0;
                std::size_t aux_off = 0;
                while (p0 < naux_sh) {
                    int p1 = p0;
                    std::size_t sub_naux = 0;
                    while (p1 < naux_sh) {
                        const std::size_t sz = aux_basis.shell_size(p1);
                        if (p1 > p0 && (sub_naux + sz) * cols > (8u * 1024u * 1024u)) break;
                        sub_naux += sz;
                        ++p1;
                    }

                    const auto tasks1 = build_3c_canonical_tasks(
                        ev_3c_d1, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
                        ocache1, def1, 0.0, nullptr, c_shell_l1.data());
                    if (!tasks1.empty()) {
                        GpuScratchScope t1_scope(ws_impl.scratch_arena, stream);
                        const auto* d_tasks1 = t1_scope.upload(tasks1.data(), tasks1.size());
                        const unsigned int blocks = choose_bounded_blocks(
                            tasks1.size(), ws_impl.multi_processor_count,
                            max_y_stride + c_stride + x_stride);
                        double* d_vrr = t1_scope.alloc<double>(
                            static_cast<std::size_t>(blocks) * max_y_stride);
                        double* d_cart = t1_scope.alloc<double>(
                            static_cast<std::size_t>(blocks) * c_stride);
                        double* d_xform = t1_scope.alloc<double>(
                            static_cast<std::size_t>(blocks) * x_stride);

                        const std::size_t step_nc = std::max<std::size_t>(
                            1u,
                            std::min(win_nc,
                                     (8u * 1024u * 1024u) /
                                         std::max<std::size_t>(1u, sub_naux * cols)));
                        const std::size_t aux_bf0 =
                            aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
                        double* d_b_d1 = t1_scope.alloc<double>(step_nc * sub_naux * cols);

                        for (std::size_t sc0 = c0; sc0 < c1; sc0 += step_nc) {
                            const std::size_t sc1 = std::min(c1, sc0 + step_nc);
                            const std::size_t nc_w = sc1 - sc0;
                            t1_scope.memset_zero(d_b_d1, nc_w * sub_naux * cols);

                            gen_3c_half_transform_deriv1_kernel<<<
                                blocks, kGen3cBlockThreads, 0, stream>>>(
                                d_tasks1,
                                static_cast<int>(tasks1.size()),
                                aux_bf0, sub_naux,
                                acache1.d_shells.data(),
                                acache1.d_prim_pairs.data(),
                                ocache1.d_shells.data(),
                                ocache1.d_shell_pairs.data(),
                                ocache1.d_prim_pairs.data(),
                                ws_impl.d_kernel_terms.data(), nterms1,
                                ev_3c_d1.prescaled_by(), *ws_impl.tables,
                                nbf, sub_nmo, sc0, sc1, natoms,
                                d_C_sub,
                                d_vrr, max_y_stride,
                                d_cart, c_stride,
                                d_xform, x_stride,
                                d_b_d1);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());

                            double* d_K_sub = d_K_win + (sc0 - c0) * nbf2;
                            launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                1.0, /*broadcast_a=*/false, /*broadcast_b=*/true,
                                d_b_d1,
                                d_Bt_R + aux_off * cols,
                                d_K_sub, stream);
                            launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                1.0, /*broadcast_a=*/true, /*broadcast_b=*/false,
                                d_btl_ptr + aux_off * cols,
                                d_b_d1,
                                d_K_sub, stream);
                        }
                    }
                    aux_off += sub_naux;
                    p0 = p1;
                }
            }

            // Term 2: `O(N^4)` atom-partitioned 2c metric derivative
            if (need_2c_1 && !tasks_2c.empty()) {
                bool def2 = false;
                const int nterms2 =
                    upload_evaluator_kernel_terms(*ev_2c_d1, ws_impl, def2, kCaller);
                ws_impl.aux_cache_b.prepare(
                    aux_basis, 0.0,
                    ev_2c_d1->cartesian_shell_normalization(),
                    ev_2c_d1->solid_harmonics_ordering(), stream);

                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_U_R, 0, 3u * b_elems * sizeof(double), stream));
                if (!sym_metric) {
                    LIBAOINT_CUDA_CHECK(
                        cudaMemsetAsync(d_U_L, 0, 3u * b_elems * sizeof(double), stream));
                }

                GpuScratchScope t2_scope(ws_impl.scratch_arena, stream);
                const unsigned int blocks = choose_bounded_blocks(
                    tasks_2c.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
                double* d_vrr2 =
                    t2_scope.alloc<double>(static_cast<std::size_t>(blocks) * 3360u);
                double* d_cart2 =
                    t2_scope.alloc<double>(static_cast<std::size_t>(blocks) * 3u * 784u);

                gen_rik_2c_deriv1_build_u_kernel<<<blocks, 64u, 0, stream>>>(
                    d_tasks_2c, static_cast<int>(tasks_2c.size()),
                    ws_impl.aux_cache_b.d_shells.data(),
                    ws_impl.aux_cache_b.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms2,
                    ev_2c_d1->prescaled_by(), *ws_impl.tables,
                    naux, cols,
                    d_btl_ptr, d_Bt_R,
                    d_vrr2,
                    d_cart2,
                    sym_metric ? nullptr : d_U_L,
                    d_U_R);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const unsigned int k_blks =
                    static_cast<unsigned int>((win_k_elems + 255u) / 256u);
                gen_rik_2c_deriv1_accum_k_kernel<<<k_blks, 256u, 0, stream>>>(
                    naux_sh, ws_impl.aux_cache_b.d_shells.data(),
                    naux, nbf, sub_nmo, c0, c1, natoms,
                    d_btl_ptr, d_Bt_R,
                    sym_metric ? d_U_R : d_U_L,
                    d_U_R,
                    d_K_win);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            K_deriv_out + (c0 - coord_begin) * nbf2,
            d_K_win,
            win_k_elems * sizeof(double),
            cudaMemcpyDeviceToHost,
            stream));
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu::detail
