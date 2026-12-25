// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 3-centre DF RI-J (`to_aux` / `from_aux`) and nuclear
// gradient (`d1`) / Hessian (`d2`) contraction kernels & drivers for general
// isotropic two-body operators.

#include "general_2body/general_2body_3c_common.cuh"
#include "core/scatter_3c_deriv.cuh"

namespace libaoint::gpu::detail {

namespace {

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_to_aux_batch_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t ndens,
    const double* __restrict__ D_batch,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ v_aux_batch)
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
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;

        const std::size_t total_work = ndens * static_cast<std::size_t>(dp);
        for (std::size_t w = threadIdx.x; w < total_work; w += kGen3cBlockThreads) {
            const std::size_t dm = w / static_cast<std::size_t>(dp);
            const int ap = static_cast<int>(w % static_cast<std::size_t>(dp));
            const double* D = D_batch + dm * mat_elems;
            const double* ao_p = ao + ap * d12;

            double acc = 0.0;
            for (int a1 = 0; a1 < d1; ++a1) {
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                for (int a2 = 0; a2 < d2; ++a2) {
                    const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                    const double d_val =
                        same_ij ? D[mu * nbf + nu] : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                    acc = std::fma(ao_p[a1 * d2 + a2], d_val, acc);
                }
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    v_aux_batch + dm * naux + off_p + static_cast<std::size_t>(ap), acc);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_from_aux_batch_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t nvecs,
    const double* __restrict__ c_aux_batch,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ J_batch)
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
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;

        const std::size_t total_work = nvecs * static_cast<std::size_t>(d12);
        for (std::size_t w = threadIdx.x; w < total_work; w += kGen3cBlockThreads) {
            const std::size_t v = w / static_cast<std::size_t>(d12);
            const int ij = static_cast<int>(w % static_cast<std::size_t>(d12));
            const int a1 = ij / d2;
            const int a2 = ij % d2;
            const double* cv = c_aux_batch + v * naux + off_p;

            double acc = 0.0;
            for (int ap = 0; ap < dp; ++ap) {
                acc = std::fma(cv[ap], ao[ap * d12 + ij], acc);
            }
            if (acc != 0.0) {
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                double* J = J_batch + v * mat_elems;
                gpu_atomic_add_f64(J + mu * nbf + nu, acc);
                if (!same_ij) {
                    gpu_atomic_add_f64(J + nu * nbf + mu, acc);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv1_contract_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    int aux_sh_base,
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
    int natoms,
    const double* __restrict__ d_c_aux,      // non-null for `contract_3c_deriv1`, nullptr for `mo_deriv1`
    const double* __restrict__ d_D_or_Deff,  // `[nbf, nbf]` if `d_c_aux != nullptr`, else `[chunk_naux, nbf, nbf]`
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_grad)
{
    __shared__ double s_R[1140];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen3cBlockThreads];

    init_hermite_tuv_lookup_block_device(6, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const int aux_sh = aux_sh_base + task.aux_sh;
        const GpuAuxShellEntry sp = aux_shells[aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        if (sp.atom >= 0 && sp.atom == s_hi.atom && sp.atom == s_lo.atom) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao9 = x_buf + ncart3;
        eval_gen_3c_d1_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao9);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;
        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const double* blk = ao9 + s * ao_sz;

            double partial = 0.0;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                const int a2 = idx % d2;
                const int tmp = idx / d2;
                const int a1 = tmp % d1;
                const int ap = tmp / d1;

                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                double w = 0.0;
                if (d_c_aux != nullptr) {
                    const double d_val = same_ij
                        ? d_D_or_Deff[mu * nbf + nu]
                        : (d_D_or_Deff[mu * nbf + nu] + d_D_or_Deff[nu * nbf + mu]);
                    w = d_c_aux[off_p + static_cast<std::size_t>(ap)] * d_val;
                } else {
                    const std::size_t p_rel =
                        (off_p - aux_bf_base) + static_cast<std::size_t>(ap);
                    const double* Dp = d_D_or_Deff + p_rel * mat_elems;
                    w = same_ij ? Dp[mu * nbf + nu] : (Dp[mu * nbf + nu] + Dp[nu * nbf + mu]);
                }
                partial = std::fma(w, blk[idx], partial);
            }
            s_red[threadIdx.x] = partial;
            __syncthreads();
            for (int stride = kGen3cBlockThreads >> 1; stride > 0; stride >>= 1) {
                if (static_cast<int>(threadIdx.x) < stride) {
                    s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && s_red[0] != 0.0) {
                gpu_atomic_add_f64(d_grad + 3 * atom + (s % 3), s_red[0]);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv2_contract_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    int aux_sh_base,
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
    int natoms,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D_or_Deff,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_hess)
{
    __shared__ double s_R[816];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen3cBlockThreads];

    init_hermite_tuv_lookup_block_device(5, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const int aux_sh = aux_sh_base + task.aux_sh;
        const GpuAuxShellEntry sp = aux_shells[aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        if (sp.atom >= 0 && sp.atom == s_hi.atom && sp.atom == s_lo.atom) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao45 = x_buf + ncart3;
        eval_gen_3c_d2_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao45);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;
        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};

        for (int p = 0; p < 9; ++p) {
            const int a_p = atoms[p / 3];
            if (a_p < 0 || a_p >= natoms) continue;
            for (int q = p; q < 9; ++q) {
                const int a_q = atoms[q / 3];
                if (a_q < 0 || a_q >= natoms) continue;
                const double* blk = ao45 + gpu_tri_index(9, p, q) * ao_sz;

                double partial = 0.0;
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                    const int i2 = idx % d2;
                    const int tmp = idx / d2;
                    const int i1 = tmp % d1;
                    const int ip = tmp / d1;

                    const std::size_t mu = off_1 + static_cast<std::size_t>(i1);
                    const std::size_t nu = off_2 + static_cast<std::size_t>(i2);
                    double w = 0.0;
                    if (d_c_aux != nullptr) {
                        const double d_val = same_ij
                            ? d_D_or_Deff[mu * nbf + nu]
                            : (d_D_or_Deff[mu * nbf + nu] + d_D_or_Deff[nu * nbf + mu]);
                        w = d_c_aux[off_p + static_cast<std::size_t>(ip)] * d_val;
                    } else {
                        const std::size_t p_rel =
                            (off_p - aux_bf_base) + static_cast<std::size_t>(ip);
                        const double* Dp = d_D_or_Deff + p_rel * mat_elems;
                        w = same_ij ? Dp[mu * nbf + nu] : (Dp[mu * nbf + nu] + Dp[nu * nbf + mu]);
                    }
                    partial = std::fma(w, blk[idx], partial);
                }
                s_red[threadIdx.x] = partial;
                __syncthreads();
                for (int stride = kGen3cBlockThreads >> 1; stride > 0; stride >>= 1) {
                    if (static_cast<int>(threadIdx.x) < stride) {
                        s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0 && s_red[0] != 0.0) {
                    const std::size_t xp =
                        3u * static_cast<std::size_t>(a_p) + static_cast<std::size_t>(p % 3);
                    const std::size_t xq =
                        3u * static_cast<std::size_t>(a_q) + static_cast<std::size_t>(q % 3);
                    gpu_atomic_add_f64(d_hess + xp * ncoords + xq, s_red[0]);
                    if (p != q) {
                        gpu_atomic_add_f64(d_hess + xq * ncoords + xp, s_red[0]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

}  // namespace

void launch_gen_3c_deriv_contract(
    int deriv_order,
    unsigned int blocks,
    const Df3cContractTask* d_tasks,
    int num_tasks,
    int mode_d,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* d_aux_shells,
    const GpuRysPreparedPair* d_aux_prims,
    const GpuShellData* d_obs_shells,
    const GpuShellPairEntry* d_obs_pairs,
    const GpuRysPreparedPair* d_obs_prims,
    const ::libaoint::detail::GpuKernelTerm* d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* d_c_aux_or_null,
    const double* d_D_or_Deff,
    double* d_vrr,
    std::size_t y_stride,
    double* d_cart,
    std::size_t cart_stride,
    double* d_xform,
    std::size_t xform_stride,
    double* d_out,
    cudaStream_t stream)
{
    if (deriv_order == 1) {
        gen_3c_deriv1_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, num_tasks, mode_d, aux_bf_base,
            d_aux_shells, d_aux_prims, d_obs_shells, d_obs_pairs, d_obs_prims,
            d_terms, nterms, prescale, tables, nbf, natoms,
            d_c_aux_or_null, d_D_or_Deff,
            d_vrr, y_stride, d_cart, cart_stride, d_xform, xform_stride, d_out);
    } else {
        gen_3c_deriv2_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, num_tasks, mode_d, aux_bf_base,
            d_aux_shells, d_aux_prims, d_obs_shells, d_obs_pairs, d_obs_prims,
            d_terms, nterms, prescale, tables, nbf, natoms,
            d_c_aux_or_null, d_D_or_Deff,
            d_vrr, y_stride, d_cart, cart_stride, d_xform, xform_stride, d_out);
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch_or_d,
    double* v_aux_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_to_aux";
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
    const std::size_t d_elems = checked_mul_size(
        ndens, checked_mul_size(nbf, nbf, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_size(ndens, naux, kCaller);

    if (ndens == 0) return;
    if (d_elems > 0 && D_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (out_elems > 0 && v_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null v_aux_out buffer");
    }
    if (buffers_overlap(D_batch_or_d, d_elems, v_aux_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": D and v_aux_out overlap");
    }
    // Host finiteness of `D_batch_or_d` is pre-validated by `df_batch_half.cu`.
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, obs_basis, kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(v_aux_batch_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(v_aux_batch_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || d_elems == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr == nullptr && !io_is_device) {
        local_env = compute_batch_shell_block_norms(obs_basis, ndens, D_batch_or_d);
        dn_ptr = &local_env;
    }
    if (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0)) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double raw_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double eff_cutoff = (dn_ptr != nullptr) ? raw_cutoff : 0.0;
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff, dn_ptr);
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

    const double* d_D_ptr = D_batch_or_d;
    double* d_v_ptr = v_aux_batch_or_d;
    if (!io_is_device) {
        d_D_ptr = scratch.upload(D_batch_or_d, d_elems);
        d_v_ptr = scratch.zero<double>(out_elems);
    }

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart3);
    double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);
    double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);

    gen_3c_to_aux_batch_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, ndens,
        d_D_ptr,
        d_vrr, max_y_stride,
        d_cart, max_ncart3,
        d_xform,
        d_v_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        scratch.copy_d2h(v_aux_batch_or_d, d_v_ptr, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch_or_d,
    double* J_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_from_aux";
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
    const std::size_t c_elems = checked_mul_size(nvecs, naux, kCaller);
    const std::size_t out_elems = checked_mul_size(
        nvecs, checked_mul_size(nbf, nbf, kCaller), kCaller);

    if (nvecs == 0) return;
    if (c_elems > 0 && c_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }
    if (out_elems > 0 && J_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null J_out buffer");
    }
    if (buffers_overlap(c_aux_batch_or_d, c_elems, J_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": c_aux and J_out overlap");
    }
    // Host finiteness of `c_aux_batch_or_d` is pre-validated by `df_batch_half.cu`.

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(J_batch_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(J_batch_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || c_elems == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> aux_vec_l1;
    if (!io_is_device) {
        aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, nvecs, c_aux_batch_or_d);
        double max_l1 = 0.0;
        for (const double v : aux_vec_l1) max_l1 = std::max(max_l1, v);
        if (!(max_l1 > 0.0)) return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff =
        io_is_device ? 0.0 : ((cutoff >= 0.0) ? cutoff : ev.precision());
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff,
        /*obs_dnorms=*/nullptr,
        /*obs_shell_mo_l1=*/nullptr,
        io_is_device ? nullptr : aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

    const double* d_c_ptr = c_aux_batch_or_d;
    double* d_J_ptr = J_batch_or_d;
    if (!io_is_device) {
        d_c_ptr = scratch.upload(c_aux_batch_or_d, c_elems);
        d_J_ptr = scratch.zero<double>(out_elems);
    }

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart3);
    double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);
    double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart3);

    gen_3c_from_aux_batch_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, nvecs,
        d_c_ptr,
        d_vrr, max_y_stride,
        d_cart, max_ncart3,
        d_xform,
        d_J_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        scratch.copy_d2h(J_batch_or_d, d_J_ptr, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

static void run_general_3c_deriv_gpu(
    int deriv_order,
    const char* kCaller,
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* out_buf,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(kCaller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, deriv_order);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_size(ncoords, ncoords, kCaller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, kCaller);
    const char* const out_name = (deriv_order == 1) ? "grad_out" : "hess_out";

    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null " + out_name + " buffer");
    }
    if ((naux > 0 && c_aux == nullptr) || (mat_elems > 0 && D == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
    }
    if (buffers_overlap(c_aux, naux, out_buf, out_elems) ||
        buffers_overlap(D, mat_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps " + out_name);
    }
    validate_host_finite(c_aux, naux, "c_aux", kCaller);
    validate_host_finite(D, mat_elems, "D", kCaller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_shell_block_norms(*dn_ptr, obs_basis, kCaller);
    } else if (nbf > 0) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }

    if (out_elems > 0) std::fill_n(out_buf, out_elems, 0.0);
    if (out_elems == 0 || naux == 0 || mat_elems == 0 ||
        (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, 1u, c_aux);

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
        ocache, definite_sign, 0.0, dn_ptr, nullptr, aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());
    const double* d_aux_vec = scratch.upload(c_aux, naux);
    const double* d_D = scratch.upload(D, mat_elems);
    double* d_out = scratch.zero<double>(out_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = ((deriv_order == 1) ? 6u : 21u) * max_ncart3;
    const std::size_t x_stride = ((deriv_order == 1) ? 10u : 46u) * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    double* d_vrr = scratch.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart = scratch.alloc<double>(static_cast<std::size_t>(blocks) * c_stride);
    double* d_xform = scratch.alloc<double>(static_cast<std::size_t>(blocks) * x_stride);

    if (deriv_order == 1) {
        gen_3c_deriv1_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            0, 0u,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, natoms,
            d_aux_vec,
            d_D,
            d_vrr, max_y_stride,
            d_cart, c_stride,
            d_xform, x_stride,
            d_out);
    } else {
        gen_3c_deriv2_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            0, 0u,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, natoms,
            d_aux_vec,
            d_D,
            d_vrr, max_y_stride,
            d_cart, c_stride,
            d_xform, x_stride,
            d_out);
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    scratch.copy_d2h(out_buf, d_out, out_elems);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_3c_deriv1_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    run_general_3c_deriv_gpu(
        1, "libaoint::gpu::contract_3c_deriv1", ev, c_aux, D, grad_out, ws, cutoff, dnorms);
}

void general_contract_3c_deriv2_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    run_general_3c_deriv_gpu(
        2, "libaoint::gpu::contract_3c_deriv2", ev, c_aux, D, hess_out, ws, cutoff, dnorms);
}

}  // namespace libaoint::gpu::detail
