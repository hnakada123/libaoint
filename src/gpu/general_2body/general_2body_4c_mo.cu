// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 4-centre (`BraKet::xx_xx`, `d0`) bounded-VRAM 2-index &
// 4-index AO -> MO transformation kernels & drivers for general isotropic
// two-body operators.

#include "general_2body/general_2body_kernels.cuh"
#include "general_2body/schwarz_drivers.hpp"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "core/gpu_matrix_ops.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/fock.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "core/linalg.cuh"
#include "core/workspace_gpu.hpp"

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

struct Gen4cBraBatchMeta {
    int sh_i = 0;
    int sh_j = 0;
    int off_i = 0;
    int off_j = 0;
    int dim_i = 0;
    int dim_j = 0;
    int ab_base = 0;
};

struct Gen4cMoStage1Task {
    int bra_pair_idx = 0;
    int ket_pair_idx = 0;
    int ab_base = 0;
    int pad = 0;
};

// ---------------------------------------------------------------------------
// 4c `contract_4c_half_transform*` & `contract_4c_mo_transform*` Stage Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_mo_stage1_kernel(
    const Gen4cMoStage1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ pairs,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C3_sub,
    std::size_t r_len,
    std::size_t nbf,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_Q1)  // [batch_ab_nbf, r_len, nbf]
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(12, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int zero4[4] = {0, 0, 0, 0};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cMoStage1Task task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = pairs[task.ket_pair_idx];

        const GpuShellData sa = shells[bp_entry.i];
        const GpuShellData sb = shells[bp_entry.j];
        const GpuShellData sc = shells[kp_entry.i];
        const GpuShellData sd = shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld;
        const GpuRysPreparedPair* b_pp = prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prims + kp_entry.prim_pair_offset;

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

        const double* ao = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            static_cast<GpuAxisMode>(sc.axis_mode),
            static_cast<GpuAxisMode>(sd.axis_mode),
            prescale, *tables.fused_xform, cart0, cart1);

        const int dab = sa.dim_out * sb.dim_out;
        const int dc = sc.dim_out;
        const int dd = sd.dim_out;
        const auto off_k = static_cast<std::size_t>(sc.bf_offset);
        const auto off_l = static_cast<std::size_t>(sd.bf_offset);
        const bool same_kl = (kp_entry.i == kp_entry.j);
        const std::size_t rn_stride = r_len * nbf;

        const std::size_t work1 = static_cast<std::size_t>(dab) * r_len * static_cast<std::size_t>(dd);
        for (std::size_t w = threadIdx.x; w < work1; w += kGen4cBlockThreads) {
            const int d_c = static_cast<int>(w % static_cast<std::size_t>(dd));
            const std::size_t tmp = w / static_cast<std::size_t>(dd);
            const std::size_t r = tmp % r_len;
            const int ab = static_cast<int>(tmp / r_len);

            double acc = 0.0;
            const double* ao_ab = ao + ab * (dc * dd);
            for (int c_c = 0; c_c < dc; ++c_c) {
                acc = std::fma(
                    ao_ab[c_c * dd + d_c],
                    C3_sub[(off_k + static_cast<std::size_t>(c_c)) * r_len + r],
                    acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    d_Q1 + static_cast<std::size_t>(task.ab_base + ab) * rn_stride +
                        r * nbf + (off_l + static_cast<std::size_t>(d_c)),
                    acc);
            }
        }
        if (!same_kl) {
            const std::size_t work2 =
                static_cast<std::size_t>(dab) * r_len * static_cast<std::size_t>(dc);
            for (std::size_t w = threadIdx.x; w < work2; w += kGen4cBlockThreads) {
                const int c_c = static_cast<int>(w % static_cast<std::size_t>(dc));
                const std::size_t tmp = w / static_cast<std::size_t>(dc);
                const std::size_t r = tmp % r_len;
                const int ab = static_cast<int>(tmp / r_len);

                double acc2 = 0.0;
                const double* ao_ab = ao + ab * (dc * dd);
                for (int d_c = 0; d_c < dd; ++d_c) {
                    acc2 = std::fma(
                        ao_ab[c_c * dd + d_c],
                        C3_sub[(off_l + static_cast<std::size_t>(d_c)) * r_len + r],
                        acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(
                        d_Q1 + static_cast<std::size_t>(task.ab_base + ab) * rn_stride +
                            r * nbf + (off_k + static_cast<std::size_t>(c_c)),
                        acc2);
                }
            }
        }
        __syncthreads();
    }
}

// Unpacks `d_H_tilde [batch_ab_nbf, r_len, s_len]` (produced by `launch_gpu_dgemm`)
// directly into `d_half_out [bra_sub_nbf, nbf, nmo_ket1, nmo_ket2]`.
__global__ void gen_4c_half_unpack_kernel(
    const Gen4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ d_H_tilde,  // [batch_ab_nbf, r_len, s_len]
    std::size_t nbf,
    std::size_t bra_bf0,
    std::size_t bra_bf_end,
    std::size_t nmo_ket1,
    std::size_t nmo_ket2,
    std::size_t r0,
    std::size_t r_len,
    std::size_t s0,
    std::size_t s_len,
    double* __restrict__ d_half_out)       // [bra_sub_nbf, nbf, nmo_ket1, nmo_ket2]
{
    const std::size_t rs_len = r_len * s_len;
    const std::size_t ket_stride = nmo_ket1 * nmo_ket2;

    for (int m_idx = static_cast<int>(blockIdx.x);
         m_idx < n_metas;
         m_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBraBatchMeta meta = metas[m_idx];
        const int dab = meta.dim_i * meta.dim_j;
        const std::size_t total = static_cast<std::size_t>(dab) * rs_len;

        for (std::size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const std::size_t s = idx % s_len;
            const std::size_t tmp = idx / s_len;
            const std::size_t r = tmp % r_len;
            const int ab = static_cast<int>(tmp / r_len);
            const int a_ao = ab / meta.dim_j;
            const int b_ao = ab % meta.dim_j;

            const double val =
                d_H_tilde[(static_cast<std::size_t>(meta.ab_base + ab) * r_len + r) * s_len + s];
            const std::size_t mu = static_cast<std::size_t>(meta.off_i + a_ao);
            const std::size_t nu = static_cast<std::size_t>(meta.off_j + b_ao);
            const std::size_t rs_out = (r0 + r) * nmo_ket2 + (s0 + s);

            if (mu >= bra_bf0 && mu < bra_bf_end) {
                d_half_out[((mu - bra_bf0) * nbf + nu) * ket_stride + rs_out] = val;
            }
            if (meta.sh_i != meta.sh_j && nu >= bra_bf0 && nu < bra_bf_end) {
                d_half_out[((nu - bra_bf0) * nbf + mu) * ket_stride + rs_out] = val;
            }
        }
    }
}

__global__ void gen_4c_mo_stage3_kernel(
    const Gen4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ d_H_tilde,  // [batch_ab_nbf, r_len * s_len]
    const double* __restrict__ d_C1_sub,   // [nbf, p_len]
    std::size_t nbf,
    std::size_t p_len,
    std::size_t rs_len,
    double* __restrict__ d_V)              // [p_len * rs_len, nbf]
{
    const std::size_t prs_len = p_len * rs_len;
    for (int m_idx = static_cast<int>(blockIdx.x);
         m_idx < n_metas;
         m_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBraBatchMeta meta = metas[m_idx];

        const std::size_t tot1 = prs_len * static_cast<std::size_t>(meta.dim_j);
        for (std::size_t idx = threadIdx.x; idx < tot1; idx += blockDim.x) {
            const int b_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_j));
            const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_j);
            const std::size_t p = prs / rs_len;
            const std::size_t rs = prs % rs_len;

            double acc = 0.0;
            for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                const auto ab = static_cast<std::size_t>(meta.ab_base + a_ao * meta.dim_j + b_ao);
                acc = std::fma(
                    d_C1_sub[static_cast<std::size_t>(meta.off_i + a_ao) * p_len + p],
                    d_H_tilde[ab * rs_len + rs],
                    acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    d_V + prs * nbf + static_cast<std::size_t>(meta.off_j + b_ao), acc);
            }
        }

        if (meta.sh_i != meta.sh_j) {
            const std::size_t tot2 = prs_len * static_cast<std::size_t>(meta.dim_i);
            for (std::size_t idx = threadIdx.x; idx < tot2; idx += blockDim.x) {
                const int a_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_i));
                const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_i);
                const std::size_t p = prs / rs_len;
                const std::size_t rs = prs % rs_len;

                double acc2 = 0.0;
                for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                    const auto ab =
                        static_cast<std::size_t>(meta.ab_base + a_ao * meta.dim_j + b_ao);
                    acc2 = std::fma(
                        d_C1_sub[static_cast<std::size_t>(meta.off_j + b_ao) * p_len + p],
                        d_H_tilde[ab * rs_len + rs],
                        acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(
                        d_V + prs * nbf + static_cast<std::size_t>(meta.off_i + a_ao), acc2);
                }
            }
        }
    }
}

}  // namespace

namespace {

void launch_gen_4c_mo_stage1_batch(
    GpuScratchScope& batch_scope,
    const DeviceBasisCache& bcache,
    GpuWorkspaceImpl& ws_impl,
    int nterms,
    double prescale,
    const double* d_c3_ptr,
    std::size_t r_len,
    std::size_t nbf,
    std::size_t max_y_stride,
    std::size_t max_ncart4,
    const std::vector<Gen4cBraBatchMeta>& metas,
    const std::vector<Gen4cMoStage1Task>& s1_tasks,
    std::size_t m_rows,
    Gen4cBraBatchMeta*& d_metas_out,
    double*& d_Q1_out)
{
    cudaStream_t stream = batch_scope.stream();
    d_Q1_out = batch_scope.zero<double>(m_rows * nbf);
    d_metas_out = batch_scope.upload(metas.data(), metas.size());
    if (s1_tasks.empty()) return;

    const unsigned int blocks = choose_bounded_blocks(
        s1_tasks.size(), ws_impl.multi_processor_count, max_y_stride + 2u * max_ncart4);
    double* d_vrr =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);
    double* d_xform =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);

    constexpr std::size_t kMaxS1TasksPerChunk = 16u * 1024u * 1024u;
    for (std::size_t t0 = 0; t0 < s1_tasks.size(); t0 += kMaxS1TasksPerChunk) {
        const std::size_t sub = std::min(kMaxS1TasksPerChunk, s1_tasks.size() - t0);
        GpuScratchScope task_scope(ws_impl.scratch_arena, stream);
        const Gen4cMoStage1Task* d_s1_tasks = task_scope.upload(s1_tasks.data() + t0, sub);
        const unsigned int sub_blocks = static_cast<unsigned int>(
            std::min<std::size_t>(sub, static_cast<std::size_t>(blocks)));
        gen_4c_mo_stage1_kernel<<<sub_blocks, kGen4cBlockThreads, 0, stream>>>(
            d_s1_tasks, static_cast<int>(sub),
            bcache.d_shells.data(), bcache.d_shell_pairs.data(),
            bcache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            prescale, *ws_impl.tables,
            d_c3_ptr, r_len, nbf,
            d_vrr, max_y_stride,
            d_cart, max_ncart4,
            d_xform,
            d_Q1_out);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void general_contract_4c_half_transform_bra_shell_range_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_or_d,
    std::size_t nmo_ket1,
    const double* C_ket2_or_d,
    std::size_t nmo_ket2,
    double* half_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_4c_half_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (bra_sh_begin < 0 || bra_sh_end < bra_sh_begin || bra_sh_end > basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": bra_sh range out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t nbf_bra_sub = basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_ket1, kCaller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_ket2, kCaller);
    const std::size_t ket_mo_prod = checked_mul_size(nmo_ket1, nmo_ket2, kCaller);
    const std::size_t out_elems = checked_mul_size(
        checked_mul_size(nbf_bra_sub, nbf, kCaller), ket_mo_prod, kCaller);

    if (out_elems == 0) return;
    if (half_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null half_out buffer");
    }
    if ((c1_elems > 0 && C_ket1_or_d == nullptr) || (c2_elems > 0 && C_ket2_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (buffers_overlap(C_ket1_or_d, c1_elems, half_out_or_d, out_elems) ||
        buffers_overlap(C_ket2_or_d, c2_elems, half_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps half_out");
    }
    // Host finiteness of `C_ket1_or_d` / `C_ket2_or_d` is pre-validated by `eri4c_mo_transform.cu`.

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(half_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(half_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_schwarz = !io_is_device && (eff_cutoff > 0.0) && definite_sign;
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), want_auto_schwarz ? &eval_auto_pair_schwarz : nullptr,
        0.0, 0.0, 0.0, stream, 0, &ev);

    const bool use_schwarz = !io_is_device && bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    std::vector<int> active_bra_pairs;
    for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
        const auto& bp = bcache.host_shell_pairs[idx];
        const bool i_in = (bp.i >= bra_sh_begin && bp.i < bra_sh_end);
        const bool j_in = (bp.j >= bra_sh_begin && bp.j < bra_sh_end);
        if (i_in || j_in) active_bra_pairs.push_back(static_cast<int>(idx));
    }
    if (active_bra_pairs.empty()) return;

    const auto& sh2bf = basis.shell2bf();
    const std::size_t bra_bf0 = sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bra_bf_end = bra_bf0 + nbf_bra_sub;

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);

    const std::vector<double> b_k2_all =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket2_or_d, nmo_ket2, 0, nmo_ket2)
                    : std::vector<double>();
    double b_k2_all_max = 1.0;
    if (use_schwarz) {
        b_k2_all_max = 0.0;
        for (const double v : b_k2_all) b_k2_all_max = std::max(b_k2_all_max, v);
        if (!(b_k2_all_max > 0.0)) return;
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_ket1, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_ket2, 64u);
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * nbf));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_out_target = half_out_or_d;
    if (!io_is_device && out_elems <= kMaxGen4cChunkDoubles) {
        d_out_target = outer_scope.zero<double>(out_elems);
    }
    double* d_c3_sub_buf = outer_scope.alloc<double>(nbf * r_tile);
    double* d_c4_sub_buf = io_is_device ? nullptr : outer_scope.alloc<double>(nbf * s_tile);

    std::vector<Gen4cBraBatchMeta> metas;
    std::vector<Gen4cMoStage1Task> s1_tasks;
    std::vector<double> h_ht;

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_tile) {
        const std::size_t r_len = std::min(r_tile, nmo_ket1 - r0);
        const double* d_c3_ptr = nullptr;
        if (io_is_device && r0 == 0 && r_len == nmo_ket1) {
            d_c3_ptr = C_ket1_or_d;
        } else {
            slice_matrix_cols_to_device_ptr(
                C_ket1_or_d, io_is_device, nbf, nmo_ket1, r0, r_len, d_c3_sub_buf, stream);
            d_c3_ptr = d_c3_sub_buf;
        }
        const std::vector<double> b_k1 =
            use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket1_or_d, nmo_ket1, r0, r0 + r_len)
                        : std::vector<double>();

        std::size_t bp_cur = 0;
        while (bp_cur < active_bra_pairs.size()) {
            metas.clear();
            s1_tasks.clear();
            int batch_ab_nbf = 0;

            while (bp_cur < active_bra_pairs.size()) {
                const int bp_idx = active_bra_pairs[bp_cur];
                const auto& bp = bcache.host_shell_pairs[static_cast<std::size_t>(bp_idx)];
                const int di = static_cast<int>(basis.shell_size(bp.i));
                const int dj = static_cast<int>(basis.shell_size(bp.j));
                const int dab = di * dj;
                if (!metas.empty() &&
                    static_cast<std::size_t>(batch_ab_nbf + dab) > max_ab_batch) {
                    break;
                }

                Gen4cBraBatchMeta m{};
                m.sh_i = bp.i;
                m.sh_j = bp.j;
                m.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
                m.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
                m.dim_i = di;
                m.dim_j = dj;
                m.ab_base = batch_ab_nbf;
                metas.push_back(m);

                for (std::size_t kp_idx = 0; kp_idx < bcache.host_shell_pairs.size(); ++kp_idx) {
                    const auto& kp = bcache.host_shell_pairs[kp_idx];
                    if (use_schwarz) {
                        const double fk =
                            b_k1[static_cast<std::size_t>(kp.i)] *
                                b_k2_all[static_cast<std::size_t>(kp.j)] +
                            ((kp.i != kp.j)
                                 ? (b_k1[static_cast<std::size_t>(kp.j)] *
                                    b_k2_all[static_cast<std::size_t>(kp.i)])
                                 : 0.0);
                        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * fk < eff_cutoff) {
                            continue;
                        }
                    }
                    s1_tasks.push_back({bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                }
                batch_ab_nbf += dab;
                ++bp_cur;
            }
            if (metas.empty()) break;

            GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
            const std::size_t m_rows = static_cast<std::size_t>(batch_ab_nbf) * r_len;
            Gen4cBraBatchMeta* d_metas = nullptr;
            double* d_Q1 = nullptr;
            launch_gen_4c_mo_stage1_batch(
                batch_scope, bcache, ws_impl, nterms, ev.prescaled_by(),
                d_c3_ptr, r_len, nbf, max_y_stride, max_ncart4,
                metas, s1_tasks, m_rows, d_metas, d_Q1);

            for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_tile) {
                GpuScratchScope s_scope(ws_impl.scratch_arena, stream);
                const std::size_t s_len = std::min(s_tile, nmo_ket2 - s0);
                const double* d_c4_ptr = nullptr;
                std::size_t c4_ldb = s_len;
                if (io_is_device) {
                    d_c4_ptr = C_ket2_or_d + s0;
                    c4_ldb = nmo_ket2;
                } else {
                    slice_matrix_cols_to_device_ptr(
                        C_ket2_or_d, false, nbf, nmo_ket2, s0, s_len, d_c4_sub_buf, stream);
                    d_c4_ptr = d_c4_sub_buf;
                }

                const std::size_t m_rows = static_cast<std::size_t>(batch_ab_nbf) * r_len;
                const std::size_t ht_elems = m_rows * s_len;
                double* d_H_tilde = s_scope.alloc<double>(ht_elems);
                launch_gpu_dgemm(
                    false, false, m_rows, s_len, nbf,
                    1.0, d_Q1, nbf, d_c4_ptr, c4_ldb,
                    0.0, d_H_tilde, s_len, stream);

                if (io_is_device || out_elems <= kMaxGen4cChunkDoubles) {
                    const unsigned int blks = static_cast<unsigned int>(metas.size());
                    gen_4c_half_unpack_kernel<<<blks, 256u, 0, stream>>>(
                        d_metas, static_cast<int>(metas.size()),
                        d_H_tilde,
                        nbf, bra_bf0, bra_bf_end,
                        nmo_ket1, nmo_ket2,
                        r0, r_len, s0, s_len,
                        d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                } else {
                    h_ht.resize(ht_elems);
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        h_ht.data(), d_H_tilde, ht_elems * sizeof(double),
                        cudaMemcpyDeviceToHost, stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

                    for (const auto& meta : metas) {
                        for (int a = 0; a < meta.dim_i; ++a) {
                            for (int b = 0; b < meta.dim_j; ++b) {
                                const int ab = meta.ab_base + a * meta.dim_j + b;
                                const std::size_t mu = static_cast<std::size_t>(meta.off_i + a);
                                const std::size_t nu = static_cast<std::size_t>(meta.off_j + b);
                                const double* src =
                                    h_ht.data() + static_cast<std::size_t>(ab) * r_len * s_len;
                                if (mu >= bra_bf0 && mu < bra_bf_end) {
                                    double* dst =
                                        half_out_or_d +
                                        ((mu - bra_bf0) * nbf + nu) * ket_mo_prod;
                                    for (std::size_t r = 0; r < r_len; ++r) {
                                        std::memcpy(
                                            dst + (r0 + r) * nmo_ket2 + s0,
                                            src + r * s_len,
                                            s_len * sizeof(double));
                                    }
                                }
                                if (meta.sh_i != meta.sh_j && nu >= bra_bf0 && nu < bra_bf_end) {
                                    double* dst =
                                        half_out_or_d +
                                        ((nu - bra_bf0) * nbf + mu) * ket_mo_prod;
                                    for (std::size_t r = 0; r < r_len; ++r) {
                                        std::memcpy(
                                            dst + (r0 + r) * nmo_ket2 + s0,
                                            src + r * s_len,
                                            s_len * sizeof(double));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!io_is_device && out_elems <= kMaxGen4cChunkDoubles) {
        outer_scope.copy_d2h(half_out_or_d, d_out_target, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_4c_mo_transform_bra_mo_range_gpu(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_or_d,
    std::size_t nmo_1,
    const double* C2_or_d,
    std::size_t nmo_2,
    const double* C3_or_d,
    std::size_t nmo_3,
    const double* C4_or_d,
    std::size_t nmo_4,
    double* eri_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_4c_mo_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (p_begin > p_end || p_end > nmo_1) {
        throw std::out_of_range(std::string(kCaller) + ": MO range [p_begin, p_end) out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t p_tot = p_end - p_begin;
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_1, kCaller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_2, kCaller);
    const std::size_t c3_elems = checked_mul_size(nbf, nmo_3, kCaller);
    const std::size_t c4_elems = checked_mul_size(nbf, nmo_4, kCaller);
    const std::size_t qrs_stride = checked_mul_size(
        nmo_2, checked_mul_size(nmo_3, nmo_4, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_size(p_tot, qrs_stride, kCaller);

    if ((c1_elems > 0 && C1_or_d == nullptr) ||
        (c2_elems > 0 && C2_or_d == nullptr) ||
        (c3_elems > 0 && C3_or_d == nullptr) ||
        (c4_elems > 0 && C4_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems == 0) return;
    if (eri_mo_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null eri_mo_out buffer");
    }
    if (buffers_overlap(C1_or_d, c1_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C2_or_d, c2_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C3_or_d, c3_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C4_or_d, c4_elems, eri_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps eri_mo_out");
    }
    // Host finiteness of `C1_or_d..C4_or_d` is pre-validated by `eri4c_mo_transform.cu`.

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(eri_mo_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(eri_mo_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0 || nbf == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_schwarz = !io_is_device && (eff_cutoff > 0.0) && definite_sign;
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), want_auto_schwarz ? &eval_auto_pair_schwarz : nullptr,
        0.0, 0.0, 0.0, stream, 0, &ev);
    if (bcache.host_shell_pairs.empty()) return;

    const bool use_schwarz = !io_is_device && bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const auto& sh2bf = basis.shell2bf();

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);

    const std::vector<double> b_c2 =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C2_or_d, nmo_2, 0, nmo_2)
                    : std::vector<double>();

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    const double* d_C2_ptr = C2_or_d;
    if (!io_is_device) {
        double* d_c2_buf = outer_scope.alloc<double>(c2_elems);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_c2_buf, C2_or_d, c2_elems * sizeof(double), cudaMemcpyHostToDevice, stream));
        d_C2_ptr = d_c2_buf;
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_3, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_4, 32u);
    const std::size_t p_win_cap = io_is_device
        ? p_tot
        : std::max<std::size_t>(
              1u, std::min(p_tot, kMaxGen4cChunkDoubles / std::max<std::size_t>(1u, qrs_stride)));
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * std::max(nbf, s_tile)));

    double* d_c1_sub_buf = outer_scope.alloc<double>(nbf * p_win_cap);
    double* d_c3_sub_buf = outer_scope.alloc<double>(nbf * r_tile);
    double* d_eri_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(p_win_cap * qrs_stride);

    std::vector<double> f_bra(bcache.host_shell_pairs.size(), 1.0);
    std::vector<double> f_ket(bcache.host_shell_pairs.size(), 1.0);
    std::vector<Gen4cBraBatchMeta> metas;
    std::vector<Gen4cMoStage1Task> s1_tasks;

    for (std::size_t p_sub0 = p_begin; p_sub0 < p_end; p_sub0 += p_win_cap) {
        const std::size_t p_len = std::min(p_win_cap, p_end - p_sub0);
        slice_matrix_cols_to_device_ptr(
            C1_or_d, io_is_device, nbf, nmo_1, p_sub0, p_len, d_c1_sub_buf, stream);

        double* d_eri_sub = io_is_device
            ? (eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride)
            : d_eri_sub_buf;
        if (!io_is_device) {
            outer_scope.memset_zero(d_eri_sub_buf, p_len * qrs_stride);
        }

        for (std::size_t r0 = 0; r0 < nmo_3; r0 += r_tile) {
            const std::size_t r_len = std::min(r_tile, nmo_3 - r0);
            const double* d_c3_ptr = nullptr;
            if (io_is_device && r0 == 0 && r_len == nmo_3) {
                d_c3_ptr = C3_or_d;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C3_or_d, io_is_device, nbf, nmo_3, r0, r_len, d_c3_sub_buf, stream);
                d_c3_ptr = d_c3_sub_buf;
            }
            const std::vector<double> b_c3 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C3_or_d, nmo_3, r0, r0 + r_len)
                            : std::vector<double>();

            const std::size_t eff_s_tile = std::min<std::size_t>(
                nmo_4,
                std::max<std::size_t>(
                    32u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_len * nbf)));
            const std::size_t p_inner_cap = std::max<std::size_t>(
                1u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_len * eff_s_tile * nbf));

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += eff_s_tile) {
                GpuScratchScope s_scope(ws_impl.scratch_arena, stream);
                const std::size_t s_len = std::min(eff_s_tile, nmo_4 - s0);
                const std::size_t rs_len = r_len * s_len;

                const double* d_c4_ptr = nullptr;
                std::size_t c4_ldb = s_len;
                if (io_is_device) {
                    d_c4_ptr = C4_or_d + s0;
                    c4_ldb = nmo_4;
                } else {
                    double* d_c4_sub = s_scope.alloc<double>(nbf * s_len);
                    slice_matrix_cols_to_device_ptr(
                        C4_or_d, false, nbf, nmo_4, s0, s_len, d_c4_sub, stream);
                    d_c4_ptr = d_c4_sub;
                }

                double max_ket_prod = 0.0;
                if (use_schwarz) {
                    const std::vector<double> b_c4 =
                        compute_shell_mo_col_l1_max(basis, C4_or_d, nmo_4, s0, s0 + s_len);
                    for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
                        const auto& kp = bcache.host_shell_pairs[idx];
                        const auto sk = static_cast<std::size_t>(kp.i);
                        const auto sl = static_cast<std::size_t>(kp.j);
                        f_ket[idx] = b_c3[sk] * b_c4[sl] +
                                     ((kp.i != kp.j) ? (b_c3[sl] * b_c4[sk]) : 0.0);
                        max_ket_prod = std::max(max_ket_prod, kp.schwarz_norm * f_ket[idx]);
                    }
                    if (!(max_ket_prod > 0.0)) continue;
                }

                for (std::size_t pi0 = 0; pi0 < p_len; pi0 += p_inner_cap) {
                    GpuScratchScope pi_scope(ws_impl.scratch_arena, stream);
                    const std::size_t pi_len = std::min(p_inner_cap, p_len - pi0);
                    const double* d_c1_inner_ptr = nullptr;
                    if (pi0 == 0 && pi_len == p_len) {
                        d_c1_inner_ptr = d_c1_sub_buf;
                    } else {
                        double* d_c1_inner = pi_scope.alloc<double>(nbf * pi_len);
                        slice_matrix_cols_to_device_ptr(
                            d_c1_sub_buf, /*src_is_device=*/true,
                            nbf, p_len, pi0, pi_len, d_c1_inner, stream);
                        d_c1_inner_ptr = d_c1_inner;
                    }

                    if (use_schwarz) {
                        const std::vector<double> b_c1 = compute_shell_mo_col_l1_max(
                            basis, C1_or_d, nmo_1, p_sub0 + pi0, p_sub0 + pi0 + pi_len);
                        for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
                            const auto& bp = bcache.host_shell_pairs[idx];
                            const auto si = static_cast<std::size_t>(bp.i);
                            const auto sj = static_cast<std::size_t>(bp.j);
                            f_bra[idx] = b_c1[si] * b_c2[sj] +
                                         ((bp.i != bp.j) ? (b_c1[sj] * b_c2[si]) : 0.0);
                        }
                    }

                    const std::size_t n_prs = pi_len * rs_len;
                    double* d_V = pi_scope.alloc<double>(n_prs * nbf);
                    LIBAOINT_CUDA_CHECK(
                        cudaMemsetAsync(d_V, 0, n_prs * nbf * sizeof(double), stream));

                    std::size_t bp_cur = 0;
                    while (bp_cur < bcache.host_shell_pairs.size()) {
                        metas.clear();
                        s1_tasks.clear();
                        int batch_ab_nbf = 0;

                        while (bp_cur < bcache.host_shell_pairs.size()) {
                            const int bp_idx = static_cast<int>(bp_cur);
                            const auto& bp = bcache.host_shell_pairs[bp_cur];
                            if (use_schwarz &&
                                bp.schwarz_norm * f_bra[bp_cur] * max_ket_prod * abs_ps <
                                    eff_cutoff) {
                                ++bp_cur;
                                continue;
                            }
                            const int di = static_cast<int>(basis.shell_size(bp.i));
                            const int dj = static_cast<int>(basis.shell_size(bp.j));
                            const int dab = di * dj;
                            if (!metas.empty() &&
                                static_cast<std::size_t>(batch_ab_nbf + dab) > max_ab_batch) {
                                break;
                            }

                            bool any_ket = false;
                            for (std::size_t kp_idx = 0;
                                 kp_idx < bcache.host_shell_pairs.size();
                                 ++kp_idx) {
                                const auto& kp = bcache.host_shell_pairs[kp_idx];
                                if (use_schwarz &&
                                    bp.schwarz_norm * kp.schwarz_norm * abs_ps *
                                            f_bra[bp_cur] * f_ket[kp_idx] <
                                        eff_cutoff) {
                                    continue;
                                }
                                any_ket = true;
                                s1_tasks.push_back(
                                    {bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                            }

                            if (any_ket) {
                                Gen4cBraBatchMeta m{};
                                m.sh_i = bp.i;
                                m.sh_j = bp.j;
                                m.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
                                m.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
                                m.dim_i = di;
                                m.dim_j = dj;
                                m.ab_base = batch_ab_nbf;
                                metas.push_back(m);
                                batch_ab_nbf += dab;
                            }
                            ++bp_cur;
                        }
                        if (metas.empty()) continue;

                        GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                        const std::size_t m_rows =
                            static_cast<std::size_t>(batch_ab_nbf) * r_len;
                        Gen4cBraBatchMeta* d_metas = nullptr;
                        double* d_Q1 = nullptr;
                        launch_gen_4c_mo_stage1_batch(
                            batch_scope, bcache, ws_impl, nterms, ev.prescaled_by(),
                            d_c3_ptr, r_len, nbf, max_y_stride, max_ncart4,
                            metas, s1_tasks, m_rows, d_metas, d_Q1);

                        double* d_H_tilde = batch_scope.alloc<double>(m_rows * s_len);
                        launch_gpu_dgemm(
                            false, false, m_rows, s_len, nbf,
                            1.0, d_Q1, nbf, d_c4_ptr, c4_ldb,
                            0.0, d_H_tilde, s_len, stream);

                        const unsigned int blks = static_cast<unsigned int>(metas.size());
                        gen_4c_mo_stage3_kernel<<<blks, 256u, 0, stream>>>(
                            d_metas, static_cast<int>(metas.size()),
                            d_H_tilde, d_c1_inner_ptr,
                            nbf, pi_len, rs_len, d_V);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    // Stage 4: sub-window `q` so `d_W` fits in <= 64 MB, using 64x64 DGEMM!
                    const std::size_t q_cap = std::clamp<std::size_t>(
                        nmo_2, 1u,
                        std::max<std::size_t>(
                            1u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, n_prs)));
                    for (std::size_t q0 = 0; q0 < nmo_2; q0 += q_cap) {
                        GpuScratchScope q_scope(ws_impl.scratch_arena, stream);
                        const std::size_t q_len = std::min<std::size_t>(q_cap, nmo_2 - q0);
                        const std::size_t w_elems = n_prs * q_len;
                        double* d_W = q_scope.alloc<double>(w_elems);
                        launch_gpu_dgemm(
                            false, false, n_prs, q_len, nbf,
                            1.0, d_V, nbf, d_C2_ptr + q0, nmo_2,
                            0.0, d_W, q_len, stream);

                        launch_eri4c_stage4_permute(
                            d_W, pi_len, q_len, r_len, s_len,
                            nmo_2, nmo_3, nmo_4,
                            0u, q0, r0, s0,
                            d_eri_sub + pi0 * qrs_stride,
                            stream);
                    }
                }
            }
        }

        if (!io_is_device) {
            outer_scope.copy_d2h(
                eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride,
                d_eri_sub_buf,
                p_len * qrs_stride);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace libaoint::gpu::detail
