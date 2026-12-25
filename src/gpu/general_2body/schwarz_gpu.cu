// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated diagonal Cauchy-Schwarz self-bound construction:
//   - `compute_pair_schwarz_norms` (host) & `detail::run_pair_schwarz_norms_gpu`
//   - `compute_aux_schwarz_norms`  (host) & `detail::run_aux_schwarz_norms_gpu`
//   - `detail::eval_auto_pair_schwarz` (automatic bounds of `DeviceBasisCache::prepare`)

#include "libaoint/gpu/schwarz.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "libaoint/config.h"
#include "general_2body/general_2body_kernels.cuh"
#include "general_2body/schwarz_drivers.hpp"
#include "general_2body/schwarz_gpu_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kSchwarzBlockThreads = 128;

int rsh_kernel_terms(
    const GpuRshParams& rsh,
    ::libaoint::detail::GpuKernelTerm terms_out[2]) noexcept
{
    int nt = 0;
    if (rsh.has_full) {
        terms_out[nt++] = {
            ::libaoint::detail::GpuKernelKind::coulomb, rsh.full_scale, 0.0};
    }
    if (rsh.has_lr) {
        terms_out[nt++] = {
            ::libaoint::detail::GpuKernelKind::erf_coulomb,
            rsh.erf_scale,
            std::sqrt(rsh.omega2)};
    }
    return nt;
}

int extract_unprescaled_schwarz_kernel_terms(
    const Evaluator& ev,
    ::libaoint::detail::GpuKernelTerm rsh_storage[2],
    const ::libaoint::detail::GpuKernelTerm*& terms_out,
    const char* caller)
{
    terms_out = nullptr;
    std::size_t nterms = 0;
    bool definite_sign = false;

    if (::libaoint::detail::try_get_two_body_kernel_terms(
            ev, terms_out, nterms, definite_sign)) {
        if (!definite_sign) {
            throw std::invalid_argument(
                std::string(caller) +
                ": operator / parameters do not define a definite Cauchy-Schwarz kernel");
        }
        if (nterms > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(std::string(caller) + ": too many kernel terms");
        }
        return static_cast<int>(nterms);
    }

    double full_s = 0.0;
    double erf_s = 0.0;
    double omega = 0.0;
    if (ev.try_get_rsh_params(full_s, erf_s, omega)) {
        const GpuRshParams rsh = GpuRshParams::from_scales(full_s, erf_s, omega);
        if (!rsh_is_definite_sign(rsh)) {
            throw std::invalid_argument(
                std::string(caller) +
                ": operator / parameters do not define a definite Cauchy-Schwarz kernel");
        }
        const int nt = rsh_kernel_terms(rsh, rsh_storage);
        terms_out = (nt > 0) ? rsh_storage : nullptr;
        return nt;
    }

    throw std::invalid_argument(
        std::string(caller) +
        ": operator / parameters do not define a definite Cauchy-Schwarz kernel");
}

void build_unpruned_pair_schwarz_host_inputs(
    const BasisContext& basis,
    std::vector<GpuSchwarzPairTask>& h_tasks,
    std::vector<GpuRysPreparedPair>& h_prim_pairs)
{
    const int nsh = basis.nshells();
    const auto& shells = basis.shells();
    const std::size_t npairs =
        static_cast<std::size_t>(nsh) * (static_cast<std::size_t>(nsh) + 1u) / 2u;

    h_tasks.resize(npairs);
    h_prim_pairs.clear();
    h_prim_pairs.reserve(npairs * 2u);

    std::size_t tri = 0;
    for (int i = 0; i < nsh; ++i) {
        const Shell& si = shells[static_cast<std::size_t>(i)];
        const auto& ai = si.alpha;
        const auto& ci = si.contr[0].coeff;

        for (int j = 0; j <= i; ++j, ++tri) {
            const Shell& sj = shells[static_cast<std::size_t>(j)];
            const auto& aj = sj.alpha;
            const auto& cj = sj.contr[0].coeff;

            const double dx = si.O[0] - sj.O[0];
            const double dy = si.O[1] - sj.O[1];
            const double dz = si.O[2] - sj.O[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;

            if (h_prim_pairs.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error(
                    "libaoint::gpu::schwarz: primitive pair count exceeds int limit");
            }
            const int pp_start = static_cast<int>(h_prim_pairs.size());
            for (std::size_t pa = 0; pa < ai.size(); ++pa) {
                const double ex1 = ai[pa];
                const double c1 = ci[pa];
                for (std::size_t pb = 0; pb < aj.size(); ++pb) {
                    const double ex2 = aj[pb];
                    const double c2 = cj[pb];
                    const double zeta = ex1 + ex2;
                    if (!(zeta > 0.0)) continue;
                    const double c_prod = c1 * c2;
                    if (c_prod == 0.0) continue;
                    const double inv_zeta = 1.0 / zeta;
                    const double ea = (ab2 == 0.0) ? 0.0 : (ex1 * ex2 * ab2 * inv_zeta);
                    const double exp_ab = (ea == 0.0) ? 1.0 : std::exp(-ea);
                    if (exp_ab == 0.0) continue;
                    if (h_prim_pairs.size() >=
                        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                        throw std::overflow_error(
                            "libaoint::gpu::schwarz: primitive pair count exceeds int limit");
                    }

                    GpuRysPreparedPair gp{};
                    gp.zeta = zeta;
                    gp.half_inv = 0.5 * inv_zeta;
                    gp.pref = c_prod * exp_ab * inv_zeta;
                    gp.two_alpha_a = 2.0 * ex1;
                    gp.two_alpha_b = 2.0 * ex2;
                    const double w1 = ex1 * inv_zeta;
                    const double w2 = ex2 * inv_zeta;
                    if (ab2 == 0.0) {
                        for (int k = 0; k < 3; ++k) {
                            gp.center[k] = si.O[static_cast<std::size_t>(k)];
                            gp.minus_first[k] = 0.0;
                            gp.minus_second[k] = 0.0;
                        }
                    } else {
                        const double ab_v[3] = {dx, dy, dz};
                        for (int k = 0; k < 3; ++k) {
                            const auto ku = static_cast<std::size_t>(k);
                            gp.center[k] = (ex1 * si.O[ku] + ex2 * sj.O[ku]) * inv_zeta;
                            gp.minus_first[k] = -w2 * ab_v[k];
                            gp.minus_second[k] = w1 * ab_v[k];
                        }
                    }
                    h_prim_pairs.push_back(gp);
                }
            }

            GpuSchwarzPairTask task{};
            task.i = i;
            task.j = j;
            task.prim_pair_offset = pp_start;
            task.nprim_pairs = static_cast<int>(h_prim_pairs.size()) - pp_start;
            h_tasks[tri] = task;
        }
    }
}

__device__ double reduce_block_max_diag_device(
    double local_max,
    double s_thread_max[kSchwarzBlockThreads]) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    s_thread_max[tid] = local_max;
    __syncthreads();

    for (int stride = kSchwarzBlockThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double a = s_thread_max[tid];
            const double b = s_thread_max[tid + stride];
            if (!std::isfinite(b) || b > a) {
                s_thread_max[tid] = b;
            }
        }
        __syncthreads();
    }
    return s_thread_max[0];
}

// Static shared memory: `23400 + 8424 + 8424 + 208 + 1024 + 2040` = 43,520 B
// (`42.50 KB < 48 KB`).
__global__ __launch_bounds__(kSchwarzBlockThreads) void gpu_pair_schwarz_diag_kernel(
    const GpuSchwarzPairTask* __restrict__ tasks,
    std::size_t num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    GpuMathTablesView tables,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_pair_norms_out)
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ double s_thread_max[kSchwarzBlockThreads];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(12, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int zero4[4] = {0, 0, 0, 0};

    for (std::size_t t_idx = static_cast<std::size_t>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<std::size_t>(gridDim.x)) {
        const GpuSchwarzPairTask task = tasks[t_idx];
        if (task.nprim_pairs <= 0) {
            if (threadIdx.x == 0) {
                d_pair_norms_out[t_idx] = 0.0;
            }
            __syncthreads();
            continue;
        }

        const GpuShellData si = shells[task.i];
        const GpuShellData sj = shells[task.j];
        const int li = si.l;
        const int lj = sj.l;
        const int nci = gpu_ncart(li);
        const int ncj = gpu_ncart(lj);
        const int ncart4 = nci * ncj * nci * ncj;

        for (int k = static_cast<int>(threadIdx.x); k < ncart4; k += kSchwarzBlockThreads) {
            cart0[k] = 0.0;
        }
        __syncthreads();

        const int L = 2 * (li + lj);
        const GpuRysPreparedPair* pp = prim_pairs + task.prim_pair_offset;

        for (int ib = 0; ib < task.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = pp[ib];
            for (int ax = static_cast<int>(threadIdx.x); ax < 3; ax += kSchwarzBlockThreads) {
                build_gen_hermite_e_axis_device(
                    li, lj, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < task.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = pp[ik];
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
                for (int ax = static_cast<int>(threadIdx.x); ax < 3; ax += kSchwarzBlockThreads) {
                    build_gen_hermite_e_axis_device(
                        li, lj, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                accumulate_general_4c_single_deriv_cart_block_device(
                    li, lj, li, lj, zero4, zero4, zero4,
                    bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
            }
        }

        const auto mi = static_cast<GpuAxisMode>(si.axis_mode);
        const auto mj = static_cast<GpuAxisMode>(sj.axis_mode);
        const double* ao = block_transform_4axis_scaled_device(
            li, lj, li, lj, mi, mj, mi, mj, 1.0, *tables.fused_xform, cart0, cart1);

        const int dim_ij = si.dim_out * sj.dim_out;
        double local_max = 0.0;
        for (int m = static_cast<int>(threadIdx.x); m < dim_ij; m += kSchwarzBlockThreads) {
            const double v = std::abs(ao[static_cast<std::size_t>(m) * dim_ij + m]);
            if (!std::isfinite(v) || v > local_max) {
                local_max = v;
            }
        }
        const double max_diag = reduce_block_max_diag_device(local_max, s_thread_max);
        if (threadIdx.x == 0) {
            d_pair_norms_out[t_idx] = gpu_upper_sqrt_d(max_diag);
        }
        __syncthreads();
    }
}

// Static shared memory: `5440 + 8424 + 8424 + 128 + 1024 + 2040` = 25,480 B
// (`24.88 KB < 48 KB`), supporting `l_aux <= 7` (`max_am_fitting(0)`).
__global__ __launch_bounds__(kSchwarzBlockThreads) void gpu_aux_schwarz_diag_kernel(
    const GpuAuxShellEntry* __restrict__ aux_shells,
    int naux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    GpuMathTablesView tables,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_aux_norms_out)
{
    __shared__ double s_R[680];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[16];
    __shared__ double s_thread_max[kSchwarzBlockThreads];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(7, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int zero4[4] = {0, 0, 0, 0};
    const double pq_zero[3] = {0.0, 0.0, 0.0};

    for (int p = static_cast<int>(blockIdx.x);
         p < naux_shells;
         p += static_cast<int>(gridDim.x)) {
        const GpuAuxShellEntry sp = aux_shells[p];
        if (sp.nprim_pairs <= 0) {
            if (threadIdx.x == 0) {
                d_aux_norms_out[p] = 0.0;
            }
            __syncthreads();
            continue;
        }

        const int lp = sp.l;
        const int ncp = gpu_ncart(lp);
        const int ncart2 = ncp * ncp;
        for (int k = static_cast<int>(threadIdx.x); k < ncart2; k += kSchwarzBlockThreads) {
            cart0[k] = 0.0;
        }
        __syncthreads();

        const int L = 2 * lp;
        const GpuRysPreparedPair* pp = aux_prims + sp.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = pp[ib];
            for (int ax = static_cast<int>(threadIdx.x); ax < 3; ax += kSchwarzBlockThreads) {
                build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < sp.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = pp[ik];
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, /*T=*/0.0, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                for (int ax = static_cast<int>(threadIdx.x); ax < 3; ax += kSchwarzBlockThreads) {
                    build_gen_hermite_e_axis_device(lp, 0, kp.half_inv, 0.0, 0.0, s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq_zero, s_R);

                accumulate_general_4c_single_deriv_cart_block_device(
                    lp, 0, lp, 0, zero4, zero4, zero4,
                    bp.two_alpha_a, 0.0, kp.two_alpha_a, 0.0,
                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
            }
        }

        const auto mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const double* ao = block_transform_2axis_scaled_device(
            lp, lp, mp, mp, 1.0, *tables.fused_xform, cart0, cart1);

        const int dim_p = sp.dim_out;
        double local_max = 0.0;
        for (int m = static_cast<int>(threadIdx.x); m < dim_p; m += kSchwarzBlockThreads) {
            const double v = std::abs(ao[static_cast<std::size_t>(m) * dim_p + m]);
            if (!std::isfinite(v) || v > local_max) {
                local_max = v;
            }
        }
        const double max_diag = reduce_block_max_diag_device(local_max, s_thread_max);
        if (threadIdx.x == 0) {
            d_aux_norms_out[p] = gpu_upper_sqrt_d(max_diag);
        }
        __syncthreads();
    }
}

}  // namespace

void run_pair_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller)
{
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::logic_error(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }

    ::libaoint::detail::GpuKernelTerm rsh_storage[2]{};
    const ::libaoint::detail::GpuKernelTerm* terms = nullptr;
    const int nterms =
        extract_unprescaled_schwarz_kernel_terms(ev, rsh_storage, terms, caller);

    const int limit = max_am(0);
    if (!basis.empty() && basis.max_l() > limit) {
        throw lmax_exceeded(
            "4eri",
            static_cast<std::size_t>(limit + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int nsh = basis.nshells();
    const std::size_t npairs =
        checked_mul_size(static_cast<std::size_t>(nsh),
                         static_cast<std::size_t>(nsh) + 1u,
                         caller) / 2u;
    if (npairs > 0 && out_or_d_out == nullptr) {
        throw std::invalid_argument(
            std::string(caller) + ": null output buffer");
    }
    if (npairs == 0) return;

    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (nterms <= 0 || terms == nullptr) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, npairs * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, npairs, 0.0);
        }
        return;
    }

    const bool gaussian_shg =
        (ev.solid_harmonics_ordering() != SHGShellOrdering_Standard);
    const CartesianShellNormalization cart_norm = ev.cartesian_shell_normalization();
    const auto& shells = basis.shells();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();

    std::vector<GpuShellData> h_shells(static_cast<std::size_t>(nsh));
    for (int s = 0; s < nsh; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const Shell& sh = shells[su];
        const int l = sh.contr[0].l;
        const bool pure = sh.contr[0].pure;
        const GpuAxisMode mode =
            to_gpu_axis_mode(l, pure, cart_norm, gaussian_shg);
        GpuShellData gs{};
        gs.l = l;
        gs.bf_offset = static_cast<int>(shell2bf[su]);
        gs.dim_out = gpu_axis_output_dim(l, mode);
        gs.atom = (su < shell2atom.size()) ? shell2atom[su] : -1;
        gs.axis_mode = static_cast<std::uint8_t>(mode);
        gs.center[0] = sh.O[0];
        gs.center[1] = sh.O[1];
        gs.center[2] = sh.O[2];
        h_shells[su] = gs;
    }

    std::vector<GpuSchwarzPairTask> h_tasks;
    std::vector<GpuRysPreparedPair> h_prim_pairs;
    build_unpruned_pair_schwarz_host_inputs(basis, h_tasks, h_prim_pairs);

    if (h_prim_pairs.empty()) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, npairs * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, npairs, 0.0);
        }
        return;
    }

    const int max_l = std::max(0, basis.max_l());
    const std::size_t max_nc = static_cast<std::size_t>(gpu_ncart(max_l));
    const std::size_t max_nc2 = max_nc * max_nc;
    const std::size_t y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * max_l)) * max_nc2;
    const std::size_t cart_stride = max_nc2 * max_nc2;
    const unsigned int blocks = choose_bounded_blocks(
        npairs, ws_impl.multi_processor_count, y_stride + 2u * cart_stride);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    GpuShellData* d_shells = scope.alloc<GpuShellData>(h_shells.size());
    GpuSchwarzPairTask* d_tasks = scope.alloc<GpuSchwarzPairTask>(h_tasks.size());
    GpuRysPreparedPair* d_prims = scope.alloc<GpuRysPreparedPair>(h_prim_pairs.size());
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_shells,
        h_shells.data(),
        h_shells.size() * sizeof(GpuShellData),
        cudaMemcpyHostToDevice,
        stream));
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_tasks,
        h_tasks.data(),
        h_tasks.size() * sizeof(GpuSchwarzPairTask),
        cudaMemcpyHostToDevice,
        stream));
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_prims,
        h_prim_pairs.data(),
        h_prim_pairs.size() * sizeof(GpuRysPreparedPair),
        cudaMemcpyHostToDevice,
        stream));
    ws_impl.d_kernel_terms.upload(terms, static_cast<std::size_t>(nterms), stream);

    double* d_y_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * y_stride);
    double* d_cart_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * cart_stride);
    double* d_xform_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * cart_stride);

    double* d_dst = out_is_device ? out_or_d_out : scope.alloc<double>(npairs);

    gpu_pair_schwarz_diag_kernel<<<blocks, kSchwarzBlockThreads, 0, stream>>>(
        d_tasks,
        npairs,
        d_shells,
        d_prims,
        ws_impl.d_kernel_terms.data(),
        nterms,
        *ws_impl.tables,
        d_y_scr, y_stride,
        d_cart_scr, cart_stride,
        d_xform_scr,
        d_dst);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!out_is_device) {
        scope.copy_d2h(out_or_d_out, d_dst, npairs);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t idx = 0; idx < npairs; ++idx) {
            if (!std::isfinite(out_or_d_out[idx])) {
                throw std::overflow_error(
                    std::string(caller) + ": diagonal self-bound overflowed");
            }
        }
    }
}

void run_aux_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller)
{
    const BraKet bk = ev.braket();
    if (bk != BraKet::xs_xs && bk != BraKet::xs_xx && bk != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) +
            ": requires BraKet::xs_xs, BraKet::xs_xx, or BraKet::xx_xs");
    }
    if (bk == BraKet::xs_xs && !ev.bra_basis().same_shells(ev.ket_basis())) {
        throw std::logic_error(
            std::string(caller) +
            ": BraKet::xs_xs requires matching bra_basis and ket_basis");
    }

    const BasisContext& aux_basis =
        (bk == BraKet::xx_xs) ? ev.ket_basis() : ev.bra_basis();

    ::libaoint::detail::GpuKernelTerm rsh_storage[2]{};
    const ::libaoint::detail::GpuKernelTerm* terms = nullptr;
    const int nterms =
        extract_unprescaled_schwarz_kernel_terms(ev, rsh_storage, terms, caller);

    const int fit_limit = max_am_fitting(0);
    if (!aux_basis.empty() && aux_basis.max_l() > fit_limit) {
        throw lmax_exceeded(
            "2eri",
            static_cast<std::size_t>(fit_limit + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }

    const std::size_t naux_sh = static_cast<std::size_t>(aux_basis.nshells());
    if (naux_sh > 0 && out_or_d_out == nullptr) {
        throw std::invalid_argument(
            std::string(caller) + ": null output buffer");
    }
    if (naux_sh == 0) return;

    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (nterms <= 0 || terms == nullptr) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, naux_sh * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, naux_sh, 0.0);
        }
        return;
    }

    ws_impl.aux_cache_b.prepare(
        aux_basis,
        /*precision=*/0.0,
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);
    ws_impl.d_kernel_terms.upload(terms, static_cast<std::size_t>(nterms), stream);

    const int max_lp = std::max(0, ws_impl.aux_cache_b.max_l);
    const std::size_t max_nc = static_cast<std::size_t>(gpu_ncart(max_lp));
    const std::size_t y_stride =
        static_cast<std::size_t>(gpu_num_hermite(max_lp)) * max_nc;
    const std::size_t cart_stride = max_nc * max_nc;
    const unsigned int blocks = choose_bounded_blocks(
        naux_sh, ws_impl.multi_processor_count, y_stride + 2u * cart_stride);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    double* d_y_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * y_stride);
    double* d_cart_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * cart_stride);
    double* d_xform_scr = scope.alloc<double>(static_cast<std::size_t>(blocks) * cart_stride);

    double* d_dst = out_is_device ? out_or_d_out : scope.alloc<double>(naux_sh);

    gpu_aux_schwarz_diag_kernel<<<blocks, kSchwarzBlockThreads, 0, stream>>>(
        ws_impl.aux_cache_b.d_shells.data(),
        static_cast<int>(naux_sh),
        ws_impl.aux_cache_b.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(),
        nterms,
        *ws_impl.tables,
        d_y_scr, y_stride,
        d_cart_scr, cart_stride,
        d_xform_scr,
        d_dst);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!out_is_device) {
        scope.copy_d2h(out_or_d_out, d_dst, naux_sh);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t p = 0; p < naux_sh; ++p) {
            if (!std::isfinite(out_or_d_out[p])) {
                throw std::overflow_error(
                    std::string(caller) + ": auxiliary diagonal self-bound overflowed");
            }
        }
    }
}

namespace {

void compute_auto_d0_pair_schwarz_norms_gpu(
    int device_id,
    int sm_count,
    cudaStream_t stream,
    const GpuMathTablesView* tables_opt,
    const BasisContext& basis,
    const std::vector<GpuShellData>& h_shells,
    const ::libaoint::detail::GpuKernelTerm* terms,
    std::size_t nterms,
    std::vector<double>& out_tri_norms)
{
    const char* const kCaller = "libaoint::gpu::compute_auto_d0_pair_schwarz_norms_gpu";
    if (!basis.empty() && basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }
    const int nsh = basis.nshells();
    if (h_shells.size() != static_cast<std::size_t>(std::max(0, nsh))) {
        throw std::invalid_argument(std::string(kCaller) + ": h_shells size mismatch");
    }
    if (nterms > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(std::string(kCaller) + ": too many kernel terms");
    }
    const auto nsh_u = static_cast<std::size_t>(std::max(0, nsh));
    const std::size_t npairs =
        (nsh_u % 2u == 0u)
            ? checked_mul_size(nsh_u / 2u, nsh_u + 1u, kCaller)
            : checked_mul_size(nsh_u, (nsh_u + 1u) / 2u, kCaller);
    out_tri_norms.assign(npairs, 0.0);
    if (npairs == 0 || nterms == 0 || terms == nullptr) return;

    std::vector<GpuSchwarzPairTask> h_tasks;
    std::vector<GpuRysPreparedPair> h_prim_pairs;
    build_unpruned_pair_schwarz_host_inputs(basis, h_tasks, h_prim_pairs);
    if (h_prim_pairs.empty()) return;

    ScopedCudaDevice dev_guard(device_id);
    std::shared_ptr<const GpuMathTablesView> tables_holder;
    const GpuMathTablesView* tables_ptr = tables_opt;
    if (tables_ptr == nullptr) {
        tables_holder = acquire_device_math_tables(device_id);
        tables_ptr = tables_holder.get();
    }

    const int max_l = std::max(0, basis.max_l());
    const std::size_t max_nc = static_cast<std::size_t>(gpu_ncart(max_l));
    const std::size_t max_nc2 = max_nc * max_nc;
    const std::size_t y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * max_l)) * max_nc2;
    const std::size_t cart_stride = max_nc2 * max_nc2;
    const unsigned int blocks = choose_bounded_blocks(
        npairs, sm_count, y_stride + 2u * cart_stride);

    DeviceBuffer<GpuShellData> d_shells(device_id);
    DeviceBuffer<GpuSchwarzPairTask> d_tasks(device_id);
    DeviceBuffer<GpuRysPreparedPair> d_prims(device_id);
    DeviceBuffer<::libaoint::detail::GpuKernelTerm> d_terms(device_id);
    DeviceBuffer<double> d_y(device_id);
    DeviceBuffer<double> d_cart0(device_id);
    DeviceBuffer<double> d_cart1(device_id);
    DeviceBuffer<double> d_out(device_id);

    d_shells.upload(h_shells.data(), h_shells.size(), stream);
    d_tasks.upload(h_tasks.data(), h_tasks.size(), stream);
    d_prims.upload(h_prim_pairs.data(), h_prim_pairs.size(), stream);
    d_terms.upload(terms, nterms, stream);
    d_y.ensure(static_cast<std::size_t>(blocks) * y_stride, stream);
    d_cart0.ensure(static_cast<std::size_t>(blocks) * cart_stride, stream);
    d_cart1.ensure(static_cast<std::size_t>(blocks) * cart_stride, stream);
    d_out.ensure(npairs, stream);

    gpu_pair_schwarz_diag_kernel<<<blocks, kSchwarzBlockThreads, 0, stream>>>(
        d_tasks.data(),
        npairs,
        d_shells.data(),
        d_prims.data(),
        d_terms.data(),
        static_cast<int>(nterms),
        *tables_ptr,
        d_y.data(),
        y_stride,
        d_cart0.data(),
        cart_stride,
        d_cart1.data(),
        d_out.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    d_out.download(out_tri_norms.data(), npairs, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (const double v : out_tri_norms) {
        if (!std::isfinite(v)) {
            throw std::overflow_error(
                "libaoint::gpu::DeviceBasisCache: diagonal self-bound overflowed");
        }
    }
}

}  // namespace

AutoPairSchwarz eval_auto_pair_schwarz(const AutoPairSchwarzRequest& req)
{
    const BasisContext& basis = *req.basis;
    AutoPairSchwarz out;
    if (req.max_deriv_order == 0 && (basis.empty() || basis.max_l() <= max_am(0))) {
        ::libaoint::detail::GpuKernelTerm rsh_terms[2]{};
        const ::libaoint::detail::GpuKernelTerm* terms = req.general_terms;
        std::size_t nterms = req.general_nterms;
        if (req.general_ev == nullptr) {
            nterms = static_cast<std::size_t>(rsh_kernel_terms(req.rsh, rsh_terms));
            terms = (nterms > 0) ? rsh_terms : nullptr;
        }
        compute_auto_d0_pair_schwarz_norms_gpu(
            req.device_id, req.multi_processor_count, req.stream, req.tables,
            basis, *req.shells, terms, nterms, out.tri_d0_norms);
    } else if (req.general_ev != nullptr) {
        out.host_bounds = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
            *req.general_ev, basis, BasisContext(), req.max_deriv_order);
    } else {
        out.host_bounds = build_auto_4c_rsh_schwarz_bounds(
            basis, req.rsh, req.max_deriv_order, req.cart_norm, req.shg_order, out.pair_scale);
    }
    return out;
}

}  // namespace libaoint::gpu::detail


namespace libaoint::gpu {

void compute_pair_schwarz_norms(
    const Evaluator& ev,
    double* pair_norms_out,
    Workspace& ws)
{
    detail::run_pair_schwarz_norms_gpu(
        ev, pair_norms_out, /*out_is_device=*/false, ws,
        "libaoint::gpu::compute_pair_schwarz_norms");
}

void compute_aux_schwarz_norms(
    const Evaluator& ev,
    double* aux_norms_out,
    Workspace& ws)
{
    detail::run_aux_schwarz_norms_gpu(
        ev, aux_norms_out, /*out_is_device=*/false, ws,
        "libaoint::gpu::compute_aux_schwarz_norms");
}

}  // namespace libaoint::gpu
