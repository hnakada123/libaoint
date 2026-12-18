// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU evaluators, density/MO contractions, nuclear derivative
// contractions, skeleton response builders, and 2-/4-index AO->MO transforms
// for all general isotropic two-body operators (`delta`, `cgtg`,
// `cgtg_x_coulomb`, `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`, and
// arbitrary multi-term `GpuKernelTerm` expansions) across 2c, 3c, and 4c.

#include "general_2body_kernels.cuh"

#include "cphf_deriv1_kernels.cuh"
#include "libaoint/config.h"
#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kGenBlockThreads = 128;
inline constexpr std::size_t kMaxGenScratchBytes = 64u * 1024u * 1024u;  // 64 MB cap
inline constexpr std::size_t kMaxGenChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

std::size_t checked_mul_gen(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool gen_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_gen_host_finite(
    const double* buf,
    std::size_t len,
    const char* name,
    const char* caller)
{
    if (len == 0) return;
    if (buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null " + name + " buffer");
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(buf[i])) {
            throw std::invalid_argument(
                std::string(caller) + ": " + name + " contains non-finite values");
        }
    }
}

bool is_exact_symmetric_matrix_gen(const double* D, std::size_t nbf) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

void validate_gen_shell_block_norms(
    const ShellBlockNorms& dn,
    const BasisContext& basis,
    const char* caller)
{
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    if (dn.nshells != nsh ||
        dn.nbf != basis.nbf() ||
        dn.pair_max.size() != n * n ||
        dn.pair_l1.size() != n * n ||
        dn.row_max.size() != n ||
        dn.row_l1_max.size() != n) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms dimension mismatch");
    }
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

double sq_dist3_gen(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

double max_ln_coeff_gen(const Shell& s) noexcept
{
    double best = std::numeric_limits<double>::lowest();
    for (const double v : s.max_ln_coeff) best = std::max(best, v);
    return best;
}

double estimate_unit_ln_scr_gen(const Shell& s, ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    if (method != ScreeningMethod::Original) {
        const Shell& u = Shell::unit();
        return ShellPair::max_ln_scr_estimate(s, u, sq_dist3_gen(s.O, u.O), /*conservative=*/true);
    }
    if (s.alpha.empty()) return std::numeric_limits<double>::lowest();
    return max_ln_coeff_gen(s);
}

double estimate_pair_ln_scr_gen(const Shell& s1, const Shell& s2, ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    const double ab2 = sq_dist3_gen(s1.O, s2.O);
    if (method != ScreeningMethod::Original) {
        return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/true);
    }
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return std::numeric_limits<double>::lowest();
    if (n1 == 1 && n2 == 1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        if (ab2 == 0.0) return c1 + c2;
        const double a1 = s1.alpha[0];
        const double a2 = s2.alpha[0];
        return -a1 * a2 / (a1 + a2) * ab2 + c1 + c2;
    }
    if (ab2 == 0.0) return max_ln_coeff_gen(s1) + max_ln_coeff_gen(s2);
    return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/false);
}

constexpr bool pass_ln_pair_gen(double bra_est, double ket_est, double ln_cut) noexcept
{
    return bra_est >= ln_cut && ket_est >= ln_cut && (bra_est + ket_est > ln_cut);
}

// Extracts and uploads general kernel terms to `ws_impl.d_kernel_terms`.
// Also accepts RSH evaluators by converting them into 1-2 `GpuKernelTerm`s when
// called from unified device helpers!
template <typename WsImplT>
int upload_evaluator_kernel_terms(
    const Evaluator& ev,
    WsImplT& ws_impl,
    bool& definite_sign_out,
    const char* caller)
{
    const ::libaoint::detail::GpuKernelTerm* terms = nullptr;
    std::size_t nterms = 0;
    if (::libaoint::detail::try_get_two_body_kernel_terms(
            ev, terms, nterms, definite_sign_out)) {
        if (nterms == 0) return 0;
        if (nterms > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(std::string(caller) + ": too many kernel terms");
        }
        ws_impl.d_kernel_terms.upload(terms, nterms, ws_impl.stream);
        return static_cast<int>(nterms);
    }

    double full_s = 0.0, erf_s = 0.0, omega = 0.0;
    if (ev.try_get_rsh_params(full_s, erf_s, omega)) {
        const GpuRshParams rsh = GpuRshParams::from_scales(full_s, erf_s, omega);
        const double s0 = rsh.full_scale;
        const double sinf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
        definite_sign_out = (s0 >= 0.0 && sinf >= 0.0) || (s0 <= 0.0 && sinf <= 0.0);
        ::libaoint::detail::GpuKernelTerm local_terms[2]{};
        int nt = 0;
        if (rsh.has_full) {
            local_terms[nt++] = {
                ::libaoint::detail::GpuKernelKind::coulomb, rsh.full_scale, 0.0};
        }
        if (rsh.has_lr) {
            local_terms[nt++] = {
                ::libaoint::detail::GpuKernelKind::erf_coulomb,
                rsh.erf_scale,
                std::sqrt(rsh.omega2)};
        }
        if (nt > 0) {
            ws_impl.d_kernel_terms.upload(local_terms, static_cast<std::size_t>(nt), ws_impl.stream);
        }
        return nt;
    }

    throw unsupported_operation(
        std::string(caller) + ": unsupported operator for two-body GPU driver");
}

unsigned int choose_bounded_blocks(
    std::size_t num_tasks,
    int sm_count,
    std::size_t per_block_doubles) noexcept
{
    if (num_tasks == 0) return 0u;
    std::size_t cap = static_cast<std::size_t>(std::max(1, 2 * sm_count));
    if (per_block_doubles > 0) {
        const std::size_t max_by_mem =
            std::max<std::size_t>(1u, kMaxGenScratchBytes / (per_block_doubles * sizeof(double)));
        cap = std::min(cap, max_by_mem);
    }
    return static_cast<unsigned int>(std::min(num_tasks, cap));
}

// Folded symmetric matrix symmetrization (`J` and symmetric-`D` `K`)
__global__ void gen_symmetrize_folded_fock_kernel(std::size_t nbf, double* __restrict__ M)
{
    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_tri) return;

    const double disc = std::sqrt(8.0 * static_cast<double>(idx) + 1.0);
    std::size_t r = static_cast<std::size_t>((disc - 1.0) * 0.5);
    while ((r + 1u) * (r + 2u) / 2u <= idx) ++r;
    while (r * (r + 1u) / 2u > idx) --r;
    const std::size_t c = idx - r * (r + 1u) / 2u;

    if (c == r) {
        M[r * nbf + r] *= 2.0;
    } else {
        const double s = M[c * nbf + r] + M[r * nbf + c];
        M[c * nbf + r] = s;
        M[r * nbf + c] = s;
    }
}

void launch_gen_symmetrize_folded(std::size_t nbf, double* d_M, cudaStream_t stream)
{
    if (nbf == 0 || d_M == nullptr) return;
    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    constexpr unsigned int kThreads = 256u;
    const unsigned int blocks =
        static_cast<unsigned int>((total_tri + kThreads - 1u) / kThreads);
    gen_symmetrize_folded_fock_kernel<<<blocks, kThreads, 0, stream>>>(nbf, d_M);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

// ===========================================================================
// SECTION 1: 2-Centre (`BraKet::xs_xs`) General Kernel CUDA Kernels & Drivers
// ===========================================================================

struct Gen2cBlockTask {
    int p = 0;
    int q = 0;
    int row_off = 0;
    int col_off = 0;
};

struct Gen2cPairTask {
    int p = 0;
    int q = 0;
};

// Static shared memory: `(680 + 1296 + 1296) * 8` = 26,176 B (`25.56 KB < 48 KB`).
__global__ void gen_2c_block_kernel(
    const Gen2cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    int deriv_order,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_bra,
    std::size_t nbf_sub_ket,
    double* __restrict__ global_y_scratch,     // [gridDim.x * 4320]
    double* __restrict__ global_ao_scratch,    // [gridDim.x * 6 * 1296]
    double* __restrict__ d_out)
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[1296];
    __shared__ double s_cart1[1296];

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 4320u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (6u * 1296u);
    const std::size_t plane_stride = nbf_sub_bra * nbf_sub_ket;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cBlockTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = bra_shells[task.p];
        const GpuAuxShellEntry sq = ket_shells[task.q];
        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * dim_q;

        if (threadIdx.x == 0) {
            eval_general_2c_pair_blocks_serial_device(
                sp.l, sq.l,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(sq.axis_mode),
                bra_prims + sp.prim_pair_offset, sp.nprim_pairs,
                ket_prims + sq.prim_pair_offset, sq.nprim_pairs,
                d_terms, nterms, deriv_order, prescale, tables,
                s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);
        }
        __syncthreads();

        auto store_plane = [&](int set_idx, int ublk_idx, double sign) {
            double* plane = d_out + static_cast<std::size_t>(set_idx) * plane_stride;
            const double* src = ao_buf + static_cast<std::size_t>(ublk_idx) * ao_sz;
            for (std::size_t k = threadIdx.x; k < ao_sz; k += blockDim.x) {
                const std::size_t r = static_cast<std::size_t>(task.row_off) + (k / dim_q);
                const std::size_t c = static_cast<std::size_t>(task.col_off) + (k % dim_q);
                plane[r * nbf_sub_ket + c] = sign * src[k];
            }
        };

        if (deriv_order == 0) {
            store_plane(0, 0, 1.0);
        } else if (deriv_order == 1) {
            for (int ax = 0; ax < 3; ++ax) {
                store_plane(ax, ax, 1.0);
                store_plane(3 + ax, ax, -1.0);
            }
        } else {
            // 21 sets: PP={0,1,2,6,7,11}, PQ={3,4,5; 8,9,10; 12,13,14} (-PP), QQ={15..20} (+PP)
            const int pp_sets[6] = {0, 1, 2, 6, 7, 11};
            for (int b = 0; b < 6; ++b) {
                store_plane(pp_sets[b], b, 1.0);
                store_plane(15 + b, b, 1.0);
            }
            store_plane(3, 0, -1.0);
            store_plane(4, 1, -1.0);
            store_plane(5, 2, -1.0);
            store_plane(8, 1, -1.0);
            store_plane(9, 3, -1.0);
            store_plane(10, 4, -1.0);
            store_plane(12, 2, -1.0);
            store_plane(13, 4, -1.0);
            store_plane(14, 5, -1.0);
        }
        __syncthreads();
    }
}

// Static shared memory: `(680 + 784 + 784) * 8` = 17,984 B (`17.56 KB < 48 KB`).
__global__ void gen_2c_deriv1_contract_kernel(
    const Gen2cPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ d_D_aux,
    std::size_t naux,
    int natoms,
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_grad)
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[784];
    __shared__ double s_cart1[784];

    if (threadIdx.x != 0) return;

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 3360u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (3u * 784u);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cPairTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.atom == sq.atom) continue;

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * dim_q;

        eval_general_2c_pair_blocks_serial_device(
            sp.l, sq.l,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
            prims + sp.prim_pair_offset, sp.nprim_pairs,
            prims + sq.prim_pair_offset, sq.nprim_pairs,
            d_terms, nterms, /*deriv_order=*/1, prescale, tables,
            s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        double gp[3]{0.0, 0.0, 0.0};
        for (int a = 0; a < dim_p; ++a) {
            const std::size_t P = off_p + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_q; ++b) {
                const std::size_t Q = off_q + static_cast<std::size_t>(b);
                const double w =
                    (task.p == task.q)
                        ? d_D_aux[P * naux + Q]
                        : (d_D_aux[P * naux + Q] + d_D_aux[Q * naux + P]);
                const std::size_t k = static_cast<std::size_t>(a * dim_q + b);
                gp[0] = std::fma(w, ao_buf[0 * ao_sz + k], gp[0]);
                gp[1] = std::fma(w, ao_buf[1 * ao_sz + k], gp[1]);
                gp[2] = std::fma(w, ao_buf[2 * ao_sz + k], gp[2]);
            }
        }
        if (sp.atom >= 0 && sp.atom < natoms) {
            for (int ax = 0; ax < 3; ++ax) {
                gpu_atomic_add_f64(d_grad + 3 * sp.atom + ax, gp[ax]);
            }
        }
        if (sq.atom >= 0 && sq.atom < natoms) {
            for (int ax = 0; ax < 3; ++ax) {
                gpu_atomic_add_f64(d_grad + 3 * sq.atom + ax, -gp[ax]);
            }
        }
    }
}

// Static shared memory: `(455 + 441 + 441) * 8` = 10,696 B (`10.45 KB < 48 KB`).
__global__ void gen_2c_deriv2_contract_kernel(
    const Gen2cPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ d_D_aux,
    std::size_t naux,
    int natoms,
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_hess)
{
    __shared__ double s_R[455];
    __shared__ double s_cart0[441];
    __shared__ double s_cart1[441];

    if (threadIdx.x != 0) return;

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 2520u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (6u * 441u);
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cPairTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.atom == sq.atom) continue;

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * dim_q;

        eval_general_2c_pair_blocks_serial_device(
            sp.l, sq.l,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
            prims + sp.prim_pair_offset, sp.nprim_pairs,
            prims + sq.prim_pair_offset, sq.nprim_pairs,
            d_terms, nterms, /*deriv_order=*/2, prescale, tables,
            s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        double h6[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int a = 0; a < dim_p; ++a) {
            const std::size_t P = off_p + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_q; ++b) {
                const std::size_t Q = off_q + static_cast<std::size_t>(b);
                const double w =
                    (task.p == task.q)
                        ? d_D_aux[P * naux + Q]
                        : (d_D_aux[P * naux + Q] + d_D_aux[Q * naux + P]);
                const std::size_t k = static_cast<std::size_t>(a * dim_q + b);
                for (int u = 0; u < 6; ++u) {
                    h6[u] = std::fma(w, ao_buf[static_cast<std::size_t>(u) * ao_sz + k], h6[u]);
                }
            }
        }

        const double h3x3[3][3] = {
            {h6[0], h6[1], h6[2]},
            {h6[1], h6[3], h6[4]},
            {h6[2], h6[4], h6[5]},
        };
        auto add_block = [&](int a1, int a2, double sign) {
            if (a1 < 0 || a1 >= natoms || a2 < 0 || a2 >= natoms) return;
            for (int i = 0; i < 3; ++i) {
                double* row =
                    d_hess + (3u * static_cast<std::size_t>(a1) + static_cast<std::size_t>(i)) *
                                 ncoords +
                    3u * static_cast<std::size_t>(a2);
                for (int j = 0; j < 3; ++j) {
                    gpu_atomic_add_f64(row + j, sign * h3x3[i][j]);
                }
            }
        };
        add_block(sp.atom, sp.atom, 1.0);
        add_block(sq.atom, sq.atom, 1.0);
        add_block(sp.atom, sq.atom, -1.0);
        add_block(sq.atom, sp.atom, -1.0);
    }
}

__global__ void gen_2c_deriv1_to_aux_kernel(
    const Gen2cPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ d_c_aux,
    std::size_t naux,
    std::size_t coord_begin,
    std::size_t coord_end,
    int natoms,
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_w_out)
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[784];
    __shared__ double s_cart1[784];

    if (threadIdx.x != 0) return;

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 3360u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (3u * 784u);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cPairTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.atom == sq.atom) continue;

        bool any_active = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (sp.atom >= 0 && sp.atom < natoms) {
                const auto xp = static_cast<std::size_t>(3 * sp.atom + ax);
                if (xp >= coord_begin && xp < coord_end) any_active = true;
            }
            if (sq.atom >= 0 && sq.atom < natoms) {
                const auto xq = static_cast<std::size_t>(3 * sq.atom + ax);
                if (xq >= coord_begin && xq < coord_end) any_active = true;
            }
        }
        if (!any_active) continue;

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * dim_q;

        eval_general_2c_pair_blocks_serial_device(
            sp.l, sq.l,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
            prims + sp.prim_pair_offset, sp.nprim_pairs,
            prims + sq.prim_pair_offset, sq.nprim_pairs,
            d_terms, nterms, /*deriv_order=*/1, prescale, tables,
            s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        for (int ax = 0; ax < 3; ++ax) {
            const double* blk = ao_buf + static_cast<std::size_t>(ax) * ao_sz;
            const bool act_p =
                (sp.atom >= 0 && sp.atom < natoms &&
                 static_cast<std::size_t>(3 * sp.atom + ax) >= coord_begin &&
                 static_cast<std::size_t>(3 * sp.atom + ax) < coord_end);
            const bool act_q =
                (sq.atom >= 0 && sq.atom < natoms &&
                 static_cast<std::size_t>(3 * sq.atom + ax) >= coord_begin &&
                 static_cast<std::size_t>(3 * sq.atom + ax) < coord_end);
            if (!act_p && !act_q) continue;

            double* row_xp =
                act_p ? (d_w_out +
                         (static_cast<std::size_t>(3 * sp.atom + ax) - coord_begin) * naux)
                      : nullptr;
            double* row_xq =
                act_q ? (d_w_out +
                         (static_cast<std::size_t>(3 * sq.atom + ax) - coord_begin) * naux)
                      : nullptr;

            for (int a = 0; a < dim_p; ++a) {
                const std::size_t P = off_p + static_cast<std::size_t>(a);
                const double cp = d_c_aux[P];
                double acc_p = 0.0;
                for (int b = 0; b < dim_q; ++b) {
                    const std::size_t Q = off_q + static_cast<std::size_t>(b);
                    const double v = blk[a * dim_q + b];
                    acc_p = std::fma(v, d_c_aux[Q], acc_p);
                    if (task.p != task.q && cp != 0.0) {
                        if (row_xp != nullptr) gpu_atomic_add_f64(row_xp + Q, v * cp);
                        if (row_xq != nullptr) gpu_atomic_add_f64(row_xq + Q, -v * cp);
                    }
                }
                if (acc_p != 0.0) {
                    if (row_xp != nullptr) gpu_atomic_add_f64(row_xp + P, acc_p);
                    if (row_xq != nullptr) gpu_atomic_add_f64(row_xq + P, -acc_p);
                }
            }
        }
    }
}

}  // namespace

void general_compute2c_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error("libaoint::gpu::compute2c_block: requires BraKet::xs_xs");
    }
    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(
            "libaoint::gpu::compute2c_block: requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::compute2c_block: cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (bra_sh_begin < 0 || bra_sh_end < bra_sh_begin || bra_sh_end > bra_basis.nshells() ||
        ket_sh_begin < 0 || ket_sh_end < ket_sh_begin || ket_sh_end > ket_basis.nshells()) {
        throw std::out_of_range("libaoint::gpu::compute2c_block: shell slice out of range");
    }

    const int fit_lim = max_am_fitting(d_ord);
    if (bra_basis.max_l() > fit_lim || ket_basis.max_l() > fit_lim) {
        const std::string task = (d_ord == 0) ? "2eri" : ("2eri" + std::to_string(d_ord));
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(fit_lim + 1),
            static_cast<std::size_t>(std::max(bra_basis.max_l(), ket_basis.max_l())));
    }

    const std::size_t nsets = ev.nshellsets();
    const std::size_t nbf_sub_bra = bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket = ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t plane_elems =
        checked_mul_gen(nbf_sub_bra, nbf_sub_ket, "libaoint::gpu::compute2c_block");
    const std::size_t total_elems =
        checked_mul_gen(nsets, plane_elems, "libaoint::gpu::compute2c_block");
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument("libaoint::gpu::compute2c_block: null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::compute2c_block");
    if (ev.is_zero_operator() || nterms == 0) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    const bool same_basis = bra_basis.same_shells(ket_basis);
    ws_impl.aux_cache_a.prepare(
        bra_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ket_cache = same_basis ? ws_impl.aux_cache_a : ws_impl.aux_cache_b;
    if (!same_basis) {
        ket_cache.prepare(
            ket_basis, (d_ord == 0) ? ev.precision() : 0.0,
            ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    if (sb == nullptr && d_ord == 0 && eff_cutoff > 0.0 && same_basis && definite_sign) {
        auto_sb = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
            ev, BasisContext(), bra_basis, 0);
        sb = auto_sb.get();
    }

    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (sb == nullptr) && (eff_cutoff > 0.0) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    std::vector<double> bra_ln;
    std::vector<double> ket_ln;
    if (use_ln_scr) {
        bra_ln.resize(static_cast<std::size_t>(bra_sh_end - bra_sh_begin));
        for (int p = bra_sh_begin; p < bra_sh_end; ++p) {
            bra_ln[static_cast<std::size_t>(p - bra_sh_begin)] =
                estimate_unit_ln_scr_gen(bra_basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
        ket_ln.resize(static_cast<std::size_t>(ket_sh_end - ket_sh_begin));
        for (int q = ket_sh_begin; q < ket_sh_end; ++q) {
            ket_ln[static_cast<std::size_t>(q - ket_sh_begin)] =
                estimate_unit_ln_scr_gen(ket_basis.shells()[static_cast<std::size_t>(q)], scr_method);
        }
    }

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t ket_bf0 =
        (ket_sh_begin < ket_sh_end) ? k_sh2bf[static_cast<std::size_t>(ket_sh_begin)] : 0u;

    auto run_bra_chunk = [&](int b0, int b1, double* d_target, std::size_t sub_bra_nbf) {
        const std::size_t sub_plane = sub_bra_nbf * nbf_sub_ket;
        const std::size_t sub_tot = nsets * sub_plane;
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_target, 0, sub_tot * sizeof(double), stream));

        const std::size_t bra_bf0 = b_sh2bf[static_cast<std::size_t>(b0)];
        std::vector<Gen2cBlockTask> tasks;
        tasks.reserve(static_cast<std::size_t>(b1 - b0) *
                      static_cast<std::size_t>(ket_sh_end - ket_sh_begin));

        for (int p = b0; p < b1; ++p) {
            for (int q = ket_sh_begin; q < ket_sh_end; ++q) {
                if (eff_cutoff > 0.0) {
                    if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                        const double bnd = sb->aux_pair_bound_d0(p, q) * abs_ps;
                        if (bnd < eff_cutoff) continue;
                    } else if (use_ln_scr) {
                        if (!pass_ln_pair_gen(
                                bra_ln[static_cast<std::size_t>(p - bra_sh_begin)],
                                ket_ln[static_cast<std::size_t>(q - ket_sh_begin)],
                                ln_cut)) {
                            continue;
                        }
                    }
                }
                if (d_ord == 1 && same_basis && p == q) continue;
                Gen2cBlockTask t{};
                t.p = p;
                t.q = q;
                t.row_off = static_cast<int>(b_sh2bf[static_cast<std::size_t>(p)] - bra_bf0);
                t.col_off = static_cast<int>(k_sh2bf[static_cast<std::size_t>(q)] - ket_bf0);
                tasks.push_back(t);
            }
        }
        if (tasks.empty()) return;

        DeviceBuffer<Gen2cBlockTask> d_t(ws_impl.device_id);
        d_t.upload(tasks.data(), tasks.size(), stream);

        const unsigned int blocks =
            choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 4320u + 6u * 1296u);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 4320u);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 6u * 1296u);

        gen_2c_block_kernel<<<blocks, 64u, 0, stream>>>(
            d_t.data(), static_cast<int>(tasks.size()),
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ket_cache.d_shells.data(),
            ket_cache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            d_ord, ev.prescaled_by(), *ws_impl.tables,
            sub_bra_nbf, nbf_sub_ket,
            ws_impl.d_block_vrr_scratch.data(),
            ws_impl.d_block_cart_scratch.data(),
            d_target);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        if (!out_is_device) {
            // Keep `d_t` alive until stream finishes before `d_t` destructor!
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            // Ensure local `d_t` is consumed before destruction on async device path!
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    };

    if (out_is_device) {
        run_bra_chunk(bra_sh_begin, bra_sh_end, out_or_d_out, nbf_sub_bra);
        return;
    }

    if (total_elems <= kMaxGenChunkDoubles) {
        ws_impl.d_df_out.ensure(total_elems);
        run_bra_chunk(bra_sh_begin, bra_sh_end, ws_impl.d_df_out.data(), nbf_sub_bra);
        ws_impl.d_df_out.download(out_or_d_out, total_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    int b0 = bra_sh_begin;
    std::size_t row_cursor = 0;
    while (b0 < bra_sh_end) {
        int b1 = b0;
        std::size_t sub_rows = 0;
        while (b1 < bra_sh_end) {
            const std::size_t sh_sz = bra_basis.shell_size(b1);
            if (b1 > b0 && nsets * (sub_rows + sh_sz) * nbf_sub_ket > kMaxGenChunkDoubles) {
                break;
            }
            sub_rows += sh_sz;
            ++b1;
        }
        const std::size_t sub_plane = sub_rows * nbf_sub_ket;
        const std::size_t sub_tot = nsets * sub_plane;
        ws_impl.d_df_out.ensure(sub_tot);
        run_bra_chunk(b0, b1, ws_impl.d_df_out.data(), sub_rows);

        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * plane_elems + row_cursor * nbf_sub_ket,
                ws_impl.d_df_out.data() + s * sub_plane,
                sub_plane * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        row_cursor += sub_rows;
        b0 = b1;
    }
}

void general_contract_2c_deriv1_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error("libaoint::gpu::contract_2c_deriv1: requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error("libaoint::gpu::contract_2c_deriv1: requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1: bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv1: cutoff must be finite");
    }
    if (basis.max_l() > max_am_fitting(1)) {
        throw lmax_exceeded(
            "2eri1",
            static_cast<std::size_t>(max_am_fitting(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t naux = basis.nbf();
    const std::size_t mat_elems =
        checked_mul_gen(naux, naux, "libaoint::gpu::contract_2c_deriv1");
    if (ncoords > 0 && grad_out == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv1: null grad_out buffer");
    }
    if (mat_elems > 0 && D_aux == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv1: null D_aux buffer");
    }
    if (gen_buffers_overlap(D_aux, mat_elems, grad_out, ncoords)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1: D_aux and grad_out overlap");
    }
    validate_gen_host_finite(D_aux, mat_elems, "D_aux", "libaoint::gpu::contract_2c_deriv1");

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_gen_shell_block_norms(*dn_ptr, basis, "libaoint::gpu::contract_2c_deriv1");
    } else if (naux > 0) {
        local_dn = compute_shell_block_norms(basis, D_aux);
        dn_ptr = &local_dn;
    }

    if (ncoords > 0) std::fill_n(grad_out, ncoords, 0.0);
    if (ncoords == 0 || naux == 0 || (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::contract_2c_deriv1");
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln = (ev.schwarz_bounds() == nullptr) && (eff_cutoff > 0.0) &&
                        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;
    const int nsh = basis.nshells();
    std::vector<double> sh_ln;
    if (use_ln) {
        sh_ln.resize(static_cast<std::size_t>(nsh));
        for (int p = 0; p < nsh; ++p) {
            sh_ln[static_cast<std::size_t>(p)] =
                estimate_unit_ln_scr_gen(basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
    }

    std::vector<Gen2cPairTask> tasks;
    for (int p = 0; p < nsh; ++p) {
        for (int q = 0; q < p; ++q) {
            if (basis.shell_atom(p) == basis.shell_atom(q)) continue;
            if (dn_ptr != nullptr &&
                !(dn_ptr->pair_l1[static_cast<std::size_t>(p * nsh + q)] > 0.0)) {
                continue;
            }
            if (use_ln &&
                !pass_ln_pair_gen(
                    sh_ln[static_cast<std::size_t>(p)],
                    sh_ln[static_cast<std::size_t>(q)],
                    ln_cut)) {
                continue;
            }
            tasks.push_back({p, q});
        }
    }
    if (tasks.empty()) return;

    DeviceBuffer<Gen2cPairTask> d_t(ws_impl.device_id);
    d_t.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_D.upload(D_aux, mat_elems, stream);
    ws_impl.d_grad.zero(ncoords, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 3360u);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 3u * 784u);

    gen_2c_deriv1_contract_kernel<<<blocks, 32u, 0, stream>>>(
        d_t.data(), static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        ws_impl.d_D.data(), naux, natoms,
        ws_impl.d_block_vrr_scratch.data(),
        ws_impl.d_block_cart_scratch.data(),
        ws_impl.d_grad.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_grad.download(grad_out, ncoords, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_2c_deriv2_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error("libaoint::gpu::contract_2c_deriv2: requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 2) {
        throw std::logic_error("libaoint::gpu::contract_2c_deriv2: requires deriv_order == 2");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv2: bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv2: cutoff must be finite");
    }
    if (basis.max_l() > max_am_fitting(2)) {
        throw lmax_exceeded(
            "2eri2",
            static_cast<std::size_t>(max_am_fitting(2) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t hess_elems =
        checked_mul_gen(ncoords, ncoords, "libaoint::gpu::contract_2c_deriv2");
    const std::size_t naux = basis.nbf();
    const std::size_t mat_elems =
        checked_mul_gen(naux, naux, "libaoint::gpu::contract_2c_deriv2");
    if (hess_elems > 0 && hess_out == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv2: null hess_out buffer");
    }
    if (mat_elems > 0 && D_aux == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv2: null D_aux buffer");
    }
    if (gen_buffers_overlap(D_aux, mat_elems, hess_out, hess_elems)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv2: D_aux and hess_out overlap");
    }
    validate_gen_host_finite(D_aux, mat_elems, "D_aux", "libaoint::gpu::contract_2c_deriv2");

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_gen_shell_block_norms(*dn_ptr, basis, "libaoint::gpu::contract_2c_deriv2");
    } else if (naux > 0) {
        local_dn = compute_shell_block_norms(basis, D_aux);
        dn_ptr = &local_dn;
    }

    if (hess_elems > 0) std::fill_n(hess_out, hess_elems, 0.0);
    if (hess_elems == 0 || naux == 0 || (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::contract_2c_deriv2");
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln = (ev.schwarz_bounds() == nullptr) && (eff_cutoff > 0.0) &&
                        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;
    const int nsh = basis.nshells();
    std::vector<double> sh_ln;
    if (use_ln) {
        sh_ln.resize(static_cast<std::size_t>(nsh));
        for (int p = 0; p < nsh; ++p) {
            sh_ln[static_cast<std::size_t>(p)] =
                estimate_unit_ln_scr_gen(basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
    }

    std::vector<Gen2cPairTask> tasks;
    for (int p = 0; p < nsh; ++p) {
        for (int q = 0; q < p; ++q) {
            if (basis.shell_atom(p) == basis.shell_atom(q)) continue;
            if (dn_ptr != nullptr &&
                !(dn_ptr->pair_l1[static_cast<std::size_t>(p * nsh + q)] > 0.0)) {
                continue;
            }
            if (use_ln &&
                !pass_ln_pair_gen(
                    sh_ln[static_cast<std::size_t>(p)],
                    sh_ln[static_cast<std::size_t>(q)],
                    ln_cut)) {
                continue;
            }
            tasks.push_back({p, q});
        }
    }
    if (tasks.empty()) return;

    DeviceBuffer<Gen2cPairTask> d_t(ws_impl.device_id);
    d_t.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_D.upload(D_aux, mat_elems, stream);
    ws_impl.d_hess.zero(hess_elems, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 2520u + 6u * 441u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 2520u);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 6u * 441u);

    gen_2c_deriv2_contract_kernel<<<blocks, 32u, 0, stream>>>(
        d_t.data(), static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        ws_impl.d_D.data(), naux, natoms,
        ws_impl.d_block_vrr_scratch.data(),
        ws_impl.d_block_cart_scratch.data(),
        ws_impl.d_hess.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_hess.download(hess_out, hess_elems, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_2c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_2c_deriv1_to_aux: requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(
            "libaoint::gpu::contract_2c_deriv1_to_aux: requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1_to_aux: bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1_to_aux: cutoff must be finite");
    }
    if (basis.max_l() > max_am_fitting(1)) {
        throw lmax_exceeded(
            "2eri1",
            static_cast<std::size_t>(max_am_fitting(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(
            "libaoint::gpu::contract_2c_deriv1_to_aux: coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t naux = basis.nbf();
    const std::size_t out_elems =
        checked_mul_gen(sub_nc, naux, "libaoint::gpu::contract_2c_deriv1_to_aux");
    if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_2c_deriv1_to_aux: null c_aux");
    }
    if (out_elems > 0 && w_aux_deriv_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1_to_aux: null w_aux_deriv_out");
    }
    if (gen_buffers_overlap(c_aux, naux, w_aux_deriv_out, out_elems)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2c_deriv1_to_aux: c_aux and w_aux_deriv_out overlap");
    }
    validate_gen_host_finite(c_aux, naux, "c_aux", "libaoint::gpu::contract_2c_deriv1_to_aux");

    if (out_elems > 0) std::fill_n(w_aux_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || naux == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::contract_2c_deriv1_to_aux");
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);

    const int nsh = basis.nshells();
    std::vector<Gen2cPairTask> tasks;
    for (int p = 0; p < nsh; ++p) {
        for (int q = 0; q < p; ++q) {
            if (basis.shell_atom(p) == basis.shell_atom(q)) continue;
            tasks.push_back({p, q});
        }
    }
    if (tasks.empty()) return;

    DeviceBuffer<Gen2cPairTask> d_t(ws_impl.device_id);
    d_t.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_df_out.zero(out_elems, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 3360u);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 3u * 784u);

    gen_2c_deriv1_to_aux_kernel<<<blocks, 32u, 0, stream>>>(
        d_t.data(), static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        ws_impl.d_aux_vec.data(), naux,
        coord_begin, coord_end, natoms,
        ws_impl.d_block_vrr_scratch.data(),
        ws_impl.d_block_cart_scratch.data(),
        ws_impl.d_df_out.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_df_out.download(w_aux_deriv_out, out_elems, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ===========================================================================
// SECTION 2: 4-Centre (`BraKet::xx_xx`) General Kernel CUDA Kernels & Drivers
// ===========================================================================

namespace {

struct Gen4cBlockTask {
    int bra_pair_idx = 0;
    int ket_pair_idx = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int r4 = 0;
    std::uint8_t swap_ab = 0;
    std::uint8_t swap_cd = 0;
    std::uint8_t pad[6]{};
};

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

__global__ void gen_detect_device_sym_flags_kernel(
    std::size_t ndens,
    std::size_t nbf,
    const double* __restrict__ d_D_batch,
    std::uint8_t* __restrict__ d_sym_flags)
{
    const std::size_t dm = blockIdx.x;
    if (dm >= ndens) return;
    __shared__ unsigned int s_asym;
    if (threadIdx.x == 0) s_asym = 0u;
    __syncthreads();

    const double* D = d_D_batch + dm * nbf * nbf;
    const std::size_t total = nbf * nbf;
    for (std::size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const std::size_t p = idx / nbf;
        const std::size_t q = idx % nbf;
        if (p < q && D[p * nbf + q] != D[q * nbf + p]) {
            gpu_atomic_add_u32(&s_asym, 1u);
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_sym_flags[dm] = (s_asym == 0u) ? 1u : 0u;
    }
}

__global__ void gen_compute_device_batch_l1_norms_kernel(
    int nshells,
    std::size_t nbf,
    std::size_t ndens,
    const GpuShellData* __restrict__ shells,
    const double* __restrict__ d_D_batch,
    const double* __restrict__ d_D_beta,
    double* __restrict__ d_pair_l1)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n2 = nshells * nshells;
    if (tid < n2) {
        const int i = tid / nshells;
        const int j = tid % nshells;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        double best = 0.0;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* D = d_D_batch + dm * nbf * nbf;
            double l1 = 0.0;
            for (int a = 0; a < si.dim_out; ++a) {
                const std::size_t mu = static_cast<std::size_t>(si.bf_offset + a);
                for (int b = 0; b < sj.dim_out; ++b) {
                    const std::size_t nu = static_cast<std::size_t>(sj.bf_offset + b);
                    const double v1 = std::abs(D[mu * nbf + nu]);
                    const double v2 = std::abs(D[nu * nbf + mu]);
                    l1 += (v1 > v2) ? v1 : v2;
                }
            }
            if (l1 > best) best = l1;
        }
        if (d_D_beta != nullptr) {
            double l1_b = 0.0;
            for (int a = 0; a < si.dim_out; ++a) {
                const std::size_t mu = static_cast<std::size_t>(si.bf_offset + a);
                for (int b = 0; b < sj.dim_out; ++b) {
                    const std::size_t nu = static_cast<std::size_t>(sj.bf_offset + b);
                    const double v1 = std::abs(d_D_beta[mu * nbf + nu]);
                    const double v2 = std::abs(d_D_beta[nu * nbf + mu]);
                    l1_b += (v1 > v2) ? v1 : v2;
                }
            }
            best += l1_b;
        }
        d_pair_l1[tid] = best;
    }
}

__global__ void gen_reduce_row_l1_max_kernel(
    int nshells,
    const double* __restrict__ d_pair_l1,
    double* __restrict__ d_row_l1_max,
    double* __restrict__ d_global_l1_max)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double gmax = 0.0;
        for (int i = 0; i < nshells; ++i) {
            double rmax = 0.0;
            for (int j = 0; j < nshells; ++j) {
                const double v = d_pair_l1[i * nshells + j];
                if (v > rmax) rmax = v;
            }
            d_row_l1_max[i] = rmax;
            if (rmax > gmax) gmax = rmax;
        }
        *d_global_l1_max = gmax;
    }
}

// Block-cooperative 4-axis `xl_cartesian -> GpuAxisMode` transformation (`128` threads)
__device__ void gen_transform_4c_single_axis_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);
    const int total_out = outer * dim_out * inner;

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += static_cast<int>(blockDim.x)) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += static_cast<int>(blockDim.x)) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner + in;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner], sum);
        }
        dst[idx] = scale * sum;
    }
}

__device__ const double* gen_transform_4c_4axis_scaled_block_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4] = {gpu_ncart(la), gpu_ncart(lb), gpu_ncart(lc), gpu_ncart(ld)};

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        gen_transform_4c_single_axis_block_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2] * dims[3];
        for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += static_cast<int>(blockDim.x)) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// Block-cooperative transposed 4-axis `GpuAxisMode -> xl_cartesian` (`W -> prescale * T^T W`)
__device__ void gen_transform_4c_single_axis_transpose_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_cart = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);
    const int total_cart = outer * dim_cart * inner;

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_cart; idx += static_cast<int>(blockDim.x)) {
            const int c = (idx / inner) % dim_cart;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_cart; idx += static_cast<int>(blockDim.x)) {
        dst[idx] = 0.0;
    }
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < outer * inner; idx += static_cast<int>(blockDim.x)) {
        const int o = idx / inner;
        const int in = idx % inner;
        const double* s_blk = src + o * dim_out * inner + in;
        double* d_blk = dst + o * dim_cart * inner + in;
        for (int r = 0; r < dim_out; ++r) {
            const double sv_r = scale * s_blk[r * inner];
            if (sv_r == 0.0) continue;
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            for (int p = p0; p < p1; ++p) {
                d_blk[csr.cols[p] * inner] =
                    std::fma(csr.vals[p], sv_r, d_blk[csr.cols[p] * inner]);
            }
        }
    }
}

__device__ const double* gen_transform_4c_4axis_transpose_block_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4] = {
        gpu_axis_output_dim(la, ma),
        gpu_axis_output_dim(lb, mb),
        gpu_axis_output_dim(lc, mc),
        gpu_axis_output_dim(ld, md),
    };

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        gen_transform_4c_single_axis_transpose_block_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_ncart(l);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2] * dims[3];
        for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += static_cast<int>(blockDim.x)) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// ---------------------------------------------------------------------------
// `compute4c_block` General Kernels (`d0`, `d1`, `d2`)
// Static shared memory <= 42.50 KB < 48 KB!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_block_d0_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_out)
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
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < ncart4; k += kGenBlockThreads) {
            cart0[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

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

        const double* ao = gen_transform_4c_4axis_scaled_block_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            static_cast<GpuAxisMode>(sc.axis_mode),
            static_cast<GpuAxisMode>(sd.axis_mode),
            prescale, *tables.fused_xform, cart0, cart1);

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
            const int a3 = idx % dd;
            const int t2 = idx / dd;
            const int a2 = t2 % dc;
            const int t1 = t2 / dc;
            const int a1 = t1 % db;
            const int a0 = t1 / db;

            const std::size_t o1 = static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
            const std::size_t o2 = static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
            const std::size_t o3 = static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
            const std::size_t o4 = static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
            d_out[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = ao[idx];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_block_d1_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ d_out)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(12, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart9 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* ao_d3 = xform_tmp + cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < 9 * ncart4; k += kGenBlockThreads) {
            cart9[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld + 1;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 1, lb + 1, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax],
                    s_E_bra[ax]);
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
                        lc + 1, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                        s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int pos = 0; pos < 3; ++pos) {
                    for (int ax = 0; ax < 3; ++ax) {
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;
                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart9 + (3 * pos + ax) * ncart4);
                    }
                }
            }
        }

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;
        const int out_pos_of_can[4] = {
            task.swap_ab ? 1 : 0,
            task.swap_ab ? 0 : 1,
            task.swap_cd ? 3 : 2,
            task.swap_cd ? 2 : 3,
        };

        auto scatter_ao_set = [&](int out_set, const double* ao_src) {
            double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
                const int a3 = idx % dd;
                const int t2 = idx / dd;
                const int a2 = t2 % dc;
                const int t1 = t2 / dc;
                const int a1 = t1 % db;
                const int a0 = t1 / db;

                const std::size_t o1 = static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
                const std::size_t o2 = static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
                const std::size_t o3 = static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
                const std::size_t o4 = static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
                plane[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = ao_src[idx];
            }
        };

        for (int ax = 0; ax < 3; ++ax) {
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
                ao_d3[idx] = 0.0;
            }
            __syncthreads();

            for (int pos = 0; pos < 3; ++pos) {
                const double* ao = gen_transform_4c_4axis_scaled_block_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    static_cast<GpuAxisMode>(sc.axis_mode),
                    static_cast<GpuAxisMode>(sd.axis_mode),
                    prescale, *tables.fused_xform,
                    cart9 + (3 * pos + ax) * ncart4, xform_tmp);
                scatter_ao_set(3 * out_pos_of_can[pos] + ax, ao);
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
                    ao_d3[idx] -= ao[idx];
                }
                __syncthreads();
            }
            scatter_ao_set(3 * out_pos_of_can[3] + ax, ao_d3);
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_block_d2_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 45 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 79 * cart_stride]
    double* __restrict__ d_out)
{
    __shared__ double s_R[1330];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(10, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart45 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (45u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (79u * cart_stride);
    double* ao78 = xform_tmp + cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < 45 * ncart4; k += kGenBlockThreads) {
            cart45[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld + 2;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 2, lb + 2, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax],
                    s_E_bra[ax]);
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
                        lc + 2, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                        s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                int b45 = 0;
                for (int p = 0; p < 9; ++p) {
                    for (int q = p; q < 9; ++q, ++b45) {
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        const int pos_p = p / 3, ax_p = p % 3;
                        const int pos_q = q / 3, ax_q = q % 3;
                        if (ax_p == 0) ++dx[pos_p];
                        else if (ax_p == 1) ++dy[pos_p];
                        else ++dz[pos_p];
                        if (ax_q == 0) ++dx[pos_q];
                        else if (ax_q == 1) ++dy[pos_q];
                        else ++dz[pos_q];

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart45 + b45 * ncart4);
                    }
                }
            }
        }

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;

        int b45 = 0;
        for (int p = 0; p < 9; ++p) {
            for (int q = p; q < 9; ++q, ++b45) {
                const double* ao = gen_transform_4c_4axis_scaled_block_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    static_cast<GpuAxisMode>(sc.axis_mode),
                    static_cast<GpuAxisMode>(sd.axis_mode),
                    prescale, *tables.fused_xform,
                    cart45 + b45 * ncart4, xform_tmp);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGenBlockThreads) {
                    dst[k] = ao[k];
                }
                __syncthreads();
            }
        }

        auto get_ao = [&](int c1, int c2) -> const double* {
            const int lo = (c1 < c2) ? c1 : c2;
            const int hi = (c1 < c2) ? c2 : c1;
            return ao78 + static_cast<std::size_t>(gpu_tri_index(12, lo, hi)) * ao_sz;
        };
        for (int p = 0; p < 9; ++p) {
            for (int ax2 = 0; ax2 < 3; ++ax2) {
                const int q = 9 + ax2;
                const double* s0 = get_ao(p, 0 + ax2);
                const double* s1 = get_ao(p, 3 + ax2);
                const double* s2 = get_ao(p, 6 + ax2);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGenBlockThreads) {
                    dst[k] = -(s0[k] + s1[k] + s2[k]);
                }
            }
        }
        __syncthreads();
        for (int ax1 = 0; ax1 < 3; ++ax1) {
            const int p = 9 + ax1;
            for (int ax2 = ax1; ax2 < 3; ++ax2) {
                const int q = 9 + ax2;
                const double* r0 = get_ao(0 + ax1, q);
                const double* r1 = get_ao(3 + ax1, q);
                const double* r2 = get_ao(6 + ax1, q);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGenBlockThreads) {
                    dst[k] = -(r0[k] + r1[k] + r2[k]);
                }
            }
        }
        __syncthreads();

        const int out_pos_of_can[4] = {
            task.swap_ab ? 1 : 0,
            task.swap_ab ? 0 : 1,
            task.swap_cd ? 3 : 2,
            task.swap_cd ? 2 : 3,
        };
        for (int p = 0; p < 12; ++p) {
            const int out_p = 3 * out_pos_of_can[p / 3] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int out_q = 3 * out_pos_of_can[q / 3] + (q % 3);
                const int lo = (out_p < out_q) ? out_p : out_q;
                const int hi = (out_p < out_q) ? out_q : out_p;
                const int out_set = gpu_tri_index(12, lo, hi);
                const double* src =
                    ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;

                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
                    const int a3 = idx % dd;
                    const int t2 = idx / dd;
                    const int a2 = t2 % dc;
                    const int t1 = t2 / dc;
                    const int a1 = t1 % db;
                    const int a0 = t1 / db;

                    const std::size_t o1 =
                        static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
                    const std::size_t o2 =
                        static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
                    const std::size_t o3 =
                        static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
                    const std::size_t o4 =
                        static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
                    plane[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = src[idx];
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_fock*` / `contract_fock_batch*` Screening & Evaluation Kernels
// ---------------------------------------------------------------------------
__global__ void gen_fock_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    bool is_deriv1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    if (use_schwarz && !is_deriv1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz && eff_cutoff > 0.0) {
        if (!is_deriv1) {
            if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * dfac < eff_cutoff) return;
        } else {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            const double q_bnd = (c1 > c2) ? c1 : c2;
            if (q_bnd * abs_ps * dfac < 0.5 * eff_cutoff) return;
        }
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_fock_batch_kernel(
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
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld;
    const int zero4[4] = {0, 0, 0, 0};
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

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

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

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double* eri_ao = gen_transform_4c_4axis_scaled_block_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            deg * prescale, *tables.fused_xform, cart0, cart1);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym = (d_sym_flags[dm] != 0u);
            double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
            double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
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
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_2body_deriv1*` & `contract_2body_deriv2*` (RHF / UHF) Kernels
// ---------------------------------------------------------------------------
__global__ void gen_energy_deriv_screen_bucket_window_kernel(
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_deriv,
    int deriv_order,
    double half_eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    if (ai >= 0 &&
        ai == shells[bp.j].atom &&
        ai == shells[kp.i].atom &&
        ai == shells[kp.j].atom) {
        return;
    }

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (!(l1_bnd > 0.0)) return;

    if (use_schwarz_deriv && half_eff_cutoff > 0.0) {
        double q_bnd = 0.0;
        if (deriv_order == 1) {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
        } else {
            const double c1 = bp.max_d2_norm * kp.schwarz_norm;
            const double c2 = bp.max_d1_norm * kp.max_d1_norm;
            const double c3 = bp.schwarz_norm * kp.max_d2_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
            if (c3 > q_bnd) q_bnd = c3;
        }
        if (q_bnd * abs_ps * l1_bnd < half_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_deriv1_uhf_kernel(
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
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_grad)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGenBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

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
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = gen_transform_4c_4axis_transpose_block_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double slot_grad[3][3]{};
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int m = 0; m < plan.n_act_pos; ++m) {
            const int pos = plan.act_pos[m];
            const int u = plan.act_slot[m];
            for (int ax = 0; ax < 3; ++ax) {
                for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
                    deriv_cart[idx] = 0.0;
                }
                __syncthreads();

                int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                if (ax == 0) dx[pos] = 1;
                else if (ax == 1) dy[pos] = 1;
                else dz[pos] = 1;

                for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
                    const GpuRysPreparedPair bp = b_pp[ib];
                    if (threadIdx.x < 3) {
                        const int e_ax = static_cast<int>(threadIdx.x);
                        build_gen_hermite_e_axis_device(
                            la + dx[0] + dy[0] + dz[0],
                            lb + dx[1] + dy[1] + dz[1],
                            bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                            s_E_bra[e_ax]);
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
                            const int e_ax = static_cast<int>(threadIdx.x);
                            build_gen_hermite_e_axis_device(
                                lc + dx[2] + dy[2] + dz[2],
                                ld + dx[3] + dy[3] + dz[3],
                                kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                                s_E_ket[e_ax]);
                        }
                        __syncthreads();

                        eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);
                    }
                }

                double partial = 0.0;
                for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
                    partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
                }
                s_red[threadIdx.x] = partial;
                __syncthreads();
                for (int stride = kGenBlockThreads >> 1; stride > 0; stride >>= 1) {
                    if (static_cast<int>(threadIdx.x) < stride) {
                        s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    slot_grad[u][ax] += s_red[0];
                }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0) {
            double skip_g[3]{0.0, 0.0, 0.0};
            for (int g = 0; g < plan.group_count; ++g) {
                const int slot = plan.compact_slot_of_group[g];
                if (slot < 0) continue;
                const int atom = plan.atom_of_group[g];
                for (int ax = 0; ax < 3; ++ax) {
                    const double val = slot_grad[slot][ax];
                    skip_g[ax] -= val;
                    if (atom >= 0 && atom < natoms) {
                        gpu_atomic_add_f64(d_grad + 3 * atom + ax, val);
                    }
                }
            }
            if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
                const int skip_atom = plan.atom_of_group[plan.skipped_group];
                if (skip_atom >= 0 && skip_atom < natoms) {
                    for (int ax = 0; ax < 3; ++ax) {
                        gpu_atomic_add_f64(d_grad + 3 * skip_atom + ax, skip_g[ax]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_deriv2_uhf_kernel(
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
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_hess)
{
    __shared__ double s_R[1330];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGenBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 2, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 2;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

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
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = gen_transform_4c_4axis_transpose_block_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double h_kept_3x3[3][3][3][3]{};  // [u][v][ax1][ax2]
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        auto eval_pair_shift_dot = [&](int pos1, int ax1, int pos2, int ax2) -> double {
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
                deriv_cart[idx] = 0.0;
            }
            __syncthreads();

            int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
            if (ax1 == 0) ++dx[pos1];
            else if (ax1 == 1) ++dy[pos1];
            else ++dz[pos1];
            if (ax2 == 0) ++dx[pos2];
            else if (ax2 == 1) ++dy[pos2];
            else ++dz[pos2];

            for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
                const GpuRysPreparedPair bp = b_pp[ib];
                if (threadIdx.x < 3) {
                    const int e_ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        la + dx[0] + dy[0] + dz[0],
                        lb + dx[1] + dy[1] + dz[1],
                        bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                        s_E_bra[e_ax]);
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
                        const int e_ax = static_cast<int>(threadIdx.x);
                        build_gen_hermite_e_axis_device(
                            lc + dx[2] + dy[2] + dz[2],
                            ld + dx[3] + dy[3] + dz[3],
                            kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                            s_E_ket[e_ax]);
                    }
                    __syncthreads();

                    eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                    accumulate_general_4c_single_deriv_cart_block_device(
                        la, lb, lc, ld, dx, dy, dz,
                        bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                        s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);
                }
            }

            double partial = 0.0;
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
                partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
            }
            s_red[threadIdx.x] = partial;
            __syncthreads();
            for (int stride = kGenBlockThreads >> 1; stride > 0; stride >>= 1) {
                if (static_cast<int>(threadIdx.x) < stride) {
                    s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                }
                __syncthreads();
            }
            const double val = s_red[0];
            __syncthreads();
            return val;
        };

        for (int m1 = 0; m1 < plan.n_act_pos; ++m1) {
            const int pos1 = plan.act_pos[m1];
            const int u1 = plan.act_slot[m1];
            for (int m2 = m1; m2 < plan.n_act_pos; ++m2) {
                const int pos2 = plan.act_pos[m2];
                const int u2 = plan.act_slot[m2];
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    const int ax2_start = (m1 == m2) ? ax1 : 0;
                    for (int ax2 = ax2_start; ax2 < 3; ++ax2) {
                        const double val = eval_pair_shift_dot(pos1, ax1, pos2, ax2);
                        if (threadIdx.x == 0) {
                            if (m1 == m2) {
                                h_kept_3x3[u1][u1][ax1][ax2] += val;
                                if (ax1 != ax2) h_kept_3x3[u1][u1][ax2][ax1] += val;
                            } else if (u1 == u2) {
                                h_kept_3x3[u1][u1][ax1][ax2] += val;
                                h_kept_3x3[u1][u1][ax2][ax1] += val;
                            } else if (u1 < u2) {
                                h_kept_3x3[u1][u2][ax1][ax2] += val;
                            } else {
                                h_kept_3x3[u2][u1][ax2][ax1] += val;
                            }
                        }
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            double kept_hess[kMaxDeriv2KeptTri]{};
            int out = 0;
            for (int u = 0; u < plan.kept_group_count; ++u) {
                kept_hess[out + 0] = h_kept_3x3[u][u][0][0];
                kept_hess[out + 1] = h_kept_3x3[u][u][0][1];
                kept_hess[out + 2] = h_kept_3x3[u][u][0][2];
                kept_hess[out + 3] = h_kept_3x3[u][u][1][1];
                kept_hess[out + 4] = h_kept_3x3[u][u][1][2];
                kept_hess[out + 5] = h_kept_3x3[u][u][2][2];
                out += 6;
                for (int v = u + 1; v < plan.kept_group_count; ++v) {
                    for (int ax1 = 0; ax1 < 3; ++ax1) {
                        for (int ax2 = 0; ax2 < 3; ++ax2) {
                            kept_hess[out + 3 * ax1 + ax2] = h_kept_3x3[u][v][ax1][ax2];
                        }
                    }
                    out += 9;
                }
            }
            finalize_and_scatter_quartet_deriv2_device(plan, kept_hess, natoms, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_fock_deriv1*` & `contract_fock_deriv1_batch*` General Kernel
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_fock_deriv1_batch_kernel(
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
             idx += kGenBlockThreads) {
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

                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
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
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
                    ao_skip[idx] = 0.0;
                }
                __syncthreads();
            }
            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;
                const double* ao = gen_transform_4c_4axis_scaled_block_device(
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
                         idx += kGenBlockThreads) {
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
// 4c `contract_4c_half_transform*` & `contract_4c_mo_transform*` Stage Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGenBlockThreads) void gen_4c_mo_stage1_kernel(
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
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGenBlockThreads) {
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

        const double* ao = gen_transform_4c_4axis_scaled_block_device(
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

        // Quarter-1: `Q1[ab, r, lam] += sum_kap (ab | kap lam) C3[kap, r]` (+ transposed `k != l`)
        const std::size_t work1 = static_cast<std::size_t>(dab) * r_len * static_cast<std::size_t>(dd);
        for (std::size_t w = threadIdx.x; w < work1; w += kGenBlockThreads) {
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
            for (std::size_t w = threadIdx.x; w < work2; w += kGenBlockThreads) {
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

__global__ void gen_4c_half_stage2_kernel(
    const Gen4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ d_Q1,      // [batch_ab_nbf, r_len, nbf]
    const double* __restrict__ d_C4_sub,  // [nbf, s_len]
    std::size_t nbf,
    std::size_t bra_bf0,
    std::size_t bra_bf_end,
    std::size_t nmo_ket1,
    std::size_t nmo_ket2,
    std::size_t r0,
    std::size_t r_len,
    std::size_t s0,
    std::size_t s_len,
    double* __restrict__ d_half_out)      // [bra_sub_nbf, nbf, nmo_ket1, nmo_ket2]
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

            const double* q_row =
                d_Q1 + (static_cast<std::size_t>(meta.ab_base + ab) * r_len + r) * nbf;
            double acc = 0.0;
            for (std::size_t lam = 0; lam < nbf; ++lam) {
                acc = std::fma(q_row[lam], d_C4_sub[lam * s_len + s], acc);
            }

            const std::size_t mu = static_cast<std::size_t>(meta.off_i + a_ao);
            const std::size_t nu = static_cast<std::size_t>(meta.off_j + b_ao);
            const std::size_t rs_out = (r0 + r) * nmo_ket2 + (s0 + s);

            if (mu >= bra_bf0 && mu < bra_bf_end) {
                d_half_out[((mu - bra_bf0) * nbf + nu) * ket_stride + rs_out] = acc;
            }
            if (meta.sh_i != meta.sh_j && nu >= bra_bf0 && nu < bra_bf_end) {
                d_half_out[((nu - bra_bf0) * nbf + mu) * ket_stride + rs_out] = acc;
            }
        }
    }
}

__global__ void gen_4c_mo_stage2_kernel(
    std::size_t batch_ab_nbf,
    std::size_t nbf,
    std::size_t r_len,
    std::size_t s_len,
    const double* __restrict__ d_Q1,      // [batch_ab_nbf, r_len, nbf]
    const double* __restrict__ d_C4_sub,  // [nbf, s_len]
    double* __restrict__ d_H_tilde)       // [batch_ab_nbf, r_len, s_len]
{
    const std::size_t total = batch_ab_nbf * r_len * s_len;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t s = gid % s_len;
    const std::size_t ar = gid / s_len;
    const double* q_row = d_Q1 + ar * nbf;
    double acc = 0.0;
    for (std::size_t lam = 0; lam < nbf; ++lam) {
        acc = std::fma(q_row[lam], d_C4_sub[lam * s_len + s], acc);
    }
    d_H_tilde[gid] = acc;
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

__global__ void gen_4c_mo_stage4_kernel(
    std::size_t p_len,
    std::size_t nmo_2,
    std::size_t nmo_3,
    std::size_t nmo_4,
    std::size_t r0,
    std::size_t r_len,
    std::size_t s0,
    std::size_t s_len,
    std::size_t nbf,
    const double* __restrict__ d_V,   // [p_len, r_len, s_len, nbf]
    const double* __restrict__ d_C2,  // [nbf, nmo_2]
    double* __restrict__ d_eri_sub)   // [p_len, nmo_2, nmo_3, nmo_4]
{
    const std::size_t rs_len = r_len * s_len;
    const std::size_t total = p_len * nmo_2 * rs_len;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t rs = gid % rs_len;
    const std::size_t pq = gid / rs_len;
    const std::size_t q = pq % nmo_2;
    const std::size_t p = pq / nmo_2;
    const std::size_t r = rs / s_len;
    const std::size_t s = rs % s_len;

    const double* v_row = d_V + (p * rs_len + rs) * nbf;
    double acc = 0.0;
    for (std::size_t nu = 0; nu < nbf; ++nu) {
        acc = std::fma(v_row[nu], d_C2[nu * nmo_2 + q], acc);
    }
    d_eri_sub[((p * nmo_2 + q) * nmo_3 + (r0 + r)) * nmo_4 + (s0 + s)] = acc;
}

__global__ void gen_slice_cols_kernel(
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    const double* __restrict__ src,
    double* __restrict__ dst)
{
    const std::size_t total = rows * ncols;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const std::size_t r = gid / ncols;
    const std::size_t c = gid % ncols;
    dst[gid] = src[r * src_ld + col0 + c];
}

void slice_matrix_cols_to_device(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    DeviceBuffer<double>& d_dst,
    cudaStream_t stream)
{
    const std::size_t elems = rows * ncols;
    if (elems == 0) return;
    d_dst.ensure(elems);
    if (src_is_device) {
        constexpr unsigned int kThreads = 256u;
        const unsigned int blocks =
            static_cast<unsigned int>((elems + kThreads - 1u) / kThreads);
        gen_slice_cols_kernel<<<blocks, kThreads, 0, stream>>>(
            rows, src_ld, col0, ncols, src_or_d, d_dst.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    } else if (col0 == 0 && ncols == src_ld) {
        d_dst.upload(src_or_d, elems, stream);
    } else {
        std::vector<double> tmp(elems);
        for (std::size_t r = 0; r < rows; ++r) {
            std::memcpy(
                tmp.data() + r * ncols,
                src_or_d + r * src_ld + col0,
                ncols * sizeof(double));
        }
        d_dst.upload(tmp.data(), elems, stream);
    }
}

}  // namespace

void general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error("libaoint::gpu::compute4c_block: requires BraKet::xx_xx");
    }
    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(
            "libaoint::gpu::compute4c_block: requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::compute4c_block: cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (s1_begin < 0 || s1_end < s1_begin || s1_end > bra_basis.nshells() ||
        s2_begin < 0 || s2_end < s2_begin || s2_end > bra_basis.nshells() ||
        s3_begin < 0 || s3_end < s3_begin || s3_end > ket_basis.nshells() ||
        s4_begin < 0 || s4_end < s4_begin || s4_end > ket_basis.nshells()) {
        throw std::out_of_range("libaoint::gpu::compute4c_block: shell slice out of range");
    }

    const int lim = max_am(d_ord);
    const int req_l = std::max(bra_basis.max_l(), ket_basis.max_l());
    if (req_l > lim) {
        const std::string task = (d_ord == 0) ? "eri" : ("eri" + std::to_string(d_ord));
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(lim + 1),
            static_cast<std::size_t>(req_l));
    }

    const std::size_t nsets = ev.nshellsets();
    const std::size_t n1 = bra_basis.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = bra_basis.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ket_basis.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n4 = ket_basis.shell_range_nbf(s4_begin, s4_end);
    const std::size_t n234 = checked_mul_gen(
        n2, checked_mul_gen(n3, n4, "libaoint::gpu::compute4c_block"),
        "libaoint::gpu::compute4c_block");
    const std::size_t set_vol = checked_mul_gen(n1, n234, "libaoint::gpu::compute4c_block");
    const std::size_t total_elems =
        checked_mul_gen(nsets, set_vol, "libaoint::gpu::compute4c_block");
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument("libaoint::gpu::compute4c_block: null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::compute4c_block");
    if (ev.is_zero_operator() || nterms == 0) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    const bool same_bk =
        bra_basis.same_shells(ket_basis) && (bra_basis.shell2atom() == ket_basis.shell2atom());
    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        bra_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        same_bk ? ext_sb : nullptr,
        same_bk && (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, d_ord, &ev);

    auto& kcache = same_bk ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_bk) {
        kcache.prepare(
            ket_basis, (d_ord == 0) ? ev.precision() : 0.0,
            ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
            nullptr, (eff_cutoff > 0.0) && definite_sign,
            0.0, 0.0, 0.0, stream, d_ord, &ev);
    }

    const bool have_schwarz =
        (eff_cutoff > 0.0) && bcache.cached_has_schwarz && kcache.cached_has_schwarz &&
        (d_ord == 0 ||
         (d_ord == 1 && bcache.cached_has_deriv1_schwarz && kcache.cached_has_deriv1_schwarz) ||
         (d_ord == 2 && bcache.cached_has_deriv2_schwarz && kcache.cached_has_deriv2_schwarz));

    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (ext_sb == nullptr) && !have_schwarz && (eff_cutoff > 0.0) &&
        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf2_0 = (s2_begin < s2_end) ? b_sh2bf[static_cast<std::size_t>(s2_begin)] : 0u;
    const std::size_t bf3_0 = (s3_begin < s3_end) ? k_sh2bf[static_cast<std::size_t>(s3_begin)] : 0u;
    const std::size_t bf4_0 = (s4_begin < s4_end) ? k_sh2bf[static_cast<std::size_t>(s4_begin)] : 0u;

    const int max_nc_b = gpu_ncart(std::max(0, bcache.max_l));
    const int max_nc_k = gpu_ncart(std::max(0, kcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc_b) * max_nc_b * max_nc_k * max_nc_k;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + d_ord)) *
        static_cast<std::size_t>(max_nc_k * max_nc_k);

    auto run_s1_chunk = [&](int a0, int a1, double* d_target, std::size_t sub_n1) {
        const std::size_t sub_vol = sub_n1 * n234;
        const std::size_t sub_tot = nsets * sub_vol;
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_target, 0, sub_tot * sizeof(double), stream));

        const std::size_t bf1_0 = b_sh2bf[static_cast<std::size_t>(a0)];
        std::vector<Gen4cBlockTask> tasks;

        for (int s1 = a0; s1 < a1; ++s1) {
            for (int s2 = s2_begin; s2 < s2_end; ++s2) {
                const int hb = (s1 >= s2) ? s1 : s2;
                const int lb = (s1 >= s2) ? s2 : s1;
                const std::size_t tri_b =
                    static_cast<std::size_t>(hb) * (static_cast<std::size_t>(hb) + 1u) / 2u +
                    static_cast<std::size_t>(lb);
                const int bp_idx = bcache.host_tri_to_pair_idx[tri_b];
                if (bp_idx < 0) continue;
                const GpuShellPairEntry& bp =
                    bcache.host_shell_pairs[static_cast<std::size_t>(bp_idx)];
                const double bra_ln = use_ln_scr
                    ? estimate_pair_ln_scr_gen(
                          bra_basis.shells()[static_cast<std::size_t>(s1)],
                          bra_basis.shells()[static_cast<std::size_t>(s2)],
                          scr_method)
                    : 0.0;
                if (use_ln_scr && bra_ln < ln_cut) continue;

                for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                    for (int s4 = s4_begin; s4 < s4_end; ++s4) {
                        const int hk = (s3 >= s4) ? s3 : s4;
                        const int lk = (s3 >= s4) ? s4 : s3;
                        const std::size_t tri_k =
                            static_cast<std::size_t>(hk) * (static_cast<std::size_t>(hk) + 1u) / 2u +
                            static_cast<std::size_t>(lk);
                        const int kp_idx = kcache.host_tri_to_pair_idx[tri_k];
                        if (kp_idx < 0) continue;
                        const GpuShellPairEntry& kp =
                            kcache.host_shell_pairs[static_cast<std::size_t>(kp_idx)];

                        if (ext_sb != nullptr && same_bk && eff_cutoff > 0.0) {
                            double bnd = 0.0;
                            if (d_ord == 0) {
                                bnd = ext_sb->quartet_bound_d0(s1, s2, s3, s4);
                            } else if (d_ord == 1 && ext_sb->has_deriv1()) {
                                bnd = ext_sb->max_quartet_bound_d1(s1, s2, s3, s4);
                            } else if (d_ord == 2 && ext_sb->has_deriv2()) {
                                bnd = ext_sb->max_quartet_bound_d2(s1, s2, s3, s4);
                            } else {
                                bnd = std::numeric_limits<double>::infinity();
                            }
                            if (bnd * abs_ps < eff_cutoff) continue;
                        } else if (have_schwarz) {
                            double bnd = 0.0;
                            if (d_ord == 0) {
                                bnd = bp.schwarz_norm * kp.schwarz_norm;
                            } else if (d_ord == 1) {
                                bnd = std::max(
                                    bp.max_d1_norm * kp.schwarz_norm,
                                    bp.schwarz_norm * kp.max_d1_norm);
                            } else {
                                bnd = std::max(
                                    {bp.max_d2_norm * kp.schwarz_norm,
                                     bp.max_d1_norm * kp.max_d1_norm,
                                     bp.schwarz_norm * kp.max_d2_norm});
                            }
                            if (bnd * abs_ps < eff_cutoff) continue;
                        } else if (use_ln_scr) {
                            const double ket_ln = estimate_pair_ln_scr_gen(
                                ket_basis.shells()[static_cast<std::size_t>(s3)],
                                ket_basis.shells()[static_cast<std::size_t>(s4)],
                                scr_method);
                            if (!pass_ln_pair_gen(bra_ln, ket_ln, ln_cut)) continue;
                        }

                        Gen4cBlockTask t{};
                        t.bra_pair_idx = bp_idx;
                        t.ket_pair_idx = kp_idx;
                        t.r1 = static_cast<int>(b_sh2bf[static_cast<std::size_t>(s1)] - bf1_0);
                        t.r2 = static_cast<int>(b_sh2bf[static_cast<std::size_t>(s2)] - bf2_0);
                        t.r3 = static_cast<int>(k_sh2bf[static_cast<std::size_t>(s3)] - bf3_0);
                        t.r4 = static_cast<int>(k_sh2bf[static_cast<std::size_t>(s4)] - bf4_0);
                        t.swap_ab = (s1 < s2) ? 1u : 0u;
                        t.swap_cd = (s3 < s4) ? 1u : 0u;
                        tasks.push_back(t);
                    }
                }
            }
        }
        if (tasks.empty()) return;

        DeviceBuffer<Gen4cBlockTask> d_t(ws_impl.device_id);
        d_t.upload(tasks.data(), tasks.size(), stream);

        if (d_ord == 0) {
            const std::size_t per_blk = max_y_stride + 2u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart4);
            ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart4);

            gen_4c_block_d0_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                d_t.data(), static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4,
                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                ws_impl.d_block_cart_scratch.data(), max_ncart4,
                ws_impl.d_block_xform_scratch.data(),
                d_target);
        } else if (d_ord == 1) {
            const std::size_t per_blk = max_y_stride + 11u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * 9u * max_ncart4);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * 2u * max_ncart4);

            gen_4c_block_d1_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                d_t.data(), static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4, sub_vol,
                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                ws_impl.d_block_cart_scratch.data(), max_ncart4,
                ws_impl.d_block_xform_scratch.data(),
                d_target);
        } else {
            const std::size_t per_blk = max_y_stride + 124u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * 45u * max_ncart4);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * 79u * max_ncart4);

            gen_4c_block_d2_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                d_t.data(), static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4, sub_vol,
                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                ws_impl.d_block_cart_scratch.data(), max_ncart4,
                ws_impl.d_block_xform_scratch.data(),
                d_target);
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    if (out_is_device) {
        run_s1_chunk(s1_begin, s1_end, out_or_d_out, n1);
        return;
    }

    if (total_elems <= kMaxGenChunkDoubles) {
        ws_impl.d_df_out.ensure(total_elems);
        run_s1_chunk(s1_begin, s1_end, ws_impl.d_df_out.data(), n1);
        ws_impl.d_df_out.download(out_or_d_out, total_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    int a0 = s1_begin;
    std::size_t n1_cursor = 0;
    while (a0 < s1_end) {
        int a1 = a0;
        std::size_t sub_n1 = 0;
        while (a1 < s1_end) {
            const std::size_t sz = bra_basis.shell_size(a1);
            if (a1 > a0 && nsets * (sub_n1 + sz) * n234 > kMaxGenChunkDoubles) break;
            sub_n1 += sz;
            ++a1;
        }
        const std::size_t sub_vol = sub_n1 * n234;
        ws_impl.d_df_out.ensure(nsets * sub_vol);
        run_s1_chunk(a0, a1, ws_impl.d_df_out.data(), sub_n1);
        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * set_vol + n1_cursor * n234,
                ws_impl.d_df_out.data() + s * sub_vol,
                sub_vol * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n1_cursor += sub_n1;
        a0 = a1;
    }
}

void general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error("libaoint::gpu::contract_fock: requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error("libaoint::gpu::contract_fock: requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_fock: bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range("libaoint::gpu::contract_fock: bra_pair range out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems =
        checked_mul_gen(nbf, nbf, "libaoint::gpu::contract_fock");
    const std::size_t batch_elems =
        checked_mul_gen(ndens, mat_elems, "libaoint::gpu::contract_fock");
    const bool want_j = (J_or_d_J != nullptr);
    const bool want_k = (K_or_d_K != nullptr);
    if (ndens == 0) return;
    if (batch_elems > 0 && (want_j || want_k) && D_or_d_D == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: null D buffer");
    }
    if (want_j && want_k && gen_buffers_overlap(J_or_d_J, batch_elems, K_or_d_K, batch_elems)) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: J and K buffers overlap");
    }
    if ((want_j && gen_buffers_overlap(D_or_d_D, batch_elems, J_or_d_J, batch_elems)) ||
        (want_k && gen_buffers_overlap(D_or_d_D, batch_elems, K_or_d_K, batch_elems))) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_gen_host_finite(D_or_d_D, batch_elems, "D", "libaoint::gpu::contract_fock");
    }
    if (dnorms_envelope != nullptr) {
        validate_gen_shell_block_norms(*dnorms_envelope, basis, "libaoint::gpu::contract_fock");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (batch_elems > 0) {
        if (io_is_device) {
            if (want_j) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_or_d_J, 0, batch_elems * sizeof(double), stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_or_d_K, 0, batch_elems * sizeof(double), stream));
            }
        } else {
            if (want_j) std::fill_n(J_or_d_J, batch_elems, 0.0);
            if (want_k) std::fill_n(K_or_d_K, batch_elems, 0.0);
        }
    }
    if (batch_elems == 0 || (!want_j && !want_k) || bra_pair_begin >= bra_pair_end) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(
        ev, ws_impl, definite_sign, "libaoint::gpu::contract_fock");
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);

    const double* d_D_ptr = D_or_d_D;
    double* d_J_ptr = J_or_d_J;
    double* d_K_ptr = K_or_d_K;
    std::vector<std::uint8_t> h_sym_flags(ndens, 1u);

    if (!io_is_device) {
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym_flags[dm] =
                is_exact_symmetric_matrix_gen(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
        ws_impl.d_sym_flags.upload(h_sym_flags.data(), ndens, stream);
        ws_impl.d_D.upload(D_or_d_D, batch_elems, stream);
        d_D_ptr = ws_impl.d_D.data();
        if (want_j) {
            ws_impl.d_J.zero(batch_elems, stream);
            d_J_ptr = ws_impl.d_J.data();
        }
        if (want_k) {
            ws_impl.d_K.zero(batch_elems, stream);
            d_K_ptr = ws_impl.d_K.data();
        }
    } else {
        ws_impl.d_sym_flags.ensure(ndens);
        gen_detect_device_sym_flags_kernel<<<static_cast<unsigned int>(ndens), 256u, 0, stream>>>(
            ndens, nbf, d_D_ptr, ws_impl.d_sym_flags.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        ws_impl.d_sym_flags.download(h_sym_flags.data(), ndens, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    double global_l1_max = 0.0;
    if (dnorms_envelope != nullptr) {
        global_l1_max = dnorms_envelope->global_l1_max;
        ws_impl.d_pair_max.upload(
            dnorms_envelope->pair_l1.data(), dnorms_envelope->pair_l1.size(), stream);
        ws_impl.d_row_max.upload(
            dnorms_envelope->row_l1_max.data(), dnorms_envelope->row_l1_max.size(), stream);
    } else if (!io_is_device) {
        const ShellBlockNorms env = compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        global_l1_max = env.global_l1_max;
        ws_impl.d_pair_max.upload(env.pair_l1.data(), env.pair_l1.size(), stream);
        ws_impl.d_row_max.upload(env.row_l1_max.data(), env.row_l1_max.size(), stream);
    } else {
        const int nsh = basis.nshells();
        const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
        ws_impl.d_pair_max.ensure(n2);
        ws_impl.d_row_max.ensure(static_cast<std::size_t>(nsh) + 1u);
        if (n2 > 0) {
            const unsigned int blks = static_cast<unsigned int>((n2 + 255u) / 256u);
            gen_compute_device_batch_l1_norms_kernel<<<blks, 256u, 0, stream>>>(
                nsh, nbf, ndens, bcache.d_shells.data(), d_D_ptr, nullptr,
                ws_impl.d_pair_max.data());
            gen_reduce_row_l1_max_kernel<<<1u, 1u, 0, stream>>>(
                nsh, ws_impl.d_pair_max.data(), ws_impl.d_row_max.data(),
                ws_impl.d_row_max.data() + nsh);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                &global_l1_max, ws_impl.d_row_max.data() + nsh, sizeof(double),
                cudaMemcpyDeviceToHost, stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (!(global_l1_max > 0.0)) return;

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart4);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_ncart4);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            if (use_schwarz && bra_s0 * ket_s0 * abs_ps * (4.0 * global_l1_max) < eff_cutoff) {
                continue;
            }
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
                    ws_impl.d_task_count.zero(1u, stream);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        ws_impl.d_pair_max.data(),
                        ws_impl.d_row_max.data(),
                        global_l1_max,
                        want_j, want_k,
                        use_schwarz, /*is_deriv1=*/false, eff_cutoff, abs_ps,
                        ws_impl.d_tasks.data(),
                        ws_impl.d_task_count.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    gen_4c_fock_batch_kernel<<<eval_blocks, kGenBlockThreads, 0, stream>>>(
                        ws_impl.d_tasks.data(),
                        ws_impl.d_task_count.data(),
                        la, lb, lc, ld,
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bcache.d_prim_pairs.data(),
                        ws_impl.d_kernel_terms.data(),
                        nterms,
                        ev.prescaled_by(),
                        *ws_impl.tables,
                        nbf, ndens,
                        d_D_ptr,
                        ws_impl.d_sym_flags.data(),
                        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                        ws_impl.d_block_cart_scratch.data(), max_ncart4,
                        ws_impl.d_block_xform_scratch.data(),
                        d_J_ptr, d_K_ptr);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        if (want_j) {
            launch_gen_symmetrize_folded(nbf, d_J_ptr + dm * mat_elems, stream);
        }
        if (want_k && h_sym_flags[dm] != 0u) {
            launch_gen_symmetrize_folded(nbf, d_K_ptr + dm * mat_elems, stream);
        }
    }

    if (!io_is_device) {
        if (want_j) ws_impl.d_J.download(J_or_d_J, batch_elems, stream);
        if (want_k) ws_impl.d_K.download(K_or_d_K, batch_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

static void run_general_4c_energy_deriv_uhf_range(
    int deriv_order,
    const char* caller,
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff) || !std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(std::string(caller) + ": scales and cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range(std::string(caller) + ": bra_pair range out of bounds");
    }
    const int lim = max_am(deriv_order);
    if (basis.max_l() > lim) {
        const std::string task = "eri" + std::to_string(deriv_order);
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(lim + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_gen(ncoords, ncoords, caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_gen(nbf, nbf, caller);
    const bool has_beta = (Db_or_d_Db != nullptr);

    if (out_elems > 0 && out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (mat_elems > 0 && Da_or_d_Da == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (gen_buffers_overlap(Da_or_d_Da, mat_elems, out_or_d_out, out_elems) ||
        (has_beta && gen_buffers_overlap(Db_or_d_Db, mat_elems, out_or_d_out, out_elems))) {
        throw std::invalid_argument(std::string(caller) + ": D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_gen_host_finite(Da_or_d_Da, mat_elems, "D", caller);
        if (has_beta) validate_gen_host_finite(Db_or_d_Db, mat_elems, "D_beta", caller);
    }
    if (dnorms_alpha != nullptr) validate_gen_shell_block_norms(*dnorms_alpha, basis, caller);
    if (has_beta && dnorms_beta != nullptr) {
        validate_gen_shell_block_norms(*dnorms_beta, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || mat_elems == 0 || bra_pair_begin >= bra_pair_end ||
        (j_scale == 0.0 && k_scale == 0.0)) {
        return;
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? deriv_order : 0, &ev);

    const double* d_Da_ptr = Da_or_d_Da;
    const double* d_Db_ptr = Db_or_d_Db;
    double* d_out_ptr = out_or_d_out;

    if (!io_is_device) {
        std::uint8_t sym2[2] = {
            static_cast<std::uint8_t>(is_exact_symmetric_matrix_gen(Da_or_d_Da, nbf) ? 1u : 0u),
            static_cast<std::uint8_t>(
                has_beta ? (is_exact_symmetric_matrix_gen(Db_or_d_Db, nbf) ? 1u : 0u) : 1u),
        };
        ws_impl.d_sym_flags.upload(sym2, 2u, stream);
        ws_impl.d_D.ensure(has_beta ? (2u * mat_elems) : mat_elems);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            ws_impl.d_D.data(), Da_or_d_Da, mat_elems * sizeof(double),
            cudaMemcpyHostToDevice, stream));
        d_Da_ptr = ws_impl.d_D.data();
        if (has_beta) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_D.data() + mat_elems, Db_or_d_Db, mat_elems * sizeof(double),
                cudaMemcpyHostToDevice, stream));
            d_Db_ptr = ws_impl.d_D.data() + mat_elems;
        }
        if (deriv_order == 1) {
            ws_impl.d_grad.zero(out_elems, stream);
            d_out_ptr = ws_impl.d_grad.data();
        } else {
            ws_impl.d_hess.zero(out_elems, stream);
            d_out_ptr = ws_impl.d_hess.data();
        }
    } else {
        ws_impl.d_sym_flags.ensure(2u);
        gen_detect_device_sym_flags_kernel<<<1u, 256u, 0, stream>>>(
            1u, nbf, d_Da_ptr, ws_impl.d_sym_flags.data());
        if (has_beta) {
            gen_detect_device_sym_flags_kernel<<<1u, 256u, 0, stream>>>(
                1u, nbf, d_Db_ptr, ws_impl.d_sym_flags.data() + 1);
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    // Build summed / envelope `pair_l1` and `row_l1_max` for UHF / RHF energy bound:
    // `D_tot` has L1 <= `L1(Da) + L1(Db)`.
    double global_l1_max = 0.0;
    if (!io_is_device || dnorms_alpha != nullptr) {
        ShellBlockNorms local_a, local_b;
        const ShellBlockNorms& dna =
            (dnorms_alpha != nullptr) ? *dnorms_alpha
                                      : (local_a = compute_shell_block_norms(basis, Da_or_d_Da));
        if (!has_beta) {
            global_l1_max = dna.global_l1_max;
            ws_impl.d_pair_max.upload(dna.pair_l1.data(), dna.pair_l1.size(), stream);
            ws_impl.d_row_max.upload(dna.row_l1_max.data(), dna.row_l1_max.size(), stream);
        } else {
            const ShellBlockNorms& dnb =
                (dnorms_beta != nullptr)
                    ? *dnorms_beta
                    : (local_b = compute_shell_block_norms(basis, Db_or_d_Db));
            std::vector<double> sum_pair(dna.pair_l1.size(), 0.0);
            std::vector<double> sum_row(dna.row_l1_max.size(), 0.0);
            for (std::size_t idx = 0; idx < sum_pair.size(); ++idx) {
                sum_pair[idx] = dna.pair_l1[idx] + dnb.pair_l1[idx];
            }
            for (std::size_t idx = 0; idx < sum_row.size(); ++idx) {
                sum_row[idx] = dna.row_l1_max[idx] + dnb.row_l1_max[idx];
                if (sum_row[idx] > global_l1_max) global_l1_max = sum_row[idx];
            }
            ws_impl.d_pair_max.upload(sum_pair.data(), sum_pair.size(), stream);
            ws_impl.d_row_max.upload(sum_row.data(), sum_row.size(), stream);
        }
    } else {
        const int nsh = basis.nshells();
        const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
        ws_impl.d_pair_max.ensure(n2);
        ws_impl.d_row_max.ensure(static_cast<std::size_t>(nsh) + 1u);
        if (n2 > 0) {
            const unsigned int blks = static_cast<unsigned int>((n2 + 255u) / 256u);
            gen_compute_device_batch_l1_norms_kernel<<<blks, 256u, 0, stream>>>(
                nsh, nbf, 1u, bcache.d_shells.data(), d_Da_ptr,
                has_beta ? d_Db_ptr : nullptr,
                ws_impl.d_pair_max.data());
            gen_reduce_row_l1_max_kernel<<<1u, 1u, 0, stream>>>(
                nsh, ws_impl.d_pair_max.data(), ws_impl.d_row_max.data(),
                ws_impl.d_row_max.data() + nsh);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                &global_l1_max, ws_impl.d_row_max.data() + nsh, sizeof(double),
                cudaMemcpyDeviceToHost, stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (!(global_l1_max > 0.0)) return;

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + deriv_order)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 3u * max_ncart4);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz_deriv =
        bcache.cached_has_schwarz && (eff_cutoff > 0.0) &&
        ((deriv_order == 1) ? bcache.cached_has_deriv1_schwarz : bcache.cached_has_deriv2_schwarz);
    const double half_eff = 0.5 * eff_cutoff;
    const double abs_ps = std::abs(ev.prescaled_by());
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);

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
                    ws_impl.d_task_count.zero(1u, stream);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_energy_deriv_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        ws_impl.d_pair_max.data(),
                        abs_j, abs_k,
                        use_schwarz_deriv, deriv_order, half_eff, abs_ps,
                        ws_impl.d_tasks.data(),
                        ws_impl.d_task_count.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    if (deriv_order == 1) {
                        gen_4c_deriv1_uhf_kernel<<<eval_blocks, kGenBlockThreads, 0, stream>>>(
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data(),
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            d_Da_ptr, d_Db_ptr,
                            ws_impl.d_sym_flags.data(),
                            j_scale, k_scale,
                            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                            ws_impl.d_block_cart_scratch.data(), max_ncart4,
                            ws_impl.d_block_xform_scratch.data(),
                            d_out_ptr);
                    } else {
                        gen_4c_deriv2_uhf_kernel<<<eval_blocks, kGenBlockThreads, 0, stream>>>(
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data(),
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            d_Da_ptr, d_Db_ptr,
                            ws_impl.d_sym_flags.data(),
                            j_scale, k_scale,
                            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                            ws_impl.d_block_cart_scratch.data(), max_ncart4,
                            ws_impl.d_block_xform_scratch.data(),
                            d_out_ptr);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    if (!io_is_device) {
        if (deriv_order == 1) {
            ws_impl.d_grad.download(out_or_d_out, out_elems, stream);
        } else {
            ws_impl.d_hess.download(out_or_d_out, out_elems, stream);
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        1, "libaoint::gpu::contract_2body_deriv1",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, grad_or_d_grad, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        2, "libaoint::gpu::contract_2body_deriv2",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, hess_or_d_hess, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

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
    const std::size_t mat_elems = checked_mul_gen(nbf, nbf, kCaller);
    const std::size_t d_elems = checked_mul_gen(ndens, mat_elems, kCaller);
    const std::size_t per_dens_out = checked_mul_gen(sub_nc, mat_elems, kCaller);
    const std::size_t out_elems = checked_mul_gen(ndens, per_dens_out, kCaller);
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
        gen_buffers_overlap(J_deriv_batch_out, out_elems, K_deriv_batch_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": J and K output buffers overlap");
    }
    if ((want_j && gen_buffers_overlap(D_batch, d_elems, J_deriv_batch_out, out_elems)) ||
        (want_k && gen_buffers_overlap(D_batch, d_elems, K_deriv_batch_out, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": D overlaps output buffer");
    }
    validate_gen_host_finite(D_batch, d_elems, "D", kCaller);
    if (dnorms_envelope != nullptr) {
        validate_gen_shell_block_norms(*dnorms_envelope, basis, kCaller);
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

    std::vector<std::uint8_t> h_sym(ndens, 1u);
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        h_sym[dm] = is_exact_symmetric_matrix_gen(D_batch + dm * mat_elems, nbf) ? 1u : 0u;
    }
    ws_impl.d_sym_flags.upload(h_sym.data(), ndens, stream);
    ws_impl.d_D.upload(D_batch, d_elems, stream);
    ws_impl.d_pair_max.upload(env.pair_l1.data(), env.pair_l1.size(), stream);
    ws_impl.d_row_max.upload(env.row_l1_max.data(), env.row_l1_max.size(), stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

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
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(eval_blocks) * 9u * max_ncart4);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const std::size_t num_pairs = ev.num_bra_pairs();

    // Chunk coordinate range `[c0, c1)` so `[ndens, c1 - c0, nbf, nbf]` fits in <= 128 MB
    const std::size_t max_coords_per_win = std::max<std::size_t>(
        1u, kMaxGenChunkDoubles / std::max<std::size_t>(1u, ndens * mat_elems));

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += max_coords_per_win) {
        const std::size_t c1 = std::min(coord_end, c0 + max_coords_per_win);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_tot = ndens * win_nc * mat_elems;
        if (want_j) ws_impl.d_J.zero(win_tot, stream);
        if (want_k) ws_impl.d_K.zero(win_tot, stream);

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
                        ws_impl.d_task_count.zero(1u, stream);
                        const int win_pairs = bw_cnt * kw_cnt;
                        const unsigned int scr_blks =
                            static_cast<unsigned int>((win_pairs + 255) / 256);

                        // Screen using Fock density factor & d1 Schwarz norm (with 0.5 safety for d1)
                        gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bra_off, bw, bw_cnt,
                            ket_off, kw, kw_cnt,
                            0u, num_pairs,
                            bcache.nshells,
                            ws_impl.d_pair_max.data(),
                            ws_impl.d_row_max.data(),
                            env.global_l1_max,
                            want_j, want_k,
                            use_schwarz_d1, /*is_deriv1=*/true,
                            eff_cutoff, abs_ps,
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        gen_4c_fock_deriv1_batch_kernel<<<eval_blocks, kGenBlockThreads, 0, stream>>>(
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data(),
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, ndens, c0, c1,
                            ws_impl.d_D.data(),
                            ws_impl.d_sym_flags.data(),
                            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                            ws_impl.d_block_cart_scratch.data(), max_ncart4,
                            ws_impl.d_block_xform_scratch.data(),
                            want_j ? ws_impl.d_J.data() : nullptr,
                            want_k ? ws_impl.d_K.data() : nullptr);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            for (std::size_t rc = 0; rc < win_nc; ++rc) {
                const std::size_t pl_off = (dm * win_nc + rc) * mat_elems;
                if (want_j) {
                    launch_gen_symmetrize_folded(nbf, ws_impl.d_J.data() + pl_off, stream);
                }
                if (want_k && h_sym[dm] != 0u) {
                    launch_gen_symmetrize_folded(nbf, ws_impl.d_K.data() + pl_off, stream);
                }
            }
        }

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const std::size_t dst_off = dm * per_dens_out + (c0 - coord_begin) * mat_elems;
            const std::size_t src_off = dm * win_nc * mat_elems;
            const std::size_t copy_len = win_nc * mat_elems;
            if (want_j) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    J_deriv_batch_out + dst_off,
                    ws_impl.d_J.data() + src_off,
                    copy_len * sizeof(double),
                    cudaMemcpyDeviceToHost,
                    stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    K_deriv_batch_out + dst_off,
                    ws_impl.d_K.data() + src_off,
                    copy_len * sizeof(double),
                    cudaMemcpyDeviceToHost,
                    stream));
            }
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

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
    const std::size_t c1_elems = checked_mul_gen(nbf, nmo_ket1, kCaller);
    const std::size_t c2_elems = checked_mul_gen(nbf, nmo_ket2, kCaller);
    const std::size_t ket_mo_prod = checked_mul_gen(nmo_ket1, nmo_ket2, kCaller);
    const std::size_t out_elems = checked_mul_gen(
        checked_mul_gen(nbf_bra_sub, nbf, kCaller), ket_mo_prod, kCaller);

    if (out_elems == 0) return;
    if (half_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null half_out buffer");
    }
    if ((c1_elems > 0 && C_ket1_or_d == nullptr) || (c2_elems > 0 && C_ket2_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (gen_buffers_overlap(C_ket1_or_d, c1_elems, half_out_or_d, out_elems) ||
        gen_buffers_overlap(C_ket2_or_d, c2_elems, half_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps half_out");
    }
    if (!io_is_device) {
        validate_gen_host_finite(C_ket1_or_d, c1_elems, "C_ket1_mo", kCaller);
        validate_gen_host_finite(C_ket2_or_d, c2_elems, "C_ket2_mo", kCaller);
    }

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
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);

    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    // Collect relevant canonical bra pairs `(i >= j)` intersecting `[bra_sh_begin, bra_sh_end)`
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

    DeviceBuffer<double> d_C3_sub(ws_impl.device_id);
    DeviceBuffer<double> d_C4_sub(ws_impl.device_id);
    DeviceBuffer<double> d_Q1(ws_impl.device_id);
    DeviceBuffer<Gen4cMoStage1Task> d_s1_tasks(ws_impl.device_id);
    DeviceBuffer<Gen4cBraBatchMeta> d_metas(ws_impl.device_id);

    double* d_out_target = half_out_or_d;
    if (!io_is_device && out_elems <= kMaxGenChunkDoubles) {
        ws_impl.d_df_out.zero(out_elems, stream);
        d_out_target = ws_impl.d_df_out.data();
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_ket1, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_ket2, 64u);
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * nbf));

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_tile) {
        const std::size_t r_len = std::min(r_tile, nmo_ket1 - r0);
        slice_matrix_cols_to_device(
            C_ket1_or_d, io_is_device, nbf, nmo_ket1, r0, r_len, d_C3_sub, stream);

        std::size_t bp_cur = 0;
        while (bp_cur < active_bra_pairs.size()) {
            std::vector<Gen4cBraBatchMeta> metas;
            std::vector<Gen4cMoStage1Task> s1_tasks;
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
                    if (use_schwarz && bp.schwarz_norm * kp.schwarz_norm * abs_ps < eff_cutoff) {
                        continue;
                    }
                    s1_tasks.push_back({bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                }
                batch_ab_nbf += dab;
                ++bp_cur;
            }
            if (metas.empty()) break;

            const std::size_t q1_elems =
                static_cast<std::size_t>(batch_ab_nbf) * r_len * nbf;
            d_Q1.zero(q1_elems, stream);
            d_metas.upload(metas.data(), metas.size(), stream);

            if (!s1_tasks.empty()) {
                d_s1_tasks.upload(s1_tasks.data(), s1_tasks.size(), stream);
                const unsigned int blocks = choose_bounded_blocks(
                    s1_tasks.size(), ws_impl.multi_processor_count,
                    max_y_stride + 2u * max_ncart4);
                ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
                ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart4);
                ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart4);

                gen_4c_mo_stage1_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                    d_s1_tasks.data(), static_cast<int>(s1_tasks.size()),
                    bcache.d_shells.data(), bcache.d_shell_pairs.data(),
                    bcache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    d_C3_sub.data(), r_len, nbf,
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), max_ncart4,
                    ws_impl.d_block_xform_scratch.data(),
                    d_Q1.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }

            for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_tile) {
                const std::size_t s_len = std::min(s_tile, nmo_ket2 - s0);
                slice_matrix_cols_to_device(
                    C_ket2_or_d, io_is_device, nbf, nmo_ket2, s0, s_len, d_C4_sub, stream);

                if (io_is_device || out_elems <= kMaxGenChunkDoubles) {
                    const unsigned int blks = static_cast<unsigned int>(metas.size());
                    gen_4c_half_stage2_kernel<<<blks, 256u, 0, stream>>>(
                        d_metas.data(), static_cast<int>(metas.size()),
                        d_Q1.data(), d_C4_sub.data(),
                        nbf, bra_bf0, bra_bf_end,
                        nmo_ket1, nmo_ket2,
                        r0, r_len, s0, s_len,
                        d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                } else {
                    // Large host output > 128 MB: compute `H_tilde [batch_ab_nbf, r_len, s_len]`
                    // on device, download tiny `[batch_ab_nbf, r_len, s_len]` tile, scatter on host!
                    const std::size_t ht_elems =
                        static_cast<std::size_t>(batch_ab_nbf) * r_len * s_len;
                    ws_impl.d_df_out.ensure(ht_elems);
                    const unsigned int blks =
                        static_cast<unsigned int>((ht_elems + 255u) / 256u);
                    gen_4c_mo_stage2_kernel<<<blks, 256u, 0, stream>>>(
                        static_cast<std::size_t>(batch_ab_nbf), nbf, r_len, s_len,
                        d_Q1.data(), d_C4_sub.data(), ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    std::vector<double> h_ht(ht_elems);
                    ws_impl.d_df_out.download(h_ht.data(), ht_elems, stream);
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

    if (!io_is_device && out_elems <= kMaxGenChunkDoubles) {
        ws_impl.d_df_out.download(half_out_or_d, out_elems, stream);
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    const std::size_t c1_elems = checked_mul_gen(nbf, nmo_1, kCaller);
    const std::size_t c2_elems = checked_mul_gen(nbf, nmo_2, kCaller);
    const std::size_t c3_elems = checked_mul_gen(nbf, nmo_3, kCaller);
    const std::size_t c4_elems = checked_mul_gen(nbf, nmo_4, kCaller);
    const std::size_t qrs_stride = checked_mul_gen(
        nmo_2, checked_mul_gen(nmo_3, nmo_4, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_gen(p_tot, qrs_stride, kCaller);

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
    if (gen_buffers_overlap(C1_or_d, c1_elems, eri_mo_out_or_d, out_elems) ||
        gen_buffers_overlap(C2_or_d, c2_elems, eri_mo_out_or_d, out_elems) ||
        gen_buffers_overlap(C3_or_d, c3_elems, eri_mo_out_or_d, out_elems) ||
        gen_buffers_overlap(C4_or_d, c4_elems, eri_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps eri_mo_out");
    }
    if (!io_is_device) {
        validate_gen_host_finite(C1_or_d, c1_elems, "C1_mo", kCaller);
        validate_gen_host_finite(C2_or_d, c2_elems, "C2_mo", kCaller);
        validate_gen_host_finite(C3_or_d, c3_elems, "C3_mo", kCaller);
        validate_gen_host_finite(C4_or_d, c4_elems, "C4_mo", kCaller);
    }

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
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);
    if (bcache.host_shell_pairs.empty()) return;

    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const auto& sh2bf = basis.shell2bf();

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);

    DeviceBuffer<double> d_C1_sub(ws_impl.device_id);
    DeviceBuffer<double> d_C2_dev(ws_impl.device_id);
    DeviceBuffer<double> d_C3_sub(ws_impl.device_id);
    DeviceBuffer<double> d_C4_sub(ws_impl.device_id);
    DeviceBuffer<double> d_Q1(ws_impl.device_id);
    DeviceBuffer<double> d_H_tilde(ws_impl.device_id);
    DeviceBuffer<double> d_V(ws_impl.device_id);
    DeviceBuffer<Gen4cMoStage1Task> d_s1_tasks(ws_impl.device_id);
    DeviceBuffer<Gen4cBraBatchMeta> d_metas(ws_impl.device_id);

    const double* d_C2_ptr = C2_or_d;
    if (!io_is_device) {
        d_C2_dev.upload(C2_or_d, c2_elems, stream);
        d_C2_ptr = d_C2_dev.data();
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_3, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_4, 32u);
    const std::size_t p_win_cap = io_is_device
        ? p_tot
        : std::max<std::size_t>(
              1u, std::min(p_tot, kMaxGenChunkDoubles / std::max<std::size_t>(1u, qrs_stride)));
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * std::max(nbf, s_tile)));

    for (std::size_t p_sub0 = p_begin; p_sub0 < p_end; p_sub0 += p_win_cap) {
        const std::size_t p_len = std::min(p_win_cap, p_end - p_sub0);
        slice_matrix_cols_to_device(
            C1_or_d, io_is_device, nbf, nmo_1, p_sub0, p_len, d_C1_sub, stream);

        double* d_eri_sub = io_is_device
            ? (eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride)
            : nullptr;
        if (!io_is_device) {
            ws_impl.d_df_out.zero(p_len * qrs_stride, stream);
            d_eri_sub = ws_impl.d_df_out.data();
        }

        // Choose `p` sub-tile inside Stage 3/4 so `d_V [p_tile * r_len * s_len * nbf]` <= 64 MB
        const std::size_t p_inner_cap = std::max<std::size_t>(
            1u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * s_tile * nbf));

        for (std::size_t r0 = 0; r0 < nmo_3; r0 += r_tile) {
            const std::size_t r_len = std::min(r_tile, nmo_3 - r0);
            slice_matrix_cols_to_device(
                C3_or_d, io_is_device, nbf, nmo_3, r0, r_len, d_C3_sub, stream);

            // Accumulate `d_V` across all bra-pair batches for each `s0` window!
            // Even cleaner: loop `s0` inside `r0` only if `d_Q1` fits, OR loop `bp_cur`
            // outside `s0` and accumulate into `d_V [n_s_tiles?]` -> keeping `s0` outside
            // `bp_cur`? Wait: Stage 1 is `O(N^4 N_mo)` (depends ONLY on `r0`, NOT `s0`!),
            // whereas Stage 3 is `O(N^3 N_mo^3)`! If `s_tile == nmo_4` (true whenever `nmo_4 <= 32`,
            // or increase `s_tile` up to `(8M) / (p_inner_cap * r_len * nbf)`!), Stage 1 runs ONCE per `r0`!
            const std::size_t eff_s_tile = std::min<std::size_t>(
                nmo_4,
                std::max<std::size_t>(
                    32u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_len * nbf)));

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += eff_s_tile) {
                const std::size_t s_len = std::min(eff_s_tile, nmo_4 - s0);
                const std::size_t rs_len = r_len * s_len;
                slice_matrix_cols_to_device(
                    C4_or_d, io_is_device, nbf, nmo_4, s0, s_len, d_C4_sub, stream);

                for (std::size_t pi0 = 0; pi0 < p_len; pi0 += p_inner_cap) {
                    const std::size_t pi_len = std::min(p_inner_cap, p_len - pi0);
                    DeviceBuffer<double> d_C1_inner(ws_impl.device_id);
                    slice_matrix_cols_to_device(
                        d_C1_sub.data(), /*src_is_device=*/true,
                        nbf, p_len, pi0, pi_len, d_C1_inner, stream);

                    d_V.zero(pi_len * rs_len * nbf, stream);

                    std::size_t bp_cur = 0;
                    while (bp_cur < bcache.host_shell_pairs.size()) {
                        std::vector<Gen4cBraBatchMeta> metas;
                        std::vector<Gen4cMoStage1Task> s1_tasks;
                        int batch_ab_nbf = 0;

                        while (bp_cur < bcache.host_shell_pairs.size()) {
                            const int bp_idx = static_cast<int>(bp_cur);
                            const auto& bp = bcache.host_shell_pairs[bp_cur];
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

                            for (std::size_t kp_idx = 0;
                                 kp_idx < bcache.host_shell_pairs.size();
                                 ++kp_idx) {
                                const auto& kp = bcache.host_shell_pairs[kp_idx];
                                if (use_schwarz &&
                                    bp.schwarz_norm * kp.schwarz_norm * abs_ps < eff_cutoff) {
                                    continue;
                                }
                                s1_tasks.push_back(
                                    {bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                            }
                            batch_ab_nbf += dab;
                            ++bp_cur;
                        }
                        if (metas.empty()) break;

                        d_Q1.zero(static_cast<std::size_t>(batch_ab_nbf) * r_len * nbf, stream);
                        d_metas.upload(metas.data(), metas.size(), stream);

                        if (!s1_tasks.empty()) {
                            d_s1_tasks.upload(s1_tasks.data(), s1_tasks.size(), stream);
                            const unsigned int blocks = choose_bounded_blocks(
                                s1_tasks.size(), ws_impl.multi_processor_count,
                                max_y_stride + 2u * max_ncart4);
                            ws_impl.d_block_vrr_scratch.ensure(
                                static_cast<std::size_t>(blocks) * max_y_stride);
                            ws_impl.d_block_cart_scratch.ensure(
                                static_cast<std::size_t>(blocks) * max_ncart4);
                            ws_impl.d_block_xform_scratch.ensure(
                                static_cast<std::size_t>(blocks) * max_ncart4);

                            gen_4c_mo_stage1_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                                d_s1_tasks.data(), static_cast<int>(s1_tasks.size()),
                                bcache.d_shells.data(), bcache.d_shell_pairs.data(),
                                bcache.d_prim_pairs.data(),
                                ws_impl.d_kernel_terms.data(), nterms,
                                ev.prescaled_by(), *ws_impl.tables,
                                d_C3_sub.data(), r_len, nbf,
                                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                                ws_impl.d_block_cart_scratch.data(), max_ncart4,
                                ws_impl.d_block_xform_scratch.data(),
                                d_Q1.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        const std::size_t ht_elems =
                            static_cast<std::size_t>(batch_ab_nbf) * rs_len;
                        d_H_tilde.ensure(ht_elems);
                        {
                            const unsigned int blks =
                                static_cast<unsigned int>((ht_elems + 255u) / 256u);
                            gen_4c_mo_stage2_kernel<<<blks, 256u, 0, stream>>>(
                                static_cast<std::size_t>(batch_ab_nbf), nbf, r_len, s_len,
                                d_Q1.data(), d_C4_sub.data(), d_H_tilde.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                        {
                            const unsigned int blks = static_cast<unsigned int>(metas.size());
                            gen_4c_mo_stage3_kernel<<<blks, 256u, 0, stream>>>(
                                d_metas.data(), static_cast<int>(metas.size()),
                                d_H_tilde.data(), d_C1_inner.data(),
                                nbf, pi_len, rs_len, d_V.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }

                    const std::size_t s4_tot = pi_len * nmo_2 * rs_len;
                    const unsigned int s4_blks =
                        static_cast<unsigned int>((s4_tot + 255u) / 256u);
                    gen_4c_mo_stage4_kernel<<<s4_blks, 256u, 0, stream>>>(
                        pi_len, nmo_2, nmo_3, nmo_4,
                        r0, r_len, s0, s_len, nbf,
                        d_V.data(), d_C2_ptr,
                        d_eri_sub + pi0 * qrs_stride);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
        }

        if (!io_is_device) {
            ws_impl.d_df_out.download(
                eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride,
                p_len * qrs_stride, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

// ===========================================================================
// SECTION 3: 3-Centre (`BraKet::xs_xx` & `BraKet::xx_xs`) General Kernel
//            CUDA Kernels & Drivers
// ===========================================================================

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

// Block-cooperative 3-axis `xl_cartesian -> GpuAxisMode` transformation (`128` threads)
__device__ const double* gen_transform_3c_3axis_scaled_block_device(
    int lp, int lo1, int lo2,
    GpuAxisMode mp, GpuAxisMode mo1, GpuAxisMode mo2,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[3] = {lp, lo1, lo2};
    const GpuAxisMode m_arr[3] = {mp, mo1, mo2};
    int dims[3] = {gpu_ncart(lp), gpu_ncart(lo1), gpu_ncart(lo2)};

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 2; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
        gen_transform_4c_single_axis_block_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2];
        for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += static_cast<int>(blockDim.x)) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// Reusable block-cooperative canonical 3c `d0` AO evaluator `[dim_P, dim_hi, dim_lo]`.
__device__ const double* eval_gen_3c_d0_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart0,
    double* __restrict__ cart1) noexcept
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < ncart3; k += static_cast<int>(blockDim.x)) {
        cart0[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2;
    const int zero4[4] = {0, 0, 0, 0};
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1, l2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            accumulate_general_4c_single_deriv_cart_block_device(
                lp, 0, l1, l2, zero4, zero4, zero4,
                bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
        }
    }

    return gen_transform_3c_3axis_scaled_block_device(
        lp, l1, l2,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart0, cart1);
}

// Reusable block-cooperative canonical 3c `d1` AO evaluator `[9, dim_P, dim_hi, dim_lo]`
// (`(P_xyz, hi_xyz, lo_xyz)`).
__device__ void eval_gen_3c_d1_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart6,      // [6 * ncart3]
    double* __restrict__ xform_tmp,  // [ncart3]
    double* __restrict__ ao9_out) noexcept  // [9 * ao_sz]
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < 6 * ncart3; k += static_cast<int>(blockDim.x)) {
        cart6[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2 + 1;
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1 + 1, l2 + 1, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                    s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            for (int kpos = 0; kpos < 2; ++kpos) {
                for (int ax = 0; ax < 3; ++ax) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    if (ax == 0) dx[2 + kpos] = 1;
                    else if (ax == 1) dy[2 + kpos] = 1;
                    else dz[2 + kpos] = 1;

                    accumulate_general_4c_single_deriv_cart_block_device(
                        lp, 0, l1, l2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                        cart6 + (3 * kpos + ax) * ncart3);
                }
            }
        }
    }

    const int ao_sz = sp.dim_out * s_hi.dim_out * s_lo.dim_out;
    for (int s = 0; s < 6; ++s) {
        const double* ao = gen_transform_3c_3axis_scaled_block_device(
            lp, l1, l2,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform,
            cart6 + s * ncart3, xform_tmp);
        double* dst = ao9_out + (3 + s) * ao_sz;
        for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
            dst[k] = ao[k];
        }
        __syncthreads();
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* d_o1 = ao9_out + (3 + ax) * ao_sz;
        const double* d_o2 = ao9_out + (6 + ax) * ao_sz;
        double* d_p = ao9_out + ax * ao_sz;
        for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
            d_p[k] = -(d_o1[k] + d_o2[k]);
        }
    }
    __syncthreads();
}

// Reusable block-cooperative canonical 3c `d2` AO evaluator `[45, dim_P, dim_hi, dim_lo]`.
__device__ void eval_gen_3c_d2_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart21,     // [21 * ncart3]
    double* __restrict__ xform_tmp,  // [ncart3]
    double* __restrict__ ao45_out) noexcept  // [45 * ao_sz]
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < 21 * ncart3; k += static_cast<int>(blockDim.x)) {
        cart21[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2 + 2;
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1 + 2, l2 + 2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                    s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            int b21 = 0;
            for (int p = 0; p < 6; ++p) {
                for (int q = p; q < 6; ++q, ++b21) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    const int pos_p = 2 + (p / 3), ax_p = p % 3;
                    const int pos_q = 2 + (q / 3), ax_q = q % 3;
                    if (ax_p == 0) ++dx[pos_p];
                    else if (ax_p == 1) ++dy[pos_p];
                    else ++dz[pos_p];
                    if (ax_q == 0) ++dx[pos_q];
                    else if (ax_q == 1) ++dy[pos_q];
                    else ++dz[pos_q];

                    accumulate_general_4c_single_deriv_cart_block_device(
                        lp, 0, l1, l2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                        cart21 + b21 * ncart3);
                }
            }
        }
    }

    const int ao_sz = sp.dim_out * s_hi.dim_out * s_lo.dim_out;
    int b21 = 0;
    for (int p = 0; p < 6; ++p) {
        for (int q = p; q < 6; ++q, ++b21) {
            const double* ao = gen_transform_3c_3axis_scaled_block_device(
                lp, l1, l2,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform,
                cart21 + b21 * ncart3, xform_tmp);
            double* dst = ao45_out + gpu_tri_index(9, 3 + p, 3 + q) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = ao[k];
            }
            __syncthreads();
        }
    }

    auto get_obs = [&](int c1, int c2) -> const double* {
        const int lo = (c1 < c2) ? c1 : c2;
        const int hi = (c1 < c2) ? c2 : c1;
        return ao45_out + gpu_tri_index(9, lo, hi) * ao_sz;
    };
    for (int ax = 0; ax < 3; ++ax) {
        for (int q = 3; q < 9; ++q) {
            const double* s1 = get_obs(3 + ax, q);
            const double* s2 = get_obs(6 + ax, q);
            double* dst = ao45_out + gpu_tri_index(9, ax, q) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = -(s1[k] + s2[k]);
            }
        }
    }
    __syncthreads();
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const double* r1 = get_obs(ax1, 3 + ax2);
            const double* r2 = get_obs(ax1, 6 + ax2);
            double* dst = ao45_out + gpu_tri_index(9, ax1, ax2) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = -(r1[k] + r2[k]);
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 3c CUDA Kernels (`<= 30.7 KB < 48 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_block_kernel(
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
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_to_aux_batch_kernel(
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
        for (std::size_t w = threadIdx.x; w < total_work; w += kGenBlockThreads) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_from_aux_batch_kernel(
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
        for (std::size_t w = threadIdx.x; w < total_work; w += kGenBlockThreads) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_deriv1_contract_kernel(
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
    __shared__ double s_red[kGenBlockThreads];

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
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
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
            for (int stride = kGenBlockThreads >> 1; stride > 0; stride >>= 1) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_deriv2_contract_kernel(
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
    __shared__ double s_red[kGenBlockThreads];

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
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGenBlockThreads) {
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
                for (int stride = kGenBlockThreads >> 1; stride > 0; stride >>= 1) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_deriv1_to_from_aux_kernel(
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
                for (int ap = static_cast<int>(threadIdx.x); ap < dp; ap += kGenBlockThreads) {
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
                for (int ij = static_cast<int>(threadIdx.x); ij < d12; ij += kGenBlockThreads) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_half_transform_kernel(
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
        const std::size_t work1 =
            static_cast<std::size_t>(dp * d1) * sub_nmo;
        for (std::size_t w = threadIdx.x; w < work1; w += kGenBlockThreads) {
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
            const std::size_t work2 =
                static_cast<std::size_t>(dp * d2) * sub_nmo;
            for (std::size_t w = threadIdx.x; w < work2; w += kGenBlockThreads) {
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

__global__ __launch_bounds__(kGenBlockThreads) void gen_3c_half_transform_deriv1_kernel(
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
            for (std::size_t w = threadIdx.x; w < work1; w += kGenBlockThreads) {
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
                for (std::size_t w = threadIdx.x; w < work2; w += kGenBlockThreads) {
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

// Dense GPU contraction helpers for 3c MO-transform, RI-K, and MO-deriv backtransform:
// 1) `B_mo [nplanes, nmo_bra, nmo_ket] = sum_mu C_bra[mu, p] * B_half[pl, mu, q]`
__global__ void gen_half_to_full_mo_kernel(
    std::size_t nplanes,
    std::size_t nbf,
    std::size_t nmo_bra,
    std::size_t nmo_ket,
    const double* __restrict__ d_C_bra,   // [nbf, nmo_bra]
    const double* __restrict__ d_B_half,  // [nplanes, nbf, nmo_ket]
    double* __restrict__ d_B_mo)          // [nplanes, nmo_bra, nmo_ket]
{
    const std::size_t pq_tot = nmo_bra * nmo_ket;
    const std::size_t total = nplanes * pq_tot;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t pl = gid / pq_tot;
    const std::size_t pq = gid % pq_tot;
    const std::size_t p = pq / nmo_ket;
    const std::size_t q = pq % nmo_ket;
    const double* B = d_B_half + pl * (nbf * nmo_ket);

    double acc = 0.0;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        acc = std::fma(d_C_bra[mu * nmo_bra + p], B[mu * nmo_ket + q], acc);
    }
    d_B_mo[gid] = acc;
}

// 2) `B_tilde [naux_rows, cols] += sum_{Q=0..naux_cols-1} M_op(P, Q) * B_src[Q, col]`
__global__ void gen_metric_dress_kernel(
    std::size_t naux_rows,
    std::size_t row0,
    std::size_t naux_cols,
    std::size_t col0,
    std::size_t naux_total,
    std::size_t cols,
    bool transpose_metric,
    const double* __restrict__ d_metric,  // [naux_total, naux_total]
    const double* __restrict__ d_B_src,   // [naux_cols, cols]
    double* __restrict__ d_B_tilde)       // [naux_rows, cols]
{
    const std::size_t total = naux_rows * cols;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t r = gid / cols;
    const std::size_t c = gid % cols;
    const std::size_t P = row0 + r;

    double acc = 0.0;
    if (!transpose_metric) {
        const double* m_row = d_metric + P * naux_total + col0;
        for (std::size_t q = 0; q < naux_cols; ++q) {
            acc = std::fma(m_row[q], d_B_src[q * cols + c], acc);
        }
    } else {
        for (std::size_t q = 0; q < naux_cols; ++q) {
            acc = std::fma(d_metric[(col0 + q) * naux_total + P], d_B_src[q * cols + c], acc);
        }
    }
    d_B_tilde[gid] += acc;
}

// 3) `K[pl, mu, nu] += alpha * sum_{P=0..sub_naux-1, m=0..sub_nmo-1} A[pl_a, P, mu, m] * B[pl_b, P, nu, m]`
__global__ void gen_rik_outer_accum_kernel(
    std::size_t nplanes,
    std::size_t sub_naux,
    std::size_t nbf,
    std::size_t sub_nmo,
    double alpha,
    bool broadcast_a,
    bool broadcast_b,
    const double* __restrict__ d_A,
    const double* __restrict__ d_B,
    double* __restrict__ d_K)
{
    const std::size_t nbf2 = nbf * nbf;
    const std::size_t total = nplanes * nbf2;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t pl = gid / nbf2;
    const std::size_t mn = gid % nbf2;
    const std::size_t mu = mn / nbf;
    const std::size_t nu = mn % nbf;

    const std::size_t p_stride = nbf * sub_nmo;
    const std::size_t pl_stride = sub_naux * p_stride;
    const double* A_pl = d_A + (broadcast_a ? 0u : pl) * pl_stride;
    const double* B_pl = d_B + (broadcast_b ? 0u : pl) * pl_stride;

    double acc = 0.0;
    for (std::size_t p = 0; p < sub_naux; ++p) {
        const double* a_row = A_pl + p * p_stride + mu * sub_nmo;
        const double* b_row = B_pl + p * p_stride + nu * sub_nmo;
        for (std::size_t m = 0; m < sub_nmo; ++m) {
            acc = std::fma(a_row[m], b_row[m], acc);
        }
    }
    d_K[gid] = std::fma(alpha, acc, d_K[gid]);
}

// 4) Backtransform `Gamma_mo [sub_naux, nmo_bra, nmo_ket]` -> `D_eff [sub_naux, nbf, nbf]`:
//    Stage A: `T[P, mu, q] = sum_p C_bra[mu, p] * Gamma[P, p, q]`
//    Stage B: `D_eff[P, mu, nu] = sum_q T[P, mu, q] * C_ket[nu, q]`
__global__ void gen_gamma_backtransform_stage1_kernel(
    std::size_t sub_naux,
    std::size_t nbf,
    std::size_t nmo_bra,
    std::size_t nmo_ket,
    const double* __restrict__ d_C_bra,
    const double* __restrict__ d_Gamma,
    double* __restrict__ d_T)
{
    const std::size_t mq_tot = nbf * nmo_ket;
    const std::size_t total = sub_naux * mq_tot;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t P = gid / mq_tot;
    const std::size_t mq = gid % mq_tot;
    const std::size_t mu = mq / nmo_ket;
    const std::size_t q = mq % nmo_ket;
    const double* c_row = d_C_bra + mu * nmo_bra;
    const double* g_p = d_Gamma + P * (nmo_bra * nmo_ket) + q;

    double acc = 0.0;
    for (std::size_t p = 0; p < nmo_bra; ++p) {
        acc = std::fma(c_row[p], g_p[p * nmo_ket], acc);
    }
    d_T[gid] = acc;
}

__global__ void gen_gamma_backtransform_stage2_kernel(
    std::size_t sub_naux,
    std::size_t nbf,
    std::size_t nmo_ket,
    const double* __restrict__ d_T,
    const double* __restrict__ d_C_ket,
    double* __restrict__ d_Deff)
{
    const std::size_t nbf2 = nbf * nbf;
    const std::size_t total = sub_naux * nbf2;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t P = gid / nbf2;
    const std::size_t mn = gid % nbf2;
    const std::size_t mu = mn / nbf;
    const std::size_t nu = mn % nbf;
    const double* t_row = d_T + (P * nbf + mu) * nmo_ket;
    const double* c_row = d_C_ket + nu * nmo_ket;

    double acc = 0.0;
    for (std::size_t q = 0; q < nmo_ket; ++q) {
        acc = std::fma(t_row[q], c_row[q], acc);
    }
    d_Deff[gid] = acc;
}

// 5) 2c metric derivative contraction for `contract_3c_ri_exchange_deriv1`:
//    `- sum_{R,S,m} B_tilde_L[R, mu, m] * V^{(x)}[R, S] * B_tilde_R[S, nu, m]`
//    via `U_R[ax, R, nu, m] = sum_{S: atom(S)!=atom(R)} V^{(R,ax)}[R,S] * B_tilde_R[S, nu, m]`
//    and `U_L[ax, R, mu, m] = sum_{S: atom(S)!=atom(R)} V^{(R,ax)}[R,S] * B_tilde_L[S, mu, m]`.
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
    std::size_t cols,  // nbf * sub_nmo
    const double* __restrict__ d_Bt_L,  // [naux, cols]
    const double* __restrict__ d_Bt_R,  // [naux, cols]
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_U_L,         // [3, naux, cols]
    double* __restrict__ d_U_R)         // [3, naux, cols]
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[784];
    __shared__ double s_cart1[784];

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

        if (threadIdx.x == 0) {
            eval_general_2c_pair_blocks_serial_device(
                sp.l, sq.l,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(sq.axis_mode),
                prims + sp.prim_pair_offset, sp.nprim_pairs,
                prims + sq.prim_pair_offset, sq.nprim_pairs,
                d_terms, nterms, /*deriv_order=*/1, prescale, tables,
                s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);
        }
        __syncthreads();

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        for (int ax = 0; ax < 3; ++ax) {
            const double* blk = ao_buf + static_cast<std::size_t>(ax) * ao_sz;
            double* ul_ax = d_U_L + static_cast<std::size_t>(ax) * u_plane;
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
                        acc_l_p = std::fma(v, d_Bt_L[Q * cols + c], acc_l_p);
                    }
                    if (acc_r_p != 0.0) gpu_atomic_add_f64(ur_ax + P * cols + c, acc_r_p);
                    if (acc_l_p != 0.0) gpu_atomic_add_f64(ul_ax + P * cols + c, acc_l_p);
                }
                if (task.p != task.q) {
                    // For `(Q, P)`: `d(Q|P)/dR_Q = - (d(P|Q)/dR_P)^T`!
                    for (int b = 0; b < dq; ++b) {
                        const std::size_t Q = off_q + static_cast<std::size_t>(b);
                        double acc_r_q = 0.0;
                        double acc_l_q = 0.0;
                        for (int a = 0; a < dp; ++a) {
                            const std::size_t P = off_p + static_cast<std::size_t>(a);
                            const double v = -blk[a * dq + b];
                            acc_r_q = std::fma(v, d_Bt_R[P * cols + c], acc_r_q);
                            acc_l_q = std::fma(v, d_Bt_L[P * cols + c], acc_l_q);
                        }
                        if (acc_r_q != 0.0) gpu_atomic_add_f64(ur_ax + Q * cols + c, acc_r_q);
                        if (acc_l_q != 0.0) gpu_atomic_add_f64(ul_ax + Q * cols + c, acc_l_q);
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

void decompose_3c_bases(
    const Evaluator& ev,
    const char* caller,
    bool& p_on_bra_out,
    const BasisContext*& aux_out,
    const BasisContext*& obs_out)
{
    if (ev.braket() == BraKet::xs_xx) {
        p_on_bra_out = true;
        aux_out = &ev.bra_basis();
        obs_out = &ev.ket_basis();
    } else if (ev.braket() == BraKet::xx_xs) {
        p_on_bra_out = false;
        aux_out = &ev.ket_basis();
        obs_out = &ev.bra_basis();
    } else {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
}

void check_3c_am_limits(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int d_ord)
{
    const int fit_lim = max_am_fitting(d_ord);
    const int obs_lim = max_am(d_ord);
    if (aux_basis.max_l() > fit_lim) {
        const std::string task = (d_ord == 0) ? "3eri" : ("3eri" + std::to_string(d_ord));
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(fit_lim + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > obs_lim) {
        const std::string task = (d_ord == 0) ? "3eri" : ("3eri" + std::to_string(d_ord));
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(obs_lim + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }
}

std::vector<Df3cContractTask> build_3c_canonical_tasks(
    const Evaluator& ev,
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_begin,
    int aux_end,
    bool relative_aux_idx,
    const DeviceBasisCache& obs_cache,
    bool definite_sign,
    double eff_cutoff,
    const ShellBlockNorms* obs_dnorms = nullptr)
{
    const int d_ord = ev.deriv_order();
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

    std::vector<double> aux_ln;
    if (use_ln) {
        aux_ln.resize(static_cast<std::size_t>(aux_end - aux_begin));
        for (int p = aux_begin; p < aux_end; ++p) {
            aux_ln[static_cast<std::size_t>(p - aux_begin)] =
                estimate_unit_ln_scr_gen(aux_basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
    }

    const int nsh_obs = obs_basis.nshells();
    std::vector<Df3cContractTask> tasks;
    tasks.reserve(static_cast<std::size_t>(aux_end - aux_begin) *
                  obs_cache.host_shell_pairs.size());

    for (int p = aux_begin; p < aux_end; ++p) {
        if (aux_basis.shells()[static_cast<std::size_t>(p)].alpha.empty()) continue;
        for (std::size_t op_idx = 0; op_idx < obs_cache.host_shell_pairs.size(); ++op_idx) {
            const auto& op = obs_cache.host_shell_pairs[op_idx];
            double d_fac = 1.0;
            if (obs_dnorms != nullptr) {
                const double l1 =
                    obs_dnorms->pair_l1[static_cast<std::size_t>(op.i * nsh_obs + op.j)];
                d_fac = (op.i == op.j) ? l1 : (2.0 * l1);
                if (!(d_fac > 0.0)) continue;
            }
            if (eff_cutoff > 0.0) {
                if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                    const double bnd = sb->triplet_bound_d0(p, op.i, op.j) * abs_ps * d_fac;
                    if (bnd < eff_cutoff) continue;
                } else if (use_ln && obs_dnorms == nullptr) {
                    const double obs_ln = estimate_pair_ln_scr_gen(
                        obs_basis.shells()[static_cast<std::size_t>(op.i)],
                        obs_basis.shells()[static_cast<std::size_t>(op.j)],
                        scr_method);
                    if (!pass_ln_pair_gen(
                            aux_ln[static_cast<std::size_t>(p - aux_begin)], obs_ln, ln_cut)) {
                        continue;
                    }
                }
            }
            tasks.push_back({
                relative_aux_idx ? (p - aux_begin) : p,
                static_cast<int>(op_idx),
            });
        }
    }
    return tasks;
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
    const std::size_t set_vol = checked_mul_gen(
        n1, checked_mul_gen(n2, n3, kCaller), kCaller);
    const std::size_t total_elems = checked_mul_gen(nsets, set_vol, kCaller);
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
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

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
                            const double aux_e = estimate_unit_ln_scr_gen(
                                aux_basis.shells()[static_cast<std::size_t>(p_sh)], scr_method);
                            const double obs_e = estimate_pair_ln_scr_gen(
                                obs_basis.shells()[static_cast<std::size_t>(o1_sh)],
                                obs_basis.shells()[static_cast<std::size_t>(o2_sh)],
                                scr_method);
                            if (!pass_ln_pair_gen(aux_e, obs_e, ln_cut)) continue;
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

        DeviceBuffer<Gen3cBlockTask> d_t(ws_impl.device_id);
        d_t.upload(tasks.data(), tasks.size(), stream);

        const std::size_t c_stride = c_mult * max_ncart3;
        const std::size_t x_stride = x_mult * max_ncart3;
        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + c_stride + x_stride);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
        ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

        gen_3c_block_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
            d_t.data(), static_cast<int>(tasks.size()),
            p_on_bra, d_ord,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            n2, n3, sub_vol,
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), c_stride,
            ws_impl.d_block_xform_scratch.data(), x_stride,
            d_target);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    if (out_is_device) {
        run_s1_chunk(s1_begin, s1_end, out_or_d_out, n1);
        return;
    }

    if (total_elems <= kMaxGenChunkDoubles) {
        ws_impl.d_df_out.ensure(total_elems);
        run_s1_chunk(s1_begin, s1_end, ws_impl.d_df_out.data(), n1);
        ws_impl.d_df_out.download(out_or_d_out, total_elems, stream);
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
            if (a1 > a0 && nsets * (sub_n1 + sz) * n23 > kMaxGenChunkDoubles) break;
            sub_n1 += sz;
            ++a1;
        }
        const std::size_t sub_vol = sub_n1 * n23;
        ws_impl.d_df_out.ensure(nsets * sub_vol);
        run_s1_chunk(a0, a1, ws_impl.d_df_out.data(), sub_n1);
        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * set_vol + n1_cursor * n23,
                ws_impl.d_df_out.data() + s * sub_vol,
                sub_vol * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n1_cursor += sub_n1;
        a0 = a1;
    }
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
    const std::size_t d_elems = checked_mul_gen(
        ndens, checked_mul_gen(nbf, nbf, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_gen(ndens, naux, kCaller);

    if (ndens == 0) return;
    if (d_elems > 0 && D_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (out_elems > 0 && v_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null v_aux_out buffer");
    }
    if (gen_buffers_overlap(D_batch_or_d, d_elems, v_aux_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": D and v_aux_out overlap");
    }
    if (!io_is_device) {
        validate_gen_host_finite(D_batch_or_d, d_elems, "D", kCaller);
    }
    if (dnorms_envelope != nullptr) {
        validate_gen_shell_block_norms(*dnorms_envelope, obs_basis, kCaller);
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
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff, dn_ptr);
    if (tasks.empty()) return;

    ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);

    const double* d_D_ptr = D_batch_or_d;
    double* d_v_ptr = v_aux_batch_or_d;
    if (!io_is_device) {
        ws_impl.d_D.upload(D_batch_or_d, d_elems, stream);
        ws_impl.d_aux_vec.zero(out_elems, stream);
        d_D_ptr = ws_impl.d_D.data();
        d_v_ptr = ws_impl.d_aux_vec.data();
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
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);

    gen_3c_to_aux_batch_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
        ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, ndens,
        d_D_ptr,
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), max_ncart3,
        ws_impl.d_block_xform_scratch.data(),
        d_v_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        ws_impl.d_aux_vec.download(v_aux_batch_or_d, out_elems, stream);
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
    const std::size_t c_elems = checked_mul_gen(nvecs, naux, kCaller);
    const std::size_t out_elems = checked_mul_gen(
        nvecs, checked_mul_gen(nbf, nbf, kCaller), kCaller);

    if (nvecs == 0) return;
    if (c_elems > 0 && c_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }
    if (out_elems > 0 && J_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null J_out buffer");
    }
    if (gen_buffers_overlap(c_aux_batch_or_d, c_elems, J_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": c_aux and J_out overlap");
    }
    if (!io_is_device) {
        validate_gen_host_finite(c_aux_batch_or_d, c_elems, "c_aux", kCaller);
    }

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

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff, nullptr);
    if (tasks.empty()) return;

    ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);

    const double* d_c_ptr = c_aux_batch_or_d;
    double* d_J_ptr = J_batch_or_d;
    if (!io_is_device) {
        ws_impl.d_aux_vec.upload(c_aux_batch_or_d, c_elems, stream);
        ws_impl.d_J.zero(out_elems, stream);
        d_c_ptr = ws_impl.d_aux_vec.data();
        d_J_ptr = ws_impl.d_J.data();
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
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);

    gen_3c_from_aux_batch_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
        ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, nvecs,
        d_c_ptr,
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), max_ncart3,
        ws_impl.d_block_xform_scratch.data(),
        d_J_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        ws_impl.d_J.download(J_batch_or_d, out_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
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
    const char* const kCaller = "libaoint::gpu::contract_3c_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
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
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_gen(nbf, nbf, kCaller);

    if (ncoords > 0 && grad_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null grad_out buffer");
    }
    if ((naux > 0 && c_aux == nullptr) || (mat_elems > 0 && D == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
    }
    if (gen_buffers_overlap(c_aux, naux, grad_out, ncoords) ||
        gen_buffers_overlap(D, mat_elems, grad_out, ncoords)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps grad_out");
    }
    validate_gen_host_finite(c_aux, naux, "c_aux", kCaller);
    validate_gen_host_finite(D, mat_elems, "D", kCaller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_gen_shell_block_norms(*dn_ptr, obs_basis, kCaller);
    } else if (nbf > 0) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }

    if (ncoords > 0) std::fill_n(grad_out, ncoords, 0.0);
    if (ncoords == 0 || naux == 0 || mat_elems == 0 ||
        (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, (obs_basis.nshells() >= 0) ? 0.0 : eff_cutoff, dn_ptr);
    if (tasks.empty()) return;

    ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_grad.zero(ncoords, stream);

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
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

    gen_3c_deriv1_contract_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
        ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
        0, 0u,
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, natoms,
        ws_impl.d_aux_vec.data(),
        ws_impl.d_D.data(),
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), c_stride,
        ws_impl.d_block_xform_scratch.data(), x_stride,
        ws_impl.d_grad.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_grad.download(grad_out, ncoords, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    const char* const kCaller = "libaoint::gpu::contract_3c_deriv2";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 2) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 2");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 2);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t hess_elems = checked_mul_gen(ncoords, ncoords, kCaller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_gen(nbf, nbf, kCaller);

    if (hess_elems > 0 && hess_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null hess_out buffer");
    }
    if ((naux > 0 && c_aux == nullptr) || (mat_elems > 0 && D == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
    }
    if (gen_buffers_overlap(c_aux, naux, hess_out, hess_elems) ||
        gen_buffers_overlap(D, mat_elems, hess_out, hess_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps hess_out");
    }
    validate_gen_host_finite(c_aux, naux, "c_aux", kCaller);
    validate_gen_host_finite(D, mat_elems, "D", kCaller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_gen_shell_block_norms(*dn_ptr, obs_basis, kCaller);
    } else if (nbf > 0) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }

    if (hess_elems > 0) std::fill_n(hess_out, hess_elems, 0.0);
    if (hess_elems == 0 || naux == 0 || mat_elems == 0 ||
        (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0, dn_ptr);
    if (tasks.empty()) return;

    ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_hess.zero(hess_elems, stream);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 21u * max_ncart3;
    const std::size_t x_stride = 46u * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

    gen_3c_deriv2_contract_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
        ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
        0, 0u,
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, natoms,
        ws_impl.d_aux_vec.data(),
        ws_impl.d_D.data(),
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), c_stride,
        ws_impl.d_block_xform_scratch.data(), x_stride,
        ws_impl.d_hess.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_hess.download(hess_out, hess_elems, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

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
    const std::size_t mat_elems = checked_mul_gen(nbf, nbf, caller);
    const std::size_t in_elems = mode_to_aux ? mat_elems : naux;
    const std::size_t plane_out = mode_to_aux ? naux : mat_elems;
    const std::size_t out_elems = checked_mul_gen(sub_nc, plane_out, caller);

    if (in_elems > 0 && in_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (gen_buffers_overlap(in_buf, in_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input and output overlap");
    }
    validate_gen_host_finite(in_buf, in_elems, mode_to_aux ? "D" : "c_aux", caller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (mode_to_aux) {
        if (dn_ptr != nullptr) {
            validate_gen_shell_block_norms(*dn_ptr, obs_basis, caller);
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

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0, mode_to_aux ? dn_ptr : nullptr);
    if (tasks.empty()) return;

    ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_D.upload(in_buf, in_elems, stream);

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
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

    const std::size_t win_cap =
        std::max<std::size_t>(1u, kMaxGenChunkDoubles / std::max<std::size_t>(1u, plane_out));
    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + win_cap);
        const std::size_t win_elems = (c1 - c0) * plane_out;
        ws_impl.d_df_out.zero(win_elems, stream);

        gen_3c_deriv1_to_from_aux_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
            ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
            mode_to_aux,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, naux, c0, c1, natoms,
            ws_impl.d_D.data(),
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), c_stride,
            ws_impl.d_block_xform_scratch.data(), x_stride,
            ws_impl.d_df_out.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        ws_impl.d_df_out.download(out_buf + (c0 - coord_begin) * plane_out, win_elems, stream);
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
    const std::size_t c_elems = checked_mul_gen(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_gen(
        naux_sub, checked_mul_gen(nbf, nmo, kCaller), kCaller);

    if (c_elems > 0 && C_mo_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems == 0) return;
    if (B_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_out buffer");
    }
    if (gen_buffers_overlap(C_mo_or_d, c_elems, B_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo and B_out overlap");
    }
    if (!io_is_device) {
        validate_gen_host_finite(C_mo_or_d, c_elems, "C_mo", kCaller);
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

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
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
            ocache, definite_sign, eff_cutoff, nullptr);
        if (tasks.empty()) return;
        ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);

        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + 2u * max_ncart3);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);
        ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);

        const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(aux_sh_begin)];
        gen_3c_half_transform_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
            ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
            aux_bf0,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, nmo, C_mo_or_d,
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), max_ncart3,
            ws_impl.d_block_xform_scratch.data(),
            B_out_or_d, 0u, nmo);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Host I/O path with bounded-VRAM auxiliary-shell chunking
    ws_impl.d_D.upload(C_mo_or_d, c_elems, stream);
    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    const std::size_t row_ld = nbf * nmo;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGenChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }
        const std::size_t chunk_elems = chunk_naux * row_ld;
        ws_impl.d_df_out.zero(chunk_elems, stream);

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, eff_cutoff, nullptr);
        if (!tasks.empty()) {
            ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + 2u * max_ncart3);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);
            ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            gen_3c_half_transform_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
                aux_bf0,
                ws_impl.aux_cache_a.d_shells.data(),
                ws_impl.aux_cache_a.d_prim_pairs.data(),
                ocache.d_shells.data(),
                ocache.d_shell_pairs.data(),
                ocache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                nbf, nmo, ws_impl.d_D.data(),
                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                ws_impl.d_block_cart_scratch.data(), max_ncart3,
                ws_impl.d_block_xform_scratch.data(),
                ws_impl.d_df_out.data(), 0u, nmo);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
            ws_impl.d_df_out.download(B_out_or_d + aux_cursor * row_ld, chunk_elems, stream);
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
    const std::size_t cb_elems = checked_mul_gen(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_gen(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_gen(nmo_bra, nmo_ket, kCaller);
    const std::size_t out_elems = checked_mul_gen(naux_sub, mo_pair, kCaller);

    if ((cb_elems > 0 && C_bra_or_d == nullptr) || (ck_elems > 0 && C_ket_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems == 0) return;
    if (B_mo_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_out buffer");
    }
    if (gen_buffers_overlap(C_bra_or_d, cb_elems, B_mo_out_or_d, out_elems) ||
        gen_buffers_overlap(C_ket_or_d, ck_elems, B_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_out");
    }
    if (!io_is_device) {
        validate_gen_host_finite(C_bra_or_d, cb_elems, "C_bra_mo", kCaller);
        validate_gen_host_finite(C_ket_or_d, ck_elems, "C_ket_mo", kCaller);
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

    DeviceBuffer<double> d_C_bra(ws_impl.device_id);
    DeviceBuffer<double> d_C_ket(ws_impl.device_id);
    DeviceBuffer<double> d_B_half(ws_impl.device_id);
    const double* d_cb_ptr = C_bra_or_d;
    const double* d_ck_ptr = C_ket_or_d;
    if (!io_is_device) {
        d_C_bra.upload(C_bra_or_d, cb_elems, stream);
        d_C_ket.upload(C_ket_or_d, ck_elems, stream);
        d_cb_ptr = d_C_bra.data();
        d_ck_ptr = d_C_ket.data();
    }

    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    const std::size_t half_row_ld = nbf * nmo_ket;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * std::max(half_row_ld, mo_pair) > kMaxGenChunkDoubles) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }
        d_B_half.zero(chunk_naux * half_row_ld, stream);
        general_contract_3c_half_transform_aux_range_gpu(
            ev, p0, p1, d_ck_ptr, nmo_ket, d_B_half.data(), /*io_is_device=*/true, ws, cutoff);

        const std::size_t chunk_mo_elems = chunk_naux * mo_pair;
        double* d_mo_dst = io_is_device
            ? (B_mo_out_or_d + aux_cursor * mo_pair)
            : (ws_impl.d_df_out.ensure(chunk_mo_elems), ws_impl.d_df_out.data());

        const unsigned int blks = static_cast<unsigned int>((chunk_mo_elems + 255u) / 256u);
        gen_half_to_full_mo_kernel<<<blks, 256u, 0, stream>>>(
            chunk_naux, nbf, nmo_bra, nmo_ket,
            d_cb_ptr, d_B_half.data(), d_mo_dst);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());

        if (!io_is_device) {
            ws_impl.d_df_out.download(B_mo_out_or_d + aux_cursor * mo_pair, chunk_mo_elems, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    const std::size_t m_elems = checked_mul_gen(naux, naux, kCaller);
    const std::size_t cl_elems = checked_mul_gen(nbf, nmo, kCaller);
    const std::size_t cr_elems = checked_mul_gen(nvecs, cl_elems, kCaller);
    const std::size_t nbf2 = checked_mul_gen(nbf, nbf, kCaller);
    const std::size_t out_elems = checked_mul_gen(nvecs, nbf2, kCaller);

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
         gen_buffers_overlap(metric_inv_or_d, m_elems, K_batch_out_or_d, out_elems)) ||
        (C_left_or_d != nullptr &&
         gen_buffers_overlap(C_left_or_d, cl_elems, K_batch_out_or_d, out_elems)) ||
        (C_right_batch_or_d != nullptr &&
         gen_buffers_overlap(C_right_batch_or_d, cr_elems, K_batch_out_or_d, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_out");
    }
    if (!io_is_device) {
        if (metric_inv_or_d != nullptr) {
            validate_gen_host_finite(metric_inv_or_d, m_elems, "metric_inv_aux", kCaller);
        }
        if (C_left_or_d != nullptr) {
            validate_gen_host_finite(C_left_or_d, cl_elems, "C_left_mo", kCaller);
        }
        if (C_right_batch_or_d != nullptr) {
            validate_gen_host_finite(C_right_batch_or_d, cr_elems, "C_right_mo", kCaller);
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

    DeviceBuffer<double> d_metric(ws_impl.device_id);
    DeviceBuffer<double> d_C_sub(ws_impl.device_id);
    DeviceBuffer<double> d_B_left(ws_impl.device_id);
    DeviceBuffer<double> d_Bt_left(ws_impl.device_id);
    DeviceBuffer<double> d_B_right(ws_impl.device_id);
    DeviceBuffer<double> d_K_dev(ws_impl.device_id);

    const double* d_m_ptr = metric_inv_or_d;
    double* d_K_ptr = K_batch_out_or_d;
    if (!io_is_device) {
        d_metric.upload(metric_inv_or_d, m_elems, stream);
        d_m_ptr = d_metric.data();
        d_K_dev.zero(out_elems, stream);
        d_K_ptr = d_K_dev.data();
    }

    // Window over MO columns `[m0, m1)` so `naux * nbf * sub_nmo <= 8M` doubles (64 MB)
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, naux * nbf)));
    const int naux_sh = aux_basis.nshells();

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
        const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
        const std::size_t cols = nbf * sub_nmo;
        const std::size_t b_elems = naux * cols;

        slice_matrix_cols_to_device(
            C_left_or_d, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
        d_B_left.zero(b_elems, stream);
        general_contract_3c_half_transform_aux_range_gpu(
            ev, 0, naux_sh, d_C_sub.data(), sub_nmo, d_B_left.data(),
            /*io_is_device=*/true, ws, cutoff);

        // `B_tilde_left[Q, mu, m] = sum_P metric_inv[P, Q] * B_left[P, mu, m]` (`M^T * B_left`)
        d_Bt_left.zero(b_elems, stream);
        {
            const unsigned int blks = static_cast<unsigned int>((b_elems + 255u) / 256u);
            gen_metric_dress_kernel<<<blks, 256u, 0, stream>>>(
                naux, 0u, naux, 0u, naux, cols,
                /*transpose_metric=*/true,
                d_m_ptr, d_B_left.data(), d_Bt_left.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        for (std::size_t v = 0; v < nvecs; ++v) {
            const double* cr_src = C_right_batch_or_d + v * cl_elems;
            if (cr_src == C_left_or_d) {
                const unsigned int blks = static_cast<unsigned int>((nbf2 + 255u) / 256u);
                gen_rik_outer_accum_kernel<<<blks, 256u, 0, stream>>>(
                    1u, naux, nbf, sub_nmo, 1.0,
                    /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left.data(), d_B_left.data(),
                    d_K_ptr + v * nbf2);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else {
                slice_matrix_cols_to_device(
                    cr_src, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
                d_B_right.zero(b_elems, stream);
                general_contract_3c_half_transform_aux_range_gpu(
                    ev, 0, naux_sh, d_C_sub.data(), sub_nmo, d_B_right.data(),
                    /*io_is_device=*/true, ws, cutoff);

                const unsigned int blks = static_cast<unsigned int>((nbf2 + 255u) / 256u);
                gen_rik_outer_accum_kernel<<<blks, 256u, 0, stream>>>(
                    1u, naux, nbf, sub_nmo, 1.0,
                    /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left.data(), d_B_right.data(),
                    d_K_ptr + v * nbf2);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    if (!io_is_device) {
        d_K_dev.download(K_batch_out_or_d, out_elems, stream);
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    const std::size_t nbf2 = checked_mul_gen(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_gen(naux, naux, kCaller);
    const std::size_t out_elems = checked_mul_gen(nsets, nbf2, kCaller);

    if (out_elems > 0 && K_batch_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_out buffer");
    }
    std::size_t total_nmo = 0;
    for (std::size_t s = 0; s < nsets; ++s) {
        const std::size_t c_elems = checked_mul_gen(nbf, nmo_per_set[s], kCaller);
        if (c_elems > 0 && C_mo_sets[s] == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null C_mo set pointer");
        }
        if (C_mo_sets[s] != nullptr &&
            gen_buffers_overlap(C_mo_sets[s], c_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps K_out");
        }
        if (!io_is_device && c_elems > 0) {
            validate_gen_host_finite(C_mo_sets[s], c_elems, "C_mo", kCaller);
        }
        total_nmo += nmo_per_set[s];
    }
    if (total_nmo > 0 && nbf > 0 && naux > 0) {
        if (metric_inv_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null metric_inv_aux buffer");
        }
        if (gen_buffers_overlap(metric_inv_aux, m_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": metric_inv_aux overlaps K_out");
        }
        if (!io_is_device) {
            validate_gen_host_finite(metric_inv_aux, m_elems, "metric_inv_aux", kCaller);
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
        (deriv_order == 1) ? ncoords : checked_mul_gen(ncoords, ncoords, caller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t cb_elems = checked_mul_gen(nbf, nmo_bra, caller);
    const std::size_t ck_elems = checked_mul_gen(nbf, nmo_ket, caller);
    const std::size_t mo_pair = checked_mul_gen(nmo_bra, nmo_ket, caller);
    const std::size_t g_elems = checked_mul_gen(naux_sub, mo_pair, caller);

    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if ((cb_elems > 0 && C_bra_mo == nullptr) ||
        (ck_elems > 0 && C_ket_mo == nullptr) ||
        (g_elems > 0 && Gamma_mo == nullptr)) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (gen_buffers_overlap(C_bra_mo, cb_elems, out_buf, out_elems) ||
        gen_buffers_overlap(C_ket_mo, ck_elems, out_buf, out_elems) ||
        gen_buffers_overlap(Gamma_mo, g_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input overlaps output");
    }
    validate_gen_host_finite(C_bra_mo, cb_elems, "C_bra_mo", caller);
    validate_gen_host_finite(C_ket_mo, ck_elems, "C_ket_mo", caller);
    validate_gen_host_finite(Gamma_mo, g_elems, "Gamma_mo", caller);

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
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    DeviceBuffer<double> d_cb(ws_impl.device_id);
    DeviceBuffer<double> d_ck(ws_impl.device_id);
    DeviceBuffer<double> d_G_chunk(ws_impl.device_id);
    DeviceBuffer<double> d_T_chunk(ws_impl.device_id);
    DeviceBuffer<double> d_Deff(ws_impl.device_id);
    d_cb.upload(C_bra_mo, cb_elems, stream);
    d_ck.upload(C_ket_mo, ck_elems, stream);

    double* d_acc = nullptr;
    if (deriv_order == 1) {
        ws_impl.d_grad.zero(out_elems, stream);
        d_acc = ws_impl.d_grad.data();
    } else {
        ws_impl.d_hess.zero(out_elems, stream);
        d_acc = ws_impl.d_hess.data();
    }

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

        d_G_chunk.upload(Gamma_mo + aux_cursor * mo_pair, chunk_naux * mo_pair, stream);
        d_T_chunk.ensure(chunk_naux * nbf * nmo_ket);
        d_Deff.ensure(chunk_naux * nbf2);
        {
            const std::size_t t_elems = chunk_naux * nbf * nmo_ket;
            const unsigned int blks = static_cast<unsigned int>((t_elems + 255u) / 256u);
            gen_gamma_backtransform_stage1_kernel<<<blks, 256u, 0, stream>>>(
                chunk_naux, nbf, nmo_bra, nmo_ket,
                d_cb.data(), d_G_chunk.data(), d_T_chunk.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        {
            const std::size_t d_elems = chunk_naux * nbf2;
            const unsigned int blks = static_cast<unsigned int>((d_elems + 255u) / 256u);
            gen_gamma_backtransform_stage2_kernel<<<blks, 256u, 0, stream>>>(
                chunk_naux, nbf, nmo_ket,
                d_T_chunk.data(), d_ck.data(), d_Deff.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr);
        if (!tasks.empty()) {
            ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
            ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            if (deriv_order == 1) {
                gen_3c_deriv1_contract_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
                    0, aux_bf0,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, natoms,
                    nullptr, d_Deff.data(),
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_acc);
            } else {
                gen_3c_deriv2_contract_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
                    0, aux_bf0,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, natoms,
                    nullptr, d_Deff.data(),
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_acc);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }

    if (deriv_order == 1) {
        ws_impl.d_grad.download(out_buf, out_elems, stream);
    } else {
        ws_impl.d_hess.download(out_buf, out_elems, stream);
    }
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
    const std::size_t c_elems = checked_mul_gen(nbf, nmo, kCaller);
    const std::size_t row_ld = checked_mul_gen(nbf, nmo, kCaller);
    const std::size_t coord_plane = checked_mul_gen(naux, row_ld, kCaller);
    const std::size_t out_elems = checked_mul_gen(sub_nc, coord_plane, kCaller);

    if (c_elems > 0 && C_mo == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems > 0 && B_half_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_half_deriv_out buffer");
    }
    if (gen_buffers_overlap(C_mo, c_elems, B_half_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps B_half_deriv_out");
    }
    validate_gen_host_finite(C_mo, c_elems, "C_mo", kCaller);

    if (out_elems > 0) std::fill_n(B_half_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || c_elems == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    ws_impl.d_D.upload(C_mo, c_elems, stream);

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
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGenChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr);
        if (!tasks.empty()) {
            ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
            ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, kMaxGenChunkDoubles / std::max<std::size_t>(1u, chunk_naux * row_ld));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t win_plane = chunk_naux * row_ld;
                ws_impl.d_df_out.zero(win_nc * win_plane, stream);

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo, c0, c1, natoms,
                    ws_impl.d_D.data(),
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_half_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_plane + aux_cursor * row_ld,
                        ws_impl.d_df_out.data() + rc * win_plane,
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
    const std::size_t cb_elems = checked_mul_gen(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_gen(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_gen(nmo_bra, nmo_ket, kCaller);
    const std::size_t coord_mo_plane = checked_mul_gen(naux, mo_pair, kCaller);
    const std::size_t out_elems = checked_mul_gen(sub_nc, coord_mo_plane, kCaller);

    if ((cb_elems > 0 && C_bra_mo == nullptr) || (ck_elems > 0 && C_ket_mo == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems > 0 && B_mo_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_deriv_out buffer");
    }
    if (gen_buffers_overlap(C_bra_mo, cb_elems, B_mo_deriv_out, out_elems) ||
        gen_buffers_overlap(C_ket_mo, ck_elems, B_mo_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_deriv_out");
    }
    validate_gen_host_finite(C_bra_mo, cb_elems, "C_bra_mo", kCaller);
    validate_gen_host_finite(C_ket_mo, ck_elems, "C_ket_mo", kCaller);

    if (out_elems > 0) std::fill_n(B_mo_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || nbf == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    DeviceBuffer<double> d_cb(ws_impl.device_id);
    DeviceBuffer<double> d_ck(ws_impl.device_id);
    DeviceBuffer<double> d_B_half(ws_impl.device_id);
    d_cb.upload(C_bra_mo, cb_elems, stream);
    d_ck.upload(C_ket_mo, ck_elems, stream);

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
            ocache, definite_sign, 0.0, nullptr);
        if (!tasks.empty()) {
            ws_impl.d_df_3c_contract_tasks.upload(tasks.data(), tasks.size(), stream);
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride);
            ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride);
            ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, (8u * 1024u * 1024u) /
                        std::max<std::size_t>(1u, chunk_naux * std::max(half_ld, mo_pair)));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t nplanes = win_nc * chunk_naux;
                d_B_half.zero(nplanes * half_ld, stream);

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGenBlockThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(), static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo_ket, c0, c1, natoms,
                    d_ck.data(),
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_B_half.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const std::size_t mo_tot = nplanes * mo_pair;
                ws_impl.d_df_out.ensure(mo_tot);
                const unsigned int blks = static_cast<unsigned int>((mo_tot + 255u) / 256u);
                gen_half_to_full_mo_kernel<<<blks, 256u, 0, stream>>>(
                    nplanes, nbf, nmo_bra, nmo_ket,
                    d_cb.data(), d_B_half.data(), ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const std::size_t win_mo_plane = chunk_naux * mo_pair;
                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_mo_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_mo_plane + aux_cursor * mo_pair,
                        ws_impl.d_df_out.data() + rc * win_mo_plane,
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

    bool p_on_bra_1 = true;
    const BasisContext* aux1_ptr = nullptr;
    const BasisContext* obs1_ptr = nullptr;
    decompose_3c_bases(ev_3c_d1, kCaller, p_on_bra_1, aux1_ptr, obs1_ptr);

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
    const std::size_t nbf2 = checked_mul_gen(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_gen(naux, naux, kCaller);
    const std::size_t c_elems = checked_mul_gen(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_gen(sub_nc, nbf2, kCaller);

    if (out_elems > 0 && K_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_deriv_out buffer");
    }
    if (nbf > 0 && nmo > 0 && naux > 0) {
        if (metric_inv_aux == nullptr || C_mo == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
        }
        if (gen_buffers_overlap(metric_inv_aux, m_elems, K_deriv_out, out_elems) ||
            gen_buffers_overlap(C_mo, c_elems, K_deriv_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_deriv_out");
        }
        validate_gen_host_finite(metric_inv_aux, m_elems, "metric_inv_aux", kCaller);
        validate_gen_host_finite(C_mo, c_elems, "C_mo", kCaller);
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

    DeviceBuffer<double> d_metric(ws_impl.device_id);
    DeviceBuffer<double> d_C_sub(ws_impl.device_id);
    DeviceBuffer<double> d_B0(ws_impl.device_id);
    DeviceBuffer<double> d_Bt_R(ws_impl.device_id);
    DeviceBuffer<double> d_Bt_L(ws_impl.device_id);
    DeviceBuffer<double> d_U_R(ws_impl.device_id);
    DeviceBuffer<double> d_U_L(ws_impl.device_id);
    DeviceBuffer<double> d_K_win(ws_impl.device_id);

    d_metric.upload(metric_inv_aux, m_elems, stream);
    const bool sym_metric = is_exact_symmetric_matrix_gen(metric_inv_aux, naux);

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
    DeviceBuffer<Gen2cPairTask> d_tasks_2c(ws_impl.device_id);
    if (!tasks_2c.empty()) {
        d_tasks_2c.upload(tasks_2c.data(), tasks_2c.size(), stream);
    }

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += coord_win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + coord_win_cap);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_k_elems = win_nc * nbf2;
        d_K_win.zero(win_k_elems, stream);

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
            const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
            const std::size_t cols = nbf * sub_nmo;
            const std::size_t b_elems = naux * cols;

            slice_matrix_cols_to_device(
                C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, d_C_sub, stream);

            d_B0.zero(b_elems, stream);
            general_contract_3c_half_transform_aux_range_gpu(
                ev_3c_d0, 0, naux_sh, d_C_sub.data(), sub_nmo, d_B0.data(),
                /*io_is_device=*/true, ws, cutoff);

            // `B_tilde_R = M * B0`, `B_tilde_L = M^T * B0`
            d_Bt_R.zero(b_elems, stream);
            {
                const unsigned int blks = static_cast<unsigned int>((b_elems + 255u) / 256u);
                gen_metric_dress_kernel<<<blks, 256u, 0, stream>>>(
                    naux, 0u, naux, 0u, naux, cols,
                    /*transpose_metric=*/false,
                    d_metric.data(), d_B0.data(), d_Bt_R.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            double* d_btl_ptr = d_Bt_R.data();
            if (!sym_metric) {
                d_Bt_L.zero(b_elems, stream);
                const unsigned int blks = static_cast<unsigned int>((b_elems + 255u) / 256u);
                gen_metric_dress_kernel<<<blks, 256u, 0, stream>>>(
                    naux, 0u, naux, 0u, naux, cols,
                    /*transpose_metric=*/true,
                    d_metric.data(), d_B0.data(), d_Bt_L.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                d_btl_ptr = d_Bt_L.data();
            }

            // Term 1: 3c `d1` half-transform slices `[p0, p1)` x `[sc0, sc1)`
            if (need_3c_1) {
                bool def1 = false;
                const int nterms1 = upload_evaluator_kernel_terms(ev_3c_d1, ws_impl, def1, kCaller);
                ws_impl.aux_cache_a.prepare(
                    aux_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(), stream);
                auto& ocache = ws_impl.basis_cache;
                ocache.prepare(
                    obs_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(),
                    nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev_3c_d1);

                const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
                const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
                const std::size_t max_ncart3 =
                    static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
                const std::size_t max_y_stride =
                    static_cast<std::size_t>(
                        gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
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
                        ocache, def1, 0.0, nullptr);
                    if (!tasks1.empty()) {
                        ws_impl.d_df_3c_contract_tasks.upload(tasks1.data(), tasks1.size(), stream);
                        const unsigned int blocks = choose_bounded_blocks(
                            tasks1.size(), ws_impl.multi_processor_count,
                            max_y_stride + c_stride + x_stride);
                        ws_impl.d_block_vrr_scratch.ensure(
                            static_cast<std::size_t>(blocks) * max_y_stride);
                        ws_impl.d_block_cart_scratch.ensure(
                            static_cast<std::size_t>(blocks) * c_stride);
                        ws_impl.d_block_xform_scratch.ensure(
                            static_cast<std::size_t>(blocks) * x_stride);

                        const std::size_t step_nc = std::max<std::size_t>(
                            1u,
                            std::min(win_nc,
                                     (8u * 1024u * 1024u) /
                                         std::max<std::size_t>(1u, sub_naux * cols)));
                        const std::size_t aux_bf0 =
                            aux_basis.shell2bf()[static_cast<std::size_t>(p0)];

                        for (std::size_t sc0 = c0; sc0 < c1; sc0 += step_nc) {
                            const std::size_t sc1 = std::min(c1, sc0 + step_nc);
                            const std::size_t nc_w = sc1 - sc0;
                            ws_impl.d_df_out.zero(nc_w * sub_naux * cols, stream);

                            gen_3c_half_transform_deriv1_kernel<<<
                                blocks, kGenBlockThreads, 0, stream>>>(
                                ws_impl.d_df_3c_contract_tasks.data(),
                                static_cast<int>(tasks1.size()),
                                aux_bf0, sub_naux,
                                ws_impl.aux_cache_a.d_shells.data(),
                                ws_impl.aux_cache_a.d_prim_pairs.data(),
                                ocache.d_shells.data(),
                                ocache.d_shell_pairs.data(),
                                ocache.d_prim_pairs.data(),
                                ws_impl.d_kernel_terms.data(), nterms1,
                                ev_3c_d1.prescaled_by(), *ws_impl.tables,
                                nbf, sub_nmo, sc0, sc1, natoms,
                                d_C_sub.data(),
                                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                                ws_impl.d_block_cart_scratch.data(), c_stride,
                                ws_impl.d_block_xform_scratch.data(), x_stride,
                                ws_impl.d_df_out.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());

                            double* d_K_sub = d_K_win.data() + (sc0 - c0) * nbf2;
                            const unsigned int k_blks =
                                static_cast<unsigned int>((nc_w * nbf2 + 255u) / 256u);
                            gen_rik_outer_accum_kernel<<<k_blks, 256u, 0, stream>>>(
                                nc_w, sub_naux, nbf, sub_nmo, 1.0,
                                /*broadcast_a=*/false, /*broadcast_b=*/true,
                                ws_impl.d_df_out.data(),
                                d_Bt_R.data() + aux_off * cols,
                                d_K_sub);
                            gen_rik_outer_accum_kernel<<<k_blks, 256u, 0, stream>>>(
                                nc_w, sub_naux, nbf, sub_nmo, 1.0,
                                /*broadcast_a=*/true, /*broadcast_b=*/false,
                                d_btl_ptr + aux_off * cols,
                                ws_impl.d_df_out.data(),
                                d_K_sub);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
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

                d_U_R.zero(3u * b_elems, stream);
                double* d_ul_ptr = d_U_R.data();
                if (!sym_metric) {
                    d_U_L.zero(3u * b_elems, stream);
                    d_ul_ptr = d_U_L.data();
                } else {
                    // When `sym_metric`, `d_btl_ptr == d_Bt_R.data()`, so `U_L == U_R`!
                    d_U_L.zero(3u * b_elems, stream);
                    d_ul_ptr = d_U_L.data();
                }

                const unsigned int blocks = choose_bounded_blocks(
                    tasks_2c.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
                ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 3360u);
                ws_impl.d_block_cart_scratch.ensure(
                    static_cast<std::size_t>(blocks) * 3u * 784u);

                gen_rik_2c_deriv1_build_u_kernel<<<blocks, 64u, 0, stream>>>(
                    d_tasks_2c.data(), static_cast<int>(tasks_2c.size()),
                    ws_impl.aux_cache_b.d_shells.data(),
                    ws_impl.aux_cache_b.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms2,
                    ev_2c_d1->prescaled_by(), *ws_impl.tables,
                    naux, cols,
                    d_btl_ptr, d_Bt_R.data(),
                    ws_impl.d_block_vrr_scratch.data(),
                    ws_impl.d_block_cart_scratch.data(),
                    d_ul_ptr, d_U_R.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const unsigned int k_blks =
                    static_cast<unsigned int>((win_k_elems + 255u) / 256u);
                gen_rik_2c_deriv1_accum_k_kernel<<<k_blks, 256u, 0, stream>>>(
                    naux_sh, ws_impl.aux_cache_b.d_shells.data(),
                    naux, nbf, sub_nmo, c0, c1, natoms,
                    d_btl_ptr, d_Bt_R.data(),
                    d_ul_ptr, d_U_R.data(),
                    d_K_win.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        d_K_win.download(K_deriv_out + (c0 - coord_begin) * nbf2, win_k_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu::detail
