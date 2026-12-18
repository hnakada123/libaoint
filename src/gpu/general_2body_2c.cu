// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU evaluators, nuclear derivative contractions, and skeleton
// response contractions for 2-centre (`BraKet::xs_xs`) general isotropic
// two-body operators (`delta`, `cgtg`, `cgtg_x_coulomb`, `delcgtg2`, `r12`,
// `stg`, `stg_x_coulomb` / `yukawa`, and multi-term `GpuKernelTerm` expansions).

#include "general_2body_kernels.cuh"

#include "driver_common.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr std::size_t kMaxGen2cChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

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
    const char* const caller =
        out_is_device ? "libaoint::gpu::compute2c_block_device" : "libaoint::gpu::compute2c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
    }
    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (bra_sh_begin < 0 || bra_sh_end < bra_sh_begin || bra_sh_end > bra_basis.nshells() ||
        ket_sh_begin < 0 || ket_sh_end < ket_sh_begin || ket_sh_end > ket_basis.nshells()) {
        throw std::out_of_range(std::string(caller) + ": shell slice out of range");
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
    const std::size_t plane_elems = checked_mul_size(nbf_sub_bra, nbf_sub_ket, caller);
    const std::size_t total_elems = checked_mul_size(nsets, plane_elems, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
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
                estimate_unit_ln_scr(bra_basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
        ket_ln.resize(static_cast<std::size_t>(ket_sh_end - ket_sh_begin));
        for (int q = ket_sh_begin; q < ket_sh_end; ++q) {
            ket_ln[static_cast<std::size_t>(q - ket_sh_begin)] =
                estimate_unit_ln_scr(ket_basis.shells()[static_cast<std::size_t>(q)], scr_method);
        }
    }

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t ket_bf0 =
        (ket_sh_begin < ket_sh_end) ? k_sh2bf[static_cast<std::size_t>(ket_sh_begin)] : 0u;

    std::vector<Gen2cBlockTask> tasks;
    auto run_bra_chunk = [&](int b0, int b1, double* d_target, std::size_t sub_bra_nbf) {
        const std::size_t sub_plane = sub_bra_nbf * nbf_sub_ket;
        const std::size_t sub_tot = nsets * sub_plane;
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_target, 0, sub_tot * sizeof(double), stream));

        const std::size_t bra_bf0 = b_sh2bf[static_cast<std::size_t>(b0)];
        tasks.clear();
        tasks.reserve(static_cast<std::size_t>(b1 - b0) *
                      static_cast<std::size_t>(ket_sh_end - ket_sh_begin));

        for (int p = b0; p < b1; ++p) {
            for (int q = ket_sh_begin; q < ket_sh_end; ++q) {
                if (eff_cutoff > 0.0) {
                    if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                        const double bnd = sb->aux_pair_bound_d0(p, q) * abs_ps;
                        if (bnd < eff_cutoff) continue;
                    } else if (use_ln_scr) {
                        if (!pass_ln_pair(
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

        GpuScratchScope scope(ws_impl.scratch_arena, stream);
        Gen2cBlockTask* d_t = scope.alloc<Gen2cBlockTask>(tasks.size());
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_t,
            tasks.data(),
            tasks.size() * sizeof(Gen2cBlockTask),
            cudaMemcpyHostToDevice,
            stream));

        const unsigned int blocks =
            choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 4320u + 6u * 1296u);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 4320u, stream);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 6u * 1296u, stream);

        gen_2c_block_kernel<<<blocks, 64u, 0, stream>>>(
            d_t, static_cast<int>(tasks.size()),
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
    };

    if (out_is_device) {
        run_bra_chunk(bra_sh_begin, bra_sh_end, out_or_d_out, nbf_sub_bra);
        return;
    }

    if (total_elems <= kMaxGen2cChunkDoubles) {
        ws_impl.d_df_out.ensure(total_elems, stream);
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
            if (b1 > b0 && nsets * (sub_rows + sh_sz) * nbf_sub_ket > kMaxGen2cChunkDoubles) {
                break;
            }
            sub_rows += sh_sz;
            ++b1;
        }
        const std::size_t sub_plane = sub_rows * nbf_sub_ket;
        const std::size_t sub_tot = nsets * sub_plane;
        ws_impl.d_df_out.ensure(sub_tot, stream);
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
    const char* const caller = "libaoint::gpu::contract_2c_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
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
    const std::size_t mat_elems = checked_mul_size(naux, naux, caller);
    if (ncoords > 0 && grad_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null grad_out buffer");
    }
    if (mat_elems > 0 && D_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D_aux buffer");
    }
    if (buffers_overlap(D_aux, mat_elems, grad_out, ncoords)) {
        throw std::invalid_argument(std::string(caller) + ": D_aux and grad_out overlap");
    }
    validate_host_finite(D_aux, mat_elems, "D_aux", caller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_shell_block_norms(*dn_ptr, basis, caller);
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
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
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
                estimate_unit_ln_scr(basis.shells()[static_cast<std::size_t>(p)], scr_method);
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
                !pass_ln_pair(
                    sh_ln[static_cast<std::size_t>(p)],
                    sh_ln[static_cast<std::size_t>(q)],
                    ln_cut)) {
                continue;
            }
            tasks.push_back({p, q});
        }
    }
    if (tasks.empty()) return;

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    Gen2cPairTask* d_t = scope.alloc<Gen2cPairTask>(tasks.size());
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_t,
        tasks.data(),
        tasks.size() * sizeof(Gen2cPairTask),
        cudaMemcpyHostToDevice,
        stream));
    ws_impl.d_D.upload(D_aux, mat_elems, stream);
    ws_impl.d_grad.zero(ncoords, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 3360u, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 3u * 784u, stream);

    gen_2c_deriv1_contract_kernel<<<blocks, 32u, 0, stream>>>(
        d_t, static_cast<int>(tasks.size()),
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
    const char* const caller = "libaoint::gpu::contract_2c_deriv2";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 2) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 2");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (basis.max_l() > max_am_fitting(2)) {
        throw lmax_exceeded(
            "2eri2",
            static_cast<std::size_t>(max_am_fitting(2) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t hess_elems = checked_mul_size(ncoords, ncoords, caller);
    const std::size_t naux = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(naux, naux, caller);
    if (hess_elems > 0 && hess_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null hess_out buffer");
    }
    if (mat_elems > 0 && D_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D_aux buffer");
    }
    if (buffers_overlap(D_aux, mat_elems, hess_out, hess_elems)) {
        throw std::invalid_argument(std::string(caller) + ": D_aux and hess_out overlap");
    }
    validate_host_finite(D_aux, mat_elems, "D_aux", caller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_shell_block_norms(*dn_ptr, basis, caller);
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
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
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
                estimate_unit_ln_scr(basis.shells()[static_cast<std::size_t>(p)], scr_method);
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
                !pass_ln_pair(
                    sh_ln[static_cast<std::size_t>(p)],
                    sh_ln[static_cast<std::size_t>(q)],
                    ln_cut)) {
                continue;
            }
            tasks.push_back({p, q});
        }
    }
    if (tasks.empty()) return;

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    Gen2cPairTask* d_t = scope.alloc<Gen2cPairTask>(tasks.size());
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_t,
        tasks.data(),
        tasks.size() * sizeof(Gen2cPairTask),
        cudaMemcpyHostToDevice,
        stream));
    ws_impl.d_D.upload(D_aux, mat_elems, stream);
    ws_impl.d_hess.zero(hess_elems, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 2520u + 6u * 441u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 2520u, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 6u * 441u, stream);

    gen_2c_deriv2_contract_kernel<<<blocks, 32u, 0, stream>>>(
        d_t, static_cast<int>(tasks.size()),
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
    const char* const caller = "libaoint::gpu::contract_2c_deriv1_to_aux";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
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
        throw std::out_of_range(std::string(caller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t naux = basis.nbf();
    const std::size_t out_elems = checked_mul_size(sub_nc, naux, caller);
    if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null c_aux");
    }
    if (out_elems > 0 && w_aux_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null w_aux_deriv_out");
    }
    if (buffers_overlap(c_aux, naux, w_aux_deriv_out, out_elems)) {
        throw std::invalid_argument(
            std::string(caller) + ": c_aux and w_aux_deriv_out overlap");
    }
    validate_host_finite(c_aux, naux, "c_aux", caller);

    if (out_elems > 0) std::fill_n(w_aux_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || naux == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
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

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    Gen2cPairTask* d_t = scope.alloc<Gen2cPairTask>(tasks.size());
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_t,
        tasks.data(),
        tasks.size() * sizeof(Gen2cPairTask),
        cudaMemcpyHostToDevice,
        stream));
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_df_out.zero(out_elems, stream);

    const unsigned int blocks =
        choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * 3360u, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * 3u * 784u, stream);

    gen_2c_deriv1_to_aux_kernel<<<blocks, 32u, 0, stream>>>(
        d_t, static_cast<int>(tasks.size()),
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

}  // namespace libaoint::gpu::detail
