// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU whole-basis direct contraction drivers for arbitrary-grid
// electrostatic potential integrals (`to_grids` `d0..d2`, `from_grids` `d0`)
// plus shared Hermite `Phi0` wave executors and grid contract validation helpers.

#include "libaoint/gpu/grid_potential.h"

#include "libaoint/config.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "grid/grid_drivers.hpp"
#include "grid/grid_potential_contract_common.hpp"
#include "grid/grid_potential_contraction_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr std::size_t kMaxPhiPoolWaveDoubles = 2u * 1024u * 1024u;  // 16 MB

// ---------------------------------------------------------------------------
// Kernel 1: `1 thread = 1 grid point` Hermite `Phi0` contraction (`d0..d2`)
// Static shared memory: 0 B.
// ---------------------------------------------------------------------------
template <int MaxLExt>
__global__ void grid_to_grids_eval_kernel(
    int deriv_order,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights_opt,
    std::size_t chunk_n,
    const GpuGridPrimPhiMeta* __restrict__ d_prim_metas,
    std::size_t n_prims,
    const double* __restrict__ d_phi_pool,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ d_out_chunk)
{
    const std::size_t g =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (g >= chunk_n) return;

    const double wg = (d_weights_opt != nullptr) ? d_weights_opt[g] : 1.0;
    const int n_comp = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 3 : 6);
    double acc[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    accumulate_grid_point_from_phi0_device<MaxLExt>(
        deriv_order, d_grids_xyz + 3u * g, wg,
        d_prim_metas, n_prims, d_phi_pool, rsh, tables, acc);

    double* dst = d_out_chunk + g * static_cast<std::size_t>(n_comp);
    for (int k = 0; k < n_comp; ++k) {
        dst[k] += acc[k];
    }
}

void launch_grid_to_grids_eval_kernel(
    int max_l_ext,
    int deriv_order,
    const double* d_grids_xyz,
    const double* d_weights_opt,
    std::size_t chunk_n,
    const GpuGridPrimPhiMeta* d_prim_metas,
    std::size_t n_prims,
    const double* d_phi_pool,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* d_out_chunk,
    cudaStream_t stream)
{
    if (chunk_n == 0 || n_prims == 0) return;
    constexpr unsigned int kThreads = 128u;
    const auto blocks = static_cast<unsigned int>((chunk_n + kThreads - 1u) / kThreads);
    if (max_l_ext <= 4) {
        grid_to_grids_eval_kernel<4><<<blocks, kThreads, 0, stream>>>(
            deriv_order, d_grids_xyz, d_weights_opt, chunk_n,
            d_prim_metas, n_prims, d_phi_pool, rsh, tables, d_out_chunk);
    } else if (max_l_ext <= 8) {
        grid_to_grids_eval_kernel<8><<<blocks, kThreads, 0, stream>>>(
            deriv_order, d_grids_xyz, d_weights_opt, chunk_n,
            d_prim_metas, n_prims, d_phi_pool, rsh, tables, d_out_chunk);
    } else {
        grid_to_grids_eval_kernel<12><<<blocks, kThreads, 0, stream>>>(
            deriv_order, d_grids_xyz, d_weights_opt, chunk_n,
            d_prim_metas, n_prims, d_phi_pool, rsh, tables, d_out_chunk);
    }
}

// Shared-memory 2-axis `xl_cartesian` -> `(mode_a, mode_b)` transform &
// symmetric accumulation into `d_V_out` for a 128-thread cooperative block.
__device__ void block_transform_and_accum_symmetric_1e_pair_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    std::size_t nbf,
    double* __restrict__ s_buf0,
    double* __restrict__ s_buf1,
    double* __restrict__ d_V_out)
{
    const double* cur = block_transform_2axis_scaled_device(
        sa.l, sb.l,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, ftab, s_buf0, s_buf1);

    const int dim_a = sa.dim_out;
    const int dim_b = sb.dim_out;
    const auto row0 = static_cast<std::size_t>(sa.bf_offset);
    const auto col0 = static_cast<std::size_t>(sb.bf_offset);
    const int out_tot = dim_a * dim_b;

    for (int idx = static_cast<int>(threadIdx.x); idx < out_tot; idx += kGridContractThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        const std::size_t mu = row0 + static_cast<std::size_t>(a);
        const std::size_t nu = col0 + static_cast<std::size_t>(b);
        const double val = cur[idx];
        d_V_out[mu * nbf + nu] += val;
        if (sh_i != sh_j) {
            d_V_out[nu * nbf + mu] += val;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: `1 block (128 threads) = 1 canonical shell pair` cooperative
// `from_grids` (`d0`) potential matrix builder.
// Static shared memory: `(455 + 3*637 + 2*784) * 8 = 31,472 B` (30.7 KB < 48 KB).
// ---------------------------------------------------------------------------
template <int MaxL0>
__global__ __launch_bounds__(kGridContractThreads) void grid_from_grids_coop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights,
    std::size_t chunk_n,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    double* __restrict__ d_V_out)
{
    __shared__ double s_r_sum[455];
    __shared__ double s_e[3][637];
    __shared__ double s_tile0[784];
    __shared__ double s_tile1[784];

    constexpr int kMaxNHerm = (MaxL0 + 1) * (MaxL0 + 2) * (MaxL0 + 3) / 6;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int l_tot = la + lb;
        const int nherm = gpu_num_hermite(l_tot);
        const int stride_t = l_tot + 1;

        for (int idx = static_cast<int>(threadIdx.x); idx < cart_sz; idx += kGridContractThreads) {
            s_tile0[idx] = 0.0;
        }
        __syncthreads();

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double zeta = alpha + beta;
                const double inv_z = 1.0 / zeta;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double sigma = 0.5 * inv_z;
                const double pref = (4.0 * kGpuPi * sigma) * scale;
                const double wa = alpha * inv_z;
                const double wb = beta * inv_z;

                for (int h = static_cast<int>(threadIdx.x); h < nherm; h += kGridContractThreads) {
                    s_r_sum[h] = 0.0;
                }
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    compute_e_coeffs_1d_device(
                        la, lb, stride_t, sigma, -wb * ab[ax], wa * ab[ax], s_e[ax]);
                }
                __syncthreads();

                double my_r_sum[kMaxNHerm];
                double r_a[kMaxNHerm];
                double r_b[kMaxNHerm];
                for (int h = 0; h < nherm; ++h) my_r_sum[h] = 0.0;

                for (std::size_t g = static_cast<std::size_t>(threadIdx.x);
                     g < chunk_n;
                     g += static_cast<std::size_t>(kGridContractThreads)) {
                    const double wg = d_weights[g];
                    if (wg == 0.0) continue;
                    const double* R = eval_coulomb_1e_charge_r_device(
                        l_tot, zeta, wa, wb,
                        sa.center, sb.center, d_grids_xyz + 3u * g,
                        wg, 0.0, false, rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm; ++h) {
                        my_r_sum[h] += R[h];
                    }
                }

                for (int h = 0; h < nherm; ++h) {
                    const double wsum = warp_reduce_sum_f64(my_r_sum[h]);
                    if (lane == 0 && wsum != 0.0) {
                        gpu_atomic_add_f64(&s_r_sum[h], wsum);
                    }
                }
                __syncthreads();

                for (int idx = static_cast<int>(threadIdx.x);
                     idx < cart_sz;
                     idx += kGridContractThreads) {
                    const int ia = idx / nb;
                    const int ib = idx % nb;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double val = contract_nuclear_elem_from_r_device(
                        lb, stride_t, ca_c, cb_c,
                        s_e[0], s_e[1], s_e[2], s_r_sum, *tables.hermite12);
                    s_tile0[idx] = std::fma(pref, val, s_tile0[idx]);
                }
                __syncthreads();
            }
        }

        block_transform_and_accum_symmetric_1e_pair_device(
            task.i, task.j, sa, sb, prescale, *tables.fused_xform,
            nbf, s_tile0, s_tile1, d_V_out);
        __syncthreads();
    }
}


struct GpuGridDevicePhiPairTask {
    int i = 0;
    int j = 0;
    int prim_task_begin = 0;
    int prim_task_count = 0;
};

struct GpuGridDevicePhiPrimTask {
    double alpha = 0.0;
    double beta = 0.0;
    double pref = 0.0;
    double sigma = 0.0;
    double wa = 0.0;
    double wb = 0.0;
    std::size_t phi_offset = 0;
};

// Device-resident `Phi0` wave builder (`1 block = 1 canonical shell pair`).
// Static shared memory: `(3*637 + 2*784)*8 + 4` = 27,836 B (27.2 KB < 48 KB).
__global__ __launch_bounds__(kGridContractThreads) void grid_build_phi0_wave_coop_kernel(
    const GpuGridDevicePhiPairTask* __restrict__ pair_tasks,
    int num_pair_tasks,
    const GpuGridDevicePhiPrimTask* __restrict__ prim_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_phi_pool)
{
    __shared__ double s_e[3][637];
    __shared__ double s_w0[784];
    __shared__ double s_w1[784];
    __shared__ int s_any_w;

    const auto& H = *tables.hermite12;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_pair_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const GpuGridDevicePhiPairTask pt = pair_tasks[t_idx];
        if (pt.prim_task_count <= 0) continue;

        const GpuOneBodyShell sa = shells[pt.i];
        const GpuOneBodyShell sb = shells[pt.j];

        const double* w_cart = block_load_and_transform_pair_weight_device<kGridContractThreads>(
            pt.i, pt.j, sa, sb, d_D, nbf, prescale, *tables.fused_xform, s_w0, s_w1);

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;

        if (threadIdx.x == 0) {
            int nz = 0;
            for (int k = 0; k < cart_sz; ++k) {
                if (w_cart[k] != 0.0) {
                    nz = 1;
                    break;
                }
            }
            s_any_w = nz;
        }
        __syncthreads();
        if (s_any_w == 0) continue;

        const int l0 = la + lb;
        const int stride_t = l0 + 1;
        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };

        for (int p = 0; p < pt.prim_task_count; ++p) {
            const GpuGridDevicePhiPrimTask pm = prim_tasks[pt.prim_task_begin + p];
            if (threadIdx.x < 3u) {
                const int ax = static_cast<int>(threadIdx.x);
                compute_e_coeffs_1d_device(
                    la, lb, stride_t, pm.sigma, -pm.wb * ab[ax], pm.wa * ab[ax], s_e[ax]);
            }
            __syncthreads();

            const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                lb, 0, 0, stride_t, pm.alpha, pm.beta, pm.sigma, -pm.wb * ab[0], pm.wa * ab[0]);
            const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                lb, 0, 0, stride_t, pm.alpha, pm.beta, pm.sigma, -pm.wb * ab[1], pm.wa * ab[1]);
            const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                lb, 0, 0, stride_t, pm.alpha, pm.beta, pm.sigma, -pm.wb * ab[2], pm.wa * ab[2]);

            double* dst_phi0 = d_phi_pool + pm.phi_offset;
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < cart_sz;
                 idx += kGridContractThreads) {
                const double w = pm.pref * w_cart[idx];
                if (w == 0.0) continue;
                const GpuCcaComp ca_c = gpu_cca_component(la, idx / nb);
                const GpuCcaComp cb_c = gpu_cca_component(lb, idx % nb);
                accumulate_hermite_phi_elem_device<true>(
                    ca_c, cb_c, 0, 0, 0, w,
                    s_e[0], px, s_e[1], py, s_e[2], pz, H, dst_phi0);
            }
            __syncthreads();
        }
    }
}

// Stream-ordered zero-copy device execution of `to_grids` (`d0..d2`, optional
// `d_weights_opt`) without host `d_D` downloads or `cudaStreamSynchronize`.
// Assumes caller has already zero-initialized `d_out_grids` on `ws.cuda_stream()`.

}  // namespace

void validate_basis_and_engine_for_grid_contract(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    int required_deriv_order,  // < 0 allows {0, 1, 2}
    const char* caller)
{
    const double prescale = eng.prescaled_by();
    if (!std::isfinite(prescale)) {
        throw std::invalid_argument(std::string(caller) + ": prescale must be finite");
    }
    const int d_ord = eng.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(std::string(caller) + ": unsupported derivative order");
    }
    if (required_deriv_order >= 0 && d_ord != required_deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires GridPotentialEngine with deriv_order == " +
            std::to_string(required_deriv_order));
    }

    const int max_l_eng = static_cast<int>(eng.max_l());
    const int deriv_lim = max_am(d_ord);
    const int nsh = ctx.nshells();
    for (int s = 0; s < nsh; ++s) {
        const int l = ctx.shell(s).contr[0].l;
        if (l > max_l_eng) {
            throw lmax_exceeded(
                "grid_potential",
                static_cast<std::size_t>(max_l_eng + 1),
                static_cast<std::size_t>(l));
        }
        if (l > deriv_lim) {
            throw lmax_exceeded(
                "grid_potential",
                static_cast<std::size_t>(deriv_lim + 1),
                static_cast<std::size_t>(l));
        }
    }
}

void validate_grids_and_weights_raw(
    const double* grids_xyz,
    const double* weights,
    bool require_weights,
    bool io_is_device,
    std::size_t ngrids,
    const char* caller)
{
    if (ngrids == 0) return;
    const std::size_t grids_doubles = checked_mul_size(3u, ngrids, caller);
    (void)checked_mul_size(sizeof(double), grids_doubles, caller);
    if (grids_xyz == nullptr) {
        throw std::invalid_argument(
            std::string(caller) + (io_is_device ? ": null d_grids_xyz buffer" : ": null grids pointer"));
    }
    if (!io_is_device) {
        for (std::size_t g = 0; g < ngrids; ++g) {
            if (!std::isfinite(grids_xyz[3u * g + 0u]) ||
                !std::isfinite(grids_xyz[3u * g + 1u]) ||
                !std::isfinite(grids_xyz[3u * g + 2u])) {
                throw std::invalid_argument(
                    std::string(caller) + ": grid coordinates must be finite");
            }
        }
    }
    if (require_weights) {
        if (weights == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + (io_is_device ? ": null d_weights buffer" : ": null weights pointer"));
        }
        if (!io_is_device) {
            for (std::size_t g = 0; g < ngrids; ++g) {
                if (!std::isfinite(weights[g])) {
                    throw std::invalid_argument(
                        std::string(caller) + ": grid weights must be finite");
                }
            }
        }
    }
}


// Builds canonical `OneBodyPairTask` list (`0 <= j <= i < nshells`)
void build_canonical_pair_tasks_host(
    int nshells,
    std::vector<OneBodyPairTask>& tasks_out)
{
    const auto n = static_cast<std::size_t>(std::max(0, nshells));
    tasks_out.clear();
    tasks_out.reserve(n * (n + 1u) / 2u);
    for (int i = 0; i < nshells; ++i) {
        for (int j = 0; j <= i; ++j) {
            OneBodyPairTask t{};
            t.i = i;
            t.j = j;
            tasks_out.push_back(t);
        }
    }
}

// Executes `to_grids`-style Hermite `Phi0` projection and grid contraction
// (`weights_opt == nullptr` for `contract_grid_potential_to_grids`,
//  `weights_opt != nullptr` for `grad_grids_out` / `hess_grids_diag_out`).
void execute_phi0_to_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const double* grids_xyz,
    const double* weights_opt,
    std::size_t ngrids,
    double* out_grids,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const int deriv_order = eng.deriv_order();
    const std::size_t n_comp =
        (deriv_order == 0) ? 1u : ((deriv_order == 1) ? 3u : 6u);
    const std::size_t nbf = ctx.nbf();
    const int nsh = ctx.nshells();
    const double prescale = eng.prescaled_by();
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& ob_cache = ws_impl.one_body_cache_a;
    ob_cache.prepare(
        ctx,
        eng.cartesian_shell_normalization(),
        eng.solid_harmonics_ordering(),
        stream);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& host_tables = ::libaoint::detail::builtin_gpu_table_views();
    const auto& host_shells = ob_cache.host_shells;
    const auto& basis_shells = ctx.shells();

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    const std::size_t max_chunk = std::min(kGridChunkPoints, ngrids);
    double* d_grids_xyz = scope.alloc<double>(3u * max_chunk);
    double* d_grid_weights =
        (weights_opt != nullptr) ? scope.alloc<double>(max_chunk) : nullptr;
    double* d_grid_out = scope.alloc<double>(n_comp * max_chunk);

    // Stream waves of pre-projected non-zero primitive pairs (`<= 16 MB` per wave)
    std::vector<GpuGridPrimPhiMeta> wave_metas;
    std::vector<double> wave_phi_pool;
    wave_metas.reserve(4096);
    wave_phi_pool.reserve(65536);

    std::vector<double> w_buf0(784), w_buf1(784), phi_tmp(455);
    int wave_max_l_ext = 0;
    bool first_wave = true;

    auto flush_wave = [&]() {
        if (wave_metas.empty()) return;
        GpuScratchScope wave_scope(ws_impl.scratch_arena, stream);
        GpuGridPrimPhiMeta* d_wave_metas =
            wave_scope.upload(wave_metas.data(), wave_metas.size());
        double* d_wave_pool =
            wave_scope.upload(wave_phi_pool.data(), wave_phi_pool.size());

        for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
            const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
            const std::size_t chunk_elems = n_comp * chunk_n;
            scope.copy_h2d(d_grids_xyz, grids_xyz + 3u * g0, 3u * chunk_n);
            if (weights_opt != nullptr) {
                scope.copy_h2d(d_grid_weights, weights_opt + g0, chunk_n);
            }
            if (first_wave) {
                scope.memset_zero(d_grid_out, chunk_elems);
            } else {
                scope.copy_h2d(d_grid_out, out_grids + g0 * n_comp, chunk_elems);
            }

            launch_grid_to_grids_eval_kernel(
                wave_max_l_ext,
                deriv_order,
                d_grids_xyz,
                d_grid_weights,
                chunk_n,
                d_wave_metas,
                wave_metas.size(),
                d_wave_pool,
                rsh,
                tables_view,
                d_grid_out,
                stream);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            scope.copy_d2h(out_grids + g0 * n_comp, d_grid_out, chunk_elems);
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        first_wave = false;
        wave_metas.clear();
        wave_phi_pool.clear();
        wave_max_l_ext = 0;
    };

    for (int i = 0; i < nsh; ++i) {
        const GpuOneBodyShell& sa = host_shells[static_cast<std::size_t>(i)];
        const Shell& sha = basis_shells[static_cast<std::size_t>(i)];
        if (sa.nprims <= 0) continue;

        for (int j = 0; j <= i; ++j) {
            const GpuOneBodyShell& sb = host_shells[static_cast<std::size_t>(j)];
            const Shell& shb = basis_shells[static_cast<std::size_t>(j)];
            if (sb.nprims <= 0) continue;

            load_1e_pair_weight_component_device(
                i, j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
                /*antisym_offdiag=*/false, D, nbf, w_buf0.data());
            const double* w_cart = transform_2axis_weight_transpose_serial_device(
                sa.l, sb.l,
                static_cast<GpuAxisMode>(sa.axis_mode),
                static_cast<GpuAxisMode>(sb.axis_mode),
                prescale, *host_tables.fused_transform_tables, w_buf0.data(), w_buf1.data());

            const int cart_sz = gpu_ncart(sa.l) * gpu_ncart(sb.l);
            bool any_w = false;
            for (int k = 0; k < cart_sz; ++k) {
                if (w_cart[k] != 0.0) {
                    any_w = true;
                    break;
                }
            }
            if (!any_w) continue;

            const int l0 = sa.l + sb.l;
            const int nherm0 = gpu_num_hermite(l0);

            for (std::size_t ipa = 0; ipa < sha.alpha.size(); ++ipa) {
                const double alpha = sha.alpha[ipa];
                const double ca = sha.contr[0].coeff[ipa];
                if (ca == 0.0) continue;
                for (std::size_t ipb = 0; ipb < shb.alpha.size(); ++ipb) {
                    const double beta = shb.alpha[ipb];
                    const double cb = shb.contr[0].coeff[ipb];
                    if (cb == 0.0) continue;

                    double zeta = 0.0, wa = 0.0, wb = 0.0;
                    if (!build_prim_pair_phi0_serial_device(
                            sa.l, sb.l, sa.center, sb.center,
                            alpha, ca, beta, cb, w_cart,
                            *host_tables.hermite_tables_12, zeta, wa, wb, phi_tmp.data())) {
                        continue;
                    }

                    if (wave_phi_pool.size() + static_cast<std::size_t>(nherm0) >
                            kMaxPhiPoolWaveDoubles &&
                        !wave_metas.empty()) {
                        flush_wave();
                    }

                    GpuGridPrimPhiMeta pm{};
                    pm.zeta = zeta;
                    pm.wa = wa;
                    pm.wb = wb;
                    pm.A[0] = sa.center[0]; pm.A[1] = sa.center[1]; pm.A[2] = sa.center[2];
                    pm.B[0] = sb.center[0]; pm.B[1] = sb.center[1]; pm.B[2] = sb.center[2];
                    pm.l0 = l0;
                    pm.phi_offset = static_cast<int>(wave_phi_pool.size());
                    wave_metas.push_back(pm);
                    wave_phi_pool.insert(
                        wave_phi_pool.end(),
                        phi_tmp.begin(),
                        phi_tmp.begin() + nherm0);
                    wave_max_l_ext = std::max(wave_max_l_ext, l0 + deriv_order);
                }
            }
        }
    }
    flush_wave();
}



void execute_phi0_to_grids_device_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_D,
    const double* d_grids_xyz,
    const double* d_weights_opt,
    std::size_t ngrids,
    double* d_out_grids,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const int deriv_order = eng.deriv_order();
    const std::size_t n_comp =
        (deriv_order == 0) ? 1u : ((deriv_order == 1) ? 3u : 6u);
    const std::size_t nbf = ctx.nbf();
    const int nsh = ctx.nshells();
    const double prescale = eng.prescaled_by();
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& ob_cache = ws_impl.one_body_cache_a;
    ob_cache.prepare(
        ctx,
        eng.cartesian_shell_normalization(),
        eng.solid_harmonics_ordering(),
        stream);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& host_shells = ob_cache.host_shells;
    const auto& basis_shells = ctx.shells();

    std::vector<GpuGridDevicePhiPairTask> wave_pair_tasks;
    std::vector<GpuGridDevicePhiPrimTask> wave_prim_tasks;
    std::vector<GpuGridPrimPhiMeta> wave_metas;
    wave_pair_tasks.reserve(1024);
    wave_prim_tasks.reserve(4096);
    wave_metas.reserve(4096);

    std::size_t wave_phi_doubles = 0;
    int wave_max_l_ext = 0;

    auto flush_wave_device = [&]() {
        if (wave_metas.empty()) return;
        GpuScratchScope wave_scope(ws_impl.scratch_arena, stream);
        GpuGridDevicePhiPairTask* d_pair_tasks =
            wave_scope.upload(wave_pair_tasks.data(), wave_pair_tasks.size());
        GpuGridDevicePhiPrimTask* d_prim_tasks =
            wave_scope.upload(wave_prim_tasks.data(), wave_prim_tasks.size());
        GpuGridPrimPhiMeta* d_wave_metas =
            wave_scope.upload(wave_metas.data(), wave_metas.size());
        double* d_wave_pool = wave_scope.zero<double>(wave_phi_doubles);

        const unsigned int build_blocks = static_cast<unsigned int>(std::min<std::size_t>(
            wave_pair_tasks.size(),
            static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
        grid_build_phi0_wave_coop_kernel<<<
            build_blocks, kGridContractThreads, 0, stream>>>(
            d_pair_tasks, static_cast<int>(wave_pair_tasks.size()),
            d_prim_tasks, ob_cache.d_shells.data(),
            d_D, nbf, prescale, tables_view, d_wave_pool);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());

        for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
            const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
            launch_grid_to_grids_eval_kernel(
                wave_max_l_ext,
                deriv_order,
                d_grids_xyz + 3u * g0,
                (d_weights_opt != nullptr) ? (d_weights_opt + g0) : nullptr,
                chunk_n,
                d_wave_metas,
                wave_metas.size(),
                d_wave_pool,
                rsh,
                tables_view,
                d_out_grids + g0 * n_comp,
                stream);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        wave_pair_tasks.clear();
        wave_prim_tasks.clear();
        wave_metas.clear();
        wave_phi_doubles = 0;
        wave_max_l_ext = 0;
    };

    std::vector<GpuGridDevicePhiPrimTask> pair_prims;
    std::vector<GpuGridPrimPhiMeta> pair_metas;

    for (int i = 0; i < nsh; ++i) {
        const GpuOneBodyShell& sa = host_shells[static_cast<std::size_t>(i)];
        const Shell& sha = basis_shells[static_cast<std::size_t>(i)];
        if (sa.nprims <= 0) continue;

        for (int j = 0; j <= i; ++j) {
            const GpuOneBodyShell& sb = host_shells[static_cast<std::size_t>(j)];
            const Shell& shb = basis_shells[static_cast<std::size_t>(j)];
            if (sb.nprims <= 0) continue;

            const int l0 = sa.l + sb.l;
            const int nherm0 = gpu_num_hermite(l0);
            const double ab0 = sa.center[0] - sb.center[0];
            const double ab1 = sa.center[1] - sb.center[1];
            const double ab2_z = sa.center[2] - sb.center[2];
            const double ab2 = ab0 * ab0 + ab1 * ab1 + ab2_z * ab2_z;

            pair_prims.clear();
            pair_metas.clear();

            for (std::size_t ipa = 0; ipa < sha.alpha.size(); ++ipa) {
                const double alpha = sha.alpha[ipa];
                const double ca = sha.contr[0].coeff[ipa];
                if (ca == 0.0) continue;
                for (std::size_t ipb = 0; ipb < shb.alpha.size(); ++ipb) {
                    const double beta = shb.alpha[ipb];
                    const double cb = shb.contr[0].coeff[ipb];
                    if (cb == 0.0) continue;

                    const double zeta = alpha + beta;
                    if (!(zeta > 0.0)) continue;
                    const double inv_z = 1.0 / zeta;
                    const double exp_ab =
                        (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                    const double scale = (ca * cb) * exp_ab;
                    if (scale == 0.0) continue;

                    const double sigma = 0.5 * inv_z;
                    const double pref = (4.0 * kGpuPi * sigma) * scale;
                    const double wa = alpha * inv_z;
                    const double wb = beta * inv_z;

                    GpuGridDevicePhiPrimTask pt{};
                    pt.alpha = alpha;
                    pt.beta = beta;
                    pt.pref = pref;
                    pt.sigma = sigma;
                    pt.wa = wa;
                    pt.wb = wb;
                    pair_prims.push_back(pt);

                    GpuGridPrimPhiMeta pm{};
                    pm.zeta = zeta;
                    pm.wa = wa;
                    pm.wb = wb;
                    pm.A[0] = sa.center[0]; pm.A[1] = sa.center[1]; pm.A[2] = sa.center[2];
                    pm.B[0] = sb.center[0]; pm.B[1] = sb.center[1]; pm.B[2] = sb.center[2];
                    pm.l0 = l0;
                    pair_metas.push_back(pm);
                }
            }

            if (pair_prims.empty()) continue;

            const std::size_t nherm0_sz = static_cast<std::size_t>(nherm0);
            const std::size_t max_prims_per_wave =
                std::max<std::size_t>(1u, kMaxPhiPoolWaveDoubles / std::max<std::size_t>(1u, nherm0_sz));
            std::size_t k = 0;
            while (k < pair_prims.size()) {
                if (!wave_metas.empty() &&
                    (wave_phi_doubles + nherm0_sz > kMaxPhiPoolWaveDoubles ||
                     wave_prim_tasks.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max() / 2))) {
                    flush_wave_device();
                }
                const std::size_t avail_by_pool =
                    (kMaxPhiPoolWaveDoubles > wave_phi_doubles)
                        ? ((kMaxPhiPoolWaveDoubles - wave_phi_doubles) / std::max<std::size_t>(1u, nherm0_sz))
                        : 0u;
                const std::size_t take = std::max<std::size_t>(
                    1u, std::min({pair_prims.size() - k, max_prims_per_wave,
                                  avail_by_pool > 0u ? avail_by_pool : 1u}));

                GpuGridDevicePhiPairTask pair_task{};
                pair_task.i = i;
                pair_task.j = j;
                pair_task.prim_task_begin = static_cast<int>(wave_prim_tasks.size());
                pair_task.prim_task_count = static_cast<int>(take);
                wave_pair_tasks.push_back(pair_task);

                for (std::size_t t = 0; t < take; ++t) {
                    pair_prims[k + t].phi_offset = wave_phi_doubles;
                    pair_metas[k + t].phi_offset = wave_phi_doubles;
                    wave_phi_doubles += nherm0_sz;
                    wave_prim_tasks.push_back(pair_prims[k + t]);
                    wave_metas.push_back(pair_metas[k + t]);
                }
                wave_max_l_ext = std::max(wave_max_l_ext, l0 + deriv_order);
                k += take;
                if (k < pair_prims.size()) {
                    flush_wave_device();
                }
            }
        }
    }
    flush_wave_device();
}




void contract_grid_potential_to_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    std::size_t ngrids,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    validate_basis_and_engine_for_grid_contract(eng, ctx, -1, caller);
    validate_grids_and_weights_raw(grids_xyz_or_d, nullptr, false, io_is_device, ngrids, caller);

    const int d_ord = eng.deriv_order();
    const std::size_t n_comp = (d_ord == 0) ? 1u : ((d_ord == 1) ? 3u : 6u);
    const std::size_t out_elems = checked_mul_size(n_comp, ngrids, caller);
    const std::size_t grids_doubles = checked_mul_size(3u, ngrids, caller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);

    if (io_is_device) {
        if (mat_elems > 0 && D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null d_D buffer");
        }
    } else {
        validate_host_finite(D_or_d_D, mat_elems, "D", caller);
    }

    if (out_elems > 0) {
        if (out_or_d_out == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + (io_is_device ? ": null d_out buffer" : ": null out buffer"));
        }
        if (buffers_overlap(D_or_d_D, mat_elems, out_or_d_out, out_elems) ||
            buffers_overlap(grids_xyz_or_d, grids_doubles, out_or_d_out, out_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(out_or_d_out, out_elems, 0.0);
        }
    }

    if (out_elems == 0 || mat_elems == 0 || eng.prescaled_by() == 0.0) return;
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    if (io_is_device) {
        execute_phi0_to_grids_device_gpu(
            eng, ctx, D_or_d_D, grids_xyz_or_d, nullptr, ngrids, out_or_d_out, ws);
    } else {
        execute_phi0_to_grids_gpu(
            eng, ctx, D_or_d_D, grids_xyz_or_d, nullptr, ngrids, out_or_d_out, ws);
    }
}

void contract_grid_potential_from_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* V_or_d_V_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    validate_basis_and_engine_for_grid_contract(eng, ctx, 0, caller);
    validate_grids_and_weights_raw(grids_xyz_or_d, weights_or_d, true, io_is_device, ngrids, caller);

    const std::size_t grids_doubles = checked_mul_size(3u, ngrids, caller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    if (mat_elems > 0) {
        if (V_or_d_V_out == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + (io_is_device ? ": null d_V_out buffer" : ": null V_out buffer"));
        }
        if (buffers_overlap(weights_or_d, ngrids, V_or_d_V_out, mat_elems) ||
            buffers_overlap(grids_xyz_or_d, grids_doubles, V_or_d_V_out, mat_elems)) {
            throw std::invalid_argument(
                std::string(caller) +
                (io_is_device ? ": input and d_V_out buffers must not overlap"
                              : ": input and V_out buffers must not overlap"));
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(V_or_d_V_out, 0, mat_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(V_or_d_V_out, mat_elems, 0.0);
        }
    }

    if (mat_elems == 0 || ngrids == 0 || eng.prescaled_by() == 0.0) return;
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& ob_cache = ws_impl.one_body_cache_a;
    ob_cache.prepare(
        ctx,
        eng.cartesian_shell_normalization(),
        eng.solid_harmonics_ordering(),
        stream);

    std::vector<OneBodyPairTask> pair_tasks;
    build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
    if (pair_tasks.empty()) return;

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    OneBodyPairTask* d_tasks = scope.upload(pair_tasks.data(), pair_tasks.size());
    double* d_V = io_is_device ? V_or_d_V_out : scope.zero<double>(mat_elems);

    const std::size_t max_chunk = std::min(kGridChunkPoints, ngrids);
    double* d_grids_buf = io_is_device ? nullptr : scope.alloc<double>(3u * max_chunk);
    double* d_weights_buf = io_is_device ? nullptr : scope.alloc<double>(max_chunk);

    const int max_l0 = 2 * std::max(0, ob_cache.max_l);
    const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
        pair_tasks.size(),
        static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const double prescale = eng.prescaled_by();

    for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
        const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
        const double* d_g_chunk = nullptr;
        const double* d_w_chunk = nullptr;
        if (io_is_device) {
            d_g_chunk = grids_xyz_or_d + 3u * g0;
            d_w_chunk = weights_or_d + g0;
        } else {
            scope.copy_h2d(d_grids_buf, grids_xyz_or_d + 3u * g0, 3u * chunk_n);
            scope.copy_h2d(d_weights_buf, weights_or_d + g0, chunk_n);
            d_g_chunk = d_grids_buf;
            d_w_chunk = d_weights_buf;
        }

        constexpr std::size_t kMaxPairLaunch = 16u * 1024u * 1024u;
        for (std::size_t t0 = 0; t0 < pair_tasks.size(); t0 += kMaxPairLaunch) {
            const std::size_t sub = std::min(kMaxPairLaunch, pair_tasks.size() - t0);
            const unsigned int sub_blocks = static_cast<unsigned int>(
                std::min<std::size_t>(sub, static_cast<std::size_t>(max_blocks)));
            if (max_l0 <= 4) {
                grid_from_grids_coop_kernel<4><<<
                    sub_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks + t0, static_cast<int>(sub),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, nbf, d_V);
            } else if (max_l0 <= 8) {
                grid_from_grids_coop_kernel<8><<<
                    sub_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks + t0, static_cast<int>(sub),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, nbf, d_V);
            } else {
                grid_from_grids_coop_kernel<12><<<
                    sub_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks + t0, static_cast<int>(sub),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, nbf, d_V);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (!io_is_device) {
        scope.copy_d2h(V_or_d_V_out, d_V, mat_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}


}  // namespace detail


void contract_grid_potential_to_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws)
{
    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    detail::contract_grid_potential_to_grids_gpu(
        eng, ctx, D, grids_raw, ngrids, out, /*io_is_device=*/false, ws,
        "libaoint::gpu::contract_grid_potential_to_grids");
}

void contract_grid_potential_from_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* V_out,
    Workspace& ws)
{
    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    detail::contract_grid_potential_from_grids_gpu(
        eng, ctx, grids_raw, weights, ngrids, V_out, /*io_is_device=*/false, ws,
        "libaoint::gpu::contract_grid_potential_from_grids");
}


}  // namespace libaoint::gpu
