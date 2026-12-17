// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU whole-basis direct contraction drivers for arbitrary-grid
// electrostatic potential integrals (`int1e_grids`, `d0..d2`):
//   - `contract_grid_potential_to_grids`   (`d0`: ESP, `d1`: dV/dR_g, `d2`: d^2V/dR_g^2)
//   - `contract_grid_potential_from_grids` (`d0`: weighted grid -> symmetric `V_out`)
//   - `contract_grid_potential_deriv1`     (`d1`: QM nuclear & grid-site gradients)
//   - `contract_grid_potential_deriv2`     (`d2`: QM nuclear, per-grid diagonal,
//                                           and optional mixed nuclear-grid Hessians)

#include "libaoint/gpu/grid_potential.h"

#include "libaoint/config.h"

#include "grid_potential_contraction_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kGridContractThreads = 128;
inline constexpr std::size_t kGridChunkPoints = 65536u;
inline constexpr std::size_t kMaxPhiPoolWaveDoubles = 2u * 1024u * 1024u;  // 16 MB

std::size_t checked_mul_grid_contract(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool host_buffers_overlap_grid(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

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

void validate_grids_and_weights_host(
    const std::array<double, 3>* grids,
    const double* weights,
    bool require_weights,
    std::size_t ngrids,
    const char* caller)
{
    if (ngrids == 0) return;
    if (grids == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null grids pointer");
    }
    for (std::size_t g = 0; g < ngrids; ++g) {
        if (!std::isfinite(grids[g][0]) ||
            !std::isfinite(grids[g][1]) ||
            !std::isfinite(grids[g][2])) {
            throw std::invalid_argument(
                std::string(caller) + ": grid coordinates must be finite");
        }
    }
    if (require_weights) {
        if (weights == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null weights pointer");
        }
        for (std::size_t g = 0; g < ngrids; ++g) {
            if (!std::isfinite(weights[g])) {
                throw std::invalid_argument(
                    std::string(caller) + ": grid weights must be finite");
            }
        }
    }
}

void validate_density_host(const double* D, std::size_t mat_elems, const char* caller)
{
    if (mat_elems == 0) return;
    if (D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null density matrix D");
    }
    for (std::size_t idx = 0; idx < mat_elems; ++idx) {
        if (!std::isfinite(D[idx])) {
            throw std::invalid_argument(
                std::string(caller) + ": density matrix entries must be finite");
        }
    }
}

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
    const int la = sa.l;
    const int lb = sb.l;
    const auto ma = static_cast<GpuAxisMode>(sa.axis_mode);
    const auto mb = static_cast<GpuAxisMode>(sb.axis_mode);
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int dim_a = sa.dim_out;
    const int dim_b = sb.dim_out;

    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = s_buf0;
    double* nxt = s_buf1;
    int cur_b = nb;
    bool scaled = false;

    auto run_axis = [&](int l, GpuAxisMode mode, int outer, int inner, double sc,
                        const double* src, double* dst) {
        const int dim_in = gpu_ncart(l);
        const int dim_out = gpu_axis_output_dim(l, mode);
        const int tot = outer * dim_out * inner;
        if (mode == GpuAxisMode::uniform_cartesian) {
            const double* corr = ftab.corr[l].data();
            for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kGridContractThreads) {
                const int c = (idx / inner) % dim_in;
                dst[idx] = (sc * corr[c]) * src[idx];
            }
            return;
        }
        const auto& csr =
            (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
        for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kGridContractThreads) {
            const int in = idx % inner;
            const int tmp = idx / inner;
            const int r = tmp % dim_out;
            const int o = tmp / dim_out;
            const double* s_blk = src + o * dim_in * inner + in;
            double sum = 0.0;
            for (int p = csr.row_ptr[r]; p < csr.row_ptr[r + 1]; ++p) {
                sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner], sum);
            }
            dst[idx] = sc * sum;
        }
    };

    if (xform_b) {
        run_axis(lb, mb, na, 1, prescale, cur, nxt);
        __syncthreads();
        cur_b = dim_b;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        run_axis(la, ma, 1, cur_b, scaled ? 1.0 : prescale, cur, nxt);
        __syncthreads();
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    const double final_scale = scaled ? 1.0 : prescale;
    const auto row0 = static_cast<std::size_t>(sa.bf_offset);
    const auto col0 = static_cast<std::size_t>(sb.bf_offset);
    const int out_tot = dim_a * dim_b;

    for (int idx = static_cast<int>(threadIdx.x); idx < out_tot; idx += kGridContractThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        const std::size_t mu = row0 + static_cast<std::size_t>(a);
        const std::size_t nu = col0 + static_cast<std::size_t>(b);
        const double val = final_scale * cur[idx];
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

// Block-parallel transposed 2-axis transform `W -> prescale * (T_a^T W T_b)`
__device__ const double* block_load_and_transform_pair_weight_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_w0,
    double* __restrict__ s_w1)
{
    const int la = sa.l;
    const int lb = sb.l;
    const int dim_a = sa.dim_out;
    const int dim_b = sb.dim_out;
    const int out_tot = dim_a * dim_b;
    const auto a0 = static_cast<std::size_t>(sa.bf_offset);
    const auto b0 = static_cast<std::size_t>(sb.bf_offset);

    for (int idx = static_cast<int>(threadIdx.x); idx < out_tot; idx += kGridContractThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        const std::size_t r = a0 + static_cast<std::size_t>(a);
        const std::size_t c = b0 + static_cast<std::size_t>(b);
        s_w0[idx] = (sh_i == sh_j) ? d_D[r * nbf + c]
                                   : (d_D[r * nbf + c] + d_D[c * nbf + r]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const double* res = transform_1e_weight_transpose_serial_device(
            la, lb,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            prescale, ftab, s_w0, s_w1);
        if (res != s_w0) {
            const int cart_sz = gpu_ncart(la) * gpu_ncart(lb);
            for (int k = 0; k < cart_sz; ++k) s_w0[k] = res[k];
        }
    }
    __syncthreads();
    return s_w0;
}

// ---------------------------------------------------------------------------
// Kernel 3: `1 block (128 threads) = 1 canonical shell pair` cooperative `d1`
// QM nuclear gradient builder.
// Static shared memory: `(364 + 286 + 3*364 + 3*504 + 2*441)*8 + 8` = 32.3 KB (< 48 KB).
// ---------------------------------------------------------------------------
template <int MaxLExt>
__global__ __launch_bounds__(kGridContractThreads) void grid_deriv1_atoms_coop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights,
    std::size_t chunk_n,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad_atoms)
{
    __shared__ double s_r_sum[364];
    __shared__ double s_phi0[286];
    __shared__ double s_phiX[3][364];
    __shared__ double s_e[3][504];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ int s_any_w;

    constexpr int kMaxNHerm = (MaxLExt + 1) * (MaxLExt + 2) * (MaxLExt + 3) / 6;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const auto& H = *tables.hermite12;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const double* w_cart = block_load_and_transform_pair_weight_device(
            task.i, task.j, sa, sb, d_D, nbf, prescale, *tables.fused_xform, s_w0, s_w1);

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

        const int X = (la <= lb) ? 0 : 1;
        const int l0 = la + lb;
        const int l_ext = l0 + 1;
        const int nherm0 = gpu_num_hermite(l0);
        const int nherm_ext = gpu_num_hermite(l_ext);
        const int stride_t = l_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        double gX_tot[3]{0.0, 0.0, 0.0};
        double gY_tot[3]{0.0, 0.0, 0.0};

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
                const int imax_e = la + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (X == 1 ? 1 : 0);

                for (int h = static_cast<int>(threadIdx.x); h < nherm0; h += kGridContractThreads) {
                    s_phi0[h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x);
                     h < nherm_ext;
                     h += kGridContractThreads) {
                    s_r_sum[h] = 0.0;
                    s_phiX[0][h] = 0.0;
                    s_phiX[1][h] = 0.0;
                    s_phiX[2][h] = 0.0;
                }
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], s_e[ax]);
                }
                __syncthreads();

                const GpuNuclearDerivAxis1e px =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
                const GpuNuclearDerivAxis1e py =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
                const GpuNuclearDerivAxis1e pz =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

                for (int idx = static_cast<int>(threadIdx.x);
                     idx < cart_sz;
                     idx += kGridContractThreads) {
                    const double w = pref * w_cart[idx];
                    if (w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, idx / nb);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, idx % nb);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phi0);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 1, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[0]);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 1, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[1]);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 0, 1, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[2]);
                }

                double my_r_sum[kMaxNHerm];
                double r_a[kMaxNHerm];
                double r_b[kMaxNHerm];
                for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] = 0.0;

                for (std::size_t g = static_cast<std::size_t>(threadIdx.x);
                     g < chunk_n;
                     g += static_cast<std::size_t>(kGridContractThreads)) {
                    const double wg = d_weights[g];
                    if (wg == 0.0) continue;
                    const double* R = eval_coulomb_1e_charge_r_device(
                        l_ext, zeta, wa, wb,
                        sa.center, sb.center, d_grids_xyz + 3u * g,
                        wg, 0.0, false, rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm_ext; ++h) {
                        my_r_sum[h] += R[h];
                    }
                }

                for (int h = 0; h < nherm_ext; ++h) {
                    const double wsum = warp_reduce_sum_f64(my_r_sum[h]);
                    if (lane == 0 && wsum != 0.0) {
                        gpu_atomic_add_f64(&s_r_sum[h], wsum);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    double gG_sum[3]{0.0, 0.0, 0.0};
                    for (int h = 0; h < nherm0; ++h) {
                        const double ph = s_phi0[h];
                        gG_sum[0] -= ph * s_r_sum[H.shift1[0][h]];
                        gG_sum[1] -= ph * s_r_sum[H.shift1[1][h]];
                        gG_sum[2] -= ph * s_r_sum[H.shift1[2][h]];
                    }
                    for (int ax = 0; ax < 3; ++ax) {
                        double gx = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            gx = std::fma(s_phiX[ax][h], s_r_sum[h], gx);
                        }
                        gX_tot[ax] += gx;
                        gY_tot[ax] += -(gx + gG_sum[ax]);
                    }
                }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0) {
            const int atom_x = (X == 0) ? sa.atom : sb.atom;
            const int atom_y = (X == 0) ? sb.atom : sa.atom;
            scatter_1e_grad_pair_atomic_device(atom_x, atom_y, gX_tot, gY_tot, d_grad_atoms);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: `1 block (128 threads) = 1 canonical shell pair` cooperative `d2`
// QM nuclear Hessian & optional `[3*natoms, 3*chunk_n]` cross Hessian builder.
// Static shared memory: `(286 + 165 + 3*220 + 6*286 + 3*385 + 2*225)*8 + 8`
//                       = 35,464 B (34.6 KB < 48 KB).
// ---------------------------------------------------------------------------
template <int MaxLExt>
__global__ __launch_bounds__(kGridContractThreads) void grid_deriv2_atoms_coop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords_atoms,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights,
    std::size_t chunk_n,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess_atoms,
    double* __restrict__ d_hess_atom_grid_chunk)
{
    __shared__ double s_r_sum[286];
    __shared__ double s_phi0[165];
    __shared__ double s_phiX[3][220];
    __shared__ double s_phiXX[6][286];
    __shared__ double s_e[3][385];
    __shared__ double s_w0[225];
    __shared__ double s_w1[225];
    __shared__ int s_any_w;

    constexpr int kMaxNHerm = (MaxLExt + 1) * (MaxLExt + 2) * (MaxLExt + 3) / 6;
    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const auto& H = *tables.hermite12;
    const std::size_t chunk_g_coords = 3u * chunk_n;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const double* w_cart = block_load_and_transform_pair_weight_device(
            task.i, task.j, sa, sb, d_D, nbf, prescale, *tables.fused_xform, s_w0, s_w1);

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

        const int X = (la <= lb) ? 0 : 1;
        const int atom_x = (X == 0) ? sa.atom : sb.atom;
        const int atom_y = (X == 0) ? sb.atom : sa.atom;

        const int l0 = la + lb;
        const int l1 = l0 + 1;
        const int l_ext = l0 + 2;
        const int nherm0 = gpu_num_hermite(l0);
        const int nherm1 = gpu_num_hermite(l1);
        const int nherm_ext = gpu_num_hermite(l_ext);
        const int stride_t = l_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        double hXX_tot[6]{};
        double hXY_tot[9]{};
        double hYY_tot[6]{};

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
                const int imax_e = la + (X == 0 ? 2 : 0);
                const int jmax_e = lb + (X == 1 ? 2 : 0);

                for (int h = static_cast<int>(threadIdx.x); h < nherm0; h += kGridContractThreads) {
                    s_phi0[h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x); h < nherm1; h += kGridContractThreads) {
                    s_phiX[0][h] = 0.0;
                    s_phiX[1][h] = 0.0;
                    s_phiX[2][h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x);
                     h < nherm_ext;
                     h += kGridContractThreads) {
                    s_r_sum[h] = 0.0;
                    for (int uv = 0; uv < 6; ++uv) s_phiXX[uv][h] = 0.0;
                }
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], s_e[ax]);
                }
                __syncthreads();

                const GpuNuclearDerivAxis1e px =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
                const GpuNuclearDerivAxis1e py =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
                const GpuNuclearDerivAxis1e pz =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

                for (int idx = static_cast<int>(threadIdx.x);
                     idx < cart_sz;
                     idx += kGridContractThreads) {
                    const double w = pref * w_cart[idx];
                    if (w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, idx / nb);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, idx % nb);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phi0);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 1, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[0]);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 1, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[1]);
                    accumulate_nuclear_hermite_phi_elem_device(
                        lb, ca_c, cb_c, 0, 0, 1, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[2]);
                    if (d_hess_atoms != nullptr) {
                        for (int uv = 0; uv < 6; ++uv) {
                            accumulate_nuclear_hermite_phi_elem_device(
                                lb, ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
                                s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiXX[uv]);
                        }
                    }
                }
                __syncthreads();

                double my_r_sum[kMaxNHerm];
                double r_a[kMaxNHerm];
                double r_b[kMaxNHerm];
                for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] = 0.0;

                for (std::size_t g = static_cast<std::size_t>(threadIdx.x);
                     g < chunk_n;
                     g += static_cast<std::size_t>(kGridContractThreads)) {
                    const double wg = d_weights[g];
                    if (wg == 0.0) continue;
                    const double* R = eval_coulomb_1e_charge_r_device(
                        l_ext, zeta, wa, wb,
                        sa.center, sb.center, d_grids_xyz + 3u * g,
                        wg, 0.0, false, rsh, tables, r_a, r_b);
                    if (d_hess_atoms != nullptr) {
                        for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] += R[h];
                    }
                    if (d_hess_atom_grid_chunk != nullptr) {
                        double hXG[9]{};
                        double hGG[6]{};
                        for (int h = 0; h < nherm0; ++h) {
                            const double ph = s_phi0[h];
                            for (int uv = 0; uv < 6; ++uv) {
                                hGG[uv] = std::fma(ph, R[H.shift2[uv][h]], hGG[uv]);
                            }
                        }
                        for (int h = 0; h < nherm1; ++h) {
                            const double r0 = R[H.shift1[0][h]];
                            const double r1 = R[H.shift1[1][h]];
                            const double r2 = R[H.shift1[2][h]];
                            for (int i = 0; i < 3; ++i) {
                                const double px_h = s_phiX[i][h];
                                hXG[3 * i + 0] -= px_h * r0;
                                hXG[3 * i + 1] -= px_h * r1;
                                hXG[3 * i + 2] -= px_h * r2;
                            }
                        }
                        const std::size_t col_base = 3u * g;
                        for (int i = 0; i < 3; ++i) {
                            for (int j = 0; j < 3; ++j) {
                                const int lo = (i < j) ? i : j;
                                const int hi = (i < j) ? j : i;
                                const double hyg = -hXG[3 * i + j] - hGG[gpu_tri_index(3, lo, hi)];
                                if (atom_x >= 0) {
                                    gpu_atomic_add_f64(
                                        d_hess_atom_grid_chunk +
                                            static_cast<std::size_t>(3 * atom_x + i) *
                                                chunk_g_coords +
                                            col_base + static_cast<std::size_t>(j),
                                        hXG[3 * i + j]);
                                }
                                if (atom_y >= 0) {
                                    gpu_atomic_add_f64(
                                        d_hess_atom_grid_chunk +
                                            static_cast<std::size_t>(3 * atom_y + i) *
                                                chunk_g_coords +
                                            col_base + static_cast<std::size_t>(j),
                                        hyg);
                                }
                            }
                        }
                    }
                }

                if (d_hess_atoms != nullptr) {
                    for (int h = 0; h < nherm_ext; ++h) {
                        const double wsum = warp_reduce_sum_f64(my_r_sum[h]);
                        if (lane == 0 && wsum != 0.0) {
                            gpu_atomic_add_f64(&s_r_sum[h], wsum);
                        }
                    }
                }
                __syncthreads();

                if (d_hess_atoms != nullptr && threadIdx.x == 0) {
                    double hGG_sum[6]{};
                    double hXG_sum[9]{};
                    for (int h = 0; h < nherm0; ++h) {
                        const double ph = s_phi0[h];
                        for (int uv = 0; uv < 6; ++uv) {
                            hGG_sum[uv] = std::fma(ph, s_r_sum[H.shift2[uv][h]], hGG_sum[uv]);
                        }
                    }
                    for (int h = 0; h < nherm1; ++h) {
                        const double r0 = s_r_sum[H.shift1[0][h]];
                        const double r1 = s_r_sum[H.shift1[1][h]];
                        const double r2 = s_r_sum[H.shift1[2][h]];
                        for (int i = 0; i < 3; ++i) {
                            const double px_h = s_phiX[i][h];
                            hXG_sum[3 * i + 0] -= px_h * r0;
                            hXG_sum[3 * i + 1] -= px_h * r1;
                            hXG_sum[3 * i + 2] -= px_h * r2;
                        }
                    }

                    double hXX_pair[6]{};
                    for (int uv = 0; uv < 6; ++uv) {
                        double s = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            s = std::fma(s_phiXX[uv][h], s_r_sum[h], s);
                        }
                        hXX_pair[uv] = s;
                        hXX_tot[uv] += s;
                    }

                    double hXY_pair[9]{};
                    double hYG_sum[9]{};
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            hYG_sum[3 * i + j] =
                                -hXG_sum[3 * i + j] - hGG_sum[gpu_tri_index(3, lo, hi)];
                            hXY_pair[3 * i + j] =
                                -hXX_pair[gpu_tri_index(3, lo, hi)] - hXG_sum[3 * i + j];
                            hXY_tot[3 * i + j] += hXY_pair[3 * i + j];
                        }
                    }
                    int uv = 0;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j, ++uv) {
                            hYY_tot[uv] += -hXY_pair[3 * j + i] - hYG_sum[3 * i + j];
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (d_hess_atoms != nullptr && threadIdx.x == 0) {
            scatter_1e_hess_same_center_atomic_device(
                atom_x, ncoords_atoms, hXX_tot, d_hess_atoms);
            scatter_1e_hess_same_center_atomic_device(
                atom_y, ncoords_atoms, hYY_tot, d_hess_atoms);
            scatter_1e_hess_cross_center_atomic_device(
                atom_x, atom_y, ncoords_atoms, hXY_tot, d_hess_atoms);
        }
        __syncthreads();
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
    const std::array<double, 3>* grids,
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
    const auto& host_shells = ob_cache.host_shells;
    const auto& basis_shells = ctx.shells();

    const std::size_t max_chunk = std::min(kGridChunkPoints, ngrids);
    ws_impl.d_grids_xyz.ensure(3u * max_chunk);
    if (weights_opt != nullptr) {
        ws_impl.d_grid_weights.ensure(max_chunk);
    }
    ws_impl.d_grid_out.ensure(n_comp * max_chunk);

    // Stream waves of pre-projected non-zero primitive pairs (`<= 16 MB` per wave)
    std::vector<GpuGridPrimPhiMeta> wave_metas;
    std::vector<double> wave_phi_pool;
    wave_metas.reserve(4096);
    wave_phi_pool.reserve(65536);

    std::vector<double> w_buf0(784), w_buf1(784), phi_tmp(455);
    int wave_max_l_ext = 0;

    auto flush_wave = [&]() {
        if (wave_metas.empty()) return;
        ws_impl.d_grid_prim_meta.upload(wave_metas.data(), wave_metas.size(), stream);
        ws_impl.d_grid_pool.upload(wave_phi_pool.data(), wave_phi_pool.size(), stream);

        for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
            const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
            const std::size_t chunk_elems = n_comp * chunk_n;
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grids_xyz.data(),
                grids[g0].data(),
                3u * chunk_n * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));
            if (weights_opt != nullptr) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    ws_impl.d_grid_weights.data(),
                    weights_opt + g0,
                    chunk_n * sizeof(double),
                    cudaMemcpyHostToDevice,
                    stream));
            }
            // Upload current host slice (already zeroed before first wave) to accumulate across waves
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grid_out.data(),
                out_grids + g0 * n_comp,
                chunk_elems * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));

            launch_grid_to_grids_eval_kernel(
                wave_max_l_ext,
                deriv_order,
                ws_impl.d_grids_xyz.data(),
                (weights_opt != nullptr) ? ws_impl.d_grid_weights.data() : nullptr,
                chunk_n,
                ws_impl.d_grid_prim_meta.data(),
                wave_metas.size(),
                ws_impl.d_grid_pool.data(),
                rsh,
                tables_view,
                ws_impl.d_grid_out.data(),
                stream);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_grids + g0 * n_comp,
                ws_impl.d_grid_out.data(),
                chunk_elems * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
            const double* w_cart = transform_1e_weight_transpose_serial_device(
                sa.l, sb.l,
                static_cast<GpuAxisMode>(sa.axis_mode),
                static_cast<GpuAxisMode>(sb.axis_mode),
                prescale, *tables_view.fused_xform, w_buf0.data(), w_buf1.data());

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
                            *tables_view.hermite12, zeta, wa, wb, phi_tmp.data())) {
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

}  // namespace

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
    constexpr const char* kCaller = "libaoint::gpu::contract_grid_potential_to_grids";
    (void)detail::GpuInternalAccess::impl(ws);
    detail::validate_basis_and_engine_for_grid_contract(eng, ctx, -1, kCaller);
    detail::validate_grids_and_weights_host(grids, nullptr, false, ngrids, kCaller);

    const int d_ord = eng.deriv_order();
    const std::size_t n_comp = (d_ord == 0) ? 1u : ((d_ord == 1) ? 3u : 6u);
    const std::size_t out_elems = detail::checked_mul_grid_contract(n_comp, ngrids, kCaller);
    const std::size_t grids_doubles = detail::checked_mul_grid_contract(3u, ngrids, kCaller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_grid_contract(nbf, nbf, kCaller);

    detail::validate_density_host(D, mat_elems, kCaller);
    if (out_elems > 0) {
        if (out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null out buffer");
        }
        if (detail::host_buffers_overlap_grid(D, mat_elems, out, out_elems) ||
            detail::host_buffers_overlap_grid(
                grids != nullptr ? grids[0].data() : nullptr, grids_doubles,
                out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and output buffers must not overlap");
        }
        std::fill_n(out, out_elems, 0.0);
    }

    if (out_elems == 0 || mat_elems == 0 || eng.prescaled_by() == 0.0) return;
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    detail::execute_phi0_to_grids_gpu(eng, ctx, D, grids, nullptr, ngrids, out, ws);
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
    constexpr const char* kCaller = "libaoint::gpu::contract_grid_potential_from_grids";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    detail::validate_basis_and_engine_for_grid_contract(eng, ctx, 0, kCaller);
    detail::validate_grids_and_weights_host(grids, weights, true, ngrids, kCaller);

    const std::size_t grids_doubles = detail::checked_mul_grid_contract(3u, ngrids, kCaller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_grid_contract(nbf, nbf, kCaller);
    if (mat_elems > 0) {
        if (V_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null V_out buffer");
        }
        if (detail::host_buffers_overlap_grid(weights, ngrids, V_out, mat_elems) ||
            detail::host_buffers_overlap_grid(
                grids != nullptr ? grids[0].data() : nullptr, grids_doubles,
                V_out, mat_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and V_out buffers must not overlap");
        }
        std::fill_n(V_out, mat_elems, 0.0);
    }

    if (mat_elems == 0 || ngrids == 0 || eng.prescaled_by() == 0.0) return;
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& ob_cache = ws_impl.one_body_cache_a;
    ob_cache.prepare(
        ctx,
        eng.cartesian_shell_normalization(),
        eng.solid_harmonics_ordering(),
        stream);

    std::vector<detail::OneBodyPairTask> pair_tasks;
    detail::build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
    if (pair_tasks.empty()) return;

    ws_impl.d_one_body_tasks.upload(pair_tasks.data(), pair_tasks.size(), stream);
    ws_impl.d_df_out.zero(mat_elems, stream);

    const std::size_t max_chunk = std::min(detail::kGridChunkPoints, ngrids);
    ws_impl.d_grids_xyz.ensure(3u * max_chunk);
    ws_impl.d_grid_weights.ensure(max_chunk);

    const int max_l0 = 2 * std::max(0, ob_cache.max_l);
    const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
        pair_tasks.size(),
        static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const double prescale = eng.prescaled_by();

    for (std::size_t g0 = 0; g0 < ngrids; g0 += detail::kGridChunkPoints) {
        const std::size_t chunk_n = std::min(detail::kGridChunkPoints, ngrids - g0);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            ws_impl.d_grids_xyz.data(),
            grids[g0].data(),
            3u * chunk_n * sizeof(double),
            cudaMemcpyHostToDevice,
            stream));
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            ws_impl.d_grid_weights.data(),
            weights + g0,
            chunk_n * sizeof(double),
            cudaMemcpyHostToDevice,
            stream));

        if (max_l0 <= 4) {
            detail::grid_from_grids_coop_kernel<4><<<
                max_blocks, detail::kGridContractThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                static_cast<int>(pair_tasks.size()),
                ob_cache.d_shells.data(),
                ob_cache.d_prims.data(),
                ws_impl.d_grids_xyz.data(),
                ws_impl.d_grid_weights.data(),
                chunk_n, rsh, prescale, tables_view, nbf,
                ws_impl.d_df_out.data());
        } else if (max_l0 <= 8) {
            detail::grid_from_grids_coop_kernel<8><<<
                max_blocks, detail::kGridContractThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                static_cast<int>(pair_tasks.size()),
                ob_cache.d_shells.data(),
                ob_cache.d_prims.data(),
                ws_impl.d_grids_xyz.data(),
                ws_impl.d_grid_weights.data(),
                chunk_n, rsh, prescale, tables_view, nbf,
                ws_impl.d_df_out.data());
        } else {
            detail::grid_from_grids_coop_kernel<12><<<
                max_blocks, detail::kGridContractThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                static_cast<int>(pair_tasks.size()),
                ob_cache.d_shells.data(),
                ob_cache.d_prims.data(),
                ws_impl.d_grids_xyz.data(),
                ws_impl.d_grid_weights.data(),
                chunk_n, rsh, prescale, tables_view, nbf,
                ws_impl.d_df_out.data());
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    ws_impl.d_df_out.download(V_out, mat_elems, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void contract_grid_potential_deriv1(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* grad_atoms_out,
    double* grad_grids_out,
    Workspace& ws)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_grid_potential_deriv1";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    detail::validate_basis_and_engine_for_grid_contract(eng, ctx, 1, kCaller);
    detail::validate_grids_and_weights_host(grids, weights, true, ngrids, kCaller);

    const int natoms = std::max(0, ctx.natoms());
    const std::size_t ncoords_atoms =
        detail::checked_mul_grid_contract(3u, static_cast<std::size_t>(natoms), kCaller);
    const std::size_t ncoords_grids =
        detail::checked_mul_grid_contract(3u, ngrids, kCaller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_grid_contract(nbf, nbf, kCaller);

    detail::validate_density_host(D, mat_elems, kCaller);

    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    const bool want_atoms = (grad_atoms_out != nullptr) && (ncoords_atoms > 0);
    const bool want_grids = (grad_grids_out != nullptr) && (ncoords_grids > 0);

    if (grad_atoms_out != nullptr && ncoords_atoms > 0) {
        if (detail::host_buffers_overlap_grid(D, mat_elems, grad_atoms_out, ncoords_atoms) ||
            detail::host_buffers_overlap_grid(weights, ngrids, grad_atoms_out, ncoords_atoms) ||
            detail::host_buffers_overlap_grid(
                grids_raw, ncoords_grids, grad_atoms_out, ncoords_atoms)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and grad_atoms_out buffers must not overlap");
        }
    }
    if (grad_grids_out != nullptr && ncoords_grids > 0) {
        if (detail::host_buffers_overlap_grid(D, mat_elems, grad_grids_out, ncoords_grids) ||
            detail::host_buffers_overlap_grid(weights, ngrids, grad_grids_out, ncoords_grids) ||
            detail::host_buffers_overlap_grid(
                grids_raw, ncoords_grids, grad_grids_out, ncoords_grids)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and grad_grids_out buffers must not overlap");
        }
    }
    if (want_atoms && want_grids &&
        detail::host_buffers_overlap_grid(
            grad_atoms_out, ncoords_atoms, grad_grids_out, ncoords_grids)) {
        throw std::invalid_argument(
            std::string(kCaller) + ": grad_atoms_out and grad_grids_out must not overlap");
    }

    if (want_atoms) std::fill_n(grad_atoms_out, ncoords_atoms, 0.0);
    if (want_grids) std::fill_n(grad_grids_out, ncoords_grids, 0.0);

    if ((!want_atoms && !want_grids) || mat_elems == 0 || ngrids == 0 ||
        eng.prescaled_by() == 0.0) {
        return;
    }
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    if (want_grids) {
        detail::execute_phi0_to_grids_gpu(
            eng, ctx, D, grids, weights, ngrids, grad_grids_out, ws);
    }

    if (want_atoms) {
        detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;

        auto& ob_cache = ws_impl.one_body_cache_a;
        ob_cache.prepare(
            ctx,
            eng.cartesian_shell_normalization(),
            eng.solid_harmonics_ordering(),
            stream);

        std::vector<detail::OneBodyPairTask> pair_tasks;
        detail::build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
        if (pair_tasks.empty()) return;

        ws_impl.d_one_body_tasks.upload(pair_tasks.data(), pair_tasks.size(), stream);
        ws_impl.d_D.upload(D, mat_elems, stream);
        ws_impl.d_grad.zero(ncoords_atoms, stream);

        const std::size_t max_chunk = std::min(detail::kGridChunkPoints, ngrids);
        ws_impl.d_grids_xyz.ensure(3u * max_chunk);
        ws_impl.d_grid_weights.ensure(max_chunk);

        const int max_l_ext = 2 * std::max(0, ob_cache.max_l) + 1;
        const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
            pair_tasks.size(),
            static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
        const detail::GpuMathTablesView tables_view = *ws_impl.tables;
        const double prescale = eng.prescaled_by();

        for (std::size_t g0 = 0; g0 < ngrids; g0 += detail::kGridChunkPoints) {
            const std::size_t chunk_n = std::min(detail::kGridChunkPoints, ngrids - g0);
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grids_xyz.data(),
                grids[g0].data(),
                3u * chunk_n * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grid_weights.data(),
                weights + g0,
                chunk_n * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));

            if (max_l_ext <= 5) {
                detail::grid_deriv1_atoms_coop_kernel<5><<<
                    max_blocks, detail::kGridContractThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(),
                    ob_cache.d_prims.data(),
                    ws_impl.d_D.data(), nbf,
                    ws_impl.d_grids_xyz.data(),
                    ws_impl.d_grid_weights.data(),
                    chunk_n, rsh, prescale, tables_view,
                    ws_impl.d_grad.data());
            } else if (max_l_ext <= 8) {
                detail::grid_deriv1_atoms_coop_kernel<8><<<
                    max_blocks, detail::kGridContractThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(),
                    ob_cache.d_prims.data(),
                    ws_impl.d_D.data(), nbf,
                    ws_impl.d_grids_xyz.data(),
                    ws_impl.d_grid_weights.data(),
                    chunk_n, rsh, prescale, tables_view,
                    ws_impl.d_grad.data());
            } else {
                detail::grid_deriv1_atoms_coop_kernel<11><<<
                    max_blocks, detail::kGridContractThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(),
                    ob_cache.d_prims.data(),
                    ws_impl.d_D.data(), nbf,
                    ws_impl.d_grids_xyz.data(),
                    ws_impl.d_grid_weights.data(),
                    chunk_n, rsh, prescale, tables_view,
                    ws_impl.d_grad.data());
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        ws_impl.d_grad.download(grad_atoms_out, ncoords_atoms, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void contract_grid_potential_deriv2(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    Workspace& ws,
    double* hess_atom_grid_out)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_grid_potential_deriv2";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    detail::validate_basis_and_engine_for_grid_contract(eng, ctx, 2, kCaller);
    detail::validate_grids_and_weights_host(grids, weights, true, ngrids, kCaller);

    const int natoms = std::max(0, ctx.natoms());
    const std::size_t ncoords_atoms =
        detail::checked_mul_grid_contract(3u, static_cast<std::size_t>(natoms), kCaller);
    const std::size_t nhess_atoms =
        detail::checked_mul_grid_contract(ncoords_atoms, ncoords_atoms, kCaller);
    const std::size_t ncoords_grids =
        detail::checked_mul_grid_contract(3u, ngrids, kCaller);
    const std::size_t ndiag_grids =
        detail::checked_mul_grid_contract(6u, ngrids, kCaller);
    const std::size_t ncross = (hess_atom_grid_out != nullptr)
        ? detail::checked_mul_grid_contract(ncoords_atoms, ncoords_grids, kCaller)
        : 0u;
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_grid_contract(nbf, nbf, kCaller);

    detail::validate_density_host(D, mat_elems, kCaller);

    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    const bool want_atoms = (hess_atoms_out != nullptr) && (nhess_atoms > 0);
    const bool want_grids_diag = (hess_grids_diag_out != nullptr) && (ndiag_grids > 0);
    const bool want_cross = (hess_atom_grid_out != nullptr) && (ncross > 0);

    auto check_input_overlap = [&](const double* out_ptr, std::size_t out_len) {
        if (out_ptr == nullptr || out_len == 0) return;
        if (detail::host_buffers_overlap_grid(D, mat_elems, out_ptr, out_len) ||
            detail::host_buffers_overlap_grid(weights, ngrids, out_ptr, out_len) ||
            detail::host_buffers_overlap_grid(grids_raw, ncoords_grids, out_ptr, out_len)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and output buffers must not overlap");
        }
    };
    check_input_overlap(hess_atoms_out, nhess_atoms);
    check_input_overlap(hess_grids_diag_out, ndiag_grids);
    check_input_overlap(hess_atom_grid_out, ncross);

    if ((want_atoms && want_grids_diag &&
         detail::host_buffers_overlap_grid(
             hess_atoms_out, nhess_atoms, hess_grids_diag_out, ndiag_grids)) ||
        (want_atoms && want_cross &&
         detail::host_buffers_overlap_grid(
             hess_atoms_out, nhess_atoms, hess_atom_grid_out, ncross)) ||
        (want_grids_diag && want_cross &&
         detail::host_buffers_overlap_grid(
             hess_grids_diag_out, ndiag_grids, hess_atom_grid_out, ncross))) {
        throw std::invalid_argument(
            std::string(kCaller) + ": output Hessian buffers must not overlap");
    }

    if (want_atoms) std::fill_n(hess_atoms_out, nhess_atoms, 0.0);
    if (want_grids_diag) std::fill_n(hess_grids_diag_out, ndiag_grids, 0.0);
    if (want_cross) std::fill_n(hess_atom_grid_out, ncross, 0.0);

    if ((!want_atoms && !want_grids_diag && !want_cross) ||
        mat_elems == 0 || ngrids == 0 || eng.prescaled_by() == 0.0) {
        return;
    }
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    if (want_grids_diag) {
        detail::execute_phi0_to_grids_gpu(
            eng, ctx, D, grids, weights, ngrids, hess_grids_diag_out, ws);
    }

    if (want_atoms || want_cross) {
        detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;

        auto& ob_cache = ws_impl.one_body_cache_a;
        ob_cache.prepare(
            ctx,
            eng.cartesian_shell_normalization(),
            eng.solid_harmonics_ordering(),
            stream);

        std::vector<detail::OneBodyPairTask> pair_tasks;
        detail::build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
        if (pair_tasks.empty()) return;

        ws_impl.d_one_body_tasks.upload(pair_tasks.data(), pair_tasks.size(), stream);
        ws_impl.d_D.upload(D, mat_elems, stream);
        if (want_atoms) {
            ws_impl.d_hess.zero(nhess_atoms, stream);
        }

        const std::size_t max_chunk = std::min(detail::kGridChunkPoints, ngrids);
        ws_impl.d_grids_xyz.ensure(3u * max_chunk);
        ws_impl.d_grid_weights.ensure(max_chunk);
        if (want_cross) {
            ws_impl.d_df_out.ensure(
                detail::checked_mul_grid_contract(ncoords_atoms, 3u * max_chunk, kCaller));
        }
        std::vector<double> host_cross_chunk;
        if (want_cross && ngrids > detail::kGridChunkPoints) {
            host_cross_chunk.resize(ncoords_atoms * 3u * max_chunk);
        }

        const int max_l_ext = 2 * std::max(0, ob_cache.max_l) + 2;
        const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
            pair_tasks.size(),
            static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
        const detail::GpuMathTablesView tables_view = *ws_impl.tables;
        const double prescale = eng.prescaled_by();

        for (std::size_t g0 = 0; g0 < ngrids; g0 += detail::kGridChunkPoints) {
            const std::size_t chunk_n = std::min(detail::kGridChunkPoints, ngrids - g0);
            const std::size_t chunk_g_coords = 3u * chunk_n;
            const std::size_t chunk_cross_elems = ncoords_atoms * chunk_g_coords;

            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grids_xyz.data(),
                grids[g0].data(),
                3u * chunk_n * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                ws_impl.d_grid_weights.data(),
                weights + g0,
                chunk_n * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));
            if (want_cross) {
                ws_impl.d_df_out.zero(chunk_cross_elems, stream);
            }

            if (max_l_ext <= 6) {
                detail::grid_deriv2_atoms_coop_kernel<6><<<
                    max_blocks, detail::kGridContractThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(),
                    ob_cache.d_prims.data(),
                    ws_impl.d_D.data(), nbf, ncoords_atoms,
                    ws_impl.d_grids_xyz.data(),
                    ws_impl.d_grid_weights.data(),
                    chunk_n, rsh, prescale, tables_view,
                    want_atoms ? ws_impl.d_hess.data() : nullptr,
                    want_cross ? ws_impl.d_df_out.data() : nullptr);
            } else {
                detail::grid_deriv2_atoms_coop_kernel<10><<<
                    max_blocks, detail::kGridContractThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(),
                    ob_cache.d_prims.data(),
                    ws_impl.d_D.data(), nbf, ncoords_atoms,
                    ws_impl.d_grids_xyz.data(),
                    ws_impl.d_grid_weights.data(),
                    chunk_n, rsh, prescale, tables_view,
                    want_atoms ? ws_impl.d_hess.data() : nullptr,
                    want_cross ? ws_impl.d_df_out.data() : nullptr);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            if (want_cross) {
                if (chunk_n == ngrids) {
                    ws_impl.d_df_out.download(hess_atom_grid_out, chunk_cross_elems, stream);
                } else {
                    ws_impl.d_df_out.download(host_cross_chunk.data(), chunk_cross_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t r = 0; r < ncoords_atoms; ++r) {
                        std::copy_n(
                            host_cross_chunk.data() + r * chunk_g_coords,
                            chunk_g_coords,
                            hess_atom_grid_out + r * ncoords_grids + 3u * g0);
                    }
                }
            }
        }

        if (want_atoms) {
            ws_impl.d_hess.download(hess_atoms_out, nhess_atoms, stream);
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
