// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU whole-basis direct contraction drivers for 3-centre 1-electron
// overlap integrals (`ThreeCenterOverlapEngine`, `<P mu nu>`, `int3c1e`, `d0..d2`):
//   - `gpu::contract_overlap_3c_to_aux`   (`d0`: `s_P = sum_{mu,nu} <P mu nu> D_{mu,nu}`)
//   - `gpu::contract_overlap_3c_from_aux` (`d0`: `V_{mu,nu} = sum_P c_P <P mu nu>`)
//   - `gpu::contract_overlap_3c_deriv1`   (`d1`: nuclear gradient contribution)
//   - `gpu::contract_overlap_3c_deriv2`   (`d2`: nuclear Hessian contribution)

#include "libaoint/gpu/overlap_3c.h"

#include "libaoint/config.h"
#include "libaoint/operator_params.h"

#include "core/driver_common.hpp"
#include "overlap_3c/overlap_3c_contraction_kernels.cuh"
#include "core/workspace_gpu.hpp"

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

inline constexpr int kOvlp3cContractThreads = 128;
inline constexpr std::size_t kMaxOvlp3cContractTasksPerBatch = 1u << 20;  // 1M tasks (16 MB)

void validate_ovlp3c_engine_and_bases(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    int required_deriv_order,
    double cutoff,
    const char* caller)
{
    (void)eng.nderiv_sets();  // validates non-moved-from `eng`
    if (eng.deriv_order() != required_deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": ThreeCenterOverlapEngine deriv_order mismatch");
    }
    if (!std::isfinite(eng.prescaled_by())) {
        throw std::invalid_argument(std::string(caller) + ": prescale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const int limit_l = std::min(
        static_cast<int>(eng.max_l()),
        max_am_fitting(required_deriv_order));
    auto check_ctx = [&](const BasisContext& ctx) {
        const auto& shells = ctx.shells();
        for (std::size_t s = 0; s < shells.size(); ++s) {
            const int l = shells[s].contr[0].l;
            if (l > limit_l) {
                throw lmax_exceeded(
                    "overlap_3c",
                    static_cast<std::size_t>(limit_l + 1),
                    static_cast<std::size_t>(l));
            }
        }
    };
    check_ctx(aux_ctx);
    if (!aux_ctx.same_shells(obs_ctx)) {
        check_ctx(obs_ctx);
    }
}

// Induced L_infinity operator norm `max_r sum_c |T_{r, c}|` of a single-axis
// `xl_cartesian` -> `mode` transformation for angular momentum `l <= 7`.
double compute_axis_linf_gain_host(
    int l,
    GpuAxisMode mode,
    const ::libaoint::detail::GpuFusedTransformTables& ftab) noexcept
{
    if (l <= 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        return 1.0;
    }
    if (mode == GpuAxisMode::uniform_cartesian) {
        const int nc = gpu_ncart(l);
        const double* corr = ftab.corr[l].data();
        double m = 1.0;
        for (int c = 0; c < nc; ++c) {
            m = std::max(m, std::abs(corr[c]));
        }
        return m;
    }
    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int dim_out = 2 * l + 1;
    double max_row_l1 = 0.0;
    for (int r = 0; r < dim_out; ++r) {
        double row_sum = 0.0;
        for (int p = csr.row_ptr[r]; p < csr.row_ptr[r + 1]; ++p) {
            row_sum += std::abs(csr.vals[p]);
        }
        max_row_l1 = std::max(max_row_l1, row_sum);
    }
    return max_row_l1;
}

struct Ovlp3cShellScreenMeta {
    double min_alpha = 0.0;
    double amp_gain = 0.0;  // `axis_linf_gain * sum_p prim_amp_bound(c_p, alpha_p, l, deriv)`
    double center[3]{};
    int l = 0;
    int atom = -1;
    bool valid = false;
};

double build_shell_screen_meta_host(
    const BasisContext& ctx,
    const std::vector<GpuOneBodyShell>& host_shells,
    int deriv_order,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    std::vector<Ovlp3cShellScreenMeta>& out_meta)
{
    const auto& shells = ctx.shells();
    const std::size_t nsh = shells.size();
    out_meta.assign(nsh, Ovlp3cShellScreenMeta{});
    double gmin = std::numeric_limits<double>::infinity();

    for (std::size_t s = 0; s < nsh; ++s) {
        const GpuOneBodyShell& gs = host_shells[s];
        if (gs.nprims <= 0) continue;
        const Shell& sh = shells[s];
        const int l = gs.l;
        double min_a = std::numeric_limits<double>::infinity();
        double amp_sum = 0.0;
        for (std::size_t p = 0; p < sh.alpha.size(); ++p) {
            const double ex = sh.alpha[p];
            const double c = sh.contr[0].coeff[p];
            if (!(ex > 0.0) || c == 0.0) continue;
            min_a = std::min(min_a, ex);
            amp_sum += prim_amp_bound_3c_device(c, ex, l, deriv_order);
        }
        if (!(amp_sum > 0.0) || !std::isfinite(min_a)) continue;

        const double gain = compute_axis_linf_gain_host(
            l, static_cast<GpuAxisMode>(gs.axis_mode), ftab);
        Ovlp3cShellScreenMeta m{};
        m.min_alpha = min_a;
        m.amp_gain = gain * amp_sum;
        m.center[0] = gs.center[0];
        m.center[1] = gs.center[1];
        m.center[2] = gs.center[2];
        m.l = l;
        m.atom = gs.atom;
        m.valid = true;
        out_meta[s] = m;
        gmin = std::min(gmin, min_a);
    }
    return std::isfinite(gmin) ? gmin : 1.0;
}

void build_obs_pair_folded_l1_host(
    const BasisContext& obs_ctx,
    const double* D,
    const ShellBlockNorms* dnorms,
    std::vector<double>& pair_w_l1_out)
{
    const int nsh = obs_ctx.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    const std::size_t ntri = n * (n + 1u) / 2u;
    pair_w_l1_out.assign(ntri, 0.0);

    if (dnorms != nullptr) {
        std::size_t tri = 0;
        for (int i = 0; i < nsh; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            for (int j = 0; j <= i; ++j, ++tri) {
                const auto uj = static_cast<std::size_t>(j);
                pair_w_l1_out[tri] =
                    (i == j)
                        ? dnorms->pair_l1[ui * n + ui]
                        : (dnorms->pair_l1[ui * n + uj] + dnorms->pair_l1[uj * n + ui]);
            }
        }
        return;
    }

    const std::size_t nbf = obs_ctx.nbf();
    const auto& sh2bf = obs_ctx.shell2bf();
    std::size_t tri = 0;
    for (int i = 0; i < nsh; ++i) {
        const std::size_t ni = obs_ctx.shell_size(i);
        const std::size_t bfi = sh2bf[static_cast<std::size_t>(i)];
        for (int j = 0; j <= i; ++j, ++tri) {
            const std::size_t nj = obs_ctx.shell_size(j);
            const std::size_t bfj = sh2bf[static_cast<std::size_t>(j)];
            double l1 = 0.0;
            if (i == j) {
                for (std::size_t a = 0; a < ni; ++a) {
                    for (std::size_t b = 0; b < nj; ++b) {
                        l1 += std::abs(D[(bfi + a) * nbf + (bfj + b)]);
                    }
                }
            } else {
                for (std::size_t a = 0; a < ni; ++a) {
                    const std::size_t mu = bfi + a;
                    for (std::size_t b = 0; b < nj; ++b) {
                        const std::size_t nu = bfj + b;
                        l1 += std::abs(D[mu * nbf + nu] + D[nu * nbf + mu]);
                    }
                }
            }
            pair_w_l1_out[tri] = l1;
        }
    }
}

void build_aux_shell_l1_host(
    const BasisContext& aux_ctx,
    const double* c_aux,
    std::vector<double>& aux_l1_out)
{
    const int nsh = aux_ctx.nshells();
    aux_l1_out.assign(static_cast<std::size_t>(nsh), 0.0);
    const auto& sh2bf = aux_ctx.shell2bf();
    for (int p = 0; p < nsh; ++p) {
        const std::size_t np = aux_ctx.shell_size(p);
        const std::size_t bfp = sh2bf[static_cast<std::size_t>(p)];
        double l1 = 0.0;
        for (std::size_t a = 0; a < np; ++a) {
            l1 += std::abs(c_aux[bfp + a]);
        }
        aux_l1_out[static_cast<std::size_t>(p)] = l1;
    }
}

struct Ovlp3cToAuxBlockPolicy {
    int tid;
    int la, lb, lc;
    int na, nc, ncart_obs;
    int si_raw, sj_raw;
    const double* __restrict__ w_cart;
    double* __restrict__ u_loc;

    __device__ inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double /*two_aX*/,
        double /*two_aY*/) noexcept
    {
        for (int bc = tid; bc < ncart_obs; bc += kOvlp3cContractThreads) {
            const double w = w_cart[bc];
            if (w == 0.0) continue;
            const GpuCcaComp cb_c = gpu_cca_component(lb, bc / nc);
            const GpuCcaComp cc_c = gpu_cca_component(lc, bc % nc);
            const int base_x = cb_c.lx * sj_raw + cc_c.lx;
            const int base_y = cb_c.ly * sj_raw + cc_c.ly;
            const int base_z = cb_c.lz * sj_raw + cc_c.lz;
            for (int ia_c = 0; ia_c < na; ++ia_c) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                const double val =
                    s_x[ca_c.lx * si_raw + base_x] *
                    s_y[ca_c.ly * si_raw + base_y] *
                    s_z[ca_c.lz * si_raw + base_z];
                u_loc[ia_c] = std::fma(w, val, u_loc[ia_c]);
            }
        }
    }
};

struct Ovlp3cFromAuxBlockPolicy {
    int tid;
    int la, lb, lc;
    int na, nc, ncart_obs;
    int si_raw, sj_raw;
    const double* __restrict__ c_cart;
    double* __restrict__ s_v0;

    __device__ inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double /*two_aX*/,
        double /*two_aY*/) noexcept
    {
        for (int bc = tid; bc < ncart_obs; bc += kOvlp3cContractThreads) {
            const GpuCcaComp cb_c = gpu_cca_component(lb, bc / nc);
            const GpuCcaComp cc_c = gpu_cca_component(lc, bc % nc);
            const int base_x = cb_c.lx * sj_raw + cc_c.lx;
            const int base_y = cb_c.ly * sj_raw + cc_c.ly;
            const int base_z = cb_c.lz * sj_raw + cc_c.lz;
            double sum = 0.0;
            for (int ia_c = 0; ia_c < na; ++ia_c) {
                const double ca_w = c_cart[ia_c];
                if (ca_w == 0.0) continue;
                const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                const double val =
                    s_x[ca_c.lx * si_raw + base_x] *
                    s_y[ca_c.ly * si_raw + base_y] *
                    s_z[ca_c.lz * si_raw + base_z];
                sum = std::fma(ca_w, val, sum);
            }
            s_v0[bc] += sum;
        }
    }
};

template <int DerivOrder>
struct Ovlp3cDerivBlockPolicy {
    static constexpr int kNAct = (DerivOrder == 1) ? 6 : 21;
    int tid;
    int la, lb, lc;
    int nc, ncart_obs, ncart_tot;
    int si_raw, sj_raw;
    int X, stepX, Y, stepY;
    const double* __restrict__ c_cart;
    const double* __restrict__ w_cart;
    double (&loc)[kNAct];

    __device__ inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double two_aX,
        double two_aY) noexcept
    {
        for (int elem = tid; elem < ncart_tot; elem += kOvlp3cContractThreads) {
            const int ia_c = elem / ncart_obs;
            const int bc = elem % ncart_obs;
            const double w = c_cart[ia_c] * w_cart[bc];
            if (w == 0.0) continue;
            const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
            const GpuCcaComp cb_c = gpu_cca_component(lb, bc / nc);
            const GpuCcaComp cc_c = gpu_cca_component(lc, bc % nc);
            double d_loc[kNAct];
            if constexpr (DerivOrder == 1) {
                eval_ovlp3c_d1_6_from_1d_device(
                    ca_c, cb_c, cc_c, si_raw, sj_raw,
                    X, stepX, two_aX, Y, stepY, two_aY,
                    s_x, s_y, s_z, d_loc);
            } else {
                eval_ovlp3c_d2_21_from_1d_device(
                    ca_c, cb_c, cc_c, si_raw, sj_raw,
                    X, stepX, two_aX, Y, stepY, two_aY,
                    s_x, s_y, s_z, d_loc);
            }
            for (int s = 0; s < kNAct; ++s) {
                loc[s] = std::fma(w, d_loc[s], loc[s]);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 1. `contract_overlap_3c_to_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 33.38 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_to_aux_tier1_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_s_aux)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_overlap_3c_to_aux_serial_device<64>(
        tasks[tid], aux_shells, aux_prims, obs_shells, obs_prims,
        d_D, nbf, prescale, tables, w0, w1, d_s_aux);
}

__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_to_aux_tier2_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_s_aux)
{
    __shared__ double s_1d[3][512];
    __shared__ double s_w0[1296];
    __shared__ double s_w1[1296];
    __shared__ double s_u_warp[4 * 36];
    __shared__ const double* s_w_cart;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Overlap3cContractTask task = tasks[t_idx];
        const GpuOneBodyShell sa = aux_shells[task.aux_sh];
        const GpuOneBodyShell sb = obs_shells[task.obs_i];
        const GpuOneBodyShell sc = obs_shells[task.obs_j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) continue;

        if (tid == 0) {
            s_w_cart = load_ovlp3c_obs_pair_weight_serial_device(
                task.obs_i, task.obs_j, sb, sc, d_D, nbf,
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();
        const double* w_cart = s_w_cart;
        if (w_cart == nullptr) {
            __syncthreads();
            continue;
        }

        const int la = sa.l;
        const int lb = sb.l;
        const int lc = sc.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int ncart_obs = nb * nc;
        const int sj_raw = lc + 1;
        const int si_raw = (lb + 1) * sj_raw;

        double u_loc[36];
        for (int ia = 0; ia < na; ++ia) u_loc[ia] = 0.0;

        Ovlp3cToAuxBlockPolicy policy{
            tid, la, lb, lc, na, nc, ncart_obs, si_raw, sj_raw, w_cart, u_loc};
        for_each_overlap_3c_prim_1d_device<Ovlp3cBlockExec, 512>(
            0, sa, aux_prims, sb, obs_prims, sc, obs_prims,
            la, lb, lc, 0, 1, s_1d, policy);

        for (int ia_c = 0; ia_c < na; ++ia_c) {
            const double wsum = warp_reduce_sum_f64(u_loc[ia_c]);
            if (lane == 0) {
                s_u_warp[warp * 36 + ia_c] = wsum;
            }
        }
        __syncthreads();

        if (tid == 0) {
            double u_cart[36];
            double u_out[36];
            for (int ia_c = 0; ia_c < na; ++ia_c) {
                u_cart[ia_c] =
                    (s_u_warp[0 * 36 + ia_c] + s_u_warp[1 * 36 + ia_c]) +
                    (s_u_warp[2 * 36 + ia_c] + s_u_warp[3 * 36 + ia_c]);
            }
            transform_xl_axis_serial_device(
                la, static_cast<GpuAxisMode>(sa.axis_mode),
                1, 1, 1.0, *tables.fused_xform, u_cart, u_out);
            const auto bf_p = static_cast<std::size_t>(sa.bf_offset);
            for (int a = 0; a < sa.dim_out; ++a) {
                gpu_atomic_add_f64(d_s_aux + bf_p + static_cast<std::size_t>(a), u_out[a]);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_overlap_3c_from_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 32.83 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_from_aux_tier1_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_V_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double v0[36];
    double v1[36];
    contract_overlap_3c_from_aux_serial_device<64>(
        tasks[tid], aux_shells, aux_prims, obs_shells, obs_prims,
        d_c_aux, nbf, prescale, tables, v0, v1, d_V_out);
}

__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_from_aux_tier2_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_V_out)
{
    __shared__ double s_1d[3][512];
    __shared__ double s_v0[1296];
    __shared__ double s_v1[1296];
    __shared__ double s_c0[36];
    __shared__ double s_c1[36];
    __shared__ const double* s_c_cart;
    __shared__ const double* s_v_blk;

    const int tid = static_cast<int>(threadIdx.x);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Overlap3cContractTask task = tasks[t_idx];
        const GpuOneBodyShell sa = aux_shells[task.aux_sh];
        const GpuOneBodyShell sb = obs_shells[task.obs_i];
        const GpuOneBodyShell sc = obs_shells[task.obs_j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int lc = sc.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int ncart_obs = nb * nc;

        if (tid == 0) {
            s_c_cart = load_ovlp3c_aux_weight_serial_device(
                sa, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
        }
        for (int bc = tid; bc < ncart_obs; bc += kOvlp3cContractThreads) {
            s_v0[bc] = 0.0;
        }
        __syncthreads();
        const double* c_cart = s_c_cart;
        if (c_cart == nullptr) {
            __syncthreads();
            continue;
        }

        const int sj_raw = lc + 1;
        const int si_raw = (lb + 1) * sj_raw;

        Ovlp3cFromAuxBlockPolicy policy{
            tid, la, lb, lc, na, nc, ncart_obs, si_raw, sj_raw, c_cart, s_v0};
        for_each_overlap_3c_prim_1d_device<Ovlp3cBlockExec, 512>(
            0, sa, aux_prims, sb, obs_prims, sc, obs_prims,
            la, lb, lc, 0, 1, s_1d, policy);

        if (tid == 0) {
            s_v_blk = transform_2c_axes_serial_device(
                lb, lc,
                static_cast<GpuAxisMode>(sb.axis_mode),
                static_cast<GpuAxisMode>(sc.axis_mode),
                prescale, *tables.fused_xform, s_v0, s_v1);
        }
        __syncthreads();

        const double* v_blk = s_v_blk;
        const int dim_b = sb.dim_out;
        const int dim_c = sc.dim_out;
        const int total_obs_dim = dim_b * dim_c;
        const auto bf_b = static_cast<std::size_t>(sb.bf_offset);
        const auto bf_c = static_cast<std::size_t>(sc.bf_offset);
        const bool same_obs = (task.obs_i == task.obs_j);

        for (int idx = tid; idx < total_obs_dim; idx += kOvlp3cContractThreads) {
            const int a = idx / dim_c;
            const int b = idx % dim_c;
            const std::size_t mu = bf_b + static_cast<std::size_t>(a);
            const std::size_t nu = bf_c + static_cast<std::size_t>(b);
            const double val = v_blk[idx];
            gpu_atomic_add_f64(d_V_out + mu * nbf + nu, val);
            if (!same_obs) {
                gpu_atomic_add_f64(d_V_out + nu * nbf + mu, val);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_overlap_3c_deriv1` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 24.89 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_deriv1_tier1_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_overlap_3c_deriv1_serial_device<64>(
        tasks[tid], aux_shells, aux_prims, obs_shells, obs_prims,
        d_c_aux, d_D, nbf, prescale, tables, w0, w1, d_grad);
}

__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_deriv1_tier2_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    __shared__ double s_1d[3][512];
    __shared__ double s_w0[784];
    __shared__ double s_w1[784];
    __shared__ double s_c0[28];
    __shared__ double s_c1[28];
    __shared__ double s_warp6[4 * 6];
    __shared__ const double* s_c_cart;
    __shared__ const double* s_w_cart;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Overlap3cContractTask task = tasks[t_idx];
        const GpuOneBodyShell sa = aux_shells[task.aux_sh];
        const GpuOneBodyShell sb = obs_shells[task.obs_i];
        const GpuOneBodyShell sc = obs_shells[task.obs_j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) continue;

        const int atoms_c[3] = {sa.atom, sb.atom, sc.atom};
        if ((atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) ||
            (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2])) {
            continue;
        }

        if (tid == 0) {
            s_c_cart = load_ovlp3c_aux_weight_serial_device(
                sa, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
            s_w_cart = (s_c_cart != nullptr)
                ? load_ovlp3c_obs_pair_weight_serial_device(
                      task.obs_i, task.obs_j, sb, sc, d_D, nbf,
                      prescale, *tables.fused_xform, s_w0, s_w1)
                : nullptr;
        }
        __syncthreads();
        const double* c_cart = s_c_cart;
        const double* w_cart = s_w_cart;
        if (c_cart == nullptr || w_cart == nullptr) {
            __syncthreads();
            continue;
        }

        const int la = sa.l;
        const int lb = sb.l;
        const int lc = sc.l;
        int Z = 0, X = 1, Y = 2;
        choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

        const int imax = la + (Z != 0 ? 1 : 0);
        const int jmax = lb + (Z != 1 ? 1 : 0);
        const int kmax = lc + (Z != 2 ? 1 : 0);
        const int sj_raw = kmax + 1;
        const int si_raw = (jmax + 1) * sj_raw;
        const int steps[3] = {si_raw, sj_raw, 1};
        const int stepX = steps[X];
        const int stepY = steps[Y];

        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int ncart_obs = nb * nc;
        const int ncart_tot = na * ncart_obs;

        double loc6[6]{};
        Ovlp3cDerivBlockPolicy<1> policy{
            tid, la, lb, lc, nc, ncart_obs, ncart_tot,
            si_raw, sj_raw, X, stepX, Y, stepY, c_cart, w_cart, loc6};
        for_each_overlap_3c_prim_1d_device<Ovlp3cBlockExec, 512>(
            1, sa, aux_prims, sb, obs_prims, sc, obs_prims,
            imax, jmax, kmax, X, Y, s_1d, policy);

        for (int s = 0; s < 6; ++s) {
            const double wsum = warp_reduce_sum_f64(loc6[s]);
            if (lane == 0) {
                s_warp6[warp * 6 + s] = wsum;
            }
        }
        __syncthreads();

        if (tid == 0) {
            double acc6[6];
            for (int s = 0; s < 6; ++s) {
                acc6[s] =
                    (s_warp6[0 * 6 + s] + s_warp6[1 * 6 + s]) +
                    (s_warp6[2 * 6 + s] + s_warp6[3 * 6 + s]);
            }
            scatter_df3c_d1_contracted_grad_atomic_device(
                atoms_c[X], atoms_c[Y], atoms_c[Z], acc6, d_grad);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. `contract_overlap_3c_deriv2` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 19.89 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_deriv2_tier1_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_overlap_3c_deriv2_serial_device<64>(
        tasks[tid], aux_shells, aux_prims, obs_shells, obs_prims,
        d_c_aux, d_D, nbf, ncoords, prescale, tables, w0, w1, d_hess);
}

__global__ __launch_bounds__(kOvlp3cContractThreads) void overlap_3c_deriv2_tier2_kernel(
    const Overlap3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    __shared__ double s_1d[3][512];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ double s_c0[21];
    __shared__ double s_c1[21];
    __shared__ double s_warp21[4 * 21];
    __shared__ const double* s_c_cart;
    __shared__ const double* s_w_cart;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Overlap3cContractTask task = tasks[t_idx];
        const GpuOneBodyShell sa = aux_shells[task.aux_sh];
        const GpuOneBodyShell sb = obs_shells[task.obs_i];
        const GpuOneBodyShell sc = obs_shells[task.obs_j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) continue;

        const int atoms_c[3] = {sa.atom, sb.atom, sc.atom};
        if ((atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) ||
            (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2])) {
            continue;
        }

        if (tid == 0) {
            s_c_cart = load_ovlp3c_aux_weight_serial_device(
                sa, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
            s_w_cart = (s_c_cart != nullptr)
                ? load_ovlp3c_obs_pair_weight_serial_device(
                      task.obs_i, task.obs_j, sb, sc, d_D, nbf,
                      prescale, *tables.fused_xform, s_w0, s_w1)
                : nullptr;
        }
        __syncthreads();
        const double* c_cart = s_c_cart;
        const double* w_cart = s_w_cart;
        if (c_cart == nullptr || w_cart == nullptr) {
            __syncthreads();
            continue;
        }

        const int la = sa.l;
        const int lb = sb.l;
        const int lc = sc.l;
        int Z = 0, X = 1, Y = 2;
        choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

        const int imax = la + (Z != 0 ? 2 : 0);
        const int jmax = lb + (Z != 1 ? 2 : 0);
        const int kmax = lc + (Z != 2 ? 2 : 0);
        const int sj_raw = kmax + 1;
        const int si_raw = (jmax + 1) * sj_raw;
        const int steps[3] = {si_raw, sj_raw, 1};
        const int stepX = steps[X];
        const int stepY = steps[Y];

        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int ncart_obs = nb * nc;
        const int ncart_tot = na * ncart_obs;

        double loc21[21]{};
        Ovlp3cDerivBlockPolicy<2> policy{
            tid, la, lb, lc, nc, ncart_obs, ncart_tot,
            si_raw, sj_raw, X, stepX, Y, stepY, c_cart, w_cart, loc21};
        for_each_overlap_3c_prim_1d_device<Ovlp3cBlockExec, 512>(
            2, sa, aux_prims, sb, obs_prims, sc, obs_prims,
            imax, jmax, kmax, X, Y, s_1d, policy);

        for (int s = 0; s < 21; ++s) {
            const double wsum = warp_reduce_sum_f64(loc21[s]);
            if (lane == 0) {
                s_warp21[warp * 21 + s] = wsum;
            }
        }
        __syncthreads();

        if (tid == 0) {
            double acc21[21];
            for (int s = 0; s < 21; ++s) {
                acc21[s] =
                    (s_warp21[0 * 21 + s] + s_warp21[1 * 21 + s]) +
                    (s_warp21[2 * 21 + s] + s_warp21[3 * 21 + s]);
            }
            scatter_df3c_d2_contracted_hess_atomic_device(
                atoms_c[X], atoms_c[Y], atoms_c[Z], ncoords, acc21, d_hess);
        }
        __syncthreads();
    }
}

enum class Ovlp3cContractMode : std::uint8_t {
    to_aux = 0,
    from_aux = 1,
    deriv1 = 2,
    deriv2 = 3,
};

void execute_ovlp3c_contraction_gpu(
    Ovlp3cContractMode mode,
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* host_c_aux,
    const double* host_D,
    double* host_out,
    std::size_t out_elems,
    std::size_t ncoords,
    double cutoff,
    const ShellBlockNorms* dnorms,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const int deriv = eng.deriv_order();
    const double prescale = eng.prescaled_by();
    const double abs_prescale = std::abs(prescale);

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const CartesianShellNormalization cart_norm = eng.cartesian_shell_normalization();
    const SHGShellOrdering shg_order = eng.solid_harmonics_ordering();

    auto& aux_cache = ws_impl.one_body_cache_a;
    aux_cache.prepare(aux_ctx, cart_norm, shg_order, stream);

    const bool same_basis =
        aux_ctx.same_shells(obs_ctx) &&
        (aux_ctx.shell2atom() == obs_ctx.shell2atom());
    auto& obs_cache = same_basis ? ws_impl.one_body_cache_a : ws_impl.one_body_cache_b;
    if (!same_basis) {
        obs_cache.prepare(obs_ctx, cart_norm, shg_order, stream);
    }

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& ftab = *::libaoint::detail::builtin_gpu_table_views().fused_transform_tables;

    std::vector<Ovlp3cShellScreenMeta> aux_meta;
    std::vector<Ovlp3cShellScreenMeta> obs_meta;
    const double aux_min_alpha = build_shell_screen_meta_host(
        aux_ctx, aux_cache.host_shells, deriv, ftab, aux_meta);
    if (same_basis) {
        obs_meta = aux_meta;
    } else {
        (void)build_shell_screen_meta_host(
            obs_ctx, obs_cache.host_shells, deriv, ftab, obs_meta);
    }

    std::vector<double> aux_w_l1;
    if (mode != Ovlp3cContractMode::to_aux) {
        build_aux_shell_l1_host(aux_ctx, host_c_aux, aux_w_l1);
    }
    double max_aux_weighted_amp = 0.0;
    for (std::size_t p = 0; p < aux_meta.size(); ++p) {
        if (!aux_meta[p].valid) continue;
        const double cw = (mode == Ovlp3cContractMode::to_aux) ? 1.0 : aux_w_l1[p];
        max_aux_weighted_amp = std::max(max_aux_weighted_amp, cw * aux_meta[p].amp_gain);
    }
    if (!(max_aux_weighted_amp > 0.0)) return;

    std::vector<double> obs_pair_w_l1;
    if (mode != Ovlp3cContractMode::from_aux) {
        build_obs_pair_folded_l1_host(obs_ctx, host_D, dnorms, obs_pair_w_l1);
    }

    const std::size_t naux = aux_ctx.nbf();
    const std::size_t nbf = obs_ctx.nbf();

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    double* d_c_aux = (mode != Ovlp3cContractMode::to_aux)
        ? scope.upload(host_c_aux, naux)
        : nullptr;
    double* d_D = (mode != Ovlp3cContractMode::from_aux)
        ? scope.upload(host_D, nbf * nbf)
        : nullptr;
    double* d_out_ptr = scope.zero<double>(out_elems);

    const double eff_cutoff = (cutoff > 0.0) ? cutoff : 1.0e-19;
    // `ti_slot_scale` combines translational-invariance reconstruction (`2^d`)
    // and multi-slot shared-atom sum safety (`2^d` for `d >= 1`).
    const double global_scale =
        abs_prescale * 6.2 * ((deriv == 0) ? 1.0 : ((deriv == 1) ? 4.0 : 16.0));
    const int tier1_limit = (deriv == 0) ? 4 : ((deriv == 1) ? 3 : 2);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::vector<Overlap3cContractTask> t1_batch;
    std::vector<Overlap3cContractTask> t2_batch;
    std::vector<Overlap3cContractTask> upload_buf;

    auto flush_batches = [&]() {
        const std::size_t n1 = t1_batch.size();
        const std::size_t n2 = t2_batch.size();
        if (n1 + n2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n1 + n2);
        upload_buf.insert(upload_buf.end(), t1_batch.begin(), t1_batch.end());
        upload_buf.insert(upload_buf.end(), t2_batch.begin(), t2_batch.end());
        GpuScratchScope wave_scope(ws_impl.scratch_arena, stream);
        Overlap3cContractTask* d_tasks =
            wave_scope.upload(upload_buf.data(), upload_buf.size());

        if (n1 > 0) {
            const unsigned int grid1 = static_cast<unsigned int>(
                (n1 + kOvlp3cContractThreads - 1u) / kOvlp3cContractThreads);
            switch (mode) {
            case Ovlp3cContractMode::to_aux:
                overlap_3c_to_aux_tier1_kernel<<<
                    grid1, kOvlp3cContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(n1),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_D, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::from_aux:
                overlap_3c_from_aux_tier1_kernel<<<
                    grid1, kOvlp3cContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(n1),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::deriv1:
                overlap_3c_deriv1_tier1_kernel<<<
                    grid1, kOvlp3cContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(n1),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, d_D, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::deriv2:
                overlap_3c_deriv2_tier1_kernel<<<
                    grid1, kOvlp3cContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(n1),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, d_D, nbf, ncoords, prescale, tables_view, d_out_ptr);
                break;
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        if (n2 > 0) {
            const unsigned int grid2 =
                std::min(static_cast<unsigned int>(n2), max_tier2_blocks);
            const Overlap3cContractTask* d_t2 = d_tasks + n1;
            switch (mode) {
            case Ovlp3cContractMode::to_aux:
                overlap_3c_to_aux_tier2_kernel<<<
                    grid2, kOvlp3cContractThreads, 0, stream>>>(
                    d_t2, static_cast<int>(n2),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_D, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::from_aux:
                overlap_3c_from_aux_tier2_kernel<<<
                    grid2, kOvlp3cContractThreads, 0, stream>>>(
                    d_t2, static_cast<int>(n2),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::deriv1:
                overlap_3c_deriv1_tier2_kernel<<<
                    grid2, kOvlp3cContractThreads, 0, stream>>>(
                    d_t2, static_cast<int>(n2),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, d_D, nbf, prescale, tables_view, d_out_ptr);
                break;
            case Ovlp3cContractMode::deriv2:
                overlap_3c_deriv2_tier2_kernel<<<
                    grid2, kOvlp3cContractThreads, 0, stream>>>(
                    d_t2, static_cast<int>(n2),
                    aux_cache.d_shells.data(), aux_cache.d_prims.data(),
                    obs_cache.d_shells.data(), obs_cache.d_prims.data(),
                    d_c_aux, d_D, nbf, ncoords, prescale, tables_view, d_out_ptr);
                break;
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        t1_batch.clear();
        t2_batch.clear();
    };

    const int nsh_aux = aux_ctx.nshells();
    const int nsh_obs = obs_ctx.nshells();
    std::size_t tri = 0;

    for (int i = 0; i < nsh_obs; ++i) {
        const Ovlp3cShellScreenMeta& mi = obs_meta[static_cast<std::size_t>(i)];
        if (!mi.valid) {
            tri += static_cast<std::size_t>(i + 1);
            continue;
        }
        for (int j = 0; j <= i; ++j, ++tri) {
            const Ovlp3cShellScreenMeta& mj = obs_meta[static_cast<std::size_t>(j)];
            if (!mj.valid) continue;

            const double w_obs =
                (mode == Ovlp3cContractMode::from_aux) ? 1.0 : obs_pair_w_l1[tri];
            if (!(w_obs > 0.0)) continue;

            const double bc0 = mj.center[0] - mi.center[0];
            const double bc1 = mj.center[1] - mi.center[1];
            const double bc2 = mj.center[2] - mi.center[2];
            const double bc2_sq = bc0 * bc0 + bc1 * bc1 + bc2 * bc2;

            const double p_min = mi.min_alpha + mj.min_alpha;
            const double inv_p_min = 1.0 / p_min;
            const double arg_ij_min =
                (bc2_sq == 0.0) ? 0.0 : (mi.min_alpha * mj.min_alpha * inv_p_min * bc2_sq);
            const double pair_amp = global_scale * w_obs * mi.amp_gain * mj.amp_gain;

            // Fast OBS-pair envelope pre-screen across all auxiliary shells `p`
            if (bc2_sq > 0.0) {
                const double inv_eta_best = 1.0 / (p_min + aux_min_alpha);
                const double best_pair_bnd =
                    pair_amp * max_aux_weighted_amp *
                    (inv_eta_best * std::sqrt(inv_eta_best)) *
                    std::exp(-0.9375 * arg_ij_min);
                if (best_pair_bnd < eff_cutoff) continue;
            }

            const double qx = (mi.min_alpha * mi.center[0] + mj.min_alpha * mj.center[0]) * inv_p_min;
            const double qy = (mi.min_alpha * mi.center[1] + mj.min_alpha * mj.center[1]) * inv_p_min;
            const double qz = (mi.min_alpha * mi.center[2] + mj.min_alpha * mj.center[2]) * inv_p_min;

            for (int p = 0; p < nsh_aux; ++p) {
                const auto up = static_cast<std::size_t>(p);
                const Ovlp3cShellScreenMeta& mp = aux_meta[up];
                if (!mp.valid) continue;

                if (deriv > 0) {
                    if ((mp.atom < 0 && mi.atom < 0 && mj.atom < 0) ||
                        (mp.atom == mi.atom && mi.atom == mj.atom)) {
                        continue;
                    }
                }

                const double w_aux =
                    (mode == Ovlp3cContractMode::to_aux) ? 1.0 : aux_w_l1[up];
                if (!(w_aux > 0.0)) continue;

                const double dx = qx - mp.center[0];
                const double dy = qy - mp.center[1];
                const double dz = qz - mp.center[2];
                const double qp2 = dx * dx + dy * dy + dz * dz;
                const double inv_eta_min = 1.0 / (p_min + mp.min_alpha);
                const double arg_tot_min =
                    arg_ij_min + ((qp2 == 0.0) ? 0.0 : (p_min * mp.min_alpha * inv_eta_min * qp2));
                const double triplet_bnd =
                    pair_amp * w_aux * mp.amp_gain *
                    (inv_eta_min * std::sqrt(inv_eta_min)) *
                    ((arg_tot_min == 0.0) ? 1.0 : std::exp(-0.9375 * arg_tot_min));
                if (triplet_bnd < eff_cutoff) continue;

                Overlap3cContractTask t{};
                t.aux_sh = p;
                t.obs_i = i;
                t.obs_j = j;
                if (mp.l + mi.l + mj.l <= tier1_limit) {
                    t1_batch.push_back(t);
                } else {
                    t2_batch.push_back(t);
                }

                if (t1_batch.size() + t2_batch.size() >= kMaxOvlp3cContractTasksPerBatch) {
                    flush_batches();
                }
            }
        }
    }
    flush_batches();

    scope.copy_d2h(host_out, d_out_ptr, out_elems);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

}  // namespace detail

void contract_overlap_3c_to_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* D,
    double* s_aux_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_overlap_3c_to_aux";
    (void)detail::GpuInternalAccess::impl(ws);
    detail::validate_ovlp3c_engine_and_bases(eng, aux_ctx, obs_ctx, 0, cutoff, kCaller);
    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, obs_ctx, kCaller);
    }

    const std::size_t naux = aux_ctx.nbf();
    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);

    detail::validate_host_finite(D, mat_elems, "D", kCaller);
    if (naux > 0) {
        if (s_aux_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null s_aux_out pointer");
        }
        if (detail::buffers_overlap(D, mat_elems, s_aux_out, naux)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D and s_aux_out buffers must not overlap");
        }
        std::fill_n(s_aux_out, naux, 0.0);
    }

    if (naux == 0 || mat_elems == 0 || eng.prescaled_by() == 0.0) return;

    detail::execute_ovlp3c_contraction_gpu(
        detail::Ovlp3cContractMode::to_aux,
        eng, aux_ctx, obs_ctx,
        nullptr, D, s_aux_out, naux, 0u,
        cutoff, dnorms, ws);
}

void contract_overlap_3c_from_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    double* V_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_overlap_3c_from_aux";
    (void)detail::GpuInternalAccess::impl(ws);
    detail::validate_ovlp3c_engine_and_bases(eng, aux_ctx, obs_ctx, 0, cutoff, kCaller);

    const std::size_t naux = aux_ctx.nbf();
    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);

    detail::validate_host_finite(c_aux, naux, "c_aux", kCaller);
    if (mat_elems > 0) {
        if (V_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null V_out pointer");
        }
        if (detail::buffers_overlap(c_aux, naux, V_out, mat_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and V_out buffers must not overlap");
        }
        std::fill_n(V_out, mat_elems, 0.0);
    }

    if (mat_elems == 0 || naux == 0 || eng.prescaled_by() == 0.0) return;

    detail::execute_ovlp3c_contraction_gpu(
        detail::Ovlp3cContractMode::from_aux,
        eng, aux_ctx, obs_ctx,
        c_aux, nullptr, V_out, mat_elems, 0u,
        cutoff, nullptr, ws);
}

void contract_overlap_3c_deriv1(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_overlap_3c_deriv1";
    (void)detail::GpuInternalAccess::impl(ws);
    detail::validate_ovlp3c_engine_and_bases(eng, aux_ctx, obs_ctx, 1, cutoff, kCaller);
    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, obs_ctx, kCaller);
    }

    const std::size_t naux = aux_ctx.nbf();
    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    const int natoms = std::max(0, std::max(aux_ctx.natoms(), obs_ctx.natoms()));
    const std::size_t ncoords =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);

    detail::validate_host_finite(c_aux, naux, "c_aux", kCaller);
    detail::validate_host_finite(D, mat_elems, "D", kCaller);

    if (ncoords > 0) {
        if (grad_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null grad_out pointer");
        }
        if (detail::buffers_overlap(c_aux, naux, grad_out, ncoords) ||
            detail::buffers_overlap(D, mat_elems, grad_out, ncoords)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and grad_out buffers must not overlap");
        }
        std::fill_n(grad_out, ncoords, 0.0);
    }

    if (ncoords == 0 || naux == 0 || mat_elems == 0 || eng.prescaled_by() == 0.0) return;

    detail::execute_ovlp3c_contraction_gpu(
        detail::Ovlp3cContractMode::deriv1,
        eng, aux_ctx, obs_ctx,
        c_aux, D, grad_out, ncoords, ncoords,
        cutoff, dnorms, ws);
}

void contract_overlap_3c_deriv2(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_overlap_3c_deriv2";
    (void)detail::GpuInternalAccess::impl(ws);
    detail::validate_ovlp3c_engine_and_bases(eng, aux_ctx, obs_ctx, 2, cutoff, kCaller);
    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, obs_ctx, kCaller);
    }

    const std::size_t naux = aux_ctx.nbf();
    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    const int natoms = std::max(0, std::max(aux_ctx.natoms(), obs_ctx.natoms()));
    const std::size_t ncoords =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);
    const std::size_t nhess =
        detail::checked_mul_size(ncoords, ncoords, kCaller);

    detail::validate_host_finite(c_aux, naux, "c_aux", kCaller);
    detail::validate_host_finite(D, mat_elems, "D", kCaller);

    if (nhess > 0) {
        if (hess_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null hess_out pointer");
        }
        if (detail::buffers_overlap(c_aux, naux, hess_out, nhess) ||
            detail::buffers_overlap(D, mat_elems, hess_out, nhess)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and hess_out buffers must not overlap");
        }
        std::fill_n(hess_out, nhess, 0.0);
    }

    if (nhess == 0 || naux == 0 || mat_elems == 0 || eng.prescaled_by() == 0.0) return;

    detail::execute_ovlp3c_contraction_gpu(
        detail::Ovlp3cContractMode::deriv2,
        eng, aux_ctx, obs_ctx,
        c_aux, D, hess_out, nhess, ncoords,
        cutoff, dnorms, ws);
}

}  // namespace libaoint::gpu
