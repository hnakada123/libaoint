// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 16 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`) MO-space 1st / 2nd nuclear derivative
// contractions and 1st nuclear derivative 2-index MO transformations:
//   - `gpu::contract_3c_mo_deriv1`
//   - `gpu::contract_3c_mo_deriv1_aux_range`
//   - `gpu::contract_3c_mo_deriv2`
//   - `gpu::contract_3c_mo_deriv2_aux_range`
//   - `gpu::contract_3c_mo_transform_deriv1`
//   - `gpu::contract_3c_mo_transform_deriv1_coord_range`

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "df_mo_deriv_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr std::size_t kMaxDfMoDerivTasksPerBatch = 1u << 20;     // 1M tasks
inline constexpr std::size_t kMaxDfMoHalfBackDoubles = 16u << 20;       // 16M doubles (128 MB)
inline constexpr std::size_t kMaxDfMoGammaSubDoubles = 8u << 20;        // 8M doubles (64 MB)
inline constexpr std::size_t kMaxDfMoDerivOutDoubles = 32u << 20;       // 32M doubles (256 MB)
inline constexpr std::size_t kMaxDfMoDerivScratchBytes = 128u << 20;    // 128 MB cap

std::size_t checked_mul_dfmoderiv(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool dfmoderiv_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_dfmoderiv_host_finite(
    const double* ptr,
    std::size_t len,
    const char* name,
    const char* caller)
{
    if (len == 0) return;
    if (ptr == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null " + name + " buffer");
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(
                std::string(caller) + ": " + name + " contains non-finite values");
        }
    }
}

bool rsh_is_definite_sign_dfmoderiv(const GpuRshParams& rsh) noexcept
{
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

std::unique_ptr<SchwarzBounds> build_auto_dfmoderiv_schwarz_bounds(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    int deriv_order,
    const GpuRshParams& rsh,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& bound_scale_out)
{
    bound_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        bound_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::coulomb, deriv_order,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        bound_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erf_coulomb, deriv_order,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, deriv_order,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        obs_basis, aux_basis, Operator::coulomb, deriv_order,
        default_parameters{}, cart_norm, shg_order);
}

// Computes `max_{col in [col0, col1)} sum_{mu in sh} |C[mu * ld + col]|` for each shell `sh`.
std::vector<double> compute_obs_shell_mo_col_l1_max(
    const BasisContext& obs_basis,
    const double* C_mo,
    std::size_t ld,
    std::size_t col0,
    std::size_t col1)
{
    const int nsh = obs_basis.nshells();
    const auto& sh2bf = obs_basis.shell2bf();
    std::vector<double> out(static_cast<std::size_t>(nsh), 0.0);
    if (col0 >= col1 || C_mo == nullptr) return out;
    const std::size_t ncols = col1 - col0;
    std::vector<double> col_sums(ncols, 0.0);
    for (int s = 0; s < nsh; ++s) {
        std::fill(col_sums.begin(), col_sums.end(), 0.0);
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(s)];
        const std::size_t sz = obs_basis.shell_size(s);
        for (std::size_t a = 0; a < sz; ++a) {
            const double* row = C_mo + (bf0 + a) * ld + col0;
            for (std::size_t c = 0; c < ncols; ++c) {
                col_sums[c] += std::abs(row[c]);
            }
        }
        double mx = 0.0;
        for (const double v : col_sums) {
            if (v > mx) mx = v;
        }
        out[static_cast<std::size_t>(s)] = mx;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Batched register-blocked FP64 GPU GEMM for half-backtransform:
//    `U_sub[(P_rel * nbf + mu) * sub_nket + q] =
//         sum_{p = 0..nmo_bra-1} C_bra[mu * nmo_bra + p] * Gamma_sub[(P_rel * nmo_bra + p) * sub_nket + q]`
//    Static shared memory: `(64*17 + 16*65) * 8` = 17,024 B (`16.63 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivGemmThreads) void df_mo_half_backtransform_gemm_kernel(
    const double* __restrict__ C_bra,
    const double* __restrict__ Gamma_sub,
    std::size_t nbf,
    std::size_t nmo_bra,
    std::size_t sub_nket,
    std::size_t tiles_mu,
    std::size_t tiles_q,
    std::size_t total_tiles,
    double* __restrict__ U_sub_out)
{
    __shared__ double s_A[64][17];
    __shared__ double s_B[16][65];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const std::size_t tiles_per_aux = tiles_mu * tiles_q;

    for (std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
         tile_idx < total_tiles;
         tile_idx += static_cast<std::size_t>(gridDim.x)) {
        const std::size_t P_rel = tile_idx / tiles_per_aux;
        const std::size_t rem = tile_idx % tiles_per_aux;
        const std::size_t row0 = (rem / tiles_q) * 64u;
        const std::size_t col0 = (rem % tiles_q) * 64u;

        const double* B_mat = Gamma_sub + P_rel * nmo_bra * sub_nket;
        double* C_mat = U_sub_out + P_rel * nbf * sub_nket;

        double acc[4][4]{};

        for (std::size_t k0 = 0; k0 < nmo_bra; k0 += 16u) {
            for (int i = tid; i < 64 * 16; i += kDfMoDerivGemmThreads) {
                const int r = i >> 4;
                const int c = i & 15;
                const std::size_t gr = row0 + static_cast<std::size_t>(r);
                const std::size_t gc = k0 + static_cast<std::size_t>(c);
                s_A[r][c] = (gr < nbf && gc < nmo_bra) ? C_bra[gr * nmo_bra + gc] : 0.0;
            }
            for (int i = tid; i < 16 * 64; i += kDfMoDerivGemmThreads) {
                const int r = i >> 6;
                const int c = i & 63;
                const std::size_t gr = k0 + static_cast<std::size_t>(r);
                const std::size_t gc = col0 + static_cast<std::size_t>(c);
                s_B[r][c] = (gr < nmo_bra && gc < sub_nket) ? B_mat[gr * sub_nket + gc] : 0.0;
            }
            __syncthreads();

            for (int kk = 0; kk < 16; ++kk) {
                double a_reg[4];
                double b_reg[4];
                for (int ir = 0; ir < 4; ++ir) a_reg[ir] = s_A[ty * 4 + ir][kk];
                for (int ic = 0; ic < 4; ++ic) b_reg[ic] = s_B[kk][tx * 4 + ic];
                for (int ir = 0; ir < 4; ++ir) {
                    for (int ic = 0; ic < 4; ++ic) {
                        acc[ir][ic] = std::fma(a_reg[ir], b_reg[ic], acc[ir][ic]);
                    }
                }
            }
            __syncthreads();
        }

        for (int ir = 0; ir < 4; ++ir) {
            const std::size_t gr = row0 + static_cast<std::size_t>(ty * 4 + ir);
            if (gr >= nbf) continue;
            for (int ic = 0; ic < 4; ++ic) {
                const std::size_t gc = col0 + static_cast<std::size_t>(tx * 4 + ic);
                if (gc < sub_nket) {
                    C_mat[gr * sub_nket + gc] = acc[ir][ic];
                }
            }
        }
    }
}

// Shared device helper inside Tier-2 `mo_deriv1` and `mo_deriv2` kernels:
// builds folded `W^AO[dim_p, dim_hi, dim_lo]` from `d_U_sub` and `d_C_ket_sub`
// (reusing `s_vrr[0..671]` to cache `C_ket_sub` tiles of width 16), then
// executes the 3-axis transposed transformation into `W^cart[np, n_hi, n_lo]`.
__device__ inline const double* build_df3c_mo_folded_weight_block_device(
    std::size_t aux_bf_base,
    const GpuAuxShellEntry& sp,
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_vrr_cache,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const int total_ao = dim_p * dim_hi * dim_lo;
    const int hi_lo = dim_hi * dim_lo;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (sh_hi == sh_lo);
    const std::size_t u_p_stride = nbf * sub_nket;

    for (int idx = tid; idx < total_ao; idx += kDfMoDerivThreads) {
        buf0[idx] = 0.0;
    }
    __syncthreads();

    // `dim_hi, dim_lo <= 21` (`l_obs <= 5`): `21 * 16 = 336` doubles each (`672 <= 1176`).
    double* s_ck_lo = s_vrr_cache;
    double* s_ck_hi = s_vrr_cache + 336;

    for (std::size_t q0 = 0; q0 < sub_nket; q0 += 16u) {
        const std::size_t rem_q = sub_nket - q0;
        const int q_cnt = static_cast<int>(rem_q < 16u ? rem_q : 16u);

        const int n_lo_q = dim_lo * q_cnt;
        for (int idx = tid; idx < n_lo_q; idx += kDfMoDerivThreads) {
            const int c = idx / q_cnt;
            const int qt = idx % q_cnt;
            s_ck_lo[idx] =
                d_C_ket_sub[(bf_lo + static_cast<std::size_t>(c)) * sub_nket +
                            (q0 + static_cast<std::size_t>(qt))];
        }
        if (!same_obs) {
            const int n_hi_q = dim_hi * q_cnt;
            for (int idx = tid; idx < n_hi_q; idx += kDfMoDerivThreads) {
                const int b = idx / q_cnt;
                const int qt = idx % q_cnt;
                s_ck_hi[idx] =
                    d_C_ket_sub[(bf_hi + static_cast<std::size_t>(b)) * sub_nket +
                                (q0 + static_cast<std::size_t>(qt))];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < total_ao; idx += kDfMoDerivThreads) {
            const int a = idx / hi_lo;
            const int rem = idx % hi_lo;
            const int b = rem / dim_lo;
            const int c = rem % dim_lo;
            const double* U_P = d_U_sub + (rel_bf_p + static_cast<std::size_t>(a)) * u_p_stride;
            const double* u_mu = U_P + (bf_hi + static_cast<std::size_t>(b)) * sub_nket + q0;
            const double* ckl = s_ck_lo + c * q_cnt;
            double sum = 0.0;
            for (int qt = 0; qt < q_cnt; ++qt) {
                sum = std::fma(u_mu[qt], ckl[qt], sum);
            }
            if (!same_obs) {
                const double* u_nu = U_P + (bf_lo + static_cast<std::size_t>(c)) * sub_nket + q0;
                const double* ckh = s_ck_hi + b * q_cnt;
                for (int qt = 0; qt < q_cnt; ++qt) {
                    sum = std::fma(u_nu[qt], ckh[qt], sum);
                }
            }
            buf0[idx] += sum;
        }
        __syncthreads();
    }

    const int l_arr[3] = {sp.l, s_hi.l, s_lo.l};
    const GpuAxisMode m_arr[3] = {
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
    };
    int dims[3] = {dim_p, dim_hi, dim_lo};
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
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
        transform_df3c_axis_transpose_block_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_ncart(l);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2];
        for (int idx = tid; idx < tot; idx += kDfMoDerivThreads) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_mo_deriv1` Tier-1 (0 B) & Tier-2 (35.72 KB < 48 KB) kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_3c_mo_deriv1_serial_device<64>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        rsh, prescale, tables, w0, w1, d_grad);
}

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_grad)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDfMoDerivSmallCartCap];
    __shared__ double s_small1[kDfMoDerivSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;
        if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoDerivSmallCartCap);
        double* buf0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        const double* w_cart = build_df3c_mo_folded_weight_block_device(
            aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
            d_U_sub, d_C_ket_sub, nbf, sub_nket,
            prescale, *tables.fused_xform, s_vrr, buf0, buf1);

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        double acc6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };

                for (int r = 0; r < total_roots; ++r) {
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext,
                            (ax == 1) ? s_pw[r] : 1.0,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, s_vrr + ax * 392);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < ncart3; idx += kDfMoDerivThreads) {
                        const double w = w_cart[idx];
                        if (w == 0.0) continue;
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, rem / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, rem % n_lo);
                        double d6[6];
                        eval_df3c_d1_6_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d6);
                        for (int s = 0; s < 6; ++s) {
                            acc6[s] = std::fma(w, d6[s], acc6[s]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Reduce 6 scalars across 128 threads reusing `s_vrr[0..767]` (`6 * 128 = 768 <= 1176`).
        for (int s = 0; s < 6; ++s) {
            s_vrr[s * kDfMoDerivThreads + tid] = acc6[s];
        }
        __syncthreads();

        if (tid < 6) {
            double sum = 0.0;
            const double* row = s_vrr + tid * kDfMoDerivThreads;
            for (int t = 0; t < kDfMoDerivThreads; ++t) sum += row[t];
            s_vrr[768 + tid] = sum;
        }
        __syncthreads();

        if (tid == 0) {
            double tot6[6];
            for (int s = 0; s < 6; ++s) tot6[s] = s_vrr[768 + s];
            scatter_df3c_d1_contracted_grad_atomic_device(
                atoms_c[c0], atoms_c[c1], atoms_c[drop_c], tot6, d_grad);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_3c_mo_deriv2` Tier-1 (0 B) & Tier-2 (35.72 KB < 48 KB) kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv2_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[27];
    double w1[27];
    contract_3c_mo_deriv2_serial_device<64>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_U_sub, d_C_ket_sub, nbf, sub_nket, ncoords,
        rsh, prescale, tables, w0, w1, d_hess);
}

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv2_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_hess)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDfMoDerivSmallCartCap];
    __shared__ double s_small1[kDfMoDerivSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;
        if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoDerivSmallCartCap);
        double* buf0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        const double* w_cart = build_df3c_mo_folded_weight_block_device(
            aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
            d_U_sub, d_C_ket_sub, nbf, sub_nket,
            prescale, *tables.fused_xform, s_vrr, buf0, buf1);

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 2 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

        const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        double acc21[21]{};
        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };

                for (int r = 0; r < total_roots; ++r) {
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext,
                            (ax == 1) ? s_pw[r] : 1.0,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, s_vrr + ax * 392);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < ncart3; idx += kDfMoDerivThreads) {
                        const double w = w_cart[idx];
                        if (w == 0.0) continue;
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, rem / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, rem % n_lo);
                        double d21[21];
                        eval_df3c_d2_21_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d21);
                        for (int s = 0; s < 21; ++s) {
                            acc21[s] = std::fma(w, d21[s], acc21[s]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Reduce 21 scalars in 3 passes of 7 (`7 * 128 = 896` + `21` = `917 <= 1176` in `s_vrr`).
        for (int pass = 0; pass < 3; ++pass) {
            for (int k = 0; k < 7; ++k) {
                s_vrr[k * kDfMoDerivThreads + tid] = acc21[7 * pass + k];
            }
            __syncthreads();
            if (tid < 7) {
                double sum = 0.0;
                const double* row = s_vrr + tid * kDfMoDerivThreads;
                for (int t = 0; t < kDfMoDerivThreads; ++t) sum += row[t];
                s_vrr[1152 + 7 * pass + tid] = sum;
            }
            __syncthreads();
        }

        if (tid == 0) {
            double tot21[21];
            for (int s = 0; s < 21; ++s) tot21[s] = s_vrr[1152 + s];
            scatter_df3c_d2_contracted_hess_atomic_device(
                atoms_c[c0], atoms_c[c1], atoms_c[drop_c], ncoords, tot21, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. `contract_3c_mo_transform_deriv1` Tier-1 (0 B) & Tier-2 (29.72 KB < 48 KB)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_transform_deriv1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_B_mo_deriv_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 36];
    double work0[36];
    double work1[36];
    contract_3c_mo_transform_deriv1_serial_device<64, 10>(
        tasks[tid], sub_c0, sub_c1, aux_bf_base, sub_naux,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_bra, sub_nbra, d_C_ket, sub_nket,
        rsh, prescale, tables, cart6, work0, work1, d_B_mo_deriv_out);
}

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_transform_deriv1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_B_mo_deriv_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small6[6 * kDfMoTransD1SmallCartCap];
    __shared__ double s_small_w0[kDfMoTransD1SmallCartCap];
    __shared__ double s_small_w1[kDfMoTransD1SmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t mo_pair_elems = sub_nbra * sub_nket;
    const std::size_t coord_plane_elems = sub_naux * mo_pair_elems;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

        int uniq_atoms[3]{-1, -1, -1};
        const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
        if (n_uniq <= 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoTransD1SmallCartCap);
        double* cart6 = use_small
            ? s_small6
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* work0 = use_small
            ? s_small_w0
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * 2u * cart_stride);
        double* work1 = use_small
            ? s_small_w1
            : (work0 + cart_stride);

        for (int idx = tid; idx < 6 * ncart3; idx += kDfMoDerivThreads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };

                for (int r = 0; r < total_roots; ++r) {
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext,
                            (ax == 1) ? s_pw[r] : 1.0,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, s_vrr + ax * 392);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < ncart3; idx += kDfMoDerivThreads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, rem / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, rem % n_lo);
                        double d6[6];
                        eval_df3c_d1_6_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d6);
                        for (int s = 0; s < 6; ++s) {
                            cart6[s * ncart3 + idx] += d6[s];
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const auto mode_p = static_cast<GpuAxisMode>(sp.axis_mode);
        const auto mode_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const auto mode_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const bool xf_lo =
            !(l_lo == 0 || mode_lo == GpuAxisMode::xl_cartesian ||
              (l_lo == 1 && mode_lo == GpuAxisMode::uniform_cartesian));
        const bool xf_hi =
            !(l_hi == 0 || mode_hi == GpuAxisMode::xl_cartesian ||
              (l_hi == 1 && mode_hi == GpuAxisMode::uniform_cartesian));
        const bool xf_p =
            !(lp == 0 || mode_p == GpuAxisMode::xl_cartesian ||
              (lp == 1 && mode_p == GpuAxisMode::uniform_cartesian));

        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        // Reuse `s_vrr` (`1,176` doubles) as `s_c_ket[21*16]` + `s_t_quarter[21*16]` (`672 <= 1176`).
        double* s_c_ket = s_vrr;
        double* s_t_quarter = s_vrr + 21 * kDfMoTransD1Tier2TileQ;

        for (int ua = 0; ua < n_uniq; ++ua) {
            const int A = uniq_atoms[ua];
            const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            if (sig0 == 0 && sig1 == 0) continue;

            for (int ax = 0; ax < 3; ++ax) {
                const auto x = static_cast<std::size_t>(3 * A + ax);
                if (x < sub_c0 || x >= sub_c1) continue;

                const double* src0 = cart6 + (0 + ax) * ncart3;
                const double* src1 = cart6 + (3 + ax) * ncart3;
                for (int idx = tid; idx < ncart3; idx += kDfMoDerivThreads) {
                    work0[idx] =
                        static_cast<double>(sig0) * src0[idx] +
                        static_cast<double>(sig1) * src1[idx];
                }
                __syncthreads();

                double* cur = work0;
                double* nxt = work1;
                int cur_lo = n_lo;
                int cur_hi = n_hi;
                bool scaled = false;

                if (xf_lo) {
                    transform_df3c_half_axis_block_device(
                        l_lo, mode_lo, np * n_hi, 1, prescale, *tables.fused_xform, cur, nxt);
                    __syncthreads();
                    cur_lo = dim_lo;
                    scaled = true;
                    double* tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }
                if (xf_hi) {
                    transform_df3c_half_axis_block_device(
                        l_hi, mode_hi, np, cur_lo, scaled ? 1.0 : prescale,
                        *tables.fused_xform, cur, nxt);
                    __syncthreads();
                    cur_hi = dim_hi;
                    scaled = true;
                    double* tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }
                if (xf_p) {
                    transform_df3c_half_axis_block_device(
                        lp, mode_p, 1, cur_hi * cur_lo, scaled ? 1.0 : prescale,
                        *tables.fused_xform, cur, nxt);
                    __syncthreads();
                    scaled = true;
                    double* tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }
                if (!scaled && prescale != 1.0) {
                    const int tot = dim_p * cur_hi * cur_lo;
                    for (int idx = tid; idx < tot; idx += kDfMoDerivThreads) {
                        cur[idx] *= prescale;
                    }
                    __syncthreads();
                }

                const double* blk = cur;
                double* coord_dst = d_B_mo_deriv_out + (x - sub_c0) * coord_plane_elems;

                for (std::size_t q0 = 0;
                     q0 < sub_nket;
                     q0 += static_cast<std::size_t>(kDfMoTransD1Tier2TileQ)) {
                    const std::size_t rem_q = sub_nket - q0;
                    const int q_cnt = static_cast<int>(
                        rem_q < static_cast<std::size_t>(kDfMoTransD1Tier2TileQ)
                            ? rem_q
                            : static_cast<std::size_t>(kDfMoTransD1Tier2TileQ));

                    // Direct orientation `(mu in s_hi, nu in s_lo)`
                    const int n_cket_lo = dim_lo * q_cnt;
                    for (int idx = tid; idx < n_cket_lo; idx += kDfMoDerivThreads) {
                        const int c = idx / q_cnt;
                        const int qt = idx % q_cnt;
                        s_c_ket[idx] =
                            d_C_ket[(bf_lo + static_cast<std::size_t>(c)) * sub_nket +
                                    (q0 + static_cast<std::size_t>(qt))];
                    }
                    __syncthreads();

                    const int n_tq_hi = dim_hi * q_cnt;
                    const std::size_t total_pq = sub_nbra * static_cast<std::size_t>(q_cnt);
                    for (int a = 0; a < dim_p; ++a) {
                        const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                        const double* blk_a = blk + a * dim_hi * dim_lo;

                        for (int idx = tid; idx < n_tq_hi; idx += kDfMoDerivThreads) {
                            const int b = idx / q_cnt;
                            const int qt = idx % q_cnt;
                            const double* row_ab = blk_a + b * dim_lo;
                            double sum = 0.0;
                            for (int c = 0; c < dim_lo; ++c) {
                                sum = std::fma(row_ab[c], s_c_ket[c * q_cnt + qt], sum);
                            }
                            s_t_quarter[idx] = sum;
                        }
                        __syncthreads();

                        double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                        for (std::size_t idx = static_cast<std::size_t>(tid);
                             idx < total_pq;
                             idx += static_cast<std::size_t>(kDfMoDerivThreads)) {
                            const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                            const int qt = static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                            double sum = 0.0;
                            for (int b = 0; b < dim_hi; ++b) {
                                const double cb =
                                    d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                                sum = std::fma(cb, s_t_quarter[b * q_cnt + qt], sum);
                            }
                            if (sum != 0.0) {
                                gpu_atomic_add_f64(
                                    dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
                            }
                        }
                        __syncthreads();
                    }

                    // Transposed orientation `(nu in s_lo on bra, mu in s_hi on ket)` when `i != j`
                    if (!same_obs) {
                        const int n_cket_hi = dim_hi * q_cnt;
                        for (int idx = tid; idx < n_cket_hi; idx += kDfMoDerivThreads) {
                            const int b = idx / q_cnt;
                            const int qt = idx % q_cnt;
                            s_c_ket[idx] =
                                d_C_ket[(bf_hi + static_cast<std::size_t>(b)) * sub_nket +
                                        (q0 + static_cast<std::size_t>(qt))];
                        }
                        __syncthreads();

                        const int n_tq_lo = dim_lo * q_cnt;
                        for (int a = 0; a < dim_p; ++a) {
                            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                            const double* blk_a = blk + a * dim_hi * dim_lo;

                            for (int idx = tid; idx < n_tq_lo; idx += kDfMoDerivThreads) {
                                const int c = idx / q_cnt;
                                const int qt = idx % q_cnt;
                                double sum = 0.0;
                                for (int b = 0; b < dim_hi; ++b) {
                                    sum = std::fma(
                                        blk_a[b * dim_lo + c], s_c_ket[b * q_cnt + qt], sum);
                                }
                                s_t_quarter[idx] = sum;
                            }
                            __syncthreads();

                            double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                            for (std::size_t idx = static_cast<std::size_t>(tid);
                                 idx < total_pq;
                                 idx += static_cast<std::size_t>(kDfMoDerivThreads)) {
                                const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                                const int qt =
                                    static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                                double sum = 0.0;
                                for (int c = 0; c < dim_lo; ++c) {
                                    const double cb =
                                        d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                                    sum = std::fma(cb, s_t_quarter[c * q_cnt + qt], sum);
                                }
                                if (sum != 0.0) {
                                    gpu_atomic_add_f64(
                                        dst_plane + p * sub_nket + static_cast<std::size_t>(qt),
                                        sum);
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }
    }
}

// Common host driver implementation for `contract_3c_mo_deriv1_aux_range`
// (`required_deriv == 1`) and `contract_3c_mo_deriv2_aux_range`
// (`required_deriv == 2`).
void contract_3c_mo_deriv_common(
    int required_deriv,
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
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();

    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords =
        checked_mul_dfmoderiv(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t out_elems =
        (required_deriv == 1) ? ncoords : checked_mul_dfmoderiv(ncoords, ncoords, caller);

    const std::size_t c_bra_elems = checked_mul_dfmoderiv(nbf, nmo_bra, caller);
    const std::size_t c_ket_elems = checked_mul_dfmoderiv(nbf, nmo_ket, caller);
    const std::size_t mo_pair_elems = checked_mul_dfmoderiv(nmo_bra, nmo_ket, caller);
    const std::size_t gamma_elems = checked_mul_dfmoderiv(naux_sub, mo_pair_elems, caller);

    validate_dfmoderiv_host_finite(C_bra_mo, c_bra_elems, "C_bra_mo", caller);
    if (C_ket_mo != C_bra_mo || c_ket_elems != c_bra_elems) {
        validate_dfmoderiv_host_finite(C_ket_mo, c_ket_elems, "C_ket_mo", caller);
    }
    validate_dfmoderiv_host_finite(Gamma_mo, gamma_elems, "Gamma_mo", caller);

    if (out_elems > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        if (dfmoderiv_buffers_overlap(C_bra_mo, c_bra_elems, out_buf, out_elems) ||
            dfmoderiv_buffers_overlap(C_ket_mo, c_ket_elems, out_buf, out_elems) ||
            dfmoderiv_buffers_overlap(Gamma_mo, gamma_elems, out_buf, out_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
        std::fill_n(out_buf, out_elems, 0.0);
    }

    const int max_l_aux_lim =
        (required_deriv == 1) ? LIBAOINT_MAX_AM_FITTING_DERIV1 : LIBAOINT_MAX_AM_FITTING_DERIV2;
    const int max_l_obs_lim =
        (required_deriv == 1) ? LIBAOINT_MAX_AM_DERIV1 : LIBAOINT_MAX_AM_DERIV2;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        const int lp = aux_basis.shell_l(p);
        if (lp > max_l_aux_lim) {
            throw lmax_exceeded(
                caller,
                static_cast<std::size_t>(max_l_aux_lim),
                static_cast<std::size_t>(lp));
        }
    }
    if (obs_basis.max_l() > max_l_obs_lim) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(max_l_obs_lim),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!native_supported && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(caller) +
            ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (out_elems == 0 || naux_sub == 0 || nbf == 0 ||
        nmo_bra == 0 || nmo_ket == 0 || zero_op) {
        return;
    }

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();
    const std::size_t aux_bf_base0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    if (!native_supported) {
        // CPU fallback: pre-half-backtransform per shell `p` on host (`[sz_p, nbf, nmo_ket]`)
        const int nsh_obs = obs_basis.nshells();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        std::vector<double> u_sh;
        std::vector<double> w_ao;

        for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
            const int ap = aux_basis.shell_atom(p);
            const std::size_t sz_p = aux_basis.shell_size(p);
            const std::size_t rel_p = aux_sh2bf[static_cast<std::size_t>(p)] - aux_bf_base0;

            double g_l1 = 0.0;
            for (std::size_t idx = 0; idx < sz_p * mo_pair_elems; ++idx) {
                g_l1 += std::abs(Gamma_mo[rel_p * mo_pair_elems + idx]);
            }
            if (!(g_l1 > 0.0)) continue;

            u_sh.assign(sz_p * nbf * nmo_ket, 0.0);
            df_mo_half_backtransform_serial_device(
                C_bra_mo, Gamma_mo + rel_p * mo_pair_elems,
                sz_p, nbf, nmo_bra, nmo_ket, u_sh.data());

            for (int i = 0; i < nsh_obs; ++i) {
                const int ai = obs_basis.shell_atom(i);
                const std::size_t sz_i = obs_basis.shell_size(i);
                const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
                for (int j = 0; j <= i; ++j) {
                    const int aj = obs_basis.shell_atom(j);
                    if (ap == ai && ai == aj) continue;
                    if (ap < 0 && ai < 0 && aj < 0) continue;

                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;

                    const std::size_t sz_j = obs_basis.shell_size(j);
                    const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                    const std::size_t blk_sz = sz_p * sz_i * sz_j;
                    w_ao.resize(blk_sz);

                    for (std::size_t a = 0; a < sz_p; ++a) {
                        const double* U_a = u_sh.data() + a * nbf * nmo_ket;
                        for (std::size_t b = 0; b < sz_i; ++b) {
                            const std::size_t mu = bf_i + b;
                            for (std::size_t c = 0; c < sz_j; ++c) {
                                const std::size_t nu = bf_j + c;
                                double sum = 0.0;
                                for (std::size_t q = 0; q < nmo_ket; ++q) {
                                    sum = std::fma(U_a[mu * nmo_ket + q],
                                                   C_ket_mo[nu * nmo_ket + q], sum);
                                }
                                if (i != j) {
                                    for (std::size_t q = 0; q < nmo_ket; ++q) {
                                        sum = std::fma(U_a[nu * nmo_ket + q],
                                                       C_ket_mo[mu * nmo_ket + q], sum);
                                    }
                                }
                                const std::size_t elem = is_xs_xx
                                    ? ((a * sz_i + b) * sz_j + c)
                                    : ((b * sz_j + c) * sz_p + a);
                                w_ao[elem] = sum;
                            }
                        }
                    }

                    const int slot_atoms[3] = {
                        is_xs_xx ? ap : ai,
                        is_xs_xx ? ai : aj,
                        is_xs_xx ? aj : ap,
                    };
                    if (required_deriv == 1) {
                        for (int s = 0; s < 3; ++s) {
                            if (slot_atoms[s] < 0) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                const double* blk =
                                    tile.data() + static_cast<std::size_t>(3 * s + ax) * blk_sz;
                                double acc = 0.0;
                                for (std::size_t idx = 0; idx < blk_sz; ++idx) {
                                    acc = std::fma(w_ao[idx], blk[idx], acc);
                                }
                                out_buf[3 * slot_atoms[s] + ax] += acc;
                            }
                        }
                    } else {
                        int set_idx = 0;
                        for (int c1 = 0; c1 < 9; ++c1) {
                            const int a1 = slot_atoms[c1 / 3];
                            const int ax1 = c1 % 3;
                            for (int c2 = c1; c2 < 9; ++c2, ++set_idx) {
                                const int a2 = slot_atoms[c2 / 3];
                                const int ax2 = c2 % 3;
                                if (a1 < 0 || a2 < 0) continue;
                                const double* blk =
                                    tile.data() + static_cast<std::size_t>(set_idx) * blk_sz;
                                double acc = 0.0;
                                for (std::size_t idx = 0; idx < blk_sz; ++idx) {
                                    acc = std::fma(w_ao[idx], blk[idx], acc);
                                }
                                const auto i1 = static_cast<std::size_t>(3 * a1 + ax1);
                                const auto i2 = static_cast<std::size_t>(3 * a2 + ax2);
                                out_buf[i1 * ncoords + i2] += acc;
                                if (c1 != c2) {
                                    out_buf[i2 * ncoords + i1] += acc;
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign_dfmoderiv(rsh)) {
        auto_sb = build_auto_dfmoderiv_schwarz_bounds(
            obs_basis, aux_basis, required_deriv, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         ((required_deriv == 1)
              ? (sb->has_deriv1() && sb->has_aux_deriv1())
              : (sb->has_deriv2() && sb->has_aux_deriv2())));

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    // Upload `C_bra_mo [nbf, nmo_bra]` into `ws_impl.d_D` once, and zero accumulator.
    ws_impl.d_D.upload(C_bra_mo, c_bra_elems, stream);
    if (required_deriv == 1) {
        ws_impl.d_grad.zero(out_elems, stream);
    } else {
        ws_impl.d_hess.zero(out_elems, stream);
    }

    const std::vector<double> b_bra_sh =
        compute_obs_shell_mo_col_l1_max(obs_basis, C_bra_mo, nmo_bra, 0u, nmo_bra);

    int max_lp = 0;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_lp = std::max(max_lp, aux_cache.host_shells[static_cast<std::size_t>(p)].l);
    }
    const int max_nobs = gpu_ncart(obs_basis.max_l());
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(gpu_ncart(max_lp) * max_nobs * max_nobs);
    const bool need_large_scratch =
        (max_ncart3 > static_cast<std::size_t>(kDfMoDerivSmallCartCap));

    unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    if (need_large_scratch) {
        const std::size_t bytes_per_blk = 2u * max_ncart3 * sizeof(double);
        const std::size_t cap_blks =
            std::max<std::size_t>(1u, kMaxDfMoDerivScratchBytes / bytes_per_blk);
        max_tier2_blocks = static_cast<unsigned int>(
            std::min<std::size_t>(max_tier2_blocks, cap_blks));
        ws_impl.d_block_cart_scratch.ensure(
            static_cast<std::size_t>(max_tier2_blocks) * max_ncart3);
        ws_impl.d_block_xform_scratch.ensure(
            static_cast<std::size_t>(max_tier2_blocks) * max_ncart3);
    }

    // Choose `ket` MO sub-window width `ket_step` so even 1 maximum auxiliary shell
    // fits in `kMaxDfMoHalfBackDoubles` (`128 MB`) and `kMaxDfMoGammaSubDoubles` (`64 MB`).
    std::size_t max_aux_sh_sz = 1u;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_aux_sh_sz = std::max(max_aux_sh_sz, aux_basis.shell_size(p));
    }
    const std::size_t ket_cap_u =
        std::max<std::size_t>(1u, kMaxDfMoHalfBackDoubles / (max_aux_sh_sz * nbf));
    const std::size_t ket_cap_g =
        std::max<std::size_t>(1u, kMaxDfMoGammaSubDoubles / (max_aux_sh_sz * nmo_bra));
    const std::size_t ket_step = std::min({nmo_ket, ket_cap_u, ket_cap_g});

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& obs_host_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const int tier1_lsum_cap = (required_deriv == 1) ? 3 : 2;
    const unsigned int max_gemm_blocks =
        static_cast<unsigned int>(std::max(1, 8 * ws_impl.multi_processor_count));

    std::vector<double> c_ket_pack;
    std::vector<double> gamma_pack;
    std::vector<double> gamma_sh_l1;
    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;

    for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_step) {
        const std::size_t q1 = std::min(nmo_ket, q0 + ket_step);
        const std::size_t sub_nket = q1 - q0;

        // Upload `C_ket_sub [nbf, sub_nket]` into `ws_impl.d_J`.
        if (q0 == 0 && sub_nket == nmo_ket) {
            ws_impl.d_J.upload(C_ket_mo, nbf * sub_nket, stream);
        } else {
            c_ket_pack.resize(nbf * sub_nket);
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                std::copy_n(C_ket_mo + mu * nmo_ket + q0,
                            sub_nket,
                            c_ket_pack.data() + mu * sub_nket);
            }
            ws_impl.d_J.upload(c_ket_pack.data(), c_ket_pack.size(), stream);
        }

        const std::vector<double> b_ket_sh =
            compute_obs_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, q0, q1);

        int sub_sh0 = aux_sh_begin;
        while (sub_sh0 < aux_sh_end) {
            int sub_sh1 = sub_sh0 + 1;
            while (sub_sh1 < aux_sh_end) {
                const std::size_t cand_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1 + 1);
                if (cand_naux * nbf * sub_nket > kMaxDfMoHalfBackDoubles ||
                    cand_naux * nmo_bra * sub_nket > kMaxDfMoGammaSubDoubles) {
                    break;
                }
                ++sub_sh1;
            }

            const std::size_t sub_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1);
            const std::size_t sub_aux_bf_base = aux_sh2bf[static_cast<std::size_t>(sub_sh0)];
            const std::size_t rel_aux0 = sub_aux_bf_base - aux_bf_base0;

            // Compute per-aux-shell L1 norm of `Gamma_sub` & pack `[sub_naux, nmo_bra, sub_nket]`.
            gamma_sh_l1.assign(static_cast<std::size_t>(sub_sh1 - sub_sh0), 0.0);
            const double* d_gamma_ptr = nullptr;
            if (q0 == 0 && sub_nket == nmo_ket) {
                const double* g_base = Gamma_mo + rel_aux0 * mo_pair_elems;
                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const std::size_t p_rel =
                        aux_sh2bf[static_cast<std::size_t>(p)] - sub_aux_bf_base;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    double s = 0.0;
                    const double* gp = g_base + p_rel * mo_pair_elems;
                    for (std::size_t idx = 0; idx < sz_p * mo_pair_elems; ++idx) {
                        s += std::abs(gp[idx]);
                    }
                    gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)] = s;
                }
                ws_impl.d_K.upload(g_base, sub_naux * mo_pair_elems, stream);
                d_gamma_ptr = ws_impl.d_K.data();
            } else {
                gamma_pack.resize(sub_naux * nmo_bra * sub_nket);
                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const std::size_t p_rel =
                        aux_sh2bf[static_cast<std::size_t>(p)] - sub_aux_bf_base;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    double s = 0.0;
                    for (std::size_t a = 0; a < sz_p; ++a) {
                        const std::size_t P_loc = p_rel + a;
                        const double* src_P = Gamma_mo + (rel_aux0 + P_loc) * mo_pair_elems;
                        double* dst_P = gamma_pack.data() + P_loc * nmo_bra * sub_nket;
                        for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                            const double* s_row = src_P + pm * nmo_ket + q0;
                            double* d_row = dst_P + pm * sub_nket;
                            for (std::size_t qc = 0; qc < sub_nket; ++qc) {
                                const double v = s_row[qc];
                                d_row[qc] = v;
                                s += std::abs(v);
                            }
                        }
                    }
                    gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)] = s;
                }
                ws_impl.d_K.upload(gamma_pack.data(), gamma_pack.size(), stream);
                d_gamma_ptr = ws_impl.d_K.data();
            }

            // Launch batched half-backtransform GEMM: `d_df_out = U_sub [sub_naux, nbf, sub_nket]`.
            ws_impl.d_df_out.ensure(sub_naux * nbf * sub_nket);
            {
                const std::size_t tiles_mu = (nbf + 63u) / 64u;
                const std::size_t tiles_q = (sub_nket + 63u) / 64u;
                const std::size_t total_tiles = sub_naux * tiles_mu * tiles_q;
                const unsigned int gemm_grid = static_cast<unsigned int>(
                    std::min<std::size_t>(total_tiles, max_gemm_blocks));
                df_mo_half_backtransform_gemm_kernel<<<
                    gemm_grid, kDfMoDerivGemmThreads, 0, stream>>>(
                    ws_impl.d_D.data(),
                    d_gamma_ptr,
                    nbf, nmo_bra, sub_nket,
                    tiles_mu, tiles_q, total_tiles,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }

            auto flush_batch = [&]() {
                const std::size_t n_t1 = tier1_tasks.size();
                const std::size_t n_t2 = tier2_tasks.size();
                if (n_t1 + n_t2 == 0) return;

                upload_buf.clear();
                upload_buf.reserve(n_t1 + n_t2);
                upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
                upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
                ws_impl.d_df_3c_contract_tasks.upload(
                    upload_buf.data(), upload_buf.size(), stream);

                if (required_deriv == 1) {
                    if (n_t1 > 0) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + static_cast<std::size_t>(kDfMoDerivThreads) - 1u) /
                            static_cast<std::size_t>(kDfMoDerivThreads));
                        df_3c_mo_deriv1_tier1_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data(),
                            static_cast<int>(n_t1),
                            sub_aux_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_df_out.data(),
                            ws_impl.d_J.data(),
                            nbf, sub_nket, rsh, prescale, tables_view,
                            ws_impl.d_grad.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        df_3c_mo_deriv1_tier2_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            sub_aux_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_df_out.data(),
                            ws_impl.d_J.data(),
                            nbf, sub_nket, rsh, prescale, tables_view,
                            need_large_scratch ? ws_impl.d_block_cart_scratch.data() : nullptr,
                            need_large_scratch ? ws_impl.d_block_xform_scratch.data() : nullptr,
                            max_ncart3,
                            ws_impl.d_grad.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    if (n_t1 > 0) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + static_cast<std::size_t>(kDfMoDerivThreads) - 1u) /
                            static_cast<std::size_t>(kDfMoDerivThreads));
                        df_3c_mo_deriv2_tier1_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data(),
                            static_cast<int>(n_t1),
                            sub_aux_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_df_out.data(),
                            ws_impl.d_J.data(),
                            nbf, sub_nket, ncoords, rsh, prescale, tables_view,
                            ws_impl.d_hess.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        df_3c_mo_deriv2_tier2_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            sub_aux_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_df_out.data(),
                            ws_impl.d_J.data(),
                            nbf, sub_nket, ncoords, rsh, prescale, tables_view,
                            need_large_scratch ? ws_impl.d_block_cart_scratch.data() : nullptr,
                            need_large_scratch ? ws_impl.d_block_xform_scratch.data() : nullptr,
                            max_ncart3,
                            ws_impl.d_hess.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
                tier1_tasks.clear();
                tier2_tasks.clear();
            };

            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                const int atom_hi = obs_basis.shell_atom(kp.i);
                const int atom_lo = obs_basis.shell_atom(kp.j);
                const int l_obs_sum =
                    obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                    obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

                const double obs_mo_fac =
                    b_bra_sh[static_cast<std::size_t>(kp.i)] *
                        b_ket_sh[static_cast<std::size_t>(kp.j)] +
                    ((kp.i != kp.j)
                         ? (b_bra_sh[static_cast<std::size_t>(kp.j)] *
                            b_ket_sh[static_cast<std::size_t>(kp.i)])
                         : 0.0);
                if (!(obs_mo_fac > 0.0)) continue;

                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const double g_l1 = gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)];
                    if (!(g_l1 > 0.0)) continue;
                    const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                    if (sp.nprim_pairs <= 0) continue;
                    if (sp.atom == atom_hi && atom_hi == atom_lo) continue;
                    if (sp.atom < 0 && atom_hi < 0 && atom_lo < 0) continue;

                    if (use_sb) {
                        const double bnd =
                            (required_deriv == 1)
                                ? sb->max_triplet_bound_d1(p, kp.i, kp.j)
                                : sb->max_triplet_bound_d2(p, kp.i, kp.j);
                        if (bnd * sb_scale * abs_ps * g_l1 * obs_mo_fac < eff_cutoff) {
                            continue;
                        }
                    }

                    const Df3cContractTask t{p, pair_idx};
                    if (sp.l + l_obs_sum <= tier1_lsum_cap) {
                        tier1_tasks.push_back(t);
                    } else {
                        tier2_tasks.push_back(t);
                    }
                    if (tier1_tasks.size() + tier2_tasks.size() >= kMaxDfMoDerivTasksPerBatch) {
                        flush_batch();
                    }
                }
            }
            flush_batch();

            sub_sh0 = sub_sh1;
        }
    }

    if (required_deriv == 1) {
        ws_impl.d_grad.download(out_buf, out_elems, stream);
    } else {
        ws_impl.d_hess.download(out_buf, out_elems, stream);
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

}  // namespace detail

// ===========================================================================
// Public Phase 16 C++17 GPU Host Contraction Drivers
// ===========================================================================

void contract_3c_mo_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_mo_deriv1: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    detail::contract_3c_mo_deriv_common(
        1, "libaoint::gpu::contract_3c_mo_deriv1",
        ev, 0, aux_basis.nshells(),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, ws, cutoff);
}

void contract_3c_mo_deriv1_aux_range(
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
    detail::contract_3c_mo_deriv_common(
        1, "libaoint::gpu::contract_3c_mo_deriv1_aux_range",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, ws, cutoff);
}

void contract_3c_mo_deriv2(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_mo_deriv2: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    detail::contract_3c_mo_deriv_common(
        2, "libaoint::gpu::contract_3c_mo_deriv2",
        ev, 0, aux_basis.nshells(),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, ws, cutoff);
}

void contract_3c_mo_deriv2_aux_range(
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
    detail::contract_3c_mo_deriv_common(
        2, "libaoint::gpu::contract_3c_mo_deriv2_aux_range",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, ws, cutoff);
}

void contract_3c_mo_transform_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    contract_3c_mo_transform_deriv1_coord_range(
        ev, 0u, static_cast<std::size_t>(3 * natoms),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_deriv_out, ws, cutoff);
}

void contract_3c_mo_transform_deriv1_coord_range(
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
    constexpr const char* kCaller =
        "libaoint::gpu::contract_3c_mo_transform_deriv1_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();

    if ((ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) ||
        ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) +
            ": requires BraKet::xs_xx or BraKet::xx_xs and deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords_tot =
        detail::checked_mul_dfmoderiv(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_bra_elems = detail::checked_mul_dfmoderiv(nbf, nmo_bra, kCaller);
    const std::size_t c_ket_elems = detail::checked_mul_dfmoderiv(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair_elems = detail::checked_mul_dfmoderiv(nmo_bra, nmo_ket, kCaller);
    const std::size_t per_coord_elems = detail::checked_mul_dfmoderiv(naux, mo_pair_elems, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_dfmoderiv(ncoords_sub, per_coord_elems, kCaller);

    detail::validate_dfmoderiv_host_finite(C_bra_mo, c_bra_elems, "C_bra_mo", kCaller);
    if (C_ket_mo != C_bra_mo || c_ket_elems != c_bra_elems) {
        detail::validate_dfmoderiv_host_finite(C_ket_mo, c_ket_elems, "C_ket_mo", kCaller);
    }

    if (out_elems > 0) {
        if (B_mo_deriv_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null B_mo_deriv_out buffer");
        }
        if (detail::dfmoderiv_buffers_overlap(C_bra_mo, c_bra_elems, B_mo_deriv_out, out_elems) ||
            detail::dfmoderiv_buffers_overlap(C_ket_mo, c_ket_elems, B_mo_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": MO input and B_mo_deriv_out buffers must not overlap");
        }
        std::fill_n(B_mo_deriv_out, out_elems, 0.0);
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!native_supported && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(kCaller) +
            ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (out_elems == 0 || nbf == 0 || zero_op) return;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();

    if (!native_supported) {
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        std::vector<double> t1_buf;
        std::vector<double> t2_buf;

        for (int i = 0; i < nsh_obs; ++i) {
            const int ai = obs_basis.shell_atom(i);
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const int aj = obs_basis.shell_atom(j);
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                t1_buf.resize(sz_i * nmo_ket);
                if (i != j) t2_buf.resize(sz_j * nmo_ket);

                for (int p = 0; p < nsh_aux; ++p) {
                    const int ap = aux_basis.shell_atom(p);
                    if (ap == ai && ai == aj) continue;
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;

                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    const std::size_t blk_sz = sz_p * sz_i * sz_j;
                    const int slot_atoms[3] = {
                        is_xs_xx ? ap : ai,
                        is_xs_xx ? ai : aj,
                        is_xs_xx ? aj : ap,
                    };

                    for (int s = 0; s < 3; ++s) {
                        if (slot_atoms[s] < 0) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto x = static_cast<std::size_t>(3 * slot_atoms[s] + ax);
                            if (x < coord_begin || x >= coord_end) continue;
                            double* coord_dst = B_mo_deriv_out + (x - coord_begin) * per_coord_elems;
                            const double* blk =
                                tile.data() + static_cast<std::size_t>(3 * s + ax) * blk_sz;

                            for (std::size_t a = 0; a < sz_p; ++a) {
                                for (std::size_t b = 0; b < sz_i; ++b) {
                                    double* t1_row = t1_buf.data() + b * nmo_ket;
                                    std::fill_n(t1_row, nmo_ket, 0.0);
                                    for (std::size_t c = 0; c < sz_j; ++c) {
                                        const std::size_t elem = is_xs_xx
                                            ? ((a * sz_i + b) * sz_j + c)
                                            : ((b * sz_j + c) * sz_p + a);
                                        const double v = blk[elem];
                                        const double* ck = C_ket_mo + (bf_j + c) * nmo_ket;
                                        for (std::size_t q = 0; q < nmo_ket; ++q) {
                                            t1_row[q] = std::fma(v, ck[q], t1_row[q]);
                                        }
                                    }
                                }
                                if (i != j) {
                                    for (std::size_t c = 0; c < sz_j; ++c) {
                                        double* t2_row = t2_buf.data() + c * nmo_ket;
                                        std::fill_n(t2_row, nmo_ket, 0.0);
                                        for (std::size_t b = 0; b < sz_i; ++b) {
                                            const std::size_t elem = is_xs_xx
                                                ? ((a * sz_i + b) * sz_j + c)
                                                : ((b * sz_j + c) * sz_p + a);
                                            const double v = blk[elem];
                                            const double* ck = C_ket_mo + (bf_i + b) * nmo_ket;
                                            for (std::size_t q = 0; q < nmo_ket; ++q) {
                                                t2_row[q] = std::fma(v, ck[q], t2_row[q]);
                                            }
                                        }
                                    }
                                }

                                double* dst_P = coord_dst + (bf_p + a) * mo_pair_elems;
                                for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                                    double* dst_row = dst_P + pm * nmo_ket;
                                    for (std::size_t b = 0; b < sz_i; ++b) {
                                        const double cb = C_bra_mo[(bf_i + b) * nmo_bra + pm];
                                        const double* t1_row = t1_buf.data() + b * nmo_ket;
                                        for (std::size_t q = 0; q < nmo_ket; ++q) {
                                            dst_row[q] = std::fma(cb, t1_row[q], dst_row[q]);
                                        }
                                    }
                                    if (i != j) {
                                        for (std::size_t c = 0; c < sz_j; ++c) {
                                            const double cb = C_bra_mo[(bf_j + c) * nmo_bra + pm];
                                            const double* t2_row = t2_buf.data() + c * nmo_ket;
                                            for (std::size_t q = 0; q < nmo_ket; ++q) {
                                                dst_row[q] = std::fma(cb, t2_row[q], dst_row[q]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_dfmoderiv(rsh)) {
        auto_sb = detail::build_auto_dfmoderiv_schwarz_bounds(
            obs_basis, aux_basis, /*deriv_order=*/1, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         sb->has_deriv1() && sb->has_aux_deriv1());
    const double half_eff_cutoff = 0.5 * eff_cutoff;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    const int max_nobs = detail::gpu_ncart(obs_basis.max_l());
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(detail::gpu_ncart(aux_basis.max_l()) * max_nobs * max_nobs);
    const bool need_large_scratch =
        (max_ncart3 > static_cast<std::size_t>(detail::kDfMoTransD1SmallCartCap));

    unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    if (need_large_scratch) {
        // `cart6` (6 * max_ncart3) + `work0/1` (2 * max_ncart3) = 8 * max_ncart3 doubles/block
        const std::size_t bytes_per_blk = 8u * max_ncart3 * sizeof(double);
        const std::size_t cap_blks =
            std::max<std::size_t>(1u, detail::kMaxDfMoDerivScratchBytes / bytes_per_blk);
        max_tier2_blocks = static_cast<unsigned int>(
            std::min<std::size_t>(max_tier2_blocks, cap_blks));
        ws_impl.d_block_cart_scratch.ensure(
            static_cast<std::size_t>(max_tier2_blocks) * 6u * max_ncart3);
        ws_impl.d_block_xform_scratch.ensure(
            static_cast<std::size_t>(max_tier2_blocks) * 2u * max_ncart3);
    }

    // Bounded-VRAM 3D windowing on `(coord, aux_sh, ket_mo)` into `ws_impl.d_df_out` (<= 256 MB).
    std::size_t max_aux_sh_sz = 1u;
    for (int p = 0; p < aux_basis.nshells(); ++p) {
        max_aux_sh_sz = std::max(max_aux_sh_sz, aux_basis.shell_size(p));
    }
    const std::size_t ket_step = std::min(
        nmo_ket,
        std::max<std::size_t>(1u, detail::kMaxDfMoDerivOutDoubles / (max_aux_sh_sz * nmo_bra)));

    ws_impl.d_D.upload(C_bra_mo, c_bra_elems, stream);
    const std::vector<double> b_bra_sh =
        detail::compute_obs_shell_mo_col_l1_max(obs_basis, C_bra_mo, nmo_bra, 0u, nmo_bra);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& obs_host_shells = obs_basis.shells();
    const int nsh_aux = aux_cache.nshells;
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    std::vector<double> c_ket_pack;
    std::vector<double> host_win_buf;
    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_step) {
        const std::size_t q1 = std::min(nmo_ket, q0 + ket_step);
        const std::size_t sub_nket = q1 - q0;
        const std::size_t sub_mo_pair = nmo_bra * sub_nket;

        if (q0 == 0 && sub_nket == nmo_ket) {
            ws_impl.d_J.upload(C_ket_mo, nbf * sub_nket, stream);
        } else {
            c_ket_pack.resize(nbf * sub_nket);
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                std::copy_n(C_ket_mo + mu * nmo_ket + q0,
                            sub_nket,
                            c_ket_pack.data() + mu * sub_nket);
            }
            ws_impl.d_J.upload(c_ket_pack.data(), c_ket_pack.size(), stream);
        }
        const std::vector<double> b_ket_sh =
            detail::compute_obs_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, q0, q1);

        int sub_sh0 = 0;
        while (sub_sh0 < nsh_aux) {
            int sub_sh1 = sub_sh0 + 1;
            while (sub_sh1 < nsh_aux) {
                const std::size_t cand_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1 + 1);
                if (cand_naux * sub_mo_pair > detail::kMaxDfMoDerivOutDoubles) break;
                ++sub_sh1;
            }
            const std::size_t sub_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1);
            const std::size_t sub_aux_bf_base = aux_sh2bf[static_cast<std::size_t>(sub_sh0)];
            const std::size_t sub_coord_plane = sub_naux * sub_mo_pair;
            const std::size_t coords_per_win =
                std::max<std::size_t>(1u, detail::kMaxDfMoDerivOutDoubles / sub_coord_plane);

            for (std::size_t sub_c0 = coord_begin;
                 sub_c0 < coord_end;
                 sub_c0 += coords_per_win) {
                const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
                const std::size_t win_coords = sub_c1 - sub_c0;
                const std::size_t win_elems = win_coords * sub_coord_plane;
                ws_impl.d_df_out.zero(win_elems, stream);

                auto flush_batch = [&]() {
                    const std::size_t n_t1 = tier1_tasks.size();
                    const std::size_t n_t2 = tier2_tasks.size();
                    if (n_t1 + n_t2 == 0) return;

                    upload_buf.clear();
                    upload_buf.reserve(n_t1 + n_t2);
                    upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
                    upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
                    ws_impl.d_df_3c_contract_tasks.upload(
                        upload_buf.data(), upload_buf.size(), stream);

                    if (n_t1 > 0) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + static_cast<std::size_t>(detail::kDfMoDerivThreads) - 1u) /
                            static_cast<std::size_t>(detail::kDfMoDerivThreads));
                        detail::df_3c_mo_transform_deriv1_tier1_kernel<<<
                            grid, detail::kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data(),
                            static_cast<int>(n_t1),
                            sub_c0, sub_c1,
                            sub_aux_bf_base, sub_naux,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_D.data(), nmo_bra,
                            ws_impl.d_J.data(), sub_nket,
                            rsh, prescale, tables_view,
                            ws_impl.d_df_out.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        detail::df_3c_mo_transform_deriv1_tier2_kernel<<<
                            grid, detail::kDfMoDerivThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            sub_c0, sub_c1,
                            sub_aux_bf_base, sub_naux,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_D.data(), nmo_bra,
                            ws_impl.d_J.data(), sub_nket,
                            rsh, prescale, tables_view,
                            need_large_scratch ? ws_impl.d_block_cart_scratch.data() : nullptr,
                            need_large_scratch ? ws_impl.d_block_xform_scratch.data() : nullptr,
                            max_ncart3,
                            ws_impl.d_df_out.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    tier1_tasks.clear();
                    tier2_tasks.clear();
                };

                for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                    const auto& kp =
                        obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                    const int atom_hi = obs_basis.shell_atom(kp.i);
                    const int atom_lo = obs_basis.shell_atom(kp.j);
                    const int l_obs_sum =
                        obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                        obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

                    const double obs_mo_fac =
                        b_bra_sh[static_cast<std::size_t>(kp.i)] *
                            b_ket_sh[static_cast<std::size_t>(kp.j)] +
                        ((kp.i != kp.j)
                             ? (b_bra_sh[static_cast<std::size_t>(kp.j)] *
                                b_ket_sh[static_cast<std::size_t>(kp.i)])
                             : 0.0);
                    if (!(obs_mo_fac > 0.0)) continue;

                    for (int p = sub_sh0; p < sub_sh1; ++p) {
                        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                        if (sp.nprim_pairs <= 0) continue;
                        const int atoms_c[3] = {sp.atom, atom_hi, atom_lo};
                        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

                        int uniq[3]{-1, -1, -1};
                        if (detail::collect_active_df3c_atoms_device(
                                atoms_c, sub_c0, sub_c1, uniq) <= 0) {
                            continue;
                        }
                        if (use_sb) {
                            if (sb->max_triplet_bound_d1(p, kp.i, kp.j) *
                                    sb_scale * abs_ps * obs_mo_fac <
                                half_eff_cutoff) {
                                continue;
                            }
                        }

                        const detail::Df3cContractTask t{p, pair_idx};
                        if (sp.l + l_obs_sum <= 3) {
                            tier1_tasks.push_back(t);
                        } else {
                            tier2_tasks.push_back(t);
                        }
                        if (tier1_tasks.size() + tier2_tasks.size() >=
                            detail::kMaxDfMoDerivTasksPerBatch) {
                            flush_batch();
                        }
                    }
                }
                flush_batch();

                if (sub_sh0 == 0 && sub_sh1 == nsh_aux && q0 == 0 && sub_nket == nmo_ket) {
                    ws_impl.d_df_out.download(
                        B_mo_deriv_out + (sub_c0 - coord_begin) * per_coord_elems,
                        win_elems, stream);
                } else {
                    host_win_buf.resize(win_elems);
                    ws_impl.d_df_out.download(host_win_buf.data(), win_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t cx = 0; cx < win_coords; ++cx) {
                        double* dst_coord =
                            B_mo_deriv_out + (sub_c0 - coord_begin + cx) * per_coord_elems;
                        const double* src_coord = host_win_buf.data() + cx * sub_coord_plane;
                        for (std::size_t P_rel = 0; P_rel < sub_naux; ++P_rel) {
                            double* dst_P =
                                dst_coord + (sub_aux_bf_base + P_rel) * mo_pair_elems;
                            const double* src_P = src_coord + P_rel * sub_mo_pair;
                            for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                                std::copy_n(src_P + pm * sub_nket,
                                            sub_nket,
                                            dst_P + pm * nmo_ket + q0);
                            }
                        }
                    }
                }
            }

            sub_sh0 = sub_sh1;
        }
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace libaoint::gpu
