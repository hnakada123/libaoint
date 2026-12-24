// SPDX-License-Identifier: Apache-2.0
//
// Shared block-cooperative 3-centre (`d0`, `d1`, `d2`) canonical AO
// evaluators, host task builders, and shared kernel launchers for general
// isotropic two-body 3-centre GPU drivers.

#pragma once

#include "general_2body/general_2body_kernels.cuh"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/df.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

inline constexpr int kGen3cBlockThreads = 128;
inline constexpr std::size_t kMaxGen3cChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

#if defined(__CUDACC__) || defined(__CUDA__)

// Reusable block-cooperative canonical 3c `d0` AO evaluator `[dim_P, dim_hi, dim_lo]`.
__device__ inline const double* eval_gen_3c_d0_canonical_block_device(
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

    return block_transform_3axis_scaled_device(
        lp, l1, l2,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart0, cart1);
}

// Reusable block-cooperative canonical 3c `d1` AO evaluator `[9, dim_P, dim_hi, dim_lo]`
// (`(P_xyz, hi_xyz, lo_xyz)`).
__device__ inline void eval_gen_3c_d1_canonical_block_device(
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
        const double* ao = block_transform_3axis_scaled_device(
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
__device__ inline void eval_gen_3c_d2_canonical_block_device(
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
            const double* ao = block_transform_3axis_scaled_device(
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
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

inline std::vector<double> compute_aux_shell_vec_l1_max(
    const BasisContext& aux_basis,
    std::size_t nvecs,
    const double* c_aux_batch)
{
    const int nsh = aux_basis.nshells();
    const std::size_t naux = aux_basis.nbf();
    const auto& sh2bf = aux_basis.shell2bf();
    std::vector<double> bounds(static_cast<std::size_t>(nsh), 0.0);
    if (nvecs == 0 || c_aux_batch == nullptr) return bounds;

    for (int p = 0; p < nsh; ++p) {
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(p)];
        const std::size_t sz = aux_basis.shell_size(p);
        double best = 0.0;
        for (std::size_t v = 0; v < nvecs; ++v) {
            const double* cv = c_aux_batch + v * naux + bf0;
            double l1 = 0.0;
            for (std::size_t a = 0; a < sz; ++a) {
                l1 += std::abs(cv[a]);
            }
            if (l1 > best) best = l1;
        }
        bounds[static_cast<std::size_t>(p)] = best;
    }
    return bounds;
}

inline std::vector<Df3cContractTask> build_3c_canonical_tasks(
    const Evaluator& ev,
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_begin,
    int aux_end,
    bool relative_aux_idx,
    const DeviceBasisCache& obs_cache,
    bool definite_sign,
    double eff_cutoff,
    const ShellBlockNorms* obs_dnorms = nullptr,
    const double* obs_shell_mo_l1 = nullptr,
    const double* aux_shell_vec_l1 = nullptr)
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
    const bool unweighted =
        (obs_dnorms == nullptr) && (obs_shell_mo_l1 == nullptr) && (aux_shell_vec_l1 == nullptr);
    const bool use_ln =
        (sb == nullptr) && unweighted && (eff_cutoff > 0.0) &&
        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;

    std::vector<double> aux_ln;
    if (use_ln) {
        aux_ln.resize(static_cast<std::size_t>(aux_end - aux_begin));
        for (int p = aux_begin; p < aux_end; ++p) {
            aux_ln[static_cast<std::size_t>(p - aux_begin)] =
                estimate_unit_ln_scr(aux_basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
    }

    const int nsh_obs = obs_basis.nshells();
    std::vector<Df3cContractTask> tasks;
    tasks.reserve(static_cast<std::size_t>(aux_end - aux_begin) *
                  obs_cache.host_shell_pairs.size());

    for (int p = aux_begin; p < aux_end; ++p) {
        if (aux_basis.shells()[static_cast<std::size_t>(p)].alpha.empty()) continue;
        double aux_fac = 1.0;
        if (aux_shell_vec_l1 != nullptr) {
            aux_fac = aux_shell_vec_l1[static_cast<std::size_t>(p)];
            if (!(aux_fac > 0.0)) continue;
        }

        for (std::size_t op_idx = 0; op_idx < obs_cache.host_shell_pairs.size(); ++op_idx) {
            const auto& op = obs_cache.host_shell_pairs[op_idx];
            double weight_fac = aux_fac;
            if (obs_dnorms != nullptr) {
                const double l1 =
                    obs_dnorms->pair_l1[static_cast<std::size_t>(op.i) *
                                            static_cast<std::size_t>(nsh_obs) +
                                        static_cast<std::size_t>(op.j)];
                const double d_fac = (op.i == op.j) ? l1 : (2.0 * l1);
                if (!(d_fac > 0.0)) continue;
                weight_fac *= d_fac;
            }
            if (obs_shell_mo_l1 != nullptr) {
                const double mo_fac = std::max(
                    obs_shell_mo_l1[static_cast<std::size_t>(op.i)],
                    obs_shell_mo_l1[static_cast<std::size_t>(op.j)]);
                if (!(mo_fac > 0.0)) continue;
                weight_fac *= mo_fac;
            }

            if (eff_cutoff > 0.0) {
                if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                    const double bnd =
                        sb->triplet_bound_d0(p, op.i, op.j) * abs_ps * weight_fac;
                    if (bnd < eff_cutoff) continue;
                } else if (use_ln) {
                    const double obs_ln = estimate_pair_ln_scr(
                        obs_basis.shells()[static_cast<std::size_t>(op.i)],
                        obs_basis.shells()[static_cast<std::size_t>(op.j)],
                        scr_method);
                    if (!pass_ln_pair(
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


}  // namespace libaoint::gpu::detail
