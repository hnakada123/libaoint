// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 12 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`) multi-density batch
// RI-J and MO half-transformation contractions (`l_aux <= 7, l_obs <= 6`):
//   - `contract_3c_to_aux_batch_serial_device`: projects up to 4 orbital density
//     matrices simultaneously onto `[sub_nd, naux]` in a single 3c Rys VRR pass.
//   - `contract_3c_from_aux_batch_serial_device`: assembles up to 4 symmetric
//     orbital Coulomb matrices simultaneously from `[sub_nv, naux]` in a single
//     3c Rys VRR pass.
//   - `contract_3c_half_transform_serial_device`: evaluates `(P | i j)` once on
//     canonical orbital shell pair `(i >= j)` and contracts both `(P | mu nu) C_{nu,m}`
//     and (when `i != j`) `(P | nu mu) C_{mu,m}` into `[chunk_naux, nbf, sub_nmo]`.

#pragma once

#include "df_contraction_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint {
class BasisContext;
class SchwarzBounds;
}  // namespace libaoint

namespace libaoint::gpu {
class Workspace;
}  // namespace libaoint::gpu

namespace libaoint::gpu::detail {

inline constexpr int kMaxDf3cBatchSubSize = 4;
inline constexpr int kDf3cBatchThreads = 128;
inline constexpr std::size_t kMaxDf3cBatchTasksPerWave = 1u << 20;      // 1M tasks (8 MB)
inline constexpr std::size_t kMaxDf3cBatchDeviceDoubles = 32u << 20;    // 32M doubles (256 MB)
inline constexpr int kDf3cHalfSmallCartCap = 1680;                      // fits in 35.75 KB shared

#if defined(__CUDACC__) || defined(__CUDA__)
// Device block-cooperative single-axis `xl_cartesian -> GpuAxisMode` helper
// shared by `df_3c_half_transform_tier2_kernel` and `df_3c_mo_transform_tier2_kernel`.
__device__ inline void transform_df3c_half_axis_block_device(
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

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_in * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total;
                     idx += kDf3cBatchThreads) {
                    dst[idx] = src[idx];
                }
            }
        } else {
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < total;
                 idx += kDf3cBatchThreads) {
                dst[idx] = scale * src[idx];
            }
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_in * inner;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < total;
             idx += kDf3cBatchThreads) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int total_out = outer * dim_out * inner;
    for (int idx = static_cast<int>(threadIdx.x);
         idx < total_out;
         idx += kDf3cBatchThreads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
        }
        dst[idx] = scale * sum;
    }
}
#endif

// Evaluates a symmetric 3-centre `d0` strip `(P | mu nu)` (`[strip_naux, nbf, nbf]`)
// for `P in [aux_sh_begin, aux_sh_end)` directly into device buffer `d_3c_strip`
// using the fast cached-`E_tilde` 2D tiled AO-Hermite kernels.
// Precondition: `ws_impl.aux_cache_a` and `ws_impl.basis_cache` are already prepared.
void eval_df3c_block_d0_strip_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb,
    double eff_cutoff,
    const double* host_c_shell_l1,
    const double* dev_c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    double* d_3c_strip,
    Workspace& ws);

// Evaluates `B_chunk[P_rel, mu, m] = sum_nu (P | mu nu) * d_C_sub[nu, m]` for
// `P in [aux_sh_begin, aux_sh_end)` directly into device buffer `d_B_chunk_out`
// (`chunk_naux * obs_basis.nbf() * sub_nmo` doubles, zero-initialized on stream).
// Precondition: `ws_impl.aux_cache_a`, `ws_impl.basis_cache`, and `ws_impl.d_D`
// (`[nbf, sub_nmo]`) have already been prepared/uploaded on `ws`'s CUDA stream.
void eval_df3c_half_transform_chunk_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb,
    double eff_cutoff,
    const double* c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t sub_nmo,
    double* d_B_chunk_out,
    Workspace& ws,
    const double* d_C_sub_override = nullptr);

// ---------------------------------------------------------------------------
// 1. Multi-density `d0` 3c RI-J projection (`sub_nd <= kMaxDf3cBatchSubSize`):
//    `v_aux_batch[d * naux + P] += sum_{mu in i, nu in j} (P | mu nu) W^{(d)}_{mu,nu}`
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_to_aux_batch_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_cart_all,
    double* __restrict__ w_tmp,
    double* __restrict__ d_v_aux_batch) noexcept
{
    if (sub_nd <= 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart_obs = n_hi * n_lo;
    const std::size_t nbf2 = nbf * nbf;

    unsigned int active_mask = 0u;
    for (int d = 0; d < sub_nd; ++d) {
        double* dst_d = w_cart_all + d * ncart_obs;
        const double* w_ptr = load_obs_pair_folded_weight_serial_device(
            kp_entry.i, kp_entry.j, s_hi, s_lo,
            d_D_batch + static_cast<std::size_t>(d) * nbf2,
            nbf, prescale, *tables.fused_xform, dst_d, w_tmp);
        bool nz = false;
        if (w_ptr != dst_d) {
            for (int k = 0; k < ncart_obs; ++k) {
                const double val = w_ptr[k];
                dst_d[k] = val;
                if (val != 0.0) nz = true;
            }
        } else {
            for (int k = 0; k < ncart_obs; ++k) {
                if (dst_d[k] != 0.0) {
                    nz = true;
                    break;
                }
            }
        }
        if (nz) active_mask |= (1u << d);
    }
    if (active_mask == 0u) return;

    double u_cart[kMaxDf3cBatchSubSize][36];
    double u_out[36];
    for (int d = 0; d < sub_nd; ++d) {
        for (int ia = 0; ia < np; ++ia) u_cart[d][ia] = 0.0;
    }

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            const int total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
                const double tr = t2_arr[r];
                if (lp == 0 && l_hi == 0 && l_lo == 0) {
                    const double pw = prefW_arr[r];
                    for (int d = 0; d < sub_nd; ++d) {
                        if ((active_mask & (1u << d)) == 0u) continue;
                        u_cart[d][0] = std::fma(pw, w_cart_all[d * ncart_obs], u_cart[d][0]);
                    }
                    continue;
                }

                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                    const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                    for (int ic = 0; ic < n_lo; ++ic) {
                        const int bc = ib_c * n_lo + ic;
                        bool any_bc = false;
                        for (int d = 0; d < sub_nd; ++d) {
                            if (((active_mask & (1u << d)) != 0u) &&
                                w_cart_all[d * ncart_obs + bc] != 0.0) {
                                any_bc = true;
                                break;
                            }
                        }
                        if (!any_bc) continue;

                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        const int off_x = cl.lx * s_l + ch.lx * s_k;
                        const int off_y = cl.ly * s_l + ch.ly * s_k;
                        const int off_z = cl.lz * s_l + ch.lz * s_k;
                        for (int ia = 0; ia < np; ++ia) {
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            const double v =
                                Ix[off_x + cp.lx] * Iy[off_y + cp.ly] * Iz[off_z + cp.lz];
                            for (int d = 0; d < sub_nd; ++d) {
                                if ((active_mask & (1u << d)) == 0u) continue;
                                u_cart[d][ia] =
                                    std::fma(w_cart_all[d * ncart_obs + bc], v, u_cart[d][ia]);
                            }
                        }
                    }
                }
            }
        }
    }

    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    for (int d = 0; d < sub_nd; ++d) {
        if ((active_mask & (1u << d)) == 0u) continue;
        transform_xl_axis_serial_device(
            lp, static_cast<GpuAxisMode>(sp.axis_mode),
            1, 1, 1.0, *tables.fused_xform, u_cart[d], u_out);
        double* dst = d_v_aux_batch + static_cast<std::size_t>(d) * naux + bf_p;
        for (int a = 0; a < sp.dim_out; ++a) {
            gpu_atomic_add_f64(dst + a, u_out[a]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-vector `d0` 3c RI-J Coulomb assembly (`sub_nv <= kMaxDf3cBatchSubSize`):
//    `J_batch[v * nbf^2 + mu*nbf + nu] += sum_{P in p} c_{v,P} (P | mu nu)`
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_from_aux_batch_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t nbf,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ j_cart_all,
    double* __restrict__ j_tmp,
    double* __restrict__ d_J_batch) noexcept
{
    if (sub_nv <= 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart_obs = n_hi * n_lo;

    double c_tmp[36];
    double c_cart[kMaxDf3cBatchSubSize][36];
    unsigned int active_mask = 0u;
    for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
        (void)load_aux_shell_weight_cart_serial_device(
            sp, d_c_aux_batch + static_cast<std::size_t>(v_idx) * naux,
            1.0, *tables.fused_xform, c_tmp, c_cart[v_idx]);
        bool nz = false;
        for (int ia = 0; ia < np; ++ia) {
            if (c_cart[v_idx][ia] != 0.0) {
                nz = true;
                break;
            }
        }
        if (nz) {
            active_mask |= (1u << v_idx);
            double* j_dst = j_cart_all + v_idx * ncart_obs;
            for (int k = 0; k < ncart_obs; ++k) j_dst[k] = 0.0;
        }
    }
    if (active_mask == 0u) return;

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            const int total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
                const double tr = t2_arr[r];
                if (lp == 0 && l_hi == 0 && l_lo == 0) {
                    const double pw = prefW_arr[r];
                    for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
                        if ((active_mask & (1u << v_idx)) == 0u) continue;
                        j_cart_all[v_idx * ncart_obs] =
                            std::fma(pw, c_cart[v_idx][0], j_cart_all[v_idx * ncart_obs]);
                    }
                    continue;
                }

                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    bool any_ia = false;
                    for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
                        if (((active_mask & (1u << v_idx)) != 0u) && c_cart[v_idx][ia] != 0.0) {
                            any_ia = true;
                            break;
                        }
                    }
                    if (!any_ia) continue;

                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const int base_x = ch.lx * s_k + cp.lx;
                        const int base_y = ch.ly * s_k + cp.ly;
                        const int base_z = ch.lz * s_k + cp.lz;
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            const double val =
                                Ix[cl.lx * s_l + base_x] *
                                Iy[cl.ly * s_l + base_y] *
                                Iz[cl.lz * s_l + base_z];
                            const int bc = ib_c * n_lo + ic;
                            for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
                                if ((active_mask & (1u << v_idx)) == 0u) continue;
                                j_cart_all[v_idx * ncart_obs + bc] = std::fma(
                                    c_cart[v_idx][ia], val, j_cart_all[v_idx * ncart_obs + bc]);
                            }
                        }
                    }
                }
            }
        }
    }

    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);
    const std::size_t nbf2 = nbf * nbf;

    for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
        if ((active_mask & (1u << v_idx)) == 0u) continue;
        const double* j_blk = transform_2c_axes_serial_device(
            l_hi, l_lo,
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform,
            j_cart_all + v_idx * ncart_obs, j_tmp);
        double* d_J = d_J_batch + static_cast<std::size_t>(v_idx) * nbf2;
        for (int a = 0; a < dim_hi; ++a) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_lo; ++b) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                const double val = j_blk[a * dim_lo + b];
                gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
                if (!same_obs) {
                    gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 3c DF MO half-transformation (`d0`, `l_aux <= 7, l_obs <= 6`):
//    `B[(P_rel * nbf + mu) * sub_nmo + m] += sum_{nu} (P | mu nu) * C_mo[nu * sub_nmo + m]`
//    exploiting canonical OBS shell pair `(kp.i >= kp.j)` symmetry.
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_half_transform_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart_buf0,
    double* __restrict__ cart_buf1,
    double* __restrict__ d_B_out) noexcept
{
    if (sub_nmo == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < ncart3; ++idx) cart_buf0[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            const int total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
                const double tr = t2_arr[r];
                if (lp == 0 && l_hi == 0 && l_lo == 0) {
                    cart_buf0[0] += prefW_arr[r];
                    continue;
                }

                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const int base_x = ch.lx * s_k + cp.lx;
                        const int base_y = ch.ly * s_k + cp.ly;
                        const int base_z = ch.lz * s_k + cp.lz;
                        double* dst_row = cart_buf0 + (ia * n_hi + ib_c) * n_lo;
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            const double val =
                                Ix[cl.lx * s_l + base_x] *
                                Iy[cl.ly * s_l + base_y] *
                                Iz[cl.lz * s_l + base_z];
                            dst_row[ic] += val;
                        }
                    }
                }
            }
        }
    }

    const double* blk = transform_3c_axes_serial_device(
        lp, l_hi, l_lo,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart_buf0, cart_buf1);

    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);

    for (int a = 0; a < dim_p; ++a) {
        const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
        for (int b = 0; b < dim_hi; ++b) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
            double* dst_hi = d_B_out + (P_rel * nbf + mu) * sub_nmo;
            const double* row_ab = blk + (a * dim_hi + b) * dim_lo;
            for (std::size_t m = 0; m < sub_nmo; ++m) {
                double sum = 0.0;
                for (int c = 0; c < dim_lo; ++c) {
                    const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                    sum = std::fma(row_ab[c], d_C_mo[nu * sub_nmo + m], sum);
                }
                gpu_atomic_add_f64(dst_hi + m, sum);
            }
        }
        if (!same_obs) {
            for (int c = 0; c < dim_lo; ++c) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                double* dst_lo = d_B_out + (P_rel * nbf + nu) * sub_nmo;
                for (std::size_t m = 0; m < sub_nmo; ++m) {
                    double sum = 0.0;
                    for (int b = 0; b < dim_hi; ++b) {
                        const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
                        sum = std::fma(
                            blk[(a * dim_hi + b) * dim_lo + c],
                            d_C_mo[mu * sub_nmo + m],
                            sum);
                    }
                    gpu_atomic_add_f64(dst_lo + m, sum);
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
