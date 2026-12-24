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

#include "df/df_contraction_kernels.cuh"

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
// Precondition: `ws_impl.aux_cache_a` and `ws_impl.basis_cache` are prepared and
// `d_C_sub` (`[nbf, sub_nmo]`) is resident on `ws`'s CUDA stream.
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
    const double* d_C_sub);

// ---------------------------------------------------------------------------
// 1. Multi-density `d0` 3c RI-J projection (`sub_nd <= kMaxDf3cBatchSubSize`)
// ---------------------------------------------------------------------------
struct Df3cToAuxBatchSerialPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int np;
    int n_hi;
    int n_lo;
    int ncart_obs;
    int s_k;
    int s_l;
    int sub_nd;
    unsigned int active_mask;
    const double* w_cart_all;
    double (*u_cart)[36];

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&)[3]) const noexcept
    {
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
};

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

    const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 20> ctx;
    Df3cToAuxBatchSerialPolicy policy{
        lp, l_hi, l_lo, np, n_hi, n_lo, ncart_obs, meta.s_k, meta.s_l,
        sub_nd, active_mask, w_cart_all, u_cart};
    for_each_df3c_rys_vrr_root_device<0>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    for (int d = 0; d < sub_nd; ++d) {
        if ((active_mask & (1u << d)) == 0u) continue;
        transform_xl_axis_serial_device(
            lp, static_cast<GpuAxisMode>(sp.axis_mode),
            1, 1, 1.0, *tables.fused_xform, u_cart[d], u_out);
        double* dst = d_v_aux_batch + static_cast<std::size_t>(d) * naux + bf_p;
        for (int a = 0; a < sp.dim_out; ++a) {
            if (u_out[a] != 0.0) gpu_atomic_add_f64(dst + a, u_out[a]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-vector `d0` 3c RI-J Coulomb assembly (`sub_nv <= kMaxDf3cBatchSubSize`)
// ---------------------------------------------------------------------------
struct Df3cFromAuxBatchSerialPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int np;
    int n_hi;
    int n_lo;
    int ncart_obs;
    int s_k;
    int s_l;
    int sub_nv;
    unsigned int active_mask;
    const double (*c_cart)[36];
    double* j_cart_all;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&)[3]) const noexcept
    {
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
};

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

    const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 20> ctx;
    Df3cFromAuxBatchSerialPolicy policy{
        lp, l_hi, l_lo, np, n_hi, n_lo, ncart_obs, meta.s_k, meta.s_l,
        sub_nv, active_mask, c_cart, j_cart_all};
    for_each_df3c_rys_vrr_root_device<0>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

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
                if (val == 0.0) continue;
                gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
                if (!same_obs) {
                    gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 3c DF MO half-transformation (`d0`, `l_aux <= 7, l_obs <= 6`)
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

    const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 20> ctx;
    Df3cD0CartSerialAccumPolicy policy{lp, l_hi, l_lo, np, n_hi, n_lo, meta.s_k, meta.s_l, cart_buf0};
    for_each_df3c_rys_vrr_root_device<0>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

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
                if (sum != 0.0) gpu_atomic_add_f64(dst_hi + m, sum);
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
                    if (sum != 0.0) gpu_atomic_add_f64(dst_lo + m, sum);
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
