// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for whole-basis arbitrary-grid
// electrostatic potential direct contractions (`int1e_grids`, `d0..d2`):
//   - `build_prim_pair_phi0_serial_device`: projects a Cartesian weight tile
//     `W_cart = prescale * (T_a^T W T_b)` for one primitive pair onto compact
//     undifferentiated Hermite coefficients `Phi0[0..nherm(la+lb)-1]`.
//   - `accumulate_grid_point_from_phi0_device`: contracts active `Phi0` entries
//     at a single grid point `R_g` (`d0`: ESP, `d1`: 3-component `d/dR_g`,
//     `d2`: 6-component upper-triangle `d^2/dR_g^2`, scaled by `weight_g`).
//   - `contract_grid_from_grids_pair_serial_device`: contracts weighted grid
//     points `sum_g w_g R_{tuv}` into symmetric `[nbf x nbf]` matrix `V_out`.
//   - `contract_grid_deriv1_atoms_pair_serial_device` and
//     `contract_grid_deriv2_atoms_pair_serial_device`: contracts weighted grid
//     points with `D` into QM nuclear `grad_atoms_out` (`[3 * natoms]`),
//     `hess_atoms_out` (`[(3 * natoms)^2]`), and optional cross Hessian
//     `hess_atom_grid_out` (`[(3 * natoms) * (3 * ngrids)]`).

#pragma once

#include "one_body_deriv_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Accumulating (`+=`) 2-axis `xl_cartesian` -> `(mode_a, mode_b)` transform
// and symmetric scatter into `[nbf x nbf]` matrix `d_V_out` for canonical
// shell pair `(sh_i >= sh_j)`. Safe across multiple grid chunks without atomics
// because distinct canonical shell pairs write disjoint `(mu, nu)` blocks.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void transform_and_accum_symmetric_1e_pair_serial_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    std::size_t nbf,
    double* __restrict__ buf0,
    double* __restrict__ buf1,
    double* __restrict__ d_V_out) noexcept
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

    double* cur = buf0;
    double* nxt = buf1;
    int cur_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_serial_device(lb, mb, na, 1, prescale, ftab, cur, nxt);
        cur_b = dim_b;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_serial_device(
            la, ma, 1, cur_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    const double final_scale = scaled ? 1.0 : prescale;
    const auto row0 = static_cast<std::size_t>(sa.bf_offset);
    const auto col0 = static_cast<std::size_t>(sb.bf_offset);

    for (int a = 0; a < dim_a; ++a) {
        const std::size_t mu = row0 + static_cast<std::size_t>(a);
        for (int b = 0; b < dim_b; ++b) {
            const std::size_t nu = col0 + static_cast<std::size_t>(b);
            const double val = final_scale * cur[a * dim_b + b];
            d_V_out[mu * nbf + nu] += val;
            if (sh_i != sh_j) {
                d_V_out[nu * nbf + mu] += val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Serial non-atomic Hermite `Phi` accumulation for single-thread execution
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_hermite_phi_serial_device(
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    int dx_ord,
    int dy_ord,
    int dz_ord,
    double weight,
    const double* __restrict__ Ex,
    const GpuNuclearDerivAxis1e& px,
    const double* __restrict__ Ey,
    const GpuNuclearDerivAxis1e& py,
    const double* __restrict__ Ez,
    const GpuNuclearDerivAxis1e& pz,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double* __restrict__ phi_out) noexcept
{
    if (weight == 0.0) return;
    const int ix = ca_c.lx, jx = cb_c.lx;
    const int iy = ca_c.ly, jy = cb_c.ly;
    const int iz = ca_c.lz, jz = cb_c.lz;
    const int tmax = ix + jx + dx_ord;
    const int umax = iy + jy + dy_ord;
    const int vmax = iz + jz + dz_ord;

    double ex_v[13], ey_v[13], ez_v[13];
    for (int t = 0; t <= tmax; ++t) {
        ex_v[t] = nuclear_e_deriv_at_device(Ex, px, dx_ord, ix, jx, t);
    }
    for (int u = 0; u <= umax; ++u) {
        ey_v[u] = nuclear_e_deriv_at_device(Ey, py, dy_ord, iy, jy, u);
    }
    for (int v = 0; v <= vmax; ++v) {
        ez_v[v] = nuclear_e_deriv_at_device(Ez, pz, dz_ord, iz, jz, v);
    }

    for (int t = 0; t <= tmax; ++t) {
        const double wx = weight * ex_v[t];
        if (wx == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double wxy = wx * ey_v[u];
            if (wxy == 0.0) continue;
            const short* idx_z = H.index[t][u];
            for (int v = 0; v <= vmax; ++v) {
                const int h = idx_z[v];
                phi_out[h] = std::fma(wxy, ez_v[v], phi_out[h]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Projects one primitive pair `(alpha, ca, beta, cb)` with Cartesian weight
// tile `w_cart[na * nb]` (`prescale` already absorbed) onto `phi0[0..nherm0-1]`.
// Returns true if at least one `phi0[h]` is non-zero.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline bool build_prim_pair_phi0_serial_device(
    int la,
    int lb,
    const double A[3],
    const double B[3],
    double alpha,
    double ca,
    double beta,
    double cb,
    const double* __restrict__ w_cart,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double& zeta_out,
    double& wa_out,
    double& wb_out,
    double* __restrict__ phi0_out) noexcept
{
    const double cacb = ca * cb;
    if (cacb == 0.0) return false;

    const double ab[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const double zeta = alpha + beta;
    const double inv_z = 1.0 / zeta;
    const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
    const double scale = cacb * exp_ab;
    if (scale == 0.0) return false;

    const double sigma = 0.5 * inv_z;
    const double pref = (4.0 * kGpuPi * sigma) * scale;
    const double wa = alpha * inv_z;
    const double wb = beta * inv_z;

    zeta_out = zeta;
    wa_out = wa;
    wb_out = wb;

    const int l0 = la + lb;
    const int nherm0 = gpu_num_hermite(l0);
    for (int h = 0; h < nherm0; ++h) phi0_out[h] = 0.0;

    const int stride_t = l0 + 1;
    double Ex[637], Ey[637], Ez[637];
    compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[0], wa * ab[0], Ex);
    compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[1], wa * ab[1], Ey);
    compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[2], wa * ab[2], Ez);

    const GpuNuclearDerivAxis1e px =
        make_nuclear_deriv_axis_device(lb, 0, 0, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
    const GpuNuclearDerivAxis1e py =
        make_nuclear_deriv_axis_device(lb, 0, 0, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
    const GpuNuclearDerivAxis1e pz =
        make_nuclear_deriv_axis_device(lb, 0, 0, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    bool nonzero = false;
    for (int ia = 0; ia < na; ++ia) {
        const GpuCcaComp ca_c = gpu_cca_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const double w = pref * w_cart[ia * nb + ib];
            if (w == 0.0) continue;
            nonzero = true;
            const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
            accumulate_hermite_phi_serial_device(
                ca_c, cb_c, 0, 0, 0, w, Ex, px, Ey, py, Ez, pz, H, phi0_out);
        }
    }
    if (!nonzero) return false;

    for (int h = 0; h < nherm0; ++h) {
        if (phi0_out[h] != 0.0) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Evaluates grid-point contraction `sum_p <Phi0_p, d^k R_p(R_g)> * weight_g`
// at a single grid point `g_xyz[3]` across `n_prims` pre-projected primitive
// pairs (`MaxLExt` bounds the stack scratch `r_a`, `r_b`):
//   - `deriv_order == 0`: accumulates 1 scalar into `acc_out[0]`
//   - `deriv_order == 1`: accumulates 3 scalars (`d/dR_{g,x..z}`) into `acc_out[0..2]`
//   - `deriv_order == 2`: accumulates 6 scalars (`(xx, xy, xz, yy, yz, zz)`)
//                         into `acc_out[0..5]`.
// ---------------------------------------------------------------------------
template <int MaxLExt>
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_grid_point_from_phi0_device(
    int deriv_order,
    const double g_xyz[3],
    double weight_g,
    const GpuGridPrimPhiMeta* __restrict__ prim_metas,
    std::size_t n_prims,
    const double* __restrict__ phi_pool,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ acc_out) noexcept
{
    if (weight_g == 0.0 || n_prims == 0) return;

    constexpr int kMaxNHerm = (MaxLExt + 1) * (MaxLExt + 2) * (MaxLExt + 3) / 6;
    double r_a[kMaxNHerm];
    double r_b[kMaxNHerm];
    const auto& H = *tables.hermite12;

    double loc[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double gx = g_xyz[0];
    const double gy = g_xyz[1];
    const double gz = g_xyz[2];

    for (std::size_t p = 0; p < n_prims; ++p) {
        const GpuGridPrimPhiMeta pm = prim_metas[p];
        const int l0 = pm.l0;
        const int l_ext = l0 + deriv_order;
        const int nherm0 = gpu_num_hermite(l0);
        const double ac[3] = {pm.A[0] - gx, pm.A[1] - gy, pm.A[2] - gz};
        const double bc[3] = {pm.B[0] - gx, pm.B[1] - gy, pm.B[2] - gz};

        const double* R = eval_coulomb_1e_grid_r_device(
            l_ext, pm.zeta, pm.wa, pm.wb, ac, bc, rsh, tables, r_a, r_b);
        const double* phi0 = phi_pool + pm.phi_offset;

        if (deriv_order == 0) {
            double s0 = 0.0;
            for (int h = 0; h < nherm0; ++h) {
                s0 = std::fma(gpu_ldg(phi0 + h), R[h], s0);
            }
            loc[0] += s0;
        } else if (deriv_order == 1) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (int h = 0; h < nherm0; ++h) {
                const double ph = gpu_ldg(phi0 + h);
                sx -= ph * R[H.shift1[0][h]];
                sy -= ph * R[H.shift1[1][h]];
                sz -= ph * R[H.shift1[2][h]];
            }
            loc[0] += sx;
            loc[1] += sy;
            loc[2] += sz;
        } else {
            double s2[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int h = 0; h < nherm0; ++h) {
                const double ph = gpu_ldg(phi0 + h);
                s2[0] = std::fma(ph, R[H.shift2[0][h]], s2[0]);
                s2[1] = std::fma(ph, R[H.shift2[1][h]], s2[1]);
                s2[2] = std::fma(ph, R[H.shift2[2][h]], s2[2]);
                s2[3] = std::fma(ph, R[H.shift2[3][h]], s2[3]);
                s2[4] = std::fma(ph, R[H.shift2[4][h]], s2[4]);
                s2[5] = std::fma(ph, R[H.shift2[5][h]], s2[5]);
            }
            for (int uv = 0; uv < 6; ++uv) loc[uv] += s2[uv];
        }
    }

    const int n_out = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 3 : 6);
    for (int k = 0; k < n_out; ++k) {
        acc_out[k] = std::fma(weight_g, loc[k], acc_out[k]);
    }
}

// ---------------------------------------------------------------------------
// Serial host/device `from_grids` (`d0`) pair evaluator on `(sh_i >= sh_j)`:
// accumulates `sum_{g=0..ngrids-1} weights[g] * <i| v(|r - R_g|) |j>` into
// symmetric `[nbf x nbf]` matrix `V_out`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_grid_from_grids_pair_serial_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ grids_xyz,
    const double* __restrict__ weights,
    std::size_t ngrids,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    double* __restrict__ V_out) noexcept
{
    if (ngrids == 0) return;
    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int l_tot = la + lb;
    const int nherm = gpu_num_hermite(l_tot);
    const int stride_t = l_tot + 1;

    double cart_buf[784];
    double xform_buf[784];
    for (int k = 0; k < cart_sz; ++k) cart_buf[k] = 0.0;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double Ex[637], Ey[637], Ez[637];
    double r_sum[455];
    double r_a[455], r_b[455];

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

            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[0], wa * ab[0], Ex);
            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[1], wa * ab[1], Ey);
            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb * ab[2], wa * ab[2], Ez);

            for (int h = 0; h < nherm; ++h) r_sum[h] = 0.0;
            for (std::size_t g = 0; g < ngrids; ++g) {
                const double wg = weights[g];
                if (wg == 0.0) continue;
                const double* R = eval_coulomb_1e_charge_r_device(
                    l_tot, zeta, wa, wb,
                    sa.center, sb.center, grids_xyz + 3u * g,
                    wg, 0.0, false, rsh, tables, r_a, r_b);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
            }

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                for (int ib = 0; ib < nb; ++ib) {
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double val = contract_nuclear_elem_from_r_device(
                        lb, stride_t, ca_c, cb_c, Ex, Ey, Ez, r_sum, *tables.hermite12);
                    cart_buf[ia * nb + ib] = std::fma(pref, val, cart_buf[ia * nb + ib]);
                }
            }
        }
    }

    transform_and_accum_symmetric_1e_pair_serial_device(
        sh_i, sh_j, sa, sb, prescale, *tables.fused_xform,
        nbf, cart_buf, xform_buf, V_out);
}

// ---------------------------------------------------------------------------
// Serial host/device `d1` QM nuclear gradient evaluator on `(sh_i >= sh_j)`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_grid_deriv1_atoms_pair_serial_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const double* __restrict__ grids_xyz,
    const double* __restrict__ weights,
    std::size_t ngrids,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ grad_atoms_out) noexcept
{
    if (ngrids == 0 || grad_atoms_out == nullptr) return;
    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);

    double w_buf0[441], w_buf1[441];
    load_1e_pair_weight_component_device(
        sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
        /*antisym_offdiag=*/false, d_D, nbf, w_buf0);
    const double* w_cart = transform_1e_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    bool any_w = false;
    for (int k = 0; k < na * nb; ++k) {
        if (w_cart[k] != 0.0) {
            any_w = true;
            break;
        }
    }
    if (!any_w) return;

    const int X = (la <= lb) ? 0 : 1;
    const int l0 = la + lb;
    const int l_ext = l0 + 1;
    const int nherm0 = gpu_num_hermite(l0);
    const int nherm_ext = gpu_num_hermite(l_ext);
    const int stride_t = l_ext + 1;
    const auto& H = *tables.hermite12;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double E_raw[3][504];
    double Phi0[286];
    double PhiX[3][364];
    double R_sum[364];
    double r_a[364], r_b[364];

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

            for (int ax = 0; ax < 3; ++ax) {
                compute_e_coeffs_1d_device(
                    imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], E_raw[ax]);
            }

            for (int h = 0; h < nherm0; ++h) Phi0[h] = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                for (int h = 0; h < nherm_ext; ++h) PhiX[ax][h] = 0.0;
            }

            const GpuNuclearDerivAxis1e px =
                make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
            const GpuNuclearDerivAxis1e py =
                make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
            const GpuNuclearDerivAxis1e pz =
                make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                for (int ib = 0; ib < nb; ++ib) {
                    const double w = pref * w_cart[ia * nb + ib];
                    if (w == 0.0) continue;
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 0, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 1, 0, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 1, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 0, 1, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                }
            }

            for (int h = 0; h < nherm_ext; ++h) R_sum[h] = 0.0;
            for (std::size_t g = 0; g < ngrids; ++g) {
                const double wg = weights[g];
                if (wg == 0.0) continue;
                const double* R = eval_coulomb_1e_charge_r_device(
                    l_ext, zeta, wa, wb,
                    sa.center, sb.center, grids_xyz + 3u * g,
                    wg, 0.0, false, rsh, tables, r_a, r_b);
                for (int h = 0; h < nherm_ext; ++h) R_sum[h] += R[h];
            }

            double gG_sum[3]{0.0, 0.0, 0.0};
            for (int h = 0; h < nherm0; ++h) {
                const double phi = Phi0[h];
                gG_sum[0] -= phi * R_sum[H.shift1[0][h]];
                gG_sum[1] -= phi * R_sum[H.shift1[1][h]];
                gG_sum[2] -= phi * R_sum[H.shift1[2][h]];
            }

            for (int ax = 0; ax < 3; ++ax) {
                double gx = 0.0;
                for (int h = 0; h < nherm_ext; ++h) {
                    gx = std::fma(PhiX[ax][h], R_sum[h], gx);
                }
                gX_tot[ax] += gx;
                gY_tot[ax] += -(gx + gG_sum[ax]);
            }
        }
    }

    const int atom_x = (X == 0) ? sa.atom : sb.atom;
    const int atom_y = (X == 0) ? sb.atom : sa.atom;
    scatter_1e_grad_pair_atomic_device(atom_x, atom_y, gX_tot, gY_tot, grad_atoms_out);
}

// ---------------------------------------------------------------------------
// Serial host/device `d2` QM nuclear Hessian & optional mixed nuclear-grid
// Hessian evaluator on canonical pair `(sh_i >= sh_j)`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_grid_deriv2_atoms_pair_serial_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords_atoms,
    const double* __restrict__ grids_xyz,
    const double* __restrict__ weights,
    std::size_t g0_global,
    std::size_t chunk_n,
    std::size_t total_ngrids,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ hess_atoms_out,
    double* __restrict__ hess_atom_grid_out) noexcept
{
    if (chunk_n == 0 || (hess_atoms_out == nullptr && hess_atom_grid_out == nullptr)) return;
    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);

    double w_buf0[225], w_buf1[225];
    load_1e_pair_weight_component_device(
        sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
        /*antisym_offdiag=*/false, d_D, nbf, w_buf0);
    const double* w_cart = transform_1e_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    bool any_w = false;
    for (int k = 0; k < na * nb; ++k) {
        if (w_cart[k] != 0.0) {
            any_w = true;
            break;
        }
    }
    if (!any_w) return;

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
    const auto& H = *tables.hermite12;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double E_raw[3][385];
    double Phi0[165];
    double PhiX[3][220];
    double PhiXX[6][286];
    double R_sum[286];
    double r_a[286], r_b[286];

    double hXX_tot[6]{};
    double hXY_tot[9]{};
    double hYY_tot[6]{};

    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    const std::size_t ncoords_grids = 3u * total_ngrids;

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

            for (int ax = 0; ax < 3; ++ax) {
                compute_e_coeffs_1d_device(
                    imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], E_raw[ax]);
            }

            for (int h = 0; h < nherm0; ++h) Phi0[h] = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                for (int h = 0; h < nherm1; ++h) PhiX[ax][h] = 0.0;
            }
            for (int uv = 0; uv < 6; ++uv) {
                for (int h = 0; h < nherm_ext; ++h) PhiXX[uv][h] = 0.0;
            }

            const GpuNuclearDerivAxis1e px =
                make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
            const GpuNuclearDerivAxis1e py =
                make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
            const GpuNuclearDerivAxis1e pz =
                make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                for (int ib = 0; ib < nb; ++ib) {
                    const double w = pref * w_cart[ia * nb + ib];
                    if (w == 0.0) continue;
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 0, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 1, 0, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 1, 0, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                    accumulate_hermite_phi_serial_device(
                        ca_c, cb_c, 0, 0, 1, w, E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                    for (int uv = 0; uv < 6; ++uv) {
                        accumulate_hermite_phi_serial_device(
                            ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiXX[uv]);
                    }
                }
            }

            for (int h = 0; h < nherm_ext; ++h) R_sum[h] = 0.0;
            for (std::size_t g = 0; g < chunk_n; ++g) {
                const double wg = weights[g];
                if (wg == 0.0) continue;
                const double* R = eval_coulomb_1e_charge_r_device(
                    l_ext, zeta, wa, wb,
                    sa.center, sb.center, grids_xyz + 3u * g,
                    wg, 0.0, false, rsh, tables, r_a, r_b);
                if (hess_atoms_out != nullptr) {
                    for (int h = 0; h < nherm_ext; ++h) R_sum[h] += R[h];
                }
                if (hess_atom_grid_out != nullptr) {
                    double hXG[9]{};
                    double hGG[6]{};
                    for (int h = 0; h < nherm0; ++h) {
                        const double ph = Phi0[h];
                        for (int uv = 0; uv < 6; ++uv) {
                            hGG[uv] = std::fma(ph, R[H.shift2[uv][h]], hGG[uv]);
                        }
                    }
                    for (int h = 0; h < nherm1; ++h) {
                        const double r0 = R[H.shift1[0][h]];
                        const double r1 = R[H.shift1[1][h]];
                        const double r2 = R[H.shift1[2][h]];
                        for (int i = 0; i < 3; ++i) {
                            const double px_h = PhiX[i][h];
                            hXG[3 * i + 0] -= px_h * r0;
                            hXG[3 * i + 1] -= px_h * r1;
                            hXG[3 * i + 2] -= px_h * r2;
                        }
                    }
                    const std::size_t col_base = 3u * (g0_global + g);
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            const double hyg = -hXG[3 * i + j] - hGG[gpu_tri_index(3, lo, hi)];
                            if (atom_x >= 0) {
                                gpu_atomic_add_f64(
                                    hess_atom_grid_out +
                                        static_cast<std::size_t>(3 * atom_x + i) * ncoords_grids +
                                        col_base + static_cast<std::size_t>(j),
                                    hXG[3 * i + j]);
                            }
                            if (atom_y >= 0) {
                                gpu_atomic_add_f64(
                                    hess_atom_grid_out +
                                        static_cast<std::size_t>(3 * atom_y + i) * ncoords_grids +
                                        col_base + static_cast<std::size_t>(j),
                                    hyg);
                            }
                        }
                    }
                }
            }

            if (hess_atoms_out != nullptr) {
                double hGG_sum[6]{};
                double hXG_sum[9]{};
                for (int h = 0; h < nherm0; ++h) {
                    const double ph = Phi0[h];
                    for (int uv = 0; uv < 6; ++uv) {
                        hGG_sum[uv] = std::fma(ph, R_sum[H.shift2[uv][h]], hGG_sum[uv]);
                    }
                }
                for (int h = 0; h < nherm1; ++h) {
                    const double r0 = R_sum[H.shift1[0][h]];
                    const double r1 = R_sum[H.shift1[1][h]];
                    const double r2 = R_sum[H.shift1[2][h]];
                    for (int i = 0; i < 3; ++i) {
                        const double px_h = PhiX[i][h];
                        hXG_sum[3 * i + 0] -= px_h * r0;
                        hXG_sum[3 * i + 1] -= px_h * r1;
                        hXG_sum[3 * i + 2] -= px_h * r2;
                    }
                }

                double hXX_pair[6]{};
                for (int uv = 0; uv < 6; ++uv) {
                    double s = 0.0;
                    for (int h = 0; h < nherm_ext; ++h) {
                        s = std::fma(PhiXX[uv][h], R_sum[h], s);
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
        }
    }

    if (hess_atoms_out != nullptr) {
        scatter_1e_hess_same_center_atomic_device(atom_x, ncoords_atoms, hXX_tot, hess_atoms_out);
        scatter_1e_hess_same_center_atomic_device(atom_y, ncoords_atoms, hYY_tot, hess_atoms_out);
        scatter_1e_hess_cross_center_atomic_device(
            atom_x, atom_y, ncoords_atoms, hXY_tot, hess_atoms_out);
    }
}

}  // namespace libaoint::gpu::detail
