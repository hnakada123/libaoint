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

}  // namespace libaoint::gpu::detail
