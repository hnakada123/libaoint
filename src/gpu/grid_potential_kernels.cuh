// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel logic for `libaoint::gpu::compute_grid_potential`:
//   - Host 1D Hermite expansion pool builder (`GpuGridHermitePool`)
//   - Active derivative set mapping (`d0`: 1, `d1`: 6 -> 9, `d2`: 21 -> 45)
//   - Tier-1 1-thread-per-grid-point register kernel (`d0`, `la + lb <= 4`)
//   - Tier-2 block-cooperative shared-memory Hermite R_tuv kernel (`d0..d2`, `l <= 6`)
//   - Device 2-axis `GpuAxisMode` transformation and translational-invariance fill.

#pragma once

#include "device_tables.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

inline void gpu_compute_e_coefficients_1d(
    int imax, int jmax, double sigma, double xpa, double xpb, double* E) noexcept
{
    const int stride_j = imax + jmax + 1;
    const int stride_i = (jmax + 1) * stride_j;
    auto idx = [stride_i, stride_j](int i, int j, int t) noexcept {
        return i * stride_i + j * stride_j + t;
    };

    E[idx(0, 0, 0)] = 1.0;
    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double val = 0.0;
            if (t > 0) val += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) val += xpa * E[idx(i, 0, t)];
            if (t + 1 <= i) val += static_cast<double>(t + 1) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = val;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += sigma * E[idx(i, j, t - 1)];
                if (t <= i + j) val += xpb * E[idx(i, j, t)];
                if (t + 1 <= i + j) val += static_cast<double>(t + 1) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = val;
            }
        }
    }
}

inline void gpu_build_1d_shell_deriv_e(
    int la, int lb, int X, int max_order, double alpha_X,
    int stride_i, int stride_j,
    const double* E, double* dE1, double* dE2,
    double two_mu) noexcept
{
    const double two_a = 2.0 * alpha_X;
    const double four_a2 = two_a * two_a;
    const int step = (X == 0) ? stride_i : stride_j;
    for (int ia = 0; ia <= la; ++ia) {
        for (int ib = 0; ib <= lb; ++ib) {
            const int base = ia * stride_i + ib * stride_j;
            const int lsum = ia + ib;
            const int pwr = (X == 0) ? ia : ib;
            const double* ep1 = E + base + step;
            const double* em1 = (pwr > 0) ? (E + base - step) : nullptr;
            for (int t = 0; t <= lsum + 1; ++t) {
                double v1 = two_a * ep1[t];
                if (pwr > 0 && t <= lsum - 1) v1 -= static_cast<double>(pwr) * em1[t];
                dE1[base + t] = v1;
            }
            if (max_order >= 2 && dE2 != nullptr) {
                const double* ep2 = E + base + 2 * step;
                const double* e0 = E + base;
                const double* em2 = (pwr >= 2) ? (E + base - 2 * step) : nullptr;
                const double mid_c = two_a * static_cast<double>(2 * pwr + 1);
                const double low_c = static_cast<double>(pwr * (pwr - 1));
                for (int t = 0; t <= lsum + 2; ++t) {
                    double v2 = four_a2 * ep2[t];
                    if (t <= lsum) v2 -= mid_c * e0[t];
                    if (pwr >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                    dE2[base + t] = v2;
                }
            }
        }
    }
    if (max_order >= 2 && dE2 != nullptr) {
        dE2[0] = dE1[0] * dE1[0] - two_mu;
    }
}

struct GpuGridPoolMeta {
    int la = 0;
    int lb = 0;
    int deriv_order = 0;
    int X = 0;
    int npairs = 0;
    int stride_i = 0;
    int stride_j = 0;
    int e_base_sz = 0;
    int off_zeta = 0;
    int off_pref = 0;
    int off_wa = 0;
    int off_wb = 0;
    int off_e = 0;
    int off_de1 = 0;
    int off_de2 = 0;
    double A[3]{};
    double B[3]{};
};

// Builds flat host buffer packing `[zeta, pref, wa, wb, e_pool, de1_pool, de2_pool]`
// for primitive pairs of `(a_exps, a_coefs, A)` and `(b_exps, b_coefs, B)`.
inline GpuGridPoolMeta build_gpu_grid_hermite_pool(
    int la,
    const std::array<double, 3>& A,
    const double* a_exps,
    const double* a_coefs,
    std::size_t nprim_a,
    int lb,
    const std::array<double, 3>& B,
    const double* b_exps,
    const double* b_coefs,
    std::size_t nprim_b,
    int deriv_order,
    std::vector<double>& flat_out)
{
    int X = 0;
    if (la < lb) {
        X = 0;
    } else if (la > lb) {
        X = 1;
    } else if (deriv_order > 0 && A != B) {
        double max_a = 0.0, max_b = 0.0;
        for (std::size_t i = 0; i < nprim_a; ++i) max_a = std::max(max_a, a_exps[i]);
        for (std::size_t i = 0; i < nprim_b; ++i) max_b = std::max(max_b, b_exps[i]);
        X = (max_a <= max_b) ? 0 : 1;
    }

    const int imax = la + (X == 0 ? deriv_order : 0);
    const int jmax = lb + (X == 1 ? deriv_order : 0);
    const int L_ext = la + lb + deriv_order;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const int e_base_sz = (la + 1) * stride_i;

    constexpr int kMaxESize = 7 * 7 * 13;  // 637
    std::array<double, kMaxESize> e_tmp{};
    std::array<double, kMaxESize> de1_tmp{};
    std::array<double, kMaxESize> de2_tmp{};

    std::vector<double> zeta, pref, wa, wb, e_pool, de1_pool, de2_pool;
    const double ab[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double alpha = a_exps[ipa];
        const double ca = a_coefs[ipa];
        if (ca == 0.0) continue;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b_coefs[ipb];
            if (cb == 0.0) continue;
            const double beta = b_exps[ipb];
            const double z = alpha + beta;
            const double cacb = ca * cb;
            const double inv_z = 1.0 / z;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = exp_ab * cacb;
            if (scale == 0.0) continue;

            const double sigma = 0.5 * inv_z;
            const double wa_pos = alpha * inv_z;
            const double wb_pos = beta * inv_z;
            const double alpha_X = (X == 0) ? alpha : beta;
            const double two_mu = 4.0 * alpha * beta * sigma;

            zeta.push_back(z);
            pref.push_back((4.0 * kGpuPi * sigma) * scale);
            wa.push_back(wa_pos);
            wb.push_back(wb_pos);

            const std::size_t base = e_pool.size();
            const auto step3 = static_cast<std::size_t>(3 * e_base_sz);
            e_pool.resize(base + step3);
            if (deriv_order >= 1) de1_pool.resize(base + step3);
            if (deriv_order >= 2) de2_pool.resize(base + step3);

            for (int ax = 0; ax < 3; ++ax) {
                const double pa_ax = -wb_pos * ab[ax];
                const double pb_ax = wa_pos * ab[ax];
                e_tmp.fill(0.0);
                gpu_compute_e_coefficients_1d(imax, jmax, sigma, pa_ax, pb_ax, e_tmp.data());
                std::copy_n(
                    e_tmp.data(), e_base_sz,
                    e_pool.data() + base + static_cast<std::size_t>(ax * e_base_sz));
                if (deriv_order >= 1) {
                    de1_tmp.fill(0.0);
                    de2_tmp.fill(0.0);
                    gpu_build_1d_shell_deriv_e(
                        la, lb, X, deriv_order, alpha_X, stride_i, stride_j,
                        e_tmp.data(), de1_tmp.data(),
                        deriv_order >= 2 ? de2_tmp.data() : nullptr,
                        two_mu);
                    std::copy_n(
                        de1_tmp.data(), e_base_sz,
                        de1_pool.data() + base + static_cast<std::size_t>(ax * e_base_sz));
                    if (deriv_order >= 2) {
                        std::copy_n(
                            de2_tmp.data(), e_base_sz,
                            de2_pool.data() + base + static_cast<std::size_t>(ax * e_base_sz));
                    }
                }
            }
        }
    }

    GpuGridPoolMeta meta{};
    meta.la = la;
    meta.lb = lb;
    meta.deriv_order = deriv_order;
    meta.X = X;
    meta.npairs = static_cast<int>(zeta.size());
    meta.stride_i = stride_i;
    meta.stride_j = stride_j;
    meta.e_base_sz = e_base_sz;
    meta.A[0] = A[0]; meta.A[1] = A[1]; meta.A[2] = A[2];
    meta.B[0] = B[0]; meta.B[1] = B[1]; meta.B[2] = B[2];

    flat_out.clear();
    if (meta.npairs == 0) return meta;

    auto append_vec = [&](const std::vector<double>& v) -> int {
        const int off = static_cast<int>(flat_out.size());
        flat_out.insert(flat_out.end(), v.begin(), v.end());
        return off;
    };

    meta.off_zeta = append_vec(zeta);
    meta.off_pref = append_vec(pref);
    meta.off_wa = append_vec(wa);
    meta.off_wb = append_vec(wb);
    meta.off_e = append_vec(e_pool);
    if (deriv_order >= 1) meta.off_de1 = append_vec(de1_pool);
    if (deriv_order >= 2) meta.off_de2 = append_vec(de2_pool);
    return meta;
}

LIBAOINT_GPU_HOST_DEVICE inline int gpu_grid_hess_idx(int P, int Q) noexcept
{
    const int lo = (P < Q) ? P : Q;
    const int hi = (P < Q) ? Q : P;
    return gpu_tri_index(9, lo, hi);
}

LIBAOINT_GPU_HOST_DEVICE inline void build_gpu_grid_active_map(
    int deriv_order, int X, int map_out[21]) noexcept
{
    if (deriv_order == 0) {
        map_out[0] = 0;
        return;
    }
    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            map_out[ax] = 6 + ax;
            map_out[3 + ax] = 3 * X + ax;
        }
        return;
    }
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            map_out[uv] = gpu_grid_hess_idx(6 + i, 6 + j);
            map_out[15 + uv] = gpu_grid_hess_idx(3 * X + i, 3 * X + j);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            map_out[6 + 3 * i + j] = gpu_grid_hess_idx(3 * X + i, 6 + j);
        }
    }
}

// Per-(ia, ib) Hermite contraction helper for d0, d1 (6 sets), and d2 (21 sets)
// reading `R[0..num_hermite(L_ext)-1]` from shared/register memory without
// allocating per-thread T1 scratch arrays.
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_grid_elem_from_r_device(
    const GpuGridPoolMeta& meta,
    const double* __restrict__ pool_buf,
    int p,
    int ia,
    int ib,
    const double* __restrict__ R,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double* __restrict__ elem_acc) noexcept
{
    const int la = meta.la;
    const int lb = meta.lb;
    const int stride_i = meta.stride_i;
    const int stride_j = meta.stride_j;
    const int e_sz = meta.e_base_sz;
    const double pref = pool_buf[meta.off_pref + p];

    if (la == 0 && lb == 0) {
        if (meta.deriv_order == 0) {
            elem_acc[0] = std::fma(pref, R[0], elem_acc[0]);
            return;
        }
        const int pbase = p * 3 * e_sz;
        const double* dex = pool_buf + meta.off_de1 + pbase;
        const double* dey = dex + e_sz;
        const double* dez = dey + e_sz;
        if (meta.deriv_order == 1) {
            elem_acc[0] = std::fma(-pref, R[1], elem_acc[0]);
            elem_acc[1] = std::fma(-pref, R[2], elem_acc[1]);
            elem_acc[2] = std::fma(-pref, R[3], elem_acc[2]);
            elem_acc[3] = std::fma(pref, std::fma(dex[1], R[1], dex[0] * R[0]), elem_acc[3]);
            elem_acc[4] = std::fma(pref, std::fma(dey[1], R[2], dey[0] * R[0]), elem_acc[4]);
            elem_acc[5] = std::fma(pref, std::fma(dez[1], R[3], dez[0] * R[0]), elem_acc[5]);
            return;
        }
        const double* de2x = pool_buf + meta.off_de2 + pbase;
        const double* de2y = de2x + e_sz;
        const double* de2z = de2y + e_sz;
        for (int k = 0; k < 6; ++k) {
            elem_acc[k] = std::fma(pref, R[4 + k], elem_acc[k]);
        }
        elem_acc[6]  = std::fma(-pref, dex[0] * R[1] + dex[1] * R[4], elem_acc[6]);
        elem_acc[7]  = std::fma(-pref, dex[0] * R[2] + dex[1] * R[5], elem_acc[7]);
        elem_acc[8]  = std::fma(-pref, dex[0] * R[3] + dex[1] * R[6], elem_acc[8]);
        elem_acc[9]  = std::fma(-pref, dey[0] * R[1] + dey[1] * R[5], elem_acc[9]);
        elem_acc[10] = std::fma(-pref, dey[0] * R[2] + dey[1] * R[7], elem_acc[10]);
        elem_acc[11] = std::fma(-pref, dey[0] * R[3] + dey[1] * R[8], elem_acc[11]);
        elem_acc[12] = std::fma(-pref, dez[0] * R[1] + dez[1] * R[6], elem_acc[12]);
        elem_acc[13] = std::fma(-pref, dez[0] * R[2] + dez[1] * R[8], elem_acc[13]);
        elem_acc[14] = std::fma(-pref, dez[0] * R[3] + dez[1] * R[9], elem_acc[14]);

        elem_acc[15] = std::fma(pref, de2x[0] * R[0] + de2x[1] * R[1] + de2x[2] * R[4], elem_acc[15]);
        elem_acc[16] = std::fma(pref, dex[0] * (dey[0] * R[0] + dey[1] * R[2]) +
                                      dex[1] * (dey[0] * R[1] + dey[1] * R[5]), elem_acc[16]);
        elem_acc[17] = std::fma(pref, dex[0] * (dez[0] * R[0] + dez[1] * R[3]) +
                                      dex[1] * (dez[0] * R[1] + dez[1] * R[6]), elem_acc[17]);
        elem_acc[18] = std::fma(pref, de2y[0] * R[0] + de2y[1] * R[2] + de2y[2] * R[7], elem_acc[18]);
        elem_acc[19] = std::fma(pref, dey[0] * (dez[0] * R[0] + dez[1] * R[3]) +
                                      dey[1] * (dez[0] * R[2] + dez[1] * R[8]), elem_acc[19]);
        elem_acc[20] = std::fma(pref, de2z[0] * R[0] + de2z[1] * R[3] + de2z[2] * R[9], elem_acc[20]);
        return;
    }

    const GpuCcaComp ca = gpu_cca_component(la, ia);
    const GpuCcaComp cb = gpu_cca_component(lb, ib);
    const int ox = ca.lx * stride_i + cb.lx * stride_j;
    const int oy = ca.ly * stride_i + cb.ly * stride_j;
    const int oz = ca.lz * stride_i + cb.lz * stride_j;
    const int tx = ca.lx + cb.lx;
    const int ty = ca.ly + cb.ly;
    const int tz = ca.lz + cb.lz;

    const int pbase = p * 3 * e_sz;
    const double* ex = pool_buf + meta.off_e + pbase + ox;
    const double* ey = pool_buf + meta.off_e + pbase + e_sz + oy;
    const double* ez = pool_buf + meta.off_e + pbase + 2 * e_sz + oz;

    if (meta.deriv_order == 0) {
        double sum_t = 0.0;
        for (int t = 0; t <= tx; ++t) {
            double sum_u = 0.0;
            for (int u = 0; u <= ty; ++u) {
                const short* idx_v = H.index[t][u];
                double sum_v = ez[0] * R[idx_v[0]];
                for (int v = 1; v <= tz; ++v) {
                    sum_v = std::fma(ez[v], R[idx_v[v]], sum_v);
                }
                sum_u = std::fma(ey[u], sum_v, sum_u);
            }
            sum_t = std::fma(ex[t], sum_u, sum_t);
        }
        elem_acc[0] = std::fma(pref, sum_t, elem_acc[0]);
        return;
    }

    const double* dex = pool_buf + meta.off_de1 + pbase + ox;
    const double* dey = pool_buf + meta.off_de1 + pbase + e_sz + oy;
    const double* dez = pool_buf + meta.off_de1 + pbase + 2 * e_sz + oz;

    if (meta.deriv_order == 1) {
        double dc_x = 0.0, dc_y = 0.0, dc_z = 0.0;
        double dx_x = 0.0, dx_y = 0.0, dx_z = 0.0;

        for (int t = 0; t <= tx + 1; ++t) {
            const double ex_t = (t <= tx) ? ex[t] : 0.0;
            const double dex_t = dex[t];
            double u0 = 0.0, uy = 0.0, uz = 0.0, udey = 0.0, udez = 0.0;

            for (int u = 0; u <= ty + 1; ++u) {
                const double ey_u = (u <= ty) ? ey[u] : 0.0;
                const double dey_u = dey[u];
                const short* idx_v = H.index[t][u];

                double v0 = 0.0;
                for (int v = 0; v <= tz; ++v) {
                    v0 = std::fma(ez[v], R[idx_v[v]], v0);
                }
                u0 = std::fma(ey_u, v0, u0);
                if (t <= tx) {
                    udey = std::fma(dey_u, v0, udey);
                    if (u <= ty) {
                        double vz = 0.0, vdez = 0.0;
                        for (int v = 0; v <= tz; ++v) {
                            vz = std::fma(ez[v], R[idx_v[v + 1]], vz);
                            vdez = std::fma(dez[v], R[idx_v[v]], vdez);
                        }
                        vdez = std::fma(dez[tz + 1], R[idx_v[tz + 1]], vdez);
                        uz = std::fma(ey_u, vz, uz);
                        udez = std::fma(ey_u, vdez, udez);
                    }
                    if (u >= 1) {
                        uy = std::fma(ey[u - 1], v0, uy);
                    }
                }
            }
            dx_x = std::fma(dex_t, u0, dx_x);
            if (t >= 1) {
                dc_x = std::fma(ex[t - 1], u0, dc_x);
            }
            if (t <= tx) {
                dc_y = std::fma(ex_t, uy, dc_y);
                dc_z = std::fma(ex_t, uz, dc_z);
                dx_y = std::fma(ex_t, udey, dx_y);
                dx_z = std::fma(ex_t, udez, dx_z);
            }
        }

        elem_acc[0] = std::fma(-pref, dc_x, elem_acc[0]);
        elem_acc[1] = std::fma(-pref, dc_y, elem_acc[1]);
        elem_acc[2] = std::fma(-pref, dc_z, elem_acc[2]);
        elem_acc[3] = std::fma(pref, dx_x, elem_acc[3]);
        elem_acc[4] = std::fma(pref, dx_y, elem_acc[4]);
        elem_acc[5] = std::fma(pref, dx_z, elem_acc[5]);
        return;
    }

    // deriv_order == 2 (21 active sets: 0..5 CC, 6..14 XC, 15..20 XX)
    const double* de2x = pool_buf + meta.off_de2 + pbase + ox;
    const double* de2y = pool_buf + meta.off_de2 + pbase + e_sz + oy;
    const double* de2z = pool_buf + meta.off_de2 + pbase + 2 * e_sz + oz;

    double cc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double xc[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double xx[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // 1. CC[0..5] (t <= tx, u <= ty, v <= tz) using H.shift2
    for (int t = 0; t <= tx; ++t) {
        const double ext = ex[t];
        for (int u = 0; u <= ty; ++u) {
            const double exy = ext * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                const double w = exy * ez[v];
                const int q = idx_v[v];
                for (int k = 0; k < 6; ++k) {
                    cc[k] = std::fma(w, R[H.shift2[k][q]], cc[k]);
                }
            }
        }
    }

    // 2. XC[0..8]: row 0 (dex * ey * ez), row 1 (ex * dey * ez), row 2 (ex * ey * dez)
    for (int t = 0; t <= tx + 1; ++t) {
        const double dext = dex[t];
        for (int u = 0; u <= ty; ++u) {
            const double wxy = dext * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                const double w = wxy * ez[v];
                const int q = idx_v[v];
                xc[0] = std::fma(w, R[H.shift1[0][q]], xc[0]);
                xc[1] = std::fma(w, R[H.shift1[1][q]], xc[1]);
                xc[2] = std::fma(w, R[H.shift1[2][q]], xc[2]);
            }
        }
    }
    for (int t = 0; t <= tx; ++t) {
        const double ext = ex[t];
        for (int u = 0; u <= ty + 1; ++u) {
            const double wxy = ext * dey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                const double w = wxy * ez[v];
                const int q = idx_v[v];
                xc[3] = std::fma(w, R[H.shift1[0][q]], xc[3]);
                xc[4] = std::fma(w, R[H.shift1[1][q]], xc[4]);
                xc[5] = std::fma(w, R[H.shift1[2][q]], xc[5]);
            }
        }
    }
    for (int t = 0; t <= tx; ++t) {
        const double ext = ex[t];
        for (int u = 0; u <= ty; ++u) {
            const double wxy = ext * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz + 1; ++v) {
                const double w = wxy * dez[v];
                const int q = idx_v[v];
                xc[6] = std::fma(w, R[H.shift1[0][q]], xc[6]);
                xc[7] = std::fma(w, R[H.shift1[1][q]], xc[7]);
                xc[8] = std::fma(w, R[H.shift1[2][q]], xc[8]);
            }
        }
    }

    // 3. XX[0..5]: (xx=0, xy=1, xz=2, yy=3, yz=4, zz=5)
    for (int t = 0; t <= tx + 2; ++t) {
        const double w_t = de2x[t];
        for (int u = 0; u <= ty; ++u) {
            const double w_tu = w_t * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                xx[0] = std::fma(w_tu * ez[v], R[idx_v[v]], xx[0]);
            }
        }
    }
    for (int t = 0; t <= tx + 1; ++t) {
        const double dext = dex[t];
        for (int u = 0; u <= ty + 1; ++u) {
            const double w_tu = dext * dey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                xx[1] = std::fma(w_tu * ez[v], R[idx_v[v]], xx[1]);
            }
        }
        for (int u = 0; u <= ty; ++u) {
            const double w_tu = dext * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz + 1; ++v) {
                xx[2] = std::fma(w_tu * dez[v], R[idx_v[v]], xx[2]);
            }
        }
    }
    for (int t = 0; t <= tx; ++t) {
        const double ext = ex[t];
        for (int u = 0; u <= ty + 2; ++u) {
            const double w_tu = ext * de2y[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz; ++v) {
                xx[3] = std::fma(w_tu * ez[v], R[idx_v[v]], xx[3]);
            }
        }
        for (int u = 0; u <= ty + 1; ++u) {
            const double w_tu = ext * dey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz + 1; ++v) {
                xx[4] = std::fma(w_tu * dez[v], R[idx_v[v]], xx[4]);
            }
        }
        for (int u = 0; u <= ty; ++u) {
            const double w_tu = ext * ey[u];
            const short* idx_v = H.index[t][u];
            for (int v = 0; v <= tz + 2; ++v) {
                xx[5] = std::fma(w_tu * de2z[v], R[idx_v[v]], xx[5]);
            }
        }
    }

    for (int k = 0; k < 6; ++k) elem_acc[k] = std::fma(pref, cc[k], elem_acc[k]);
    for (int k = 0; k < 9; ++k) elem_acc[6 + k] = std::fma(-pref, xc[k], elem_acc[6 + k]);
    for (int k = 0; k < 6; ++k) elem_acc[15 + k] = std::fma(pref, xx[k], elem_acc[15 + k]);
}

// Transform one grid point's raw `xl_cartesian` [na x nb] block into `[dim_a x dim_b]`
// according to `(mode_a, mode_b)` and `prescale`.
LIBAOINT_GPU_HOST_DEVICE inline void transform_grid_pair_point_device(
    int la,
    int lb,
    GpuAxisMode mode_a,
    GpuAxisMode mode_b,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ cart_src,
    double* __restrict__ out_dst) noexcept
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int da = gpu_axis_output_dim(la, mode_a);
    const int db = gpu_axis_output_dim(lb, mode_b);

    // Axis B first: [na, nb, 1] -> tmp [na, db] (max size 28 * 28 = 784 doubles,
    // or for pure <= 28 * 13 = 364 doubles; executed per grid point in parallel kernel).
    double tmp[28 * 28];
    transform_xl_axis_serial_device(lb, mode_b, na, 1, 1.0, ftab, cart_src, tmp);
    transform_xl_axis_serial_device(la, mode_a, 1, db, prescale, ftab, tmp, out_dst);
    (void)nb;
    (void)da;
}

}  // namespace libaoint::gpu::detail
