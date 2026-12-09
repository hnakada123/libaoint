// SPDX-License-Identifier: Apache-2.0
//
// 3-stage Hermite sum-factorization McMurchie-Davidson kernels for point-charge
// / finite-Gaussian nuclear attraction potentials and their 1-pass analytical
// 1st and 2nd geometrical derivatives.

#include "md_1e.hpp"
#include "md_1e_internal.hpp"

#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace libaoint::engine::md_1e {

namespace {

using detail::HermiteTables;
using detail::PrimitivePair;
using detail::apply_component_normalization;
using detail::build_1d_shell_deriv_e;
using detail::compute_e_coefficients;
using detail::compute_r_integrals_simd;
using detail::for_each_primitive_pair;
using detail::hermite_tables;
using detail::kMaxAngularMomentum;
using detail::kMaxESize;
using detail::kMaxHermite;
using detail::kMaxLTotal;
using detail::num_hermite;
using detail::validate_charges;
using detail::validate_nuclear_deriv;
using detail::validate_shell;

constexpr int kMaxT1Size =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) *
    (kMaxLTotal + 1) * (kMaxLTotal + 1);  // 8281

struct NuclearScratch {
    std::array<std::array<double, kMaxESize>, 3> e;
    std::array<std::array<double, kMaxESize>, 3> de1;
    std::array<std::array<double, kMaxESize>, 3> de2;
    std::array<Simd, kMaxHermite> r_a;
    std::array<Simd, kMaxHermite> r_b;
    std::array<Vec8d, kMaxHermite> r8_a;
    std::array<Vec8d, kMaxHermite> r8_b;
    std::array<Simd, kMaxHermite> r_sum;
    std::array<std::array<Simd, kMaxT1Size>, 5> t1_simd;
    std::array<std::array<double, kMaxT1Size>, 3> t1_scalar;
};

NuclearScratch& nuclear_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1eNuclear, NuclearScratch>();
}

const Simd* compute_r_integrals(
    int L, double zeta,
    const std::array<double, 3>& P,
    const PointCharge* charges,
    int nvalid,
    const Attenuation& v,
    NuclearScratch& scr)
{
    return compute_r_integrals_simd<Simd>(
        L, zeta, P, charges, nvalid, v, scr.r_a.data(), scr.r_b.data());
}

const Vec8d* compute_r_integrals8(
    int L, double zeta,
    const std::array<double, 3>& P,
    const PointCharge* charges,
    const Attenuation& v,
    NuclearScratch& scr)
{
    return compute_r_integrals_simd<Vec8d>(
        L, zeta, P, charges, 8, v, scr.r8_a.data(), scr.r8_b.data());
}

// Stage-1 z-contraction for 3-stage Hermite sum-factorization (O(l^7) -> O(l^5)).
template <class Value>
inline void build_t1_z_table(
    int la, int lb,
    int dv_extra,
    int r_vshift,
    int tu_extra,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1) noexcept
{
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    for (int iz = 0; iz <= la; ++iz) {
        for (int jz = 0; jz <= lb; ++jz) {
            const double* __restrict__ ez = ez_table + iz * stride_i + jz * stride_j;
            const int vmax = iz + jz + dv_extra;
            const int l_xy = (la - iz) + (lb - jz) + tu_extra;
            Value* __restrict__ dst_tu =
                T1 + static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ dst_u = dst_tu + t * u_stride;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u] + r_vshift;
                    Value acc = Value(ez[0]) * R[idx_v[0]];
                    for (int v = 1; v <= vmax; ++v) {
                        acc += Value(ez[v]) * R[idx_v[v]];
                    }
                    dst_u[u] = acc;
                }
            }
        }
    }
}

template <class Value>
inline Value dot_1d(const double* __restrict__ e, const Value* __restrict__ u, int tmax) noexcept
{
    Value acc = Value(e[0]) * u[0];
    for (int t = 1; t <= tmax; ++t) {
        acc += Value(e[t]) * u[t];
    }
    return acc;
}

}  // namespace

void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    std::fill(out, out + static_cast<std::size_t>(na) * nb, 0.0);
    if (ncharges == 0) return;

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const int L_tot = a.l + b.l;
    const int stride_j = L_tot + 1;
    const int stride_i = (b.l + 1) * stride_j;
    const int u_stride = L_tot + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    const int nherm = num_hermite(L_tot);
    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();
    double* const T1 = scr.t1_scalar[0].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        for (std::size_t x = 0; x < 3; ++x) {
            compute_e_coefficients(a.l, b.l, pair.sigma, pair.pa[x], pair.pb[x], scr.e[x].data());
        }

        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);
        std::size_t c0 = 0;
        for (; c0 + 8 <= ncharges; c0 += 8) {
            const Vec8d* R8 = compute_r_integrals8(
                L_tot, pair.zeta, pair.center, charges + c0, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
        }
        for (; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_tot, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
        }
        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 0, stride_i, stride_j, u_stride, ez, R_buf, H, T1);

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            double* __restrict__ row = out + static_cast<std::size_t>(ia) * nb;

            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                const double* __restrict__ t1_tu =
                    T1 + static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                const int tx = ca.lx + cb.lx;
                const int ty = ca.ly + cb.ly;

                double sum = 0.0;
                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ t1_u = t1_tu + t * u_stride;
                    double in_u = ey_ab[0] * t1_u[0];
                    for (int u = 1; u <= ty; ++u) {
                        in_u += ey_ab[u] * t1_u[u];
                    }
                    sum += ex_ab[t] * in_u;
                }
                row[ib] += prefactor * sum;
            }
        }
    });

    apply_component_normalization(a.l, b.l, out);
}

void compute_nuclear_deriv1_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_nuclear_deriv(a, b, 1, charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill(out, out + (6 + 3 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    const int X = (a.l <= b.l) ? 0 : 1;
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? 1 : 0);
    const int jmax = b.l + (X == 1 ? 1 : 0);
    const int L_ext = a.l + b.l + 1;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const int nherm_ext = num_hermite(L_ext);

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();
    const double* const dex = scr.de1[0].data();
    const double* const dey = scr.de1[1].data();
    const double* const dez = scr.de1[2].data();

    double* const dX = out + static_cast<std::size_t>(3 * X) * set;
    double* const dY = out + static_cast<std::size_t>(3 * Y) * set;

    const int u_stride = L_ext + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    Simd* const T1_0 = scr.t1_simd[0].data();
    Simd* const T1_z = scr.t1_simd[1].data();
    double* const T1s_e = scr.t1_scalar[0].data();
    double* const T1s_de = scr.t1_scalar[1].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs],
                                   scr.e[axs].data());
            build_1d_shell_deriv_e(a.l, b.l, X, 1, alpha_X, stride_i, stride_j,
                                   scr.e[axs].data(), scr.de1[axs].data(), nullptr);
        }

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        const Simd neg_pref_v(-prefactor);
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];

            build_t1_z_table<Simd>(
                a.l, b.l, 0, 0, 1, stride_i, stride_j, u_stride, ez, R, H, T1_0);
            build_t1_z_table<Simd>(
                a.l, b.l, 0, 1, 0, stride_i, stride_j, u_stride, ez, R, H, T1_z);

            double* const c_base = out + (6 + 3 * c0) * set;
            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                    const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                    const std::size_t z_off =
                        static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                    const Simd* __restrict__ t1_0 = T1_0 + z_off;
                    const Simd* __restrict__ t1_z = T1_z + z_off;
                    const int tx = ca.lx + cb.lx;
                    const int ty = ca.ly + cb.ly;

                    Simd U0[kMaxLTotal + 1];
                    Simd s1_y(0.0), s2_z(0.0);
                    for (int t = 0; t <= tx; ++t) {
                        const Simd* __restrict__ r0 = t1_0 + t * u_stride;
                        const Simd* __restrict__ rz = t1_z + t * u_stride;
                        Simd u0 = Simd(ey_ab[0]) * r0[0];
                        Simd uy = Simd(ey_ab[0]) * r0[1];
                        Simd uz = Simd(ey_ab[0]) * rz[0];
                        for (int u = 1; u <= ty; ++u) {
                            const Simd eyv(ey_ab[u]);
                            u0 += eyv * r0[u];
                            uy += eyv * r0[u + 1];
                            uz += eyv * rz[u];
                        }
                        U0[t] = u0;
                        const Simd exv(ex_ab[t]);
                        s1_y += exv * uy;
                        s2_z += exv * uz;
                    }
                    {
                        const Simd* __restrict__ r0_hi = t1_0 + (tx + 1) * u_stride;
                        Simd u0_hi = Simd(ey_ab[0]) * r0_hi[0];
                        for (int u = 1; u <= ty; ++u) {
                            u0_hi += Simd(ey_ab[u]) * r0_hi[u];
                        }
                        U0[tx + 1] = u0_hi;
                    }
                    const Simd s0_x = dot_1d<Simd>(ex_ab, U0 + 1, tx);

                    const Simd s3[3] = {
                        neg_pref_v * s0_x,
                        neg_pref_v * s1_y,
                        neg_pref_v * s2_z,
                    };
                    const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                    for (int ax = 0; ax < 3; ++ax) {
                        alignas(32) double lanes[kSimdW];
                        s3[ax].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            c_base[static_cast<std::size_t>(3 * lane + ax) * set + elem] +=
                                lanes[lane];
                        }
                    }
                }
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 1, stride_i, stride_j, u_stride, ez, R_buf, H, T1s_e);
        build_t1_z_table<double>(
            a.l, b.l, 1, 0, 0, stride_i, stride_j, u_stride, dez, R_buf, H, T1s_de);

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const int ox = ca.lx * stride_i + cb.lx * stride_j;
                const int oy = ca.ly * stride_i + cb.ly * stride_j;
                const int tx = ca.lx + cb.lx, ty = ca.ly + cb.ly;
                const std::size_t z_off =
                    static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                const double* __restrict__ t1_e = T1s_e + z_off;
                const double* __restrict__ t1_de = T1s_de + z_off;
                const double* __restrict__ ex_ab = ex + ox;
                const double* __restrict__ dex_ab = dex + ox;
                const double* __restrict__ ey_ab = ey + oy;
                const double* __restrict__ dey_ab = dey + oy;

                double U_e[kMaxLTotal + 1];
                double val_y = 0.0, val_z = 0.0;
                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ re = t1_e + t * u_stride;
                    const double* __restrict__ rde = t1_de + t * u_stride;
                    double ue = ey_ab[0] * re[0];
                    double udey = dey_ab[0] * re[0];
                    double udez = ey_ab[0] * rde[0];
                    for (int u = 1; u <= ty; ++u) {
                        ue += ey_ab[u] * re[u];
                        udey += dey_ab[u] * re[u];
                        udez += ey_ab[u] * rde[u];
                    }
                    udey += dey_ab[ty + 1] * re[ty + 1];
                    U_e[t] = ue;
                    val_y += ex_ab[t] * udey;
                    val_z += ex_ab[t] * udez;
                }
                {
                    const double* __restrict__ re_hi = t1_e + (tx + 1) * u_stride;
                    double ue_hi = ey_ab[0] * re_hi[0];
                    for (int u = 1; u <= ty; ++u) ue_hi += ey_ab[u] * re_hi[u];
                    U_e[tx + 1] = ue_hi;
                }
                const double val_x = dot_1d<double>(dex_ab, U_e, tx + 1);

                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                dX[0 * set + elem] += prefactor * val_x;
                dX[1 * set + elem] += prefactor * val_y;
                dX[2 * set + elem] += prefactor * val_z;
            }
        }
    });

    for (int ax = 0; ax < 3; ++ax) {
        apply_component_normalization(a.l, b.l, dX + static_cast<std::size_t>(ax) * set);
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int ax = 0; ax < 3; ++ax) {
            apply_component_normalization(
                a.l, b.l, out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set);
        }
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* sx_ptr = dX + static_cast<std::size_t>(ax) * set;
        double* dy_ptr = dY + static_cast<std::size_t>(ax) * set;
        for (std::size_t k = 0; k < set; ++k) dy_ptr[k] = -sx_ptr[k];
        for (std::size_t c = 0; c < ncharges; ++c) {
            const double* sc_ptr = out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set;
            for (std::size_t k = 0; k < set; ++k) dy_ptr[k] -= sc_ptr[k];
        }
    }
}

void compute_nuclear_deriv2_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_nuclear_deriv(a, b, 2, charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill(out, out + (21 + 24 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    const int X = (a.l <= b.l) ? 0 : 1;
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? 2 : 0);
    const int jmax = b.l + (X == 1 ? 2 : 0);
    const int L_ext = a.l + b.l + 2;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const int nherm_ext = num_hermite(L_ext);

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    const double* const e_ax[3] = {scr.e[0].data(), scr.e[1].data(), scr.e[2].data()};
    const double* const de1_ax[3] = {scr.de1[0].data(), scr.de1[1].data(), scr.de1[2].data()};
    const double* const de2_ax[3] = {scr.de2[0].data(), scr.de2[1].data(), scr.de2[2].data()};

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
    };
    auto charge_set = [&](std::size_t c, int k) {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set;
    };

    const int u_stride = L_ext + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    Simd* const T1_0 = scr.t1_simd[0].data();
    Simd* const T1_z1 = scr.t1_simd[1].data();
    Simd* const T1_z2 = scr.t1_simd[2].data();
    Simd* const T1_dz1 = scr.t1_simd[3].data();
    Simd* const T1_dz1_z1 = scr.t1_simd[4].data();
    double* const T1s_e = scr.t1_scalar[0].data();
    double* const T1s_de1 = scr.t1_scalar[1].data();
    double* const T1s_de2 = scr.t1_scalar[2].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs],
                                   scr.e[axs].data());
            build_1d_shell_deriv_e(a.l, b.l, X, 2, alpha_X, stride_i, stride_j,
                                   scr.e[axs].data(), scr.de1[axs].data(), scr.de2[axs].data());
        }

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        const Simd pref_v(prefactor);
        const Simd neg_pref_v(-prefactor);
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];

            build_t1_z_table<Simd>(
                a.l, b.l, 0, 0, 2, stride_i, stride_j, u_stride, e_ax[2], R, H, T1_0);
            build_t1_z_table<Simd>(
                a.l, b.l, 0, 1, 1, stride_i, stride_j, u_stride, e_ax[2], R, H, T1_z1);
            build_t1_z_table<Simd>(
                a.l, b.l, 0, 2, 0, stride_i, stride_j, u_stride, e_ax[2], R, H, T1_z2);
            build_t1_z_table<Simd>(
                a.l, b.l, 1, 0, 1, stride_i, stride_j, u_stride, de1_ax[2], R, H, T1_dz1);
            build_t1_z_table<Simd>(
                a.l, b.l, 1, 1, 0, stride_i, stride_j, u_stride, de1_ax[2], R, H, T1_dz1_z1);

            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    const int ox = ca.lx * stride_i + cb.lx * stride_j;
                    const int oy = ca.ly * stride_i + cb.ly * stride_j;
                    const int tx = ca.lx + cb.lx;
                    const int ty = ca.ly + cb.ly;
                    const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                    const std::size_t z_off =
                        static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;

                    const double* __restrict__ ex_ab = e_ax[0] + ox;
                    const double* __restrict__ dex_ab = de1_ax[0] + ox;
                    const double* __restrict__ ey_ab = e_ax[1] + oy;
                    const double* __restrict__ dey_ab = de1_ax[1] + oy;

                    const Simd* __restrict__ t1_0 = T1_0 + z_off;
                    const Simd* __restrict__ t1_z1 = T1_z1 + z_off;
                    const Simd* __restrict__ t1_z2 = T1_z2 + z_off;
                    const Simd* __restrict__ t1_dz1 = T1_dz1 + z_off;
                    const Simd* __restrict__ t1_dz1_z1 = T1_dz1_z1 + z_off;

                    Simd U0[kMaxLTotal + 1];
                    Simd U0_u1[kMaxLTotal + 1];
                    Simd Uz1[kMaxLTotal + 1];
                    Simd Ud0[kMaxLTotal + 1];
                    Simd U_dz1[kMaxLTotal + 1];

                    Simd cc_yy(0.0), cc_yz(0.0), cc_zz(0.0);
                    Simd xc_11(0.0), xc_12(0.0), xc_21(0.0), xc_22(0.0);

                    for (int t = 0; t <= tx; ++t) {
                        const Simd* __restrict__ r0 = t1_0 + t * u_stride;
                        const Simd* __restrict__ rz1 = t1_z1 + t * u_stride;
                        const Simd* __restrict__ rz2 = t1_z2 + t * u_stride;
                        const Simd* __restrict__ rdz1 = t1_dz1 + t * u_stride;
                        const Simd* __restrict__ rdzz = t1_dz1_z1 + t * u_stride;

                        Simd u0(0.0), u0_1(0.0), u0_2(0.0);
                        Simd uz1(0.0), uz1_1(0.0), uz2(0.0);
                        Simd u_dz1(0.0), u_dz1_1(0.0), u_dzz(0.0);
                        for (int u = 0; u <= ty; ++u) {
                            const Simd eyv(ey_ab[u]);
                            u0 += eyv * r0[u];
                            u0_1 += eyv * r0[u + 1];
                            u0_2 += eyv * r0[u + 2];
                            uz1 += eyv * rz1[u];
                            uz1_1 += eyv * rz1[u + 1];
                            uz2 += eyv * rz2[u];
                            u_dz1 += eyv * rdz1[u];
                            u_dz1_1 += eyv * rdz1[u + 1];
                            u_dzz += eyv * rdzz[u];
                        }
                        Simd ud0(0.0), ud0_1(0.0), udz1(0.0);
                        for (int u = 0; u <= ty + 1; ++u) {
                            const Simd deyv(dey_ab[u]);
                            ud0 += deyv * r0[u];
                            ud0_1 += deyv * r0[u + 1];
                            udz1 += deyv * rz1[u];
                        }

                        U0[t] = u0;
                        U0_u1[t] = u0_1;
                        Uz1[t] = uz1;
                        Ud0[t] = ud0;
                        U_dz1[t] = u_dz1;

                        const Simd exv(ex_ab[t]);
                        cc_yy += exv * u0_2;
                        cc_yz += exv * uz1_1;
                        cc_zz += exv * uz2;
                        xc_11 += exv * ud0_1;
                        xc_12 += exv * udz1;
                        xc_21 += exv * u_dz1_1;
                        xc_22 += exv * u_dzz;
                    }
                    {
                        const int t1 = tx + 1;
                        const Simd* __restrict__ r0 = t1_0 + t1 * u_stride;
                        const Simd* __restrict__ rz1 = t1_z1 + t1 * u_stride;
                        const Simd* __restrict__ rdz1 = t1_dz1 + t1 * u_stride;
                        Simd u0(0.0), u0_1(0.0), uz1(0.0), u_dz1(0.0);
                        for (int u = 0; u <= ty; ++u) {
                            const Simd eyv(ey_ab[u]);
                            u0 += eyv * r0[u];
                            u0_1 += eyv * r0[u + 1];
                            uz1 += eyv * rz1[u];
                            u_dz1 += eyv * rdz1[u];
                        }
                        Simd ud0(0.0);
                        for (int u = 0; u <= ty + 1; ++u) {
                            ud0 += Simd(dey_ab[u]) * r0[u];
                        }
                        U0[t1] = u0;
                        U0_u1[t1] = u0_1;
                        Uz1[t1] = uz1;
                        Ud0[t1] = ud0;
                        U_dz1[t1] = u_dz1;
                    }
                    {
                        const int t2 = tx + 2;
                        const Simd* __restrict__ r0 = t1_0 + t2 * u_stride;
                        Simd u0(0.0);
                        for (int u = 0; u <= ty; ++u) {
                            u0 += Simd(ey_ab[u]) * r0[u];
                        }
                        U0[t2] = u0;
                    }

                    const Simd cc6[6] = {
                        pref_v * dot_1d<Simd>(ex_ab, U0 + 2, tx),
                        pref_v * dot_1d<Simd>(ex_ab, U0_u1 + 1, tx),
                        pref_v * dot_1d<Simd>(ex_ab, Uz1 + 1, tx),
                        pref_v * cc_yy,
                        pref_v * cc_yz,
                        pref_v * cc_zz,
                    };
                    for (int uv = 0; uv < 6; ++uv) {
                        alignas(32) double lanes[kSimdW];
                        cc6[uv].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            charge_set(c0 + static_cast<std::size_t>(lane), 18 + uv)[elem] +=
                                lanes[lane];
                        }
                    }

                    const Simd xc9[9] = {
                        neg_pref_v * dot_1d<Simd>(dex_ab, U0 + 1, tx + 1),
                        neg_pref_v * dot_1d<Simd>(dex_ab, U0_u1, tx + 1),
                        neg_pref_v * dot_1d<Simd>(dex_ab, Uz1, tx + 1),
                        neg_pref_v * dot_1d<Simd>(ex_ab, Ud0 + 1, tx),
                        neg_pref_v * xc_11,
                        neg_pref_v * xc_12,
                        neg_pref_v * dot_1d<Simd>(ex_ab, U_dz1 + 1, tx),
                        neg_pref_v * xc_21,
                        neg_pref_v * xc_22,
                    };
                    for (int ij = 0; ij < 9; ++ij) {
                        alignas(32) double lanes[kSimdW];
                        xc9[ij].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            charge_set(c0 + static_cast<std::size_t>(lane),
                                       9 * X + ij)[elem] += lanes[lane];
                        }
                    }
                }
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 2, stride_i, stride_j, u_stride, e_ax[2], R_buf, H, T1s_e);
        build_t1_z_table<double>(
            a.l, b.l, 1, 0, 1, stride_i, stride_j, u_stride, de1_ax[2], R_buf, H, T1s_de1);
        build_t1_z_table<double>(
            a.l, b.l, 2, 0, 0, stride_i, stride_j, u_stride, de2_ax[2], R_buf, H, T1s_de2);

        double* const h_xx_dst[6] = {
            shell_set(3 * X + 0, 3 * X + 0),
            shell_set(3 * X + 0, 3 * X + 1),
            shell_set(3 * X + 0, 3 * X + 2),
            shell_set(3 * X + 1, 3 * X + 1),
            shell_set(3 * X + 1, 3 * X + 2),
            shell_set(3 * X + 2, 3 * X + 2),
        };
        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const int ox = ca.lx * stride_i + cb.lx * stride_j;
                const int oy = ca.ly * stride_i + cb.ly * stride_j;
                const int tx = ca.lx + cb.lx;
                const int ty = ca.ly + cb.ly;
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                const std::size_t z_off =
                    static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;

                const double* __restrict__ ex_ab = e_ax[0] + ox;
                const double* __restrict__ de1x_ab = de1_ax[0] + ox;
                const double* __restrict__ de2x_ab = de2_ax[0] + ox;
                const double* __restrict__ ey_ab = e_ax[1] + oy;
                const double* __restrict__ de1y_ab = de1_ax[1] + oy;
                const double* __restrict__ de2y_ab = de2_ax[1] + oy;

                const double* __restrict__ ts_e = T1s_e + z_off;
                const double* __restrict__ ts_d1 = T1s_de1 + z_off;
                const double* __restrict__ ts_d2 = T1s_de2 + z_off;

                double Us_ey_ez[kMaxLTotal + 1];
                double Us_d1y_ez[kMaxLTotal + 1];
                double Us_ey_d1z[kMaxLTotal + 1];
                double h_11 = 0.0, h_12 = 0.0, h_22 = 0.0;

                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ re = ts_e + t * u_stride;
                    const double* __restrict__ rd1 = ts_d1 + t * u_stride;
                    const double* __restrict__ rd2 = ts_d2 + t * u_stride;
                    double u_ee = 0.0, u_ed1 = 0.0, u_ed2 = 0.0;
                    for (int u = 0; u <= ty; ++u) {
                        const double eyv = ey_ab[u];
                        u_ee += eyv * re[u];
                        u_ed1 += eyv * rd1[u];
                        u_ed2 += eyv * rd2[u];
                    }
                    double u_d1e = 0.0, u_d1d1 = 0.0;
                    for (int u = 0; u <= ty + 1; ++u) {
                        const double d1yv = de1y_ab[u];
                        u_d1e += d1yv * re[u];
                        u_d1d1 += d1yv * rd1[u];
                    }
                    double u_d2e = 0.0;
                    for (int u = 0; u <= ty + 2; ++u) {
                        u_d2e += de2y_ab[u] * re[u];
                    }
                    Us_ey_ez[t] = u_ee;
                    Us_d1y_ez[t] = u_d1e;
                    Us_ey_d1z[t] = u_ed1;
                    const double exv = ex_ab[t];
                    h_11 += exv * u_d2e;
                    h_12 += exv * u_d1d1;
                    h_22 += exv * u_ed2;
                }
                {
                    const int t1 = tx + 1;
                    const double* __restrict__ re = ts_e + t1 * u_stride;
                    const double* __restrict__ rd1 = ts_d1 + t1 * u_stride;
                    double u_ee = 0.0, u_ed1 = 0.0;
                    for (int u = 0; u <= ty; ++u) {
                        u_ee += ey_ab[u] * re[u];
                        u_ed1 += ey_ab[u] * rd1[u];
                    }
                    double u_d1e = 0.0;
                    for (int u = 0; u <= ty + 1; ++u) {
                        u_d1e += de1y_ab[u] * re[u];
                    }
                    Us_ey_ez[t1] = u_ee;
                    Us_d1y_ez[t1] = u_d1e;
                    Us_ey_d1z[t1] = u_ed1;
                }
                {
                    const int t2 = tx + 2;
                    const double* __restrict__ re = ts_e + t2 * u_stride;
                    double u_ee = 0.0;
                    for (int u = 0; u <= ty; ++u) u_ee += ey_ab[u] * re[u];
                    Us_ey_ez[t2] = u_ee;
                }

                h_xx_dst[0][elem] += prefactor * dot_1d<double>(de2x_ab, Us_ey_ez, tx + 2);
                h_xx_dst[1][elem] += prefactor * dot_1d<double>(de1x_ab, Us_d1y_ez, tx + 1);
                h_xx_dst[2][elem] += prefactor * dot_1d<double>(de1x_ab, Us_ey_d1z, tx + 1);
                h_xx_dst[3][elem] += prefactor * h_11;
                h_xx_dst[4][elem] += prefactor * h_12;
                h_xx_dst[5][elem] += prefactor * h_22;
            }
        }
    });

    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            apply_component_normalization(a.l, b.l, shell_set(3 * X + i, 3 * X + j));
        }
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int uv = 0; uv < 6; ++uv) {
            apply_component_normalization(a.l, b.l, charge_set(c, 18 + uv));
        }
        for (int ij = 0; ij < 9; ++ij) {
            apply_component_normalization(a.l, b.l, charge_set(c, 9 * X + ij));
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* xc = charge_set(c, 9 * X + 3 * i + j);
                const double* cc = charge_set(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set(ix, 3 + jy) : shell_set(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* h_xy = h_ab_slot(i, j);
            const double* h_xx = shell_set(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* xc = charge_set(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* h_yy = shell_set(3 * Y + i, 3 * Y + j);
            const double* h_xy_ji = h_ab_slot(j, i);
            for (std::size_t k = 0; k < set; ++k) h_yy[k] = -h_xy_ji[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_yy[k] -= yc[k];
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
