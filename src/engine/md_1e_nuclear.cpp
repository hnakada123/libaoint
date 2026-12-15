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

struct OpVop1dSet {
    static constexpr int kStrideT = kMaxLTotal + 1;                          // 13
    static constexpr int kStrideI = (kMaxAngularMomentum + 1) * kStrideT;    // 91
    static constexpr int kTableSz = (kMaxAngularMomentum + 1) * kStrideI;    // 637
    std::array<std::array<double, kTableSz>, 4> tbl;
};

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
    std::array<std::array<Vec8d, kMaxT1Size>, 4> t1_simd8;
    std::array<std::array<double, kMaxT1Size>, 4> t1_scalar;
    std::array<OpVop1dSet, 3> op_f0;
    std::array<OpVop1dSet, 3> op_df1;
    std::array<OpVop1dSet, 3> op_df2;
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

    if (a.l == 0 && b.l == 0) {
        alignas(64) Vec8d r8_a[1], r8_b[1];
        alignas(32) Simd r4_a[1], r4_b[1];
        double total = 0.0;
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            Simd acc(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    0, pair.zeta, pair.center, charges + c0, 8, v, r8_a, r8_b);
                acc += R8[0].lo() + R8[0].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    0, pair.zeta, pair.center, charges + c0, nvalid, v, r4_a, r4_b);
                acc += R4[0];
            }
            total += (2.0 * kPi / pair.zeta) * pair.scale * hsum(acc);
        });
        out[0] = total;
        return;
    }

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

    if (a.l == 0 && b.l == 0) {
        alignas(64) Vec8d r8_a[4], r8_b[4];
        alignas(32) Simd r4_a[4], r4_b[4];
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double neg_pref = -pref;
            const double d0_a[3] = {
                2.0 * pair.alpha * pair.pa[0],
                2.0 * pair.alpha * pair.pa[1],
                2.0 * pair.alpha * pair.pa[2],
            };
            const double d1_a = 2.0 * pair.alpha * pair.sigma;
            Simd r_sum[4] = {Simd(0.0), Simd(0.0), Simd(0.0), Simd(0.0)};

            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    1, pair.zeta, pair.center, charges + c0, 8, v, r8_a, r8_b);
                for (int h = 0; h < 4; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                const Vec8d vnp(neg_pref);
                double* const c_base = out + (6 + 3 * c0);
                for (int ax = 0; ax < 3; ++ax) {
                    alignas(64) double lanes[8];
                    (vnp * R8[1 + ax]).store(lanes);
                    for (int lane = 0; lane < 8; ++lane) {
                        c_base[3 * lane + ax] += lanes[lane];
                    }
                }
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    1, pair.zeta, pair.center, charges + c0, nvalid, v, r4_a, r4_b);
                for (int h = 0; h < 4; ++h) r_sum[h] += R4[h];
                const Simd vnp(neg_pref);
                double* const c_base = out + (6 + 3 * c0);
                for (int ax = 0; ax < 3; ++ax) {
                    alignas(32) double lanes[kSimdW];
                    (vnp * R4[1 + ax]).store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        c_base[3 * lane + ax] += lanes[lane];
                    }
                }
            }
            const double rs0 = hsum(r_sum[0]);
            out[0] += pref * (d0_a[0] * rs0 + d1_a * hsum(r_sum[1]));
            out[1] += pref * (d0_a[1] * rs0 + d1_a * hsum(r_sum[2]));
            out[2] += pref * (d0_a[2] * rs0 + d1_a * hsum(r_sum[3]));
        });
        for (int ax = 0; ax < 3; ++ax) {
            double dy = -out[ax];
            for (std::size_t c = 0; c < ncharges; ++c) dy -= out[6 + 3 * c + ax];
            out[3 + ax] = dy;
        }
        return;
    }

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

        std::size_t c0 = 0;
        if (ncharges >= 8) {
            const Vec8d neg_pref_v8(-prefactor);
            Vec8d* const T18_0 = scr.t1_simd8[0].data();
            Vec8d* const T18_z = scr.t1_simd8[1].data();
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals8(
                    L_ext, pair.zeta, pair.center, charges + c0, v, scr);
                for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();

                build_t1_z_table<Vec8d>(
                    a.l, b.l, 0, 0, 1, stride_i, stride_j, u_stride, ez, R8, H, T18_0);
                build_t1_z_table<Vec8d>(
                    a.l, b.l, 0, 1, 0, stride_i, stride_j, u_stride, ez, R8, H, T18_z);

                double* const c_base = out + (6 + 3 * c0) * set;
                for (int ia = 0; ia < na; ++ia) {
                    const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                    for (int ib = 0; ib < nb; ++ib) {
                        const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                        const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                        const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                        const std::size_t z_off =
                            static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                        const Vec8d* __restrict__ t1_0 = T18_0 + z_off;
                        const Vec8d* __restrict__ t1_z = T18_z + z_off;
                        const int tx = ca.lx + cb.lx;
                        const int ty = ca.ly + cb.ly;

                        Vec8d U0[kMaxLTotal + 1];
                        Vec8d s1_y(0.0), s2_z(0.0);
                        for (int t = 0; t <= tx; ++t) {
                            const Vec8d* __restrict__ r0 = t1_0 + t * u_stride;
                            const Vec8d* __restrict__ rz = t1_z + t * u_stride;
                            Vec8d u0 = Vec8d(ey_ab[0]) * r0[0];
                            Vec8d uy = Vec8d(ey_ab[0]) * r0[1];
                            Vec8d uz = Vec8d(ey_ab[0]) * rz[0];
                            for (int u = 1; u <= ty; ++u) {
                                const Vec8d eyv(ey_ab[u]);
                                u0 += eyv * r0[u];
                                uy += eyv * r0[u + 1];
                                uz += eyv * rz[u];
                            }
                            U0[t] = u0;
                            const Vec8d exv(ex_ab[t]);
                            s1_y += exv * uy;
                            s2_z += exv * uz;
                        }
                        {
                            const Vec8d* __restrict__ r0_hi = t1_0 + (tx + 1) * u_stride;
                            Vec8d u0_hi = Vec8d(ey_ab[0]) * r0_hi[0];
                            for (int u = 1; u <= ty; ++u) {
                                u0_hi += Vec8d(ey_ab[u]) * r0_hi[u];
                            }
                            U0[tx + 1] = u0_hi;
                        }
                        const Vec8d s0_x = dot_1d<Vec8d>(ex_ab, U0 + 1, tx);
                        const Vec8d s3[3] = {
                            neg_pref_v8 * s0_x,
                            neg_pref_v8 * s1_y,
                            neg_pref_v8 * s2_z,
                        };
                        const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                        for (int ax = 0; ax < 3; ++ax) {
                            alignas(64) double lanes[8];
                            s3[ax].store(lanes);
                            for (int lane = 0; lane < 8; ++lane) {
                                c_base[static_cast<std::size_t>(3 * lane + ax) * set + elem] +=
                                    lanes[lane];
                            }
                        }
                    }
                }
            }
        }

        for (; c0 < ncharges; c0 += kSimdW) {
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

    if (a.l == 0 && b.l == 0) {
        static constexpr int kR2Idx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];

        auto s_slot = [&](int p, int q) -> double& {
            return out[tri_index(6, p, q)];
        };
        auto c_slot = [&](std::size_t c, int k) -> double& {
            return out[21 + 24 * c + static_cast<std::size_t>(k)];
        };

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double neg_pref = -pref;
            const double g_a[3] = {
                2.0 * pair.alpha * pair.pa[0],
                2.0 * pair.alpha * pair.pa[1],
                2.0 * pair.alpha * pair.pa[2],
            };
            const double h_a = 2.0 * pair.alpha * pair.sigma;
            Simd r_sum[10];
            for (int h = 0; h < 10; ++h) r_sum[h] = Simd(0.0);

            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    2, pair.zeta, pair.center, charges + c0, 8, v, r8_a, r8_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                const Vec8d vp(pref), vnp(neg_pref), vha(h_a);
                for (int uv = 0; uv < 6; ++uv) {
                    alignas(64) double lanes[8];
                    (vp * R8[4 + uv]).store(lanes);
                    for (int l = 0; l < 8; ++l) {
                        c_slot(c0 + static_cast<std::size_t>(l), 18 + uv) += lanes[l];
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const Vec8d vgi(g_a[i]);
                    for (int j = 0; j < 3; ++j) {
                        alignas(64) double lanes[8];
                        (vnp * (vgi * R8[1 + j] + vha * R8[kR2Idx[i][j]])).store(lanes);
                        for (int l = 0; l < 8; ++l) {
                            c_slot(c0 + static_cast<std::size_t>(l), 3 * i + j) += lanes[l];
                        }
                    }
                }
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    2, pair.zeta, pair.center, charges + c0, nvalid, v, r4_a, r4_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R4[h];
                const Simd vp(pref), vnp(neg_pref), vha(h_a);
                for (int uv = 0; uv < 6; ++uv) {
                    alignas(32) double lanes[kSimdW];
                    (vp * R4[4 + uv]).store(lanes);
                    for (int l = 0; l < nvalid; ++l) {
                        c_slot(c0 + static_cast<std::size_t>(l), 18 + uv) += lanes[l];
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const Simd vgi(g_a[i]);
                    for (int j = 0; j < 3; ++j) {
                        alignas(32) double lanes[kSimdW];
                        (vnp * (vgi * R4[1 + j] + vha * R4[kR2Idx[i][j]])).store(lanes);
                        for (int l = 0; l < nvalid; ++l) {
                            c_slot(c0 + static_cast<std::size_t>(l), 3 * i + j) += lanes[l];
                        }
                    }
                }
            }

            double rs[10];
            for (int h = 0; h < 10; ++h) rs[h] = hsum(r_sum[h]);
            const double diag_sub = (2.0 * pair.alpha * pair.beta / pair.zeta) * rs[0];
            const double h_a2 = h_a * h_a;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    double val = g_a[i] * g_a[j] * rs[0] +
                                 h_a * (g_a[i] * rs[1 + j] + g_a[j] * rs[1 + i]) +
                                 h_a2 * rs[kR2Idx[i][j]];
                    if (i == j) val -= diag_sub;
                    s_slot(i, j) += pref * val;
                }
            }
        });

        for (std::size_t c = 0; c < ncharges; ++c) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double xc = c_slot(c, 3 * i + j);
                    const double cc = c_slot(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                    c_slot(c, 9 + 3 * i + j) = -xc - cc;
                }
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double hab = -s_slot(std::min(i, j), std::max(i, j));
                for (std::size_t c = 0; c < ncharges; ++c) hab -= c_slot(c, 3 * i + j);
                s_slot(i, 3 + j) = hab;
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                double hbb = -s_slot(j, 3 + i);
                for (std::size_t c = 0; c < ncharges; ++c) hbb -= c_slot(c, 9 + 3 * i + j);
                s_slot(3 + i, 3 + j) = hbb;
            }
        }
        return;
    }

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

namespace {

inline void build_opvop_1d_axis(
    int la, int lb, int X, int deriv_order,
    double alpha, double beta, double sigma, double xpa, double xpb,
    OpVop1dSet& f0,
    OpVop1dSet* df1,
    OpVop1dSet* df2) noexcept
{
    const int dA = (deriv_order > 0 && X == 0) ? deriv_order : 0;
    const int dB = (deriv_order > 0 && X == 1) ? deriv_order : 0;
    const int imax_e = la + 1 + dA;
    const int jmax_e = lb + 1 + dB;

    double E_raw[kMaxESize];
    compute_e_coefficients(imax_e, jmax_e, sigma, xpa, xpb, E_raw);
    const int s_je = imax_e + jmax_e + 1;
    const int s_ie = (jmax_e + 1) * s_je;
    auto E_at = [&](int i, int j, int t) noexcept -> double {
        return (t <= i + j) ? E_raw[i * s_ie + j * s_je + t] : 0.0;
    };

    const double two_a = 2.0 * alpha;
    const double two_b = 2.0 * beta;
    double f10_ext[7][7][15];
    for (int ia = 0; ia <= la + dA; ++ia) {
        for (int ib = 0; ib <= jmax_e; ++ib) {
            const int tmax = ia + ib + 1;
            for (int t = 0; t <= tmax; ++t) {
                double v = two_a * E_at(ia + 1, ib, t);
                if (ia > 0) v -= static_cast<double>(ia) * E_at(ia - 1, ib, t);
                f10_ext[ia][ib][t] = v;
            }
        }
    }

    for (int ia = 0; ia <= la + dA; ++ia) {
        for (int ib = 0; ib <= lb + dB; ++ib) {
            const int base = ia * OpVop1dSet::kStrideI + ib * OpVop1dSet::kStrideT;
            const int lsum = ia + ib;
            for (int t = 0; t <= lsum; ++t) {
                f0.tbl[0][static_cast<std::size_t>(base + t)] = E_at(ia, ib, t);
            }
            for (int t = 0; t <= lsum + 1; ++t) {
                f0.tbl[1][static_cast<std::size_t>(base + t)] = f10_ext[ia][ib][t];
            }
            for (int t = 0; t <= lsum + 1; ++t) {
                double v = two_b * E_at(ia, ib + 1, t);
                if (ib > 0) v -= static_cast<double>(ib) * E_at(ia, ib - 1, t);
                f0.tbl[2][static_cast<std::size_t>(base + t)] = v;
            }
            for (int t = 0; t <= lsum + 2; ++t) {
                double v = two_b * f10_ext[ia][ib + 1][t];
                if (ib > 0 && t <= lsum) {
                    v -= static_cast<double>(ib) * f10_ext[ia][ib - 1][t];
                }
                f0.tbl[3][static_cast<std::size_t>(base + t)] = v;
            }
        }
    }

    if (deriv_order <= 0 || df1 == nullptr) return;

    static constexpr int kDegAdd[4] = {0, 1, 1, 2};
    const double alpha_X = (X == 0) ? alpha : beta;
    const double two_aX = 2.0 * alpha_X;
    const double four_aX2 = two_aX * two_aX;
    const int step = (X == 0) ? OpVop1dSet::kStrideI : OpVop1dSet::kStrideT;

    for (int k = 0; k < 4; ++k) {
        const int dk = kDegAdd[k];
        const double* src = f0.tbl[static_cast<std::size_t>(k)].data();
        double* dst1 = df1->tbl[static_cast<std::size_t>(k)].data();
        double* dst2 = (deriv_order >= 2 && df2 != nullptr)
                           ? df2->tbl[static_cast<std::size_t>(k)].data()
                           : nullptr;
        for (int ia = 0; ia <= la; ++ia) {
            for (int ib = 0; ib <= lb; ++ib) {
                const int base = ia * OpVop1dSet::kStrideI + ib * OpVop1dSet::kStrideT;
                const int deg0 = ia + ib + dk;
                const int pwr = (X == 0) ? ia : ib;
                const double* sp1 = src + base + step;
                const double* sm1 = (pwr > 0) ? (src + base - step) : nullptr;
                for (int t = 0; t <= deg0 + 1; ++t) {
                    double v1 = two_aX * sp1[t];
                    if (pwr > 0 && t <= deg0 - 1) v1 -= static_cast<double>(pwr) * sm1[t];
                    dst1[base + t] = v1;
                }
                if (dst2 != nullptr) {
                    const double* sp2 = src + base + 2 * step;
                    const double* s0 = src + base;
                    const double* sm2 = (pwr >= 2) ? (src + base - 2 * step) : nullptr;
                    const double mid_c = two_aX * static_cast<double>(2 * pwr + 1);
                    const double low_c = static_cast<double>(pwr * (pwr - 1));
                    for (int t = 0; t <= deg0 + 2; ++t) {
                        double v2 = four_aX2 * sp2[t];
                        if (t <= deg0) v2 -= mid_c * s0[t];
                        if (pwr >= 2 && t <= deg0 - 2) v2 += low_c * sm2[t];
                        dst2[base + t] = v2;
                    }
                }
            }
        }
    }
}

template <class Value>
inline void build_opvop_t1z_4(
    int la, int lb,
    int dz_ord,
    int r_vshift,
    int xy_extra,
    int u_stride,
    const OpVop1dSet& fz,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* const t1_4[4]) noexcept
{
    static constexpr int kDegAdd[4] = {0, 1, 1, 2};
    for (int kz = 0; kz < 4; ++kz) {
        const int dk = kDegAdd[kz];
        build_t1_z_table<Value>(
            la, lb,
            dz_ord + dk,
            r_vshift,
            xy_extra + (2 - dk),
            OpVop1dSet::kStrideI,
            OpVop1dSet::kStrideT,
            u_stride,
            fz.tbl[static_cast<std::size_t>(kz)].data(),
            R, H,
            t1_4[kz]);
    }
}

template <class Value, class StoreFn>
inline void contract_opvop_4comp(
    int la, int lb, int na, int nb,
    int dx_ord, int dy_ord,
    int t_shift, int u_shift,
    int u_stride,
    Value scale_v,
    const OpVop1dSet& fx,
    const OpVop1dSet& fy,
    Value* const t1_4[4],
    StoreFn&& store_fn) noexcept
{
    const auto& comps_a = md_eri::cartesian_components(la);
    const auto& comps_b = md_eri::cartesian_components(lb);
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;

    const double* const fx00 = fx.tbl[0].data();
    const double* const fx10 = fx.tbl[1].data();
    const double* const fx01 = fx.tbl[2].data();
    const double* const fx11 = fx.tbl[3].data();

    const double* const fy00 = fy.tbl[0].data();
    const double* const fy10 = fy.tbl[1].data();
    const double* const fy01 = fy.tbl[2].data();
    const double* const fy11 = fy.tbl[3].data();

    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
            const int ox = ca.lx * OpVop1dSet::kStrideI + cb.lx * OpVop1dSet::kStrideT;
            const int oy = ca.ly * OpVop1dSet::kStrideI + cb.ly * OpVop1dSet::kStrideT;
            const int tx0 = ca.lx + cb.lx + dx_ord;
            const int ty0 = ca.ly + cb.ly + dy_ord;
            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
            const std::size_t z_off =
                static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride +
                static_cast<std::size_t>(t_shift * u_stride + u_shift);

            const double* __restrict__ x00 = fx00 + ox;
            const double* __restrict__ x10 = fx10 + ox;
            const double* __restrict__ x01 = fx01 + ox;
            const double* __restrict__ x11 = fx11 + ox;

            const double* __restrict__ y00 = fy00 + oy;
            const double* __restrict__ y10 = fy10 + oy;
            const double* __restrict__ y01 = fy01 + oy;
            const double* __restrict__ y11 = fy11 + oy;

            const Value* __restrict__ z00_base = t1_4[0] + z_off;
            const Value* __restrict__ z10_base = t1_4[1] + z_off;
            const Value* __restrict__ z01_base = t1_4[2] + z_off;
            const Value* __restrict__ z11_base = t1_4[3] + z_off;

            Value o0(0.0), o1(0.0), o2(0.0), o3(0.0);

            for (int t = 0; t <= tx0 + 2; ++t) {
                const Value* __restrict__ r00 = z00_base + t * u_stride;
                const Value u_00_00 = dot_1d<Value>(y00, r00, ty0);
                o0 += Value(x11[t]) * u_00_00;

                if (t <= tx0 + 1) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value u_01_00 = dot_1d<Value>(y01, r00, ty0 + 1);
                    const Value u_10_00 = dot_1d<Value>(y10, r00, ty0 + 1);
                    const Value u_00_10 = dot_1d<Value>(y00, r10, ty0);
                    const Value u_00_01 = dot_1d<Value>(y00, r01, ty0);
                    const Value vx10(x10[t]);
                    const Value vx01(x01[t]);
                    o2 += vx01 * u_00_10 - vx10 * u_00_01;
                    o3 += vx10 * u_01_00 - vx01 * u_10_00;
                }

                if (t <= tx0) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value* __restrict__ r11 = z11_base + t * u_stride;
                    const Value u_11_00 = dot_1d<Value>(y11, r00, ty0 + 2);
                    const Value u_00_11 = dot_1d<Value>(y00, r11, ty0);
                    const Value u_10_01 = dot_1d<Value>(y10, r01, ty0 + 1);
                    const Value u_01_10 = dot_1d<Value>(y01, r10, ty0 + 1);
                    const Value vx00(x00[t]);
                    o0 += vx00 * (u_11_00 + u_00_11);
                    o1 += vx00 * (u_10_01 - u_01_10);
                }
            }

            store_fn(elem, scale_v * o0, scale_v * o1, scale_v * o2, scale_v * o3);
        }
    }
}

inline void normalize_opvop_block4(int la, int lb, std::size_t set, double* block4)
{
    if (la < 2 && lb < 2) return;
    for (int m = 0; m < 4; ++m) {
        apply_component_normalization(la, lb, block4 + static_cast<std::size_t>(m) * set);
    }
}

}  // namespace

void compute_opvop_1pass(
    int deriv_order,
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
    if (deriv_order < 0 || deriv_order > 2 ||
        a.l + 1 + deriv_order > kMaxAngularMomentum ||
        b.l + 1 + deriv_order > kMaxAngularMomentum) {
        throw std::length_error("md_1e: opVop derivative exceeds supported angular momentum");
    }

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t set4 = 4u * set;
    const std::size_t nderiv =
        (deriv_order == 0) ? 1u
      : (deriv_order == 1) ? (6u + 3u * ncharges)
                           : (21u + 24u * ncharges);
    std::fill_n(out, nderiv * set4, 0.0);
    if (ncharges == 0) return;

    if (deriv_order == 0 && a.l == 0 && b.l == 0) {
        const double ab0 = a.center[0] - b.center[0];
        const double ab1 = a.center[1] - b.center[1];
        const double ab2 = a.center[2] - b.center[2];
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            Simd r_sum[10];
            for (int h = 0; h < 10; ++h) r_sum[h] = Simd(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    2, pair.zeta, pair.center, charges + c0, 8, v, r8_a, r8_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    2, pair.zeta, pair.center, charges + c0, nvalid, v, r4_a, r4_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R4[h];
            }
            double rs[10];
            for (int h = 0; h < 10; ++h) rs[h] = hsum(r_sum[h]);

            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double two_a = 2.0 * pair.alpha;
            const double two_b = 2.0 * pair.beta;
            const double ha = two_a * pair.sigma;
            const double hb = two_b * pair.sigma;
            const double ga0 = two_a * pair.pa[0], ga1 = two_a * pair.pa[1], ga2 = two_a * pair.pa[2];
            const double gb0 = two_b * pair.pb[0], gb1 = two_b * pair.pb[1], gb2 = two_b * pair.pb[2];
            const double c_rot = -two_a * hb;

            const double o0 = (ga0 * gb0 + ga1 * gb1 + ga2 * gb2 + 3.0 * (two_a * hb)) * rs[0] +
                              (ga0 * hb + ha * gb0) * rs[1] +
                              (ga1 * hb + ha * gb1) * rs[2] +
                              (ga2 * hb + ha * gb2) * rs[3] +
                              (ha * hb) * (rs[4] + rs[7] + rs[9]);
            out[0] += pref * o0;
            out[1] += pref * (c_rot * (ab1 * rs[3] - ab2 * rs[2]));
            out[2] += pref * (c_rot * (ab2 * rs[1] - ab0 * rs[3]));
            out[3] += pref * (c_rot * (ab0 * rs[2] - ab1 * rs[1]));
        });
        return;
    }

    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    const int X = (a.l <= b.l) ? 0 : 1;
    const int Y = 1 - X;
    const int L_ext = a.l + b.l + 2 + deriv_order;
    const int u_stride = L_ext + 1;
    const int nherm = num_hermite(L_ext);

    double* const T1s_4[4] = {
        scr.t1_scalar[0].data(),
        scr.t1_scalar[1].data(),
        scr.t1_scalar[2].data(),
        scr.t1_scalar[3].data(),
    };
    Simd* const T1v_4[4] = {
        scr.t1_simd[0].data(),
        scr.t1_simd[1].data(),
        scr.t1_simd[2].data(),
        scr.t1_simd[3].data(),
    };

    if (deriv_order == 0) {
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            for (std::size_t ax = 0; ax < 3; ++ax) {
                build_opvop_1d_axis(
                    a.l, b.l, 0, 0, pair.alpha, pair.beta, pair.sigma,
                    pair.pa[ax], pair.pb[ax], scr.op_f0[ax], nullptr, nullptr);
            }
            Simd* r_sum = scr.r_sum.data();
            for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals8(
                    L_ext, pair.zeta, pair.center, charges + c0, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals(
                    L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
            }
            double R_buf[kMaxHermite];
            for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

            build_opvop_t1z_4<double>(
                a.l, b.l, 0, 0, 0, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_f0[1], T1s_4,
                [&](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                    out[0 * set + elem] += v0;
                    out[1 * set + elem] += v1;
                    out[2 * set + elem] += v2;
                    out[3 * set + elem] += v3;
                });
        });
        normalize_opvop_block4(a.l, b.l, set, out);
        return;
    }

    if (deriv_order == 1) {
        double* const dX_base = out + static_cast<std::size_t>(3 * X) * set4;
        double* const dY_base = out + static_cast<std::size_t>(3 * Y) * set4;

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            for (std::size_t ax = 0; ax < 3; ++ax) {
                build_opvop_1d_axis(
                    a.l, b.l, X, 1, pair.alpha, pair.beta, pair.sigma,
                    pair.pa[ax], pair.pb[ax], scr.op_f0[ax], &scr.op_df1[ax], nullptr);
            }
            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            const Simd neg_pref_v(-prefactor);
            Simd* r_sum = scr.r_sum.data();
            for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);

            std::size_t c0 = 0;
            if (ncharges >= 8) {
                Vec8d* const T1v8_4[4] = {
                    scr.t1_simd8[0].data(),
                    scr.t1_simd8[1].data(),
                    scr.t1_simd8[2].data(),
                    scr.t1_simd8[3].data(),
                };
                const Vec8d neg_pref_v8(-prefactor);
                for (; c0 + 8 <= ncharges; c0 += 8) {
                    const Vec8d* R8 = compute_r_integrals8(
                        L_ext, pair.zeta, pair.center, charges + c0, v, scr);
                    for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();

                    auto store_c8 = [&](int ax_c) {
                        return [&, ax_c](std::size_t elem, Vec8d v0, Vec8d v1, Vec8d v2, Vec8d v3) noexcept {
                            alignas(64) double l0[8], l1[8], l2[8], l3[8];
                            v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                            for (int lane = 0; lane < 8; ++lane) {
                                double* dst = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane)) +
                                                     static_cast<std::size_t>(ax_c)) * set4;
                                dst[0 * set + elem] += l0[lane];
                                dst[1 * set + elem] += l1[lane];
                                dst[2 * set + elem] += l2[lane];
                                dst[3 * set + elem] += l3[lane];
                            }
                        };
                    };

                    build_opvop_t1z_4<Vec8d>(
                        a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R8, H, T1v8_4);
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(0));
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(1));

                    build_opvop_t1z_4<Vec8d>(
                        a.l, b.l, 0, 1, 0, u_stride, scr.op_f0[2], R8, H, T1v8_4);
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(2));
                }
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals(
                    L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];

                auto store_c = [&](int ax_c) {
                    return [&, ax_c](std::size_t elem, Simd v0, Simd v1, Simd v2, Simd v3) noexcept {
                        alignas(32) double l0[kSimdW], l1[kSimdW], l2[kSimdW], l3[kSimdW];
                        v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            double* dst = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane)) +
                                                 static_cast<std::size_t>(ax_c)) * set4;
                            dst[0 * set + elem] += l0[lane];
                            dst[1 * set + elem] += l1[lane];
                            dst[2 * set + elem] += l2[lane];
                            dst[3 * set + elem] += l3[lane];
                        }
                    };
                };

                // C_x and C_y share T1v_4 with r_vshift = 0, xy_extra = 1
                build_opvop_t1z_4<Simd>(
                    a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R, H, T1v_4);
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(0));
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(1));

                // C_z uses r_vshift = 1, xy_extra = 0
                build_opvop_t1z_4<Simd>(
                    a.l, b.l, 0, 1, 0, u_stride, scr.op_f0[2], R, H, T1v_4);
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(2));
            }

            double R_buf[kMaxHermite];
            for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

            auto store_x = [&](int ax_x) {
                double* dst = dX_base + static_cast<std::size_t>(ax_x) * set4;
                return [dst, set](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                    dst[0 * set + elem] += v0;
                    dst[1 * set + elem] += v1;
                    dst[2 * set + elem] += v2;
                    dst[3 * set + elem] += v3;
                };
            };

            // X_x and X_y share T1s_4 built from op_f0[2] (xy_extra = 1)
            build_opvop_t1z_4<double>(
                a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, prefactor,
                scr.op_df1[0], scr.op_f0[1], T1s_4, store_x(0));
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_df1[1], T1s_4, store_x(1));

            // X_z uses op_df1[2] (dz_ord = 1, xy_extra = 0)
            build_opvop_t1z_4<double>(
                a.l, b.l, 1, 0, 0, u_stride, scr.op_df1[2], R_buf, H, T1s_4);
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_f0[1], T1s_4, store_x(2));
        });

        for (int ax = 0; ax < 3; ++ax) {
            normalize_opvop_block4(a.l, b.l, set, dX_base + static_cast<std::size_t>(ax) * set4);
        }
        for (std::size_t c = 0; c < ncharges; ++c) {
            for (int ax = 0; ax < 3; ++ax) {
                normalize_opvop_block4(
                    a.l, b.l, set, out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set4);
            }
        }
        for (int ax = 0; ax < 3; ++ax) {
            const double* sx_ptr = dX_base + static_cast<std::size_t>(ax) * set4;
            double* dy_ptr = dY_base + static_cast<std::size_t>(ax) * set4;
            for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] = -sx_ptr[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* sc_ptr = out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set4;
                for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] -= sc_ptr[k];
            }
        }
        return;
    }

    // deriv_order == 2
    auto shell_set4 = [&](int p, int q) -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set4;
    };
    auto charge_set4 = [&](std::size_t c, int k) -> double* {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set4;
    };

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        for (std::size_t ax = 0; ax < 3; ++ax) {
            build_opvop_1d_axis(
                a.l, b.l, X, 2, pair.alpha, pair.beta, pair.sigma,
                pair.pa[ax], pair.pb[ax], scr.op_f0[ax], &scr.op_df1[ax], &scr.op_df2[ax]);
        }
        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        const Simd pref_v(prefactor);
        const Simd neg_pref_v(-prefactor);
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];

            auto store_c2 = [&](int k_slot) {
                return [&, k_slot](std::size_t elem, Simd v0, Simd v1, Simd v2, Simd v3) noexcept {
                    alignas(32) double l0[kSimdW], l1[kSimdW], l2[kSimdW], l3[kSimdW];
                    v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        double* dst = charge_set4(c0 + static_cast<std::size_t>(lane), k_slot);
                        dst[0 * set + elem] += l0[lane];
                        dst[1 * set + elem] += l1[lane];
                        dst[2 * set + elem] += l2[lane];
                        dst[3 * set + elem] += l3[lane];
                    }
                };
            };

            // Group 1: (op_f0[2], r_vshift = 0, xy_extra = 2) -> CC_xx(18), CC_xy(19), CC_yy(21),
            //          XC_00, XC_01, XC_10, XC_11
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 0, 2, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 2, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 0));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 1, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 1));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 2, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 3));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 1, 0, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 0));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 0, 1, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 1));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 1, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 3));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 0, 1, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 4));

            // Group 2: (op_f0[2], r_vshift = 1, xy_extra = 1) -> CC_xz(20), CC_yz(22), XC_02, XC_12
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 1, 1, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 2));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 4));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 2));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 5));

            // Group 3: (op_f0[2], r_vshift = 2, xy_extra = 0) -> CC_zz(23)
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 2, 0, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 5));

            // Group 4: (op_df1[2], r_vshift = 0, xy_extra = 1) -> XC_20, XC_21
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 1, 0, 1, u_stride, scr.op_df1[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 6));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 7));

            // Group 5: (op_df1[2], r_vshift = 1, xy_extra = 0) -> XC_22
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 1, 1, 0, u_stride, scr.op_df1[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 8));
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

        auto store_xx = [&](int i, int j) {
            double* dst = shell_set4(3 * X + i, 3 * X + j);
            return [dst, set](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                dst[0 * set + elem] += v0;
                dst[1 * set + elem] += v1;
                dst[2 * set + elem] += v2;
                dst[3 * set + elem] += v3;
            };
        };

        // Scalar Group 1: op_f0[2] (xy_extra = 2) -> XX_00, XX_01, XX_11
        build_opvop_t1z_4<double>(
            a.l, b.l, 0, 0, 2, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 2, 0, 0, 0, u_stride, prefactor,
            scr.op_df2[0], scr.op_f0[1], T1s_4, store_xx(0, 0));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 1, 1, 0, 0, u_stride, prefactor,
            scr.op_df1[0], scr.op_df1[1], T1s_4, store_xx(0, 1));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 2, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_df2[1], T1s_4, store_xx(1, 1));

        // Scalar Group 2: op_df1[2] (dz = 1, xy_extra = 1) -> XX_02, XX_12
        build_opvop_t1z_4<double>(
            a.l, b.l, 1, 0, 1, u_stride, scr.op_df1[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, prefactor,
            scr.op_df1[0], scr.op_f0[1], T1s_4, store_xx(0, 2));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_df1[1], T1s_4, store_xx(1, 2));

        // Scalar Group 3: op_df2[2] (dz = 2, xy_extra = 0) -> XX_22
        build_opvop_t1z_4<double>(
            a.l, b.l, 2, 0, 0, u_stride, scr.op_df2[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_f0[1], T1s_4, store_xx(2, 2));
    });

    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            normalize_opvop_block4(a.l, b.l, set, shell_set4(3 * X + i, 3 * X + j));
        }
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int uv = 0; uv < 6; ++uv) {
            normalize_opvop_block4(a.l, b.l, set, charge_set4(c, 18 + uv));
        }
        for (int ij = 0; ij < 9; ++ij) {
            normalize_opvop_block4(a.l, b.l, set, charge_set4(c, 9 * X + ij));
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* xc = charge_set4(c, 9 * X + 3 * i + j);
                const double* cc = charge_set4(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* yc = charge_set4(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot4 = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set4(ix, 3 + jy) : shell_set4(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* h_xy = h_ab_slot4(i, j);
            const double* h_xx = shell_set4(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set4; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* xc = charge_set4(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* h_yy = shell_set4(3 * Y + i, 3 * Y + j);
            const double* h_xy_ji = h_ab_slot4(j, i);
            for (std::size_t k = 0; k < set4; ++k) h_yy[k] = -h_xy_ji[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* yc = charge_set4(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) h_yy[k] -= yc[k];
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
