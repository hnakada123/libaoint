// SPDX-License-Identifier: Apache-2.0
//
// Unified outer-charge-batched 3-stage Hermite sum-factorization kernels for
// point-charge / finite-Gaussian nuclear attraction potentials (`d0`, `d1`,
// `d2`). Relativistic `opVop` kernels live in `md_1e_opvop.cpp`.

#include "md_1e.hpp"
#include "md_1e_coulomb_internal.hpp"

#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace libaoint::engine::md_1e {

namespace {

using detail::ChargeBatchPack;
using detail::HermitePair1ePool;
using detail::HermiteTables;
using detail::apply_component_normalization;
using detail::choose_1e_deriv_center;
using detail::contract_coulomb_1e_d0;
using detail::contract_coulomb_1e_d1;
using detail::contract_coulomb_1e_d2;
using detail::eval_coulomb_1e_batch_r;
using detail::hermite_tables;
using detail::kMaxHermite;
using detail::num_hermite;
using detail::reduce_r_sum4_to_scalar;
using detail::unpack_simd_sets_to_charges;
using detail::validate_charges;
using detail::validate_nuclear_deriv;
using detail::validate_shell;

struct NuclearScratch {
    HermitePair1ePool pool;
    std::array<Vec4d, kMaxHermite> r4_a{};
    std::array<Vec4d, kMaxHermite> r4_b{};
    std::array<Vec8d, kMaxHermite> r8_a{};
    std::array<Vec8d, kMaxHermite> r8_b{};
    std::vector<Vec4d> r_sum4;
    std::vector<Vec8d> t1_8;
    std::vector<Vec4d> t1_4;
    std::vector<double> t1_s;
    std::vector<Vec8d> acc8;
    std::vector<Vec4d> acc4;
};

NuclearScratch& nuclear_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1eNuclear, NuclearScratch>();
}

}  // namespace

void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);

    const int la = a.l;
    const int lb = b.l;
    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill_n(out, set, 0.0);
    if (ncharges == 0) return;

    const NormalizedRshOp rsh = NormalizedRshOp::from_scales(v.full, v.erf, v.omega);
    if (rsh.is_zero()) return;

    NuclearScratch& scr = nuclear_scratch();
    scr.pool.build(a, b, 0, 0);
    const std::size_t npairs = scr.pool.size();
    if (npairs == 0) return;

    const int L_tot = la + lb;
    const int nherm = num_hermite(L_tot);
    const HermiteTables& H = hermite_tables();
    if (scr.r_sum4.size() < npairs * static_cast<std::size_t>(nherm)) {
        scr.r_sum4.resize(npairs * static_cast<std::size_t>(nherm));
    }
    std::fill_n(scr.r_sum4.data(), npairs * static_cast<std::size_t>(nherm), Vec4d(0.0));

    std::size_t c0 = 0;
    for (; c0 + 8 <= ncharges; c0 += 8) {
        const auto pack = ChargeBatchPack<Vec8d>::from_charges(a.center, b.center, charges + c0, 8);
        for (std::size_t p = 0; p < npairs; ++p) {
            const Vec8d* R8 = eval_coulomb_1e_batch_r<Vec8d>(
                L_tot, scr.pool.zeta[p], scr.pool.wa[p], scr.pool.wb[p],
                pack, rsh, H, scr.r8_a.data(), scr.r8_b.data());
            Vec4d* __restrict__ rs = scr.r_sum4.data() + p * static_cast<std::size_t>(nherm);
            for (int h = 0; h < nherm; ++h) rs[h] += R8[h].lo() + R8[h].hi();
        }
    }
    for (; c0 < ncharges; c0 += 4) {
        const int nv = static_cast<int>(std::min<std::size_t>(4u, ncharges - c0));
        const auto pack = ChargeBatchPack<Vec4d>::from_charges(a.center, b.center, charges + c0, nv);
        for (std::size_t p = 0; p < npairs; ++p) {
            const Vec4d* R4 = eval_coulomb_1e_batch_r<Vec4d>(
                L_tot, scr.pool.zeta[p], scr.pool.wa[p], scr.pool.wb[p],
                pack, rsh, H, scr.r4_a.data(), scr.r4_b.data());
            Vec4d* __restrict__ rs = scr.r_sum4.data() + p * static_cast<std::size_t>(nherm);
            for (int h = 0; h < nherm; ++h) rs[h] += R4[h];
        }
    }

    const int u_stride = L_tot + 1;
    const std::size_t t1_sz =
        (la == 0 && lb == 0)
            ? 0u
            : static_cast<std::size_t>(la + 1) * (lb + 1) *
                  static_cast<std::size_t>(u_stride * u_stride);
    if (scr.t1_s.size() < t1_sz) scr.t1_s.resize(t1_sz);

    double R_buf[kMaxHermite];
    for (std::size_t p = 0; p < npairs; ++p) {
        reduce_r_sum4_to_scalar(
            scr.r_sum4.data() + p * static_cast<std::size_t>(nherm), nherm, R_buf);
        contract_coulomb_1e_d0<double>(
            la, lb, scr.pool, p, R_buf, H, scr.t1_s.data(), out);
    }

    if (apply_norm) apply_component_normalization(la, lb, out);
}

void compute_nuclear_deriv1_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm)
{
    validate_nuclear_deriv(a, b, 1, charges, ncharges);

    const int la = a.l;
    const int lb = b.l;
    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill_n(out, (6 + 3 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    const NormalizedRshOp rsh = NormalizedRshOp::from_scales(v.full, v.erf, v.omega);
    if (rsh.is_zero()) return;

    const int X = choose_1e_deriv_center(a, b, 1);
    const int Y = 1 - X;
    NuclearScratch& scr = nuclear_scratch();
    scr.pool.build(a, b, X, 1);
    const std::size_t npairs = scr.pool.size();
    if (npairs == 0) return;

    const int L_ext = la + lb + 1;
    const int nherm = num_hermite(L_ext);
    const int u_stride = L_ext + 1;
    const std::size_t t1_sz =
        (la == 0 && lb == 0)
            ? 0u
            : static_cast<std::size_t>(la + 1) * (lb + 1) *
                  static_cast<std::size_t>(u_stride * u_stride);
    const HermiteTables& H = hermite_tables();

    if (scr.r_sum4.size() < npairs * static_cast<std::size_t>(nherm)) {
        scr.r_sum4.resize(npairs * static_cast<std::size_t>(nherm));
    }
    std::fill_n(scr.r_sum4.data(), npairs * static_cast<std::size_t>(nherm), Vec4d(0.0));
    if (ncharges >= 8) {
        if (scr.t1_8.size() < 2 * t1_sz) scr.t1_8.resize(2 * t1_sz);
        if (scr.acc8.size() < 3 * set) scr.acc8.resize(3 * set);
    }
    if ((ncharges & 7u) != 0u) {
        if (scr.t1_4.size() < 2 * t1_sz) scr.t1_4.resize(2 * t1_sz);
        if (scr.acc4.size() < 3 * set) scr.acc4.resize(3 * set);
    }
    if (scr.t1_s.size() < 2 * t1_sz) scr.t1_s.resize(2 * t1_sz);

    const bool need_corr = apply_norm && (la >= 2 || lb >= 2);
    const double* const shape_a = need_corr ? cartesian_component_corrections(la) : nullptr;
    const double* const shape_b = need_corr ? cartesian_component_corrections(lb) : nullptr;

    auto run_batch = [&]<SimdReal Vec>(
                         std::size_t c0, int nvalid,
                         Vec* __restrict__ t1_buf,
                         Vec* __restrict__ acc_c3,
                         Vec* __restrict__ ra_buf,
                         Vec* __restrict__ rb_buf) {
        const auto pack =
            ChargeBatchPack<Vec>::from_charges(a.center, b.center, charges + c0, nvalid);
        std::fill_n(acc_c3, 3 * set, Vec(0.0));
        for (std::size_t p = 0; p < npairs; ++p) {
            const Vec* R = eval_coulomb_1e_batch_r<Vec>(
                L_ext, scr.pool.zeta[p], scr.pool.wa[p], scr.pool.wb[p],
                pack, rsh, H, ra_buf, rb_buf);
            Vec4d* __restrict__ rs = scr.r_sum4.data() + p * static_cast<std::size_t>(nherm);
            if constexpr (std::is_same_v<Vec, Vec8d>) {
                for (int h = 0; h < nherm; ++h) rs[h] += R[h].lo() + R[h].hi();
            } else {
                for (int h = 0; h < nherm; ++h) rs[h] += R[h];
            }
            contract_coulomb_1e_d1<Vec, true, false>(
                la, lb, scr.pool, p, R, H, t1_buf, t1_sz, acc_c3, nullptr);
        }
        double* dst_ptrs[8];
        for (int lane = 0; lane < nvalid; ++lane) {
            dst_ptrs[lane] = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane))) * set;
        }
        unpack_simd_sets_to_charges<Vec>(
            acc_c3, 3, na, nb, need_corr, shape_a, shape_b, nvalid, dst_ptrs, set);
    };

    std::size_t c0 = 0;
    for (; c0 + 8 <= ncharges; c0 += 8) {
        run_batch.template operator()<Vec8d>(
            c0, 8, scr.t1_8.data(), scr.acc8.data(), scr.r8_a.data(), scr.r8_b.data());
    }
    for (; c0 < ncharges; c0 += 4) {
        const int nv = static_cast<int>(std::min<std::size_t>(4u, ncharges - c0));
        run_batch.template operator()<Vec4d>(
            c0, nv, scr.t1_4.data(), scr.acc4.data(), scr.r4_a.data(), scr.r4_b.data());
    }

    double* const dX = out + static_cast<std::size_t>(3 * X) * set;
    double* const dY = out + static_cast<std::size_t>(3 * Y) * set;
    double R_buf[kMaxHermite];
    for (std::size_t p = 0; p < npairs; ++p) {
        reduce_r_sum4_to_scalar(
            scr.r_sum4.data() + p * static_cast<std::size_t>(nherm), nherm, R_buf);
        contract_coulomb_1e_d1<double, false, true>(
            la, lb, scr.pool, p, R_buf, H, scr.t1_s.data(), t1_sz, nullptr, dX);
    }
    if (need_corr) {
        for (int ax = 0; ax < 3; ++ax) {
            apply_component_normalization(la, lb, dX + static_cast<std::size_t>(ax) * set);
        }
    }

    for (int ax = 0; ax < 3; ++ax) {
        const double* __restrict__ sx_ptr = dX + static_cast<std::size_t>(ax) * set;
        double* __restrict__ dy_ptr = dY + static_cast<std::size_t>(ax) * set;
        for (std::size_t k = 0; k < set; ++k) dy_ptr[k] = -sx_ptr[k];
        for (std::size_t c = 0; c < ncharges; ++c) {
            const double* __restrict__ sc_ptr =
                out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set;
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
    double* out,
    bool apply_norm)
{
    validate_nuclear_deriv(a, b, 2, charges, ncharges);

    const int la = a.l;
    const int lb = b.l;
    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill_n(out, (21 + 24 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    const NormalizedRshOp rsh = NormalizedRshOp::from_scales(v.full, v.erf, v.omega);
    if (rsh.is_zero()) return;

    const int X = choose_1e_deriv_center(a, b, 2);
    const int Y = 1 - X;
    NuclearScratch& scr = nuclear_scratch();
    scr.pool.build(a, b, X, 2);
    const std::size_t npairs = scr.pool.size();
    if (npairs == 0) return;

    const int L_ext = la + lb + 2;
    const int nherm = num_hermite(L_ext);
    const int u_stride = L_ext + 1;
    const std::size_t t1_sz =
        (la == 0 && lb == 0)
            ? 0u
            : static_cast<std::size_t>(la + 1) * (lb + 1) *
                  static_cast<std::size_t>(u_stride * u_stride);
    const HermiteTables& H = hermite_tables();

    if (scr.r_sum4.size() < npairs * static_cast<std::size_t>(nherm)) {
        scr.r_sum4.resize(npairs * static_cast<std::size_t>(nherm));
    }
    std::fill_n(scr.r_sum4.data(), npairs * static_cast<std::size_t>(nherm), Vec4d(0.0));
    if (ncharges >= 8) {
        if (scr.t1_8.size() < 5 * t1_sz) scr.t1_8.resize(5 * t1_sz);
        if (scr.acc8.size() < 15 * set) scr.acc8.resize(15 * set);
    }
    if ((ncharges & 7u) != 0u) {
        if (scr.t1_4.size() < 5 * t1_sz) scr.t1_4.resize(5 * t1_sz);
        if (scr.acc4.size() < 15 * set) scr.acc4.resize(15 * set);
    }
    if (scr.t1_s.size() < 3 * t1_sz) scr.t1_s.resize(3 * t1_sz);

    const bool need_corr = apply_norm && (la >= 2 || lb >= 2);
    const double* const shape_a = need_corr ? cartesian_component_corrections(la) : nullptr;
    const double* const shape_b = need_corr ? cartesian_component_corrections(lb) : nullptr;

    auto shell_set = [&](int p, int q) -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
    };
    auto charge_set = [&](std::size_t c, int k) -> double* {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set;
    };

    auto run_batch = [&]<SimdReal Vec>(
                         std::size_t c0, int nvalid,
                         Vec* __restrict__ t1_buf,
                         Vec* __restrict__ acc15,
                         Vec* __restrict__ ra_buf,
                         Vec* __restrict__ rb_buf) {
        const auto pack =
            ChargeBatchPack<Vec>::from_charges(a.center, b.center, charges + c0, nvalid);
        std::fill_n(acc15, 15 * set, Vec(0.0));
        Vec* const acc_cc6 = acc15;
        Vec* const acc_xc9 = acc15 + 6 * set;
        for (std::size_t p = 0; p < npairs; ++p) {
            const Vec* R = eval_coulomb_1e_batch_r<Vec>(
                L_ext, scr.pool.zeta[p], scr.pool.wa[p], scr.pool.wb[p],
                pack, rsh, H, ra_buf, rb_buf);
            Vec4d* __restrict__ rs = scr.r_sum4.data() + p * static_cast<std::size_t>(nherm);
            if constexpr (std::is_same_v<Vec, Vec8d>) {
                for (int h = 0; h < nherm; ++h) rs[h] += R[h].lo() + R[h].hi();
            } else {
                for (int h = 0; h < nherm; ++h) rs[h] += R[h];
            }
            contract_coulomb_1e_d2<Vec, true, false>(
                la, lb, scr.pool, p, R, H, t1_buf, t1_sz, acc_cc6, acc_xc9, nullptr);
        }
        double* cc_ptrs[8];
        double* xc_ptrs[8];
        for (int lane = 0; lane < nvalid; ++lane) {
            const std::size_t c = c0 + static_cast<std::size_t>(lane);
            cc_ptrs[lane] = charge_set(c, 18);
            xc_ptrs[lane] = charge_set(c, 9 * X);
        }
        unpack_simd_sets_to_charges<Vec>(
            acc_cc6, 6, na, nb, need_corr, shape_a, shape_b, nvalid, cc_ptrs, set);
        unpack_simd_sets_to_charges<Vec>(
            acc_xc9, 9, na, nb, need_corr, shape_a, shape_b, nvalid, xc_ptrs, set);
    };

    std::size_t c0 = 0;
    for (; c0 + 8 <= ncharges; c0 += 8) {
        run_batch.template operator()<Vec8d>(
            c0, 8, scr.t1_8.data(), scr.acc8.data(), scr.r8_a.data(), scr.r8_b.data());
    }
    for (; c0 < ncharges; c0 += 4) {
        const int nv = static_cast<int>(std::min<std::size_t>(4u, ncharges - c0));
        run_batch.template operator()<Vec4d>(
            c0, nv, scr.t1_4.data(), scr.acc4.data(), scr.r4_a.data(), scr.r4_b.data());
    }

    // Accumulate 6 contiguous XX sets and copy into upper-triangle shell_set slots.
    if (scr.t1_s.size() < 3 * t1_sz + 6 * set) scr.t1_s.resize(3 * t1_sz + 6 * set);
    double* const xx_contig = scr.t1_s.data() + 3 * t1_sz;
    std::fill_n(xx_contig, 6 * set, 0.0);

    double R_buf[kMaxHermite];
    for (std::size_t p = 0; p < npairs; ++p) {
        reduce_r_sum4_to_scalar(
            scr.r_sum4.data() + p * static_cast<std::size_t>(nherm), nherm, R_buf);
        contract_coulomb_1e_d2<double, false, true>(
            la, lb, scr.pool, p, R_buf, H, scr.t1_s.data(), t1_sz, nullptr, nullptr, xx_contig);
    }

    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            double* dst = shell_set(3 * X + i, 3 * X + j);
            std::copy_n(xx_contig + static_cast<std::size_t>(uv) * set, set, dst);
            if (need_corr) apply_component_normalization(la, lb, dst);
        }
    }

    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* __restrict__ xc = charge_set(c, 9 * X + 3 * i + j);
                const double* __restrict__ cc =
                    charge_set(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* __restrict__ yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set(ix, 3 + jy) : shell_set(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* __restrict__ h_xy = h_ab_slot(i, j);
            const double* __restrict__ h_xx =
                shell_set(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* __restrict__ xc = charge_set(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* __restrict__ h_yy = shell_set(3 * Y + i, 3 * Y + j);
            const double* __restrict__ h_xy_ji = h_ab_slot(j, i);
            for (std::size_t k = 0; k < set; ++k) h_yy[k] = -h_xy_ji[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* __restrict__ yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_yy[k] -= yc[k];
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
