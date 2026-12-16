// SPDX-License-Identifier: Apache-2.0
//
// 1D-factorized McMurchie-Davidson one-electron kernels: overlap, kinetic
// energy (with 1-pass analytical 1st and 2nd derivatives), and Cartesian
// multipole moments.

#include "md_1e.hpp"
#include "md_1e_internal.hpp"

#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libaoint::engine::md_1e {

namespace {

using detail::PrimitivePair;
using detail::apply_component_normalization;
using detail::for_each_primitive_pair;
using detail::kMaxAngularMomentum;
using detail::validate_shell;

constexpr int kMaxPairCartSize =
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2) *
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2);  // 784

struct OvlpKinScratch {
    std::array<std::array<Simd, kMaxPairCartSize>, 6> pair_acc_simd;
    std::array<std::array<Vec8d, kMaxPairCartSize>, 6> pair_acc_simd8;
    std::vector<Simd> mult_acc_simd;
    std::vector<Vec8d> mult_acc_simd8;
};

OvlpKinScratch& ovlp_kin_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1e, OvlpKinScratch>();
}

template <class Val, std::size_t NRows, std::size_t NCols>
inline void compute_overlap_1d_dim_t(
    int imax, int jmax, Val sigma,
    Val XPA, Val XPB,
    Val (&s)[NRows][NCols]) noexcept
{
    s[0][0] = Val(1.0);
    for (int i = 0; i < imax; ++i) {
        Val value = XPA * s[i][0];
        if (i > 0) value += sigma * (Val(static_cast<double>(i)) * s[i - 1][0]);
        s[i + 1][0] = value;
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            Val value = XPB * s[i][j];
            if (i > 0) value += sigma * (Val(static_cast<double>(i)) * s[i - 1][j]);
            if (j > 0) value += sigma * (Val(static_cast<double>(j)) * s[i][j - 1]);
            s[i][j + 1] = value;
        }
    }
}

template <std::size_t NCols>
void compute_overlap_1d(
    int imax, int jmax, double sigma,
    double XPA, double XPB,
    double (&s)[kMaxAngularMomentum + 1][NCols])
{
    compute_overlap_1d_dim_t<double, kMaxAngularMomentum + 1, NCols>(
        imax, jmax, sigma, XPA, XPB, s);
}

struct Unused1eTable {};

template <class Val, int DerivOrder, int MaxDim, std::size_t NRowsIn, std::size_t NColsIn>
inline void build_1d_shell_deriv_from_table_dim(
    int la, int lb, int X, Val alpha_X,
    const Val (&src)[NRowsIn][NColsIn],
    Val (&d0)[MaxDim + 1][MaxDim + 1],
    std::conditional_t<(DerivOrder >= 1), Val[MaxDim + 1][MaxDim + 1], Unused1eTable>& d1,
    std::conditional_t<(DerivOrder >= 2), Val[MaxDim + 1][MaxDim + 1], Unused1eTable>& d2) noexcept
{
    const Val two_a = Val(2.0) * alpha_X;
    const Val four_a2 = two_a * two_a;
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            d0[i][j] = src[i][j];
            if constexpr (DerivOrder >= 1) {
                if (X == 0) {
                    Val v1 = two_a * src[i + 1][j];
                    if (i > 0) v1 -= Val(static_cast<double>(i)) * src[i - 1][j];
                    d1[i][j] = v1;
                } else {
                    Val v1 = two_a * src[i][j + 1];
                    if (j > 0) v1 -= Val(static_cast<double>(j)) * src[i][j - 1];
                    d1[i][j] = v1;
                }
            }
            if constexpr (DerivOrder >= 2) {
                if (X == 0) {
                    Val v2 = four_a2 * src[i + 2][j] -
                             two_a * Val(static_cast<double>(2 * i + 1)) * src[i][j];
                    if (i >= 2) v2 += Val(static_cast<double>(i * (i - 1))) * src[i - 2][j];
                    d2[i][j] = v2;
                } else {
                    Val v2 = four_a2 * src[i][j + 2] -
                             two_a * Val(static_cast<double>(2 * j + 1)) * src[i][j];
                    if (j >= 2) v2 += Val(static_cast<double>(j * (j - 1))) * src[i][j - 2];
                    d2[i][j] = v2;
                }
            }
        }
    }
}

template <bool IsKinetic, int DerivOrder, int MaxDim, class Val>
inline void eval_ovlp_kin_batch_dim(
    int la, int lb, int na, int nb, int X,
    Val pref, Val sigma, Val alpha, Val beta,
    const Val pa[3], const Val pb[3],
    Val* const dst_sets[]) noexcept
{
    if constexpr (!IsKinetic && DerivOrder == 0 && MaxDim <= 2) {
        if (la <= 1 && lb <= 1) {
            Val* __restrict__ d0 = dst_sets[0];
            if (la == 0 && lb == 0) {
                d0[0] += pref;
                return;
            }
            if (la == 1 && lb == 0) {
                d0[0] += pref * pa[0];
                d0[1] += pref * pa[1];
                d0[2] += pref * pa[2];
                return;
            }
            if (la == 0 && lb == 1) {
                d0[0] += pref * pb[0];
                d0[1] += pref * pb[1];
                d0[2] += pref * pb[2];
                return;
            }
            // (p|p)
            d0[0] += pref * (pa[0] * pb[0] + sigma);
            d0[1] += pref * (pa[0] * pb[1]);
            d0[2] += pref * (pa[0] * pb[2]);
            d0[3] += pref * (pa[1] * pb[0]);
            d0[4] += pref * (pa[1] * pb[1] + sigma);
            d0[5] += pref * (pa[1] * pb[2]);
            d0[6] += pref * (pa[2] * pb[0]);
            d0[7] += pref * (pa[2] * pb[1]);
            d0[8] += pref * (pa[2] * pb[2] + sigma);
            return;
        }
    }

    const Val alpha_X = (X == 0) ? alpha : beta;
    const Val two_a = Val(2.0) * alpha;
    const Val two_b = Val(2.0) * beta;
    const Val four_ab = two_a * two_b;
    const Val mu = (alpha * beta) * (Val(2.0) * sigma);

    constexpr int kKinExtra = IsKinetic ? 1 : 0;
    constexpr int kMaxSRow = MaxDim + DerivOrder + kKinExtra;
    constexpr int kMaxSCol = MaxDim + DerivOrder + kKinExtra;

    const int imax = la + (X == 0 ? DerivOrder : 0);
    const int jmax_d = lb + (X == 1 ? DerivOrder : 0);
    const int imax_s = imax + kKinExtra;
    const int jmax_s = jmax_d + kKinExtra;

    using Table = Val[MaxDim + 1][MaxDim + 1];
    Table S0[3];
    std::conditional_t<(DerivOrder >= 1), Table, Unused1eTable> S1[3];
    std::conditional_t<(DerivOrder >= 2), Table, Unused1eTable> S2[3];
    std::conditional_t<IsKinetic, Table, Unused1eTable> D0[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Table, Unused1eTable> D1[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Table, Unused1eTable> D2[3];

    for (int ax = 0; ax < 3; ++ax) {
        Val s[kMaxSRow + 1][kMaxSCol + 1];
        compute_overlap_1d_dim_t(imax_s, jmax_s, sigma, pa[ax], pb[ax], s);
        build_1d_shell_deriv_from_table_dim<Val, DerivOrder, MaxDim>(
            la, lb, X, alpha_X, s, S0[ax], S1[ax], S2[ax]);

        const Val g = (X == 0) ? (two_a * pa[ax]) : (two_b * pb[ax]);
        const Val g2 = g * g;
        if constexpr (DerivOrder >= 2) {
            S2[ax][0][0] = g2 - Val(2.0) * mu;
        }

        if constexpr (IsKinetic) {
            Val d_raw[MaxDim + DerivOrder + 1][MaxDim + DerivOrder + 1];
            for (int i = 0; i <= imax; ++i) {
                for (int j = 0; j <= jmax_d; ++j) {
                    Val dv = four_ab * s[i + 1][j + 1];
                    if (i > 0) dv -= two_b * Val(static_cast<double>(i)) * s[i - 1][j + 1];
                    if (j > 0) dv -= two_a * Val(static_cast<double>(j)) * s[i + 1][j - 1];
                    if (i > 0 && j > 0) {
                        dv += Val(static_cast<double>(i * j)) * s[i - 1][j - 1];
                    }
                    d_raw[i][j] = dv;
                }
            }
            build_1d_shell_deriv_from_table_dim<Val, DerivOrder, MaxDim>(
                la, lb, X, alpha_X, d_raw, D0[ax], D1[ax], D2[ax]);
            D0[ax][0][0] = Val(2.0) * mu - g2;
            if constexpr (DerivOrder >= 1) {
                D1[ax][0][0] = g * (Val(6.0) * mu - g2);
            }
            if constexpr (DerivOrder >= 2) {
                D2[ax][0][0] = (Val(12.0) * mu - g2) * g2 - Val(12.0) * (mu * mu);
            }
        }
    }

    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);

    for (int ia = 0; ia < na; ++ia) {
        const auto ca = comps_a[static_cast<std::size_t>(ia)];
        const int ix = ca.lx, iy = ca.ly, iz = ca.lz;
        const std::size_t row_off = static_cast<std::size_t>(ia) * nb;

        for (int ib = 0; ib < nb; ++ib) {
            const auto cb = comps_b[static_cast<std::size_t>(ib)];
            const int jx = cb.lx, jy = cb.ly, jz = cb.lz;
            const std::size_t idx = row_off + static_cast<std::size_t>(ib);

            const Val sx0 = S0[0][ix][jx], sy0 = S0[1][iy][jy], sz0 = S0[2][iz][jz];

            if constexpr (!IsKinetic) {
                if constexpr (DerivOrder == 0) {
                    dst_sets[0][idx] += pref * (sx0 * sy0 * sz0);
                } else if constexpr (DerivOrder == 1) {
                    const Val sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                    dst_sets[0][idx] += pref * (sx1 * sy0 * sz0);
                    dst_sets[1][idx] += pref * (sx0 * sy1 * sz0);
                    dst_sets[2][idx] += pref * (sx0 * sy0 * sz1);
                } else {
                    const Val sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                    const Val sx2 = S2[0][ix][jx], sy2 = S2[1][iy][jy], sz2 = S2[2][iz][jz];
                    dst_sets[0][idx] += pref * (sx2 * sy0 * sz0);
                    dst_sets[1][idx] += pref * (sx1 * sy1 * sz0);
                    dst_sets[2][idx] += pref * (sx1 * sy0 * sz1);
                    dst_sets[3][idx] += pref * (sx0 * sy2 * sz0);
                    dst_sets[4][idx] += pref * (sx0 * sy1 * sz1);
                    dst_sets[5][idx] += pref * (sx0 * sy0 * sz2);
                }
            } else {
                const Val dx0 = D0[0][ix][jx], dy0 = D0[1][iy][jy], dz0 = D0[2][iz][jz];
                if constexpr (DerivOrder == 0) {
                    dst_sets[0][idx] += pref * (dx0 * sy0 * sz0 + sx0 * dy0 * sz0 + sx0 * sy0 * dz0);
                } else if constexpr (DerivOrder == 1) {
                    const Val sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                    const Val dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                    dst_sets[0][idx] += pref * (dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0));
                    dst_sets[1][idx] += pref * (dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0));
                    dst_sets[2][idx] += pref * (dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0));
                } else {
                    const Val sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                    const Val sx2 = S2[0][ix][jx], sy2 = S2[1][iy][jy], sz2 = S2[2][iz][jz];
                    const Val dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                    const Val dx2 = D2[0][ix][jx], dy2 = D2[1][iy][jy], dz2 = D2[2][iz][jz];
                    dst_sets[0][idx] += pref * (dx2 * sy0 * sz0 + sx2 * (dy0 * sz0 + sy0 * dz0));
                    dst_sets[1][idx] += pref * (dx1 * sy1 * sz0 + sx1 * dy1 * sz0 + sx1 * sy1 * dz0);
                    dst_sets[2][idx] += pref * (dx1 * sy0 * sz1 + sx1 * dy0 * sz1 + sx1 * sy0 * dz1);
                    dst_sets[3][idx] += pref * (dy2 * sx0 * sz0 + sy2 * (dx0 * sz0 + sx0 * dz0));
                    dst_sets[4][idx] += pref * (dx0 * sy1 * sz1 + sx0 * dy1 * sz1 + sx0 * sy1 * dz1);
                    dst_sets[5][idx] += pref * (dz2 * sx0 * sy0 + sz2 * (dx0 * sy0 + sx0 * dy0));
                }
            }
        }
    }
}

template <bool IsKinetic, int DerivOrder, int MaxDim>
void compute_ovlp_kin_impl(
    const Shell& a, const Shell& b,
    int na, int nb, std::size_t set, int X,
    int npairs,
    const double* __restrict__ alpha_raw,
    const double* __restrict__ beta_raw,
    const double* __restrict__ cacb_raw,
    const double ab[3], double ab2,
    double* (&primary_dst)[(DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 3 : 6)])
{
    constexpr int kPrimarySets = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 3 : 6);
    constexpr double kKinScale = IsKinetic ? 0.5 : 1.0;

    auto eval_pair_chunk = [&]<class Val>(
                               Val va, Val vb, Val vc, Val* const dst[]) noexcept {
        const Val inv_z = Val(1.0) / (va + vb);
        const Val scale = (ab2 == 0.0) ? vc : (vc * simd_exp((va * vb) * inv_z * Val(-ab2)));
        if constexpr (std::is_same_v<Val, double>) {
            if (scale == 0.0) return;
        }
        const Val x = Val(kPi) * inv_z;
        const Val pref = Val(kKinScale) * (x * simd_sqrt(x)) * scale;
        const Val sigma = Val(0.5) * inv_z;
        const Val wa = -vb * inv_z;
        const Val wb = va * inv_z;
        const Val pa_v[3] = {wa * Val(ab[0]), wa * Val(ab[1]), wa * Val(ab[2])};
        const Val pb_v[3] = {wb * Val(ab[0]), wb * Val(ab[1]), wb * Val(ab[2])};
        eval_ovlp_kin_batch_dim<IsKinetic, DerivOrder, MaxDim, Val>(
            a.l, b.l, na, nb, X, pref, sigma, va, vb, pa_v, pb_v, dst);
    };

    // Ultra-fast cancellation-free closed-form (s|s) overlap/kinetic d0 path.
    if constexpr (DerivOrder == 0 && MaxDim <= 2) {
        if (a.l == 0 && b.l == 0) {
            Vec4d acc4(0.0);
            int p0 = 0;
            const Vec8d v8_pi(kPi);
            const Vec8d v8_ab2(ab2);
            const Vec8d v8_nab2(-ab2);
            for (; p0 + 8 <= npairs; p0 += 8) {
                const Vec8d va = Vec8d::loadu(alpha_raw + p0);
                const Vec8d vb = Vec8d::loadu(beta_raw + p0);
                const Vec8d vc = Vec8d::loadu(cacb_raw + p0);
                const Vec8d inv_z = Vec8d(1.0) / (va + vb);
                const Vec8d mu = (va * vb) * inv_z;
                const Vec8d scale = (ab2 == 0.0) ? vc : (vc * vec8_exp(mu * v8_nab2));
                const Vec8d x = v8_pi * inv_z;
                Vec8d val = x * vec8_sqrt(x) * scale;
                if constexpr (IsKinetic) {
                    val = val * mu * (Vec8d(3.0) - Vec8d(2.0) * mu * v8_ab2);
                }
                acc4 += val.lo() + val.hi();
            }
            const Vec4d v4_pi(kPi);
            const Vec4d v4_ab2(ab2);
            const Vec4d v4_nab2(-ab2);
            for (; p0 + 4 <= npairs; p0 += 4) {
                const Vec4d va = Vec4d::loadu(alpha_raw + p0);
                const Vec4d vb = Vec4d::loadu(beta_raw + p0);
                const Vec4d vc = Vec4d::loadu(cacb_raw + p0);
                const Vec4d inv_z = Vec4d(1.0) / (va + vb);
                const Vec4d mu = (va * vb) * inv_z;
                const Vec4d scale = (ab2 == 0.0) ? vc : (vc * vec4_exp(mu * v4_nab2));
                const Vec4d x = v4_pi * inv_z;
                Vec4d val = x * vec4_sqrt(x) * scale;
                if constexpr (IsKinetic) {
                    val = val * mu * (Vec4d(3.0) - Vec4d(2.0) * mu * v4_ab2);
                }
                acc4 += val;
            }
            double sum = hsum(acc4);
            for (; p0 < npairs; ++p0) {
                const double alpha = alpha_raw[p0];
                const double beta = beta_raw[p0];
                const double inv_z = 1.0 / (alpha + beta);
                const double mu = alpha * beta * inv_z;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-mu * ab2);
                const double x = kPi * inv_z;
                double val = x * std::sqrt(x) * (cacb_raw[p0] * exp_ab);
                if constexpr (IsKinetic) {
                    val *= mu * (3.0 - 2.0 * mu * ab2);
                }
                sum += val;
            }
            primary_dst[0][0] = sum;
            return;
        }
    }

    auto eval_scalar_one = [&](int idx) noexcept {
        eval_pair_chunk(alpha_raw[idx], beta_raw[idx], cacb_raw[idx], primary_dst);
    };

    if (npairs == 1) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            std::fill_n(primary_dst[b_idx], set, 0.0);
        }
        eval_scalar_one(0);
        return;
    }

    constexpr std::size_t kStackAccCap = (MaxDim <= 2) ? 36u : 1u;
    alignas(64) Vec4d stack_acc4[kPrimarySets][kStackAccCap];
    alignas(64) Vec8d stack_acc8[kPrimarySets][kStackAccCap];
    const bool use_stack = (MaxDim <= 2 && set <= kStackAccCap);

    Simd* simd_dst[kPrimarySets];
    Vec8d* simd8_dst[kPrimarySets];
    if (use_stack) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            simd_dst[b_idx] = stack_acc4[b_idx];
            simd8_dst[b_idx] = stack_acc8[b_idx];
            for (std::size_t k = 0; k < set; ++k) simd_dst[b_idx][k] = Simd(0.0);
        }
    } else {
        OvlpKinScratch& scr = ovlp_kin_scratch();
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            simd_dst[b_idx] = scr.pair_acc_simd[static_cast<std::size_t>(b_idx)].data();
            simd8_dst[b_idx] = scr.pair_acc_simd8[static_cast<std::size_t>(b_idx)].data();
            for (std::size_t k = 0; k < set; ++k) simd_dst[b_idx][k] = Simd(0.0);
        }
    }

    int p0 = 0;
    if (npairs >= 8) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            for (std::size_t k = 0; k < set; ++k) simd8_dst[b_idx][k] = Vec8d(0.0);
        }
        for (; p0 + 8 <= npairs; p0 += 8) {
            eval_pair_chunk(
                Vec8d::loadu(alpha_raw + p0),
                Vec8d::loadu(beta_raw + p0),
                Vec8d::loadu(cacb_raw + p0),
                simd8_dst);
        }
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            for (std::size_t k = 0; k < set; ++k) {
                simd_dst[b_idx][k] += simd8_dst[b_idx][k].lo() + simd8_dst[b_idx][k].hi();
            }
        }
    }

    for (; p0 + 4 <= npairs; p0 += 4) {
        eval_pair_chunk(
            Vec4d::loadu(alpha_raw + p0),
            Vec4d::loadu(beta_raw + p0),
            Vec4d::loadu(cacb_raw + p0),
            simd_dst);
    }

    const int rem = npairs - p0;
    if (rem >= 2) {
        alignas(32) double a_tail[4], b_tail[4], c_tail[4];
        for (int l = 0; l < 4; ++l) {
            const int src_i = p0 + (l < rem ? l : 0);
            a_tail[l] = alpha_raw[src_i];
            b_tail[l] = beta_raw[src_i];
            c_tail[l] = (l < rem) ? cacb_raw[src_i] : 0.0;
        }
        eval_pair_chunk(Vec4d::load(a_tail), Vec4d::load(b_tail), Vec4d::load(c_tail), simd_dst);
        p0 = npairs;
    }

    for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
        double* __restrict__ dst = primary_dst[b_idx];
        const Simd* __restrict__ src = simd_dst[b_idx];
        std::size_t k = 0;
        for (; k + 4 <= set; k += 4) {
            hsum4(src[k + 0], src[k + 1], src[k + 2], src[k + 3]).storeu(dst + k);
        }
        for (; k < set; ++k) dst[k] = hsum(src[k]);
    }

    if (p0 < npairs) {
        eval_scalar_one(p0);
    }
}

template <bool IsKinetic, int DerivOrder>
void compute_ovlp_kin_unified(const Shell& a, const Shell& b, double* out, bool apply_norm = true)
{
    validate_shell(a);
    validate_shell(b);
    if constexpr (DerivOrder > 0) {
        if (std::min(a.l, b.l) + DerivOrder > kMaxAngularMomentum) {
            throw am_limit_exceeded(
                "md_1e: overlap/kinetic derivative exceeds supported angular momentum");
        }
    }

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const int X = detail::choose_1e_deriv_center(a, b, DerivOrder);

    constexpr int kPrimarySets = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 3 : 6);
    double* primary_dst[kPrimarySets];
    if constexpr (DerivOrder == 0) {
        primary_dst[0] = out;
    } else if constexpr (DerivOrder == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            primary_dst[ax] = out + static_cast<std::size_t>(3 * X + ax) * set;
        }
    } else {
        constexpr int kAAIdx[6] = {0, 1, 2, 6, 7, 11};
        for (int b_idx = 0; b_idx < 6; ++b_idx) {
            primary_dst[b_idx] = out + static_cast<std::size_t>(kAAIdx[b_idx]) * set;
        }
    }

    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();
    const std::size_t max_pairs = nprim_a * nprim_b;

    alignas(64) double alpha_stk[64];
    alignas(64) double beta_stk[64];
    alignas(64) double cacb_stk[64];
    std::vector<double> heap_raw;
    double* alpha_raw = alpha_stk;
    double* beta_raw = beta_stk;
    double* cacb_raw = cacb_stk;
    if (max_pairs > 64) [[unlikely]] {
        heap_raw.resize(3 * max_pairs);
        alpha_raw = heap_raw.data();
        beta_raw = alpha_raw + max_pairs;
        cacb_raw = beta_raw + max_pairs;
    }

    int npairs = 0;
    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double ca = a.primitives[ipa].coefficient;
        if (ca == 0.0) continue;
        const double alpha = a.primitives[ipa].exponent;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b.primitives[ipb].coefficient;
            if (cb == 0.0) continue;
            alpha_raw[npairs] = alpha;
            beta_raw[npairs] = b.primitives[ipb].exponent;
            cacb_raw[npairs] = ca * cb;
            ++npairs;
        }
    }

    if (npairs == 0) {
        constexpr std::size_t kTotalSets = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 6 : 21);
        std::fill_n(out, kTotalSets * set, 0.0);
        return;
    }

    const double ab[3] = {
        a.center[0] - b.center[0],
        a.center[1] - b.center[1],
        a.center[2] - b.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

    if (a.l <= 2 && b.l <= 2) [[likely]] {
        compute_ovlp_kin_impl<IsKinetic, DerivOrder, 2>(
            a, b, na, nb, set, X, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, primary_dst);
    } else {
        compute_ovlp_kin_impl<IsKinetic, DerivOrder, kMaxAngularMomentum>(
            a, b, na, nb, set, X, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, primary_dst);
    }

    if (apply_norm) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            apply_component_normalization(a.l, b.l, primary_dst[b_idx]);
        }
    }

    if constexpr (DerivOrder == 1) {
        const double* __restrict__ dX = out + static_cast<std::size_t>(3 * X) * set;
        double* __restrict__ dY = out + static_cast<std::size_t>(3 * (1 - X)) * set;
        for (std::size_t k = 0; k < 3 * set; ++k) dY[k] = -dX[k];
    } else if constexpr (DerivOrder == 2) {
        auto shell_set = [&](int p, int q) {
            return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
        };
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* __restrict__ src = shell_set(std::min(i, j), std::max(i, j));
                double* __restrict__ dst = shell_set(i, 3 + j);
                for (std::size_t k = 0; k < set; ++k) dst[k] = -src[k];
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                std::copy_n(shell_set(i, j), set, shell_set(3 + i, 3 + j));
            }
        }
    }
}

}  // namespace

void compute_overlap(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<false, 0>(a, b, out, apply_norm);
}

void compute_overlap_deriv1(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<false, 1>(a, b, out, apply_norm);
}

void compute_overlap_deriv2(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<false, 2>(a, b, out, apply_norm);
}

void compute_kinetic(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<true, 0>(a, b, out, apply_norm);
}

void compute_kinetic_deriv1(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<true, 1>(a, b, out, apply_norm);
}

void compute_kinetic_deriv2(const Shell& a, const Shell& b, double* out, bool apply_norm)
{
    compute_ovlp_kin_unified<true, 2>(a, b, out, apply_norm);
}

struct MultipoleTriple1e {
    unsigned char kx, ky, kz;
};

constexpr std::array<MultipoleTriple1e, 35> kMultipoleTriples1e = [] {
    std::array<MultipoleTriple1e, 35> arr{};
    int m = 0;
    for (int n = 0; n <= kMaxMultipoleOrder; ++n) {
        for (int kx = n; kx >= 0; --kx) {
            for (int ky = n - kx; ky >= 0; --ky) {
                arr[static_cast<std::size_t>(m++)] = {
                    static_cast<unsigned char>(kx),
                    static_cast<unsigned char>(ky),
                    static_cast<unsigned char>(n - kx - ky),
                };
            }
        }
    }
    return arr;
}();

template <int DerivOrder, int MaxDim, bool Overwrite, SimdReal Val>
inline void eval_multipoles_batch_dim(
    int la, int lb, int na, int nb, int order, int nmom,
    Val pref, Val sigma, Val alpha, Val beta,
    const Val pa[3], const Val pb[3],
    const double bo[3],
    Val* __restrict__ dst_base,
    std::size_t dst_stride) noexcept
{
    constexpr int kRows = MaxDim + DerivOrder + 1;
    constexpr int kCols = MaxDim + DerivOrder + kMaxMultipoleOrder + 1;
    using RawTable = Val[kRows][kCols];
    using OutTable = Val[MaxDim + 1][MaxDim + 2];

    RawTable mom[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 1), OutTable, Unused1eTable> da[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 1), OutTable, Unused1eTable> db[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), OutTable, Unused1eTable> daa[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), OutTable, Unused1eTable> dbb[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), OutTable, Unused1eTable> dab[3][kMaxMultipoleOrder + 1];

    const int la_eff = (MaxDim == 0) ? 0 : la;
    const int lb_eff = (MaxDim == 0) ? 0 : lb;
    const int imax = la_eff + DerivOrder;
    const int jmax = lb_eff + DerivOrder + order;
    const Val two_a = Val(2.0) * alpha;
    const Val two_b = Val(2.0) * beta;
    const Val four_a2 = two_a * two_a;
    const Val four_b2 = two_b * two_b;

    for (int axis = 0; axis < 3; ++axis) {
        compute_overlap_1d_dim_t(imax, jmax, sigma, pa[axis], pb[axis], mom[axis][0]);
        const Val vbo(bo[axis]);
        for (int n = 1; n <= order; ++n) {
            const int jlim = jmax - n;
            for (int i = 0; i <= imax; ++i) {
                for (int j = 0; j <= jlim; ++j) {
                    mom[axis][n][i][j] =
                        simd_fmadd(vbo, mom[axis][n - 1][i][j], mom[axis][n - 1][i][j + 1]);
                }
            }
        }
        if constexpr (DerivOrder >= 1) {
            const int j_da_lim = lb_eff + (DerivOrder >= 2 ? 1 : 0);
            for (int n = 0; n <= order; ++n) {
                for (int i = 0; i <= la_eff; ++i) {
                    for (int j = 0; j <= j_da_lim; ++j) {
                        Val va = two_a * mom[axis][n][i + 1][j];
                        if (i > 0) va -= Val(static_cast<double>(i)) * mom[axis][n][i - 1][j];
                        da[axis][n][i][j] = va;
                    }
                    for (int j = 0; j <= lb_eff; ++j) {
                        Val vb = two_b * mom[axis][n][i][j + 1];
                        if (j > 0) vb -= Val(static_cast<double>(j)) * mom[axis][n][i][j - 1];
                        db[axis][n][i][j] = vb;
                        if constexpr (DerivOrder >= 2) {
                            Val vaa = four_a2 * mom[axis][n][i + 2][j] -
                                      two_a * Val(static_cast<double>(2 * i + 1)) * mom[axis][n][i][j];
                            if (i >= 2) {
                                vaa += Val(static_cast<double>(i * (i - 1))) * mom[axis][n][i - 2][j];
                            }
                            daa[axis][n][i][j] = vaa;

                            Val vbb = four_b2 * mom[axis][n][i][j + 2] -
                                      two_b * Val(static_cast<double>(2 * j + 1)) * mom[axis][n][i][j];
                            if (j >= 2) {
                                vbb += Val(static_cast<double>(j * (j - 1))) * mom[axis][n][i][j - 2];
                            }
                            dbb[axis][n][i][j] = vbb;
                        }
                    }
                    if constexpr (DerivOrder >= 2) {
                        for (int j = 0; j <= lb_eff; ++j) {
                            Val vab = two_b * da[axis][n][i][j + 1];
                            if (j > 0) vab -= Val(static_cast<double>(j)) * da[axis][n][i][j - 1];
                            dab[axis][n][i][j] = vab;
                        }
                    }
                }
            }
        }
    }

    auto write_slot = [&](int d, int m, std::size_t elem, Val val) noexcept {
        const std::size_t pos =
            static_cast<std::size_t>(d * nmom + m) * dst_stride + elem;
        if constexpr (Overwrite) {
            dst_base[pos] = val;
        } else {
            dst_base[pos] += val;
        }
    };

    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);

    for (int m = 0; m < nmom; ++m) {
        const auto mt = kMultipoleTriples1e[static_cast<std::size_t>(m)];
        const int kx = mt.kx, ky = mt.ky, kz = mt.kz;
        for (int ia = 0; ia < na; ++ia) {
            const auto ca = comps_a[static_cast<std::size_t>(ia)];
            const int ix = ca.lx, iy = ca.ly, iz = ca.lz;
            for (int ib = 0; ib < nb; ++ib) {
                const auto cb = comps_b[static_cast<std::size_t>(ib)];
                const int jx = cb.lx, jy = cb.ly, jz = cb.lz;
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                const Val mx = mom[0][kx][ix][jx];
                const Val my = mom[1][ky][iy][jy];
                const Val mz = mom[2][kz][iz][jz];

                if constexpr (DerivOrder == 0) {
                    write_slot(0, m, elem, pref * (mx * my * mz));
                } else if constexpr (DerivOrder == 1) {
                    const Val ax = da[0][kx][ix][jx], ay = da[1][ky][iy][jy], az = da[2][kz][iz][jz];
                    const Val bx = db[0][kx][ix][jx], by = db[1][ky][iy][jy], bz = db[2][kz][iz][jz];
                    write_slot(0, m, elem, pref * (ax * my * mz));
                    write_slot(1, m, elem, pref * (mx * ay * mz));
                    write_slot(2, m, elem, pref * (mx * my * az));
                    write_slot(3, m, elem, pref * (bx * my * mz));
                    write_slot(4, m, elem, pref * (mx * by * mz));
                    write_slot(5, m, elem, pref * (mx * my * bz));
                } else {
                    const Val ax = da[0][kx][ix][jx], ay = da[1][ky][iy][jy], az = da[2][kz][iz][jz];
                    const Val bx = db[0][kx][ix][jx], by = db[1][ky][iy][jy], bz = db[2][kz][iz][jz];
                    write_slot(0,  m, elem, pref * (daa[0][kx][ix][jx] * my * mz));
                    write_slot(1,  m, elem, pref * (ax * ay * mz));
                    write_slot(2,  m, elem, pref * (ax * my * az));
                    write_slot(3,  m, elem, pref * (dab[0][kx][ix][jx] * my * mz));
                    write_slot(4,  m, elem, pref * (ax * by * mz));
                    write_slot(5,  m, elem, pref * (ax * my * bz));
                    write_slot(6,  m, elem, pref * (mx * daa[1][ky][iy][jy] * mz));
                    write_slot(7,  m, elem, pref * (mx * ay * az));
                    write_slot(8,  m, elem, pref * (bx * ay * mz));
                    write_slot(9,  m, elem, pref * (mx * dab[1][ky][iy][jy] * mz));
                    write_slot(10, m, elem, pref * (mx * ay * bz));
                    write_slot(11, m, elem, pref * (mx * my * daa[2][kz][iz][jz]));
                    write_slot(12, m, elem, pref * (bx * my * az));
                    write_slot(13, m, elem, pref * (mx * by * az));
                    write_slot(14, m, elem, pref * (mx * my * dab[2][kz][iz][jz]));
                    write_slot(15, m, elem, pref * (dbb[0][kx][ix][jx] * my * mz));
                    write_slot(16, m, elem, pref * (bx * by * mz));
                    write_slot(17, m, elem, pref * (bx * my * bz));
                    write_slot(18, m, elem, pref * (mx * dbb[1][ky][iy][jy] * mz));
                    write_slot(19, m, elem, pref * (mx * by * bz));
                    write_slot(20, m, elem, pref * (mx * my * dbb[2][kz][iz][jz]));
                }
            }
        }
    }
}

template <int DerivOrder, int MaxDim>
void compute_multipoles_impl(
    int la, int lb, int na, int nb, std::size_t block,
    int order, int nmom,
    int npairs,
    const double* __restrict__ alpha_raw,
    const double* __restrict__ beta_raw,
    const double* __restrict__ cacb_raw,
    const double ab[3], double ab2,
    const double bo[3],
    double* out, std::size_t stride)
{
    constexpr int kNDeriv = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 6 : 21);
    const int nsets = kNDeriv * nmom;

    if (npairs == 1) {
        const double va = alpha_raw[0];
        const double vb = beta_raw[0];
        const double inv_z = 1.0 / (va + vb);
        const double scale =
            (ab2 == 0.0) ? cacb_raw[0] : (cacb_raw[0] * fast_exp_scalar(-va * vb * inv_z * ab2));
        if (scale == 0.0) {
            for (int s = 0; s < nsets; ++s) {
                std::fill_n(out + static_cast<std::size_t>(s) * stride, block, 0.0);
            }
            return;
        }
        const double x = kPi * inv_z;
        const double pref = (x * std::sqrt(x)) * scale;
        const double sigma = 0.5 * inv_z;
        const double wa = -vb * inv_z;
        const double wb = va * inv_z;
        const double pa[3] = {wa * ab[0], wa * ab[1], wa * ab[2]};
        const double pb[3] = {wb * ab[0], wb * ab[1], wb * ab[2]};
        eval_multipoles_batch_dim<DerivOrder, MaxDim, /*Overwrite=*/true, double>(
            la, lb, na, nb, order, nmom, pref, sigma, va, vb, pa, pb, bo, out, stride);
        return;
    }

    auto run_chunk = [&]<SimdReal Val>(
                         Val va, Val vb, Val vc, Val* __restrict__ acc_buf) noexcept {
        const Val inv_z = Val(1.0) / (va + vb);
        const Val scale = (ab2 == 0.0) ? vc : (vc * simd_exp((va * vb) * inv_z * Val(-ab2)));
        const Val x = Val(kPi) * inv_z;
        const Val pref = (x * simd_sqrt(x)) * scale;
        const Val sigma = Val(0.5) * inv_z;
        const Val wa = -vb * inv_z;
        const Val wb = va * inv_z;
        const Val pa[3] = {wa * Val(ab[0]), wa * Val(ab[1]), wa * Val(ab[2])};
        const Val pb[3] = {wb * Val(ab[0]), wb * Val(ab[1]), wb * Val(ab[2])};
        eval_multipoles_batch_dim<DerivOrder, MaxDim, /*Overwrite=*/false, Val>(
            la, lb, na, nb, order, nmom, pref, sigma, va, vb, pa, pb, bo, acc_buf, block);
    };

    const std::size_t total_acc = static_cast<std::size_t>(nsets) * block;
    constexpr std::size_t kStackCap = (DerivOrder == 0 && MaxDim <= 1) ? (35u * 9u) : 1u;
    alignas(64) Simd stack_acc4[kStackCap];
    alignas(64) Vec8d stack_acc8[kStackCap];
    Simd* acc4 = stack_acc4;
    Vec8d* acc8 = stack_acc8;
    if (!(DerivOrder == 0 && MaxDim <= 1 && total_acc <= kStackCap)) {
        OvlpKinScratch& scr = ovlp_kin_scratch();
        if (scr.mult_acc_simd.size() < total_acc) scr.mult_acc_simd.resize(total_acc);
        acc4 = scr.mult_acc_simd.data();
        if (npairs >= 8) {
            if (scr.mult_acc_simd8.size() < total_acc) scr.mult_acc_simd8.resize(total_acc);
            acc8 = scr.mult_acc_simd8.data();
        }
    }

    for (std::size_t k = 0; k < total_acc; ++k) acc4[k] = Simd(0.0);

    int p0 = 0;
    if (npairs >= 8) {
        for (std::size_t k = 0; k < total_acc; ++k) acc8[k] = Vec8d(0.0);
        for (; p0 + 8 <= npairs; p0 += 8) {
            run_chunk(
                Vec8d::loadu(alpha_raw + p0),
                Vec8d::loadu(beta_raw + p0),
                Vec8d::loadu(cacb_raw + p0),
                acc8);
        }
        for (std::size_t k = 0; k < total_acc; ++k) {
            acc4[k] += acc8[k].lo() + acc8[k].hi();
        }
    }

    for (; p0 + 4 <= npairs; p0 += 4) {
        run_chunk(
            Vec4d::loadu(alpha_raw + p0),
            Vec4d::loadu(beta_raw + p0),
            Vec4d::loadu(cacb_raw + p0),
            acc4);
    }

    const int rem = npairs - p0;
    if (rem > 0) {
        alignas(32) double a_tail[4], b_tail[4], c_tail[4];
        for (int l = 0; l < 4; ++l) {
            const int src_i = p0 + (l < rem ? l : 0);
            a_tail[l] = alpha_raw[src_i];
            b_tail[l] = beta_raw[src_i];
            c_tail[l] = (l < rem) ? cacb_raw[src_i] : 0.0;
        }
        run_chunk(Vec4d::load(a_tail), Vec4d::load(b_tail), Vec4d::load(c_tail), acc4);
    }

    for (int s = 0; s < nsets; ++s) {
        double* __restrict__ dst = out + static_cast<std::size_t>(s) * stride;
        const Simd* __restrict__ src = acc4 + static_cast<std::size_t>(s) * block;
        std::size_t k = 0;
        for (; k + 4 <= block; k += 4) {
            hsum4(src[k + 0], src[k + 1], src[k + 2], src[k + 3]).storeu(dst + k);
        }
        for (; k < block; ++k) dst[k] = hsum(src[k]);
    }
}

template <int DerivOrder>
void compute_multipoles_unified(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    std::size_t stride,
    bool apply_norm)
{
    validate_shell(a);
    validate_shell(b);
    if (order < 0 || order > kMaxMultipoleOrder) {
        throw std::invalid_argument("md_1e: multipole order out of range (max 4)");
    }
    if constexpr (DerivOrder > 0) {
        if (a.l + DerivOrder > kMaxAngularMomentum || b.l + DerivOrder > kMaxAngularMomentum) {
            throw am_limit_exceeded(
                "md_1e: multipole derivative exceeds supported angular momentum");
        }
    }

    constexpr int kNDeriv = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 6 : 21);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t block = static_cast<std::size_t>(na) * nb;
    const int nmom = num_multipoles(order);
    const int nsets = kNDeriv * nmom;

    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();
    const std::size_t max_pairs = nprim_a * nprim_b;

    alignas(64) double alpha_stk[64];
    alignas(64) double beta_stk[64];
    alignas(64) double cacb_stk[64];
    std::vector<double> heap_raw;
    double* alpha_raw = alpha_stk;
    double* beta_raw = beta_stk;
    double* cacb_raw = cacb_stk;
    if (max_pairs > 64) [[unlikely]] {
        heap_raw.resize(3 * max_pairs);
        alpha_raw = heap_raw.data();
        beta_raw = alpha_raw + max_pairs;
        cacb_raw = beta_raw + max_pairs;
    }

    int npairs = 0;
    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double ca = a.primitives[ipa].coefficient;
        if (ca == 0.0) continue;
        const double alpha = a.primitives[ipa].exponent;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b.primitives[ipb].coefficient;
            if (cb == 0.0) continue;
            alpha_raw[npairs] = alpha;
            beta_raw[npairs] = b.primitives[ipb].exponent;
            cacb_raw[npairs] = ca * cb;
            ++npairs;
        }
    }

    if (npairs == 0) {
        for (int s = 0; s < nsets; ++s) {
            std::fill_n(out + static_cast<std::size_t>(s) * stride, block, 0.0);
        }
        return;
    }

    const double ab[3] = {
        a.center[0] - b.center[0],
        a.center[1] - b.center[1],
        a.center[2] - b.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const double bo[3] = {
        b.center[0] - origin[0],
        b.center[1] - origin[1],
        b.center[2] - origin[2],
    };

    if (a.l == 0 && b.l == 0) {
        compute_multipoles_impl<DerivOrder, 0>(
            0, 0, 1, 1, 1, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, bo, out,
            stride);
        return;
    }
    if (a.l <= 1 && b.l <= 1) {
        compute_multipoles_impl<DerivOrder, 1>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride);
        return;
    }
    if (a.l <= 2 && b.l <= 2) {
        compute_multipoles_impl<DerivOrder, 2>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride);
    } else {
        compute_multipoles_impl<DerivOrder, kMaxAngularMomentum>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride);
    }

    if (apply_norm) {
        for (int s = 0; s < nsets; ++s) {
            apply_component_normalization(a.l, b.l, out + static_cast<std::size_t>(s) * stride);
        }
    }
}

void compute_multipoles(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    std::size_t stride,
    bool apply_norm)
{
    compute_multipoles_unified<0>(a, b, origin, order, out, stride, apply_norm);
}

void compute_multipoles_deriv1(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    bool apply_norm)
{
    const std::size_t set =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    compute_multipoles_unified<1>(a, b, origin, order, out, set, apply_norm);
}

void compute_multipoles_deriv2(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    bool apply_norm)
{
    const std::size_t set =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    compute_multipoles_unified<2>(a, b, origin, order, out, set, apply_norm);
}

}  // namespace libaoint::engine::md_1e
