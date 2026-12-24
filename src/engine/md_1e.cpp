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
#include "translational_invariance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libaoint::engine::md_1e {

namespace {

using detail::apply_component_normalization;
using detail::kMaxAngularMomentum;
using detail::validate_shell;

constexpr int kMaxPairCartSize =
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2) *
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2);  // 784

struct OvlpKinScratch {
    std::array<std::array<Simd, kMaxPairCartSize>, 6> pair_acc_simd;
    std::array<std::array<Vec8d, kMaxPairCartSize>, 6> pair_acc_simd8;
};

OvlpKinScratch& ovlp_kin_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1e, OvlpKinScratch>();
}

template <std::size_t InlinePairs>
inline int flatten_primitive_pairs(
    const Shell& a,
    const Shell& b,
    SmallScratchBuffer<double, 3u * InlinePairs>& buf,
    ScratchArena& arena,
    double*& alpha_raw,
    double*& beta_raw,
    double*& cacb_raw)
{
    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();
    if (nprim_a != 0 &&
        (nprim_b > (std::numeric_limits<std::size_t>::max() / 3u) / nprim_a ||
         nprim_a * nprim_b > static_cast<std::size_t>(std::numeric_limits<int>::max()))) {
        throw std::overflow_error("md_1e: primitive pair count overflow");
    }
    const std::size_t max_pairs = nprim_a * nprim_b;
    buf.resize(3u * max_pairs, arena);
    alpha_raw = buf.data();
    beta_raw = alpha_raw + max_pairs;
    cacb_raw = beta_raw + max_pairs;

    int npairs = 0;
    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double ca = a.primitives[ipa].coefficient;
        if (ca == 0.0) continue;
        const double alpha = a.primitives[ipa].exponent;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b.primitives[ipb].coefficient;
            if (cb == 0.0) continue;
            const double beta = b.primitives[ipb].exponent;
            const double cacb = ca * cb;
            if (!std::isfinite(alpha + beta) || !std::isfinite(cacb)) {
                throw std::invalid_argument("md_1e: primitive pair overflowed");
            }
            alpha_raw[npairs] = alpha;
            beta_raw[npairs] = beta;
            cacb_raw[npairs] = cacb;
            ++npairs;
        }
    }
    return npairs;
}

struct Unused1eTable {};

template <class Val, std::size_t N>
inline void transpose_square_1d_table(
    int la, int lb,
    const Val (&src)[N][N],
    Val (&dst)[N][N]) noexcept
{
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            dst[i][j] = src[j][i];
        }
    }
}

template <bool IsKinetic, int DerivOrder, int MaxDim, class Val>
struct OvlpKinWork {
    using Table = Val[MaxDim + 1][MaxDim + 1];
    Table S0[3];
    std::conditional_t<(DerivOrder >= 1), Table, Unused1eTable> S1[3];
    std::conditional_t<(DerivOrder >= 2), Table, Unused1eTable> S2[3];
    std::conditional_t<IsKinetic, Table, Unused1eTable> D0[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Table, Unused1eTable> D1[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Table, Unused1eTable> D2[3];
    Table tS0;
    std::conditional_t<(DerivOrder >= 1), Table, Unused1eTable> tS1;
    std::conditional_t<(DerivOrder >= 2), Table, Unused1eTable> tS2;
    std::conditional_t<IsKinetic, Table, Unused1eTable> tD0;
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Table, Unused1eTable> tD1;
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Table, Unused1eTable> tD2;
    OvlpKin1dEScratch<IsKinetic, DerivOrder, MaxDim, Val> e1d;
};

template <bool IsKinetic, int DerivOrder, int MaxDim, class Val>
inline void eval_ovlp_kin_batch_dim(
    int la, int lb, int na, int nb, int X,
    Val pref, Val sigma, Val alpha, Val beta,
    const Val pa[3], const Val pb[3],
    Val* const dst_sets[],
    OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Val>* arena_work) noexcept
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

    const Val two_sigma = Val(2.0) * sigma;
    const Val wa_pos = alpha * two_sigma;
    const Val wb_pos = beta * two_sigma;
    const Val two_mu = (Val(2.0) * alpha) * wb_pos;

    constexpr bool kUseArenaWork = (MaxDim > 2 || DerivOrder >= 1);
    auto run_with_work = [&](OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Val>& work) noexcept {
        for (int ax = 0; ax < 3; ++ax) {
            const Val ga = (Val(2.0) * alpha) * pa[ax];
            const Val gb = (Val(2.0) * beta) * pb[ax];
            if (X == 0) {
                eval_ovlp_kin_1d_a_tables<IsKinetic, DerivOrder, MaxDim, Val, Unused1eTable>(
                    la, lb, sigma, pa[ax], pb[ax], wa_pos, wb_pos, ga, gb, two_mu,
                    work.e1d,
                    work.S0[ax], work.S1[ax], work.S2[ax], work.D0[ax], work.D1[ax], work.D2[ax]);
            } else {
                eval_ovlp_kin_1d_a_tables<IsKinetic, DerivOrder, MaxDim, Val, Unused1eTable>(
                    lb, la, sigma, pb[ax], pa[ax], wb_pos, wa_pos, gb, ga, two_mu,
                    work.e1d,
                    work.tS0, work.tS1, work.tS2, work.tD0, work.tD1, work.tD2);
                transpose_square_1d_table(la, lb, work.tS0, work.S0[ax]);
                if constexpr (DerivOrder >= 1) {
                    transpose_square_1d_table(la, lb, work.tS1, work.S1[ax]);
                }
                if constexpr (DerivOrder >= 2) {
                    transpose_square_1d_table(la, lb, work.tS2, work.S2[ax]);
                }
                if constexpr (IsKinetic) {
                    transpose_square_1d_table(la, lb, work.tD0, work.D0[ax]);
                    if constexpr (DerivOrder >= 1) {
                        transpose_square_1d_table(la, lb, work.tD1, work.D1[ax]);
                    }
                    if constexpr (DerivOrder >= 2) {
                        transpose_square_1d_table(la, lb, work.tD2, work.D2[ax]);
                    }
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

                const Val sx0 = work.S0[0][ix][jx];
                const Val sy0 = work.S0[1][iy][jy];
                const Val sz0 = work.S0[2][iz][jz];

                if constexpr (!IsKinetic) {
                    if constexpr (DerivOrder == 0) {
                        dst_sets[0][idx] += pref * (sx0 * sy0 * sz0);
                    } else if constexpr (DerivOrder == 1) {
                        const Val sx1 = work.S1[0][ix][jx];
                        const Val sy1 = work.S1[1][iy][jy];
                        const Val sz1 = work.S1[2][iz][jz];
                        dst_sets[0][idx] += pref * (sx1 * sy0 * sz0);
                        dst_sets[1][idx] += pref * (sx0 * sy1 * sz0);
                        dst_sets[2][idx] += pref * (sx0 * sy0 * sz1);
                    } else {
                        const Val sx1 = work.S1[0][ix][jx];
                        const Val sy1 = work.S1[1][iy][jy];
                        const Val sz1 = work.S1[2][iz][jz];
                        const Val sx2 = work.S2[0][ix][jx];
                        const Val sy2 = work.S2[1][iy][jy];
                        const Val sz2 = work.S2[2][iz][jz];
                        dst_sets[0][idx] += pref * (sx2 * sy0 * sz0);
                        dst_sets[1][idx] += pref * (sx1 * sy1 * sz0);
                        dst_sets[2][idx] += pref * (sx1 * sy0 * sz1);
                        dst_sets[3][idx] += pref * (sx0 * sy2 * sz0);
                        dst_sets[4][idx] += pref * (sx0 * sy1 * sz1);
                        dst_sets[5][idx] += pref * (sx0 * sy0 * sz2);
                    }
                } else {
                    const Val dx0 = work.D0[0][ix][jx];
                    const Val dy0 = work.D0[1][iy][jy];
                    const Val dz0 = work.D0[2][iz][jz];
                    if constexpr (DerivOrder == 0) {
                        dst_sets[0][idx] +=
                            pref * (dx0 * sy0 * sz0 + sx0 * dy0 * sz0 + sx0 * sy0 * dz0);
                    } else if constexpr (DerivOrder == 1) {
                        const Val sx1 = work.S1[0][ix][jx];
                        const Val sy1 = work.S1[1][iy][jy];
                        const Val sz1 = work.S1[2][iz][jz];
                        const Val dx1 = work.D1[0][ix][jx];
                        const Val dy1 = work.D1[1][iy][jy];
                        const Val dz1 = work.D1[2][iz][jz];
                        dst_sets[0][idx] +=
                            pref * (dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0));
                        dst_sets[1][idx] +=
                            pref * (dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0));
                        dst_sets[2][idx] +=
                            pref * (dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0));
                    } else {
                        const Val sx1 = work.S1[0][ix][jx];
                        const Val sy1 = work.S1[1][iy][jy];
                        const Val sz1 = work.S1[2][iz][jz];
                        const Val sx2 = work.S2[0][ix][jx];
                        const Val sy2 = work.S2[1][iy][jy];
                        const Val sz2 = work.S2[2][iz][jz];
                        const Val dx1 = work.D1[0][ix][jx];
                        const Val dy1 = work.D1[1][iy][jy];
                        const Val dz1 = work.D1[2][iz][jz];
                        const Val dx2 = work.D2[0][ix][jx];
                        const Val dy2 = work.D2[1][iy][jy];
                        const Val dz2 = work.D2[2][iz][jz];
                        dst_sets[0][idx] +=
                            pref * (dx2 * sy0 * sz0 + sx2 * (dy0 * sz0 + sy0 * dz0));
                        dst_sets[1][idx] +=
                            pref * (dx1 * sy1 * sz0 + sx1 * dy1 * sz0 + sx1 * sy1 * dz0);
                        dst_sets[2][idx] +=
                            pref * (dx1 * sy0 * sz1 + sx1 * dy0 * sz1 + sx1 * sy0 * dz1);
                        dst_sets[3][idx] +=
                            pref * (dy2 * sx0 * sz0 + sy2 * (dx0 * sz0 + sx0 * dz0));
                        dst_sets[4][idx] +=
                            pref * (dx0 * sy1 * sz1 + sx0 * dy1 * sz1 + sx0 * sy1 * dz1);
                        dst_sets[5][idx] +=
                            pref * (dz2 * sx0 * sy0 + sz2 * (dx0 * sy0 + sx0 * dy0));
                    }
                }
            }
        }
    };

    if constexpr (kUseArenaWork) {
        run_with_work(*arena_work);
    } else {
        OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Val> stack_work;
        run_with_work(stack_work);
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
    double* (&primary_dst)[(DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 3 : 6)],
    ScratchArena& arena)
{
    constexpr int kPrimarySets = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 3 : 6);
    constexpr double kKinScale = IsKinetic ? 0.5 : 1.0;
    constexpr bool kUseArenaWork = (MaxDim > 2 || DerivOrder >= 1);

    auto eval_pair_chunk = [&]<class Val>(
                               Val va, Val vb, Val vc, Val* const dst[],
                               OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Val>* work) noexcept {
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
            a.l, b.l, na, nb, X, pref, sigma, va, vb, pa_v, pb_v, dst, work);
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

    auto eval_scalar_one = [&](int idx) {
        ScratchArenaScope work1_scope;
        OvlpKinWork<IsKinetic, DerivOrder, MaxDim, double>* work1 = nullptr;
        if constexpr (kUseArenaWork) {
            work1 = work1_scope.arena().alloc_uninit<
                OvlpKinWork<IsKinetic, DerivOrder, MaxDim, double>>(1u);
        }
        eval_pair_chunk(alpha_raw[idx], beta_raw[idx], cacb_raw[idx], primary_dst, work1);
    };

    if (npairs == 1) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            std::fill_n(primary_dst[b_idx], set, 0.0);
        }
        eval_scalar_one(0);
        return;
    }

    constexpr std::size_t kStackAccCap = (MaxDim <= 2 && DerivOrder <= 1) ? 36u : 1u;
    alignas(64) Vec4d stack_acc4[kPrimarySets][kStackAccCap];
    alignas(64) Vec8d stack_acc8[kPrimarySets][kStackAccCap];
    const bool use_stack = (MaxDim <= 2 && DerivOrder <= 1 && set <= kStackAccCap);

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
        const auto mark8 = arena.mark();
        OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Vec8d>* work8 = nullptr;
        if constexpr (kUseArenaWork) {
            work8 = arena.alloc_uninit<OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Vec8d>>(1u);
        }
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            for (std::size_t k = 0; k < set; ++k) simd8_dst[b_idx][k] = Vec8d(0.0);
        }
        for (; p0 + 8 <= npairs; p0 += 8) {
            eval_pair_chunk(
                Vec8d::loadu(alpha_raw + p0),
                Vec8d::loadu(beta_raw + p0),
                Vec8d::loadu(cacb_raw + p0),
                simd8_dst,
                work8);
        }
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            for (std::size_t k = 0; k < set; ++k) {
                simd_dst[b_idx][k] += simd8_dst[b_idx][k].lo() + simd8_dst[b_idx][k].hi();
            }
        }
        arena.rewind(mark8);
    }

    if (p0 + 2 <= npairs) {
        const auto mark4 = arena.mark();
        OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Vec4d>* work4 = nullptr;
        if constexpr (kUseArenaWork) {
            work4 = arena.alloc_uninit<OvlpKinWork<IsKinetic, DerivOrder, MaxDim, Vec4d>>(1u);
        }
        for (; p0 + 4 <= npairs; p0 += 4) {
            eval_pair_chunk(
                Vec4d::loadu(alpha_raw + p0),
                Vec4d::loadu(beta_raw + p0),
                Vec4d::loadu(cacb_raw + p0),
                simd_dst,
                work4);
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
            eval_pair_chunk(
                Vec4d::load(a_tail), Vec4d::load(b_tail), Vec4d::load(c_tail), simd_dst, work4);
            p0 = npairs;
        }
        arena.rewind(mark4);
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
void compute_ovlp_kin_unified(const Shell& a, const Shell& b, double* out, bool apply_norm)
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

    ScratchArenaScope arena_scope;
    SmallScratchBuffer<double, 192u> prim_buf;
    double* alpha_raw = nullptr;
    double* beta_raw = nullptr;
    double* cacb_raw = nullptr;
    const int npairs = flatten_primitive_pairs<64u>(
        a, b, prim_buf, arena_scope.arena(), alpha_raw, beta_raw, cacb_raw);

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
            a, b, na, nb, set, X, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, primary_dst,
            arena_scope.arena());
    } else {
        compute_ovlp_kin_impl<IsKinetic, DerivOrder, kMaxAngularMomentum>(
            a, b, na, nb, set, X, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, primary_dst,
            arena_scope.arena());
    }

    if (apply_norm) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            apply_component_normalization(a.l, b.l, primary_dst[b_idx]);
        }
    }

    if constexpr (DerivOrder == 1) {
        ti::recover_2center_1e_d1(X, set, out);
    } else if constexpr (DerivOrder == 2) {
        ti::recover_2center_1e_d2_from_aa(set, out);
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

template <int DerivOrder, int MaxDim, SimdReal Val>
struct MultipoleWork {
    static constexpr int kRows = MaxDim + 1;
    static constexpr int kCols = MaxDim + kMaxMultipoleOrder + 1;
    static constexpr int kSJ = 2 * MaxDim + kMaxMultipoleOrder + 3;
    static constexpr int kSI = kCols * kSJ;
    static constexpr int kEBufSz = kRows * kSI;
    using MomTable = Val[kRows][kCols];

    MomTable mom[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 1), MomTable, Unused1eTable> da[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 1), MomTable, Unused1eTable> db[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), MomTable, Unused1eTable> daa[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), MomTable, Unused1eTable> dbb[3][kMaxMultipoleOrder + 1];
    std::conditional_t<(DerivOrder >= 2), MomTable, Unused1eTable> dab[3][kMaxMultipoleOrder + 1];

    Val E0[kEBufSz];
    std::conditional_t<(DerivOrder >= 1), Val[kEBufSz], Unused1eTable> EA;
    std::conditional_t<(DerivOrder >= 1), Val[kEBufSz], Unused1eTable> EB;
    std::conditional_t<(DerivOrder >= 2), Val[kEBufSz], Unused1eTable> EAA;
    std::conditional_t<(DerivOrder >= 2), Val[kEBufSz], Unused1eTable> EBB;
    std::conditional_t<(DerivOrder >= 2), Val[kEBufSz], Unused1eTable> EAB;
};

template <int DerivOrder, int MaxDim, bool Overwrite, SimdReal Val>
inline void eval_multipoles_batch_dim(
    int la, int lb, int na, int nb, int order, int nmom,
    Val pref, Val sigma, Val alpha, Val beta,
    const Val pa[3], const Val pb[3],
    const double bo[3],
    Val* __restrict__ dst_base,
    std::size_t dst_stride,
    MultipoleWork<DerivOrder, MaxDim, Val>* arena_work) noexcept
{
    using Work = MultipoleWork<DerivOrder, MaxDim, Val>;
    constexpr int kSJ = Work::kSJ;
    constexpr int kSI = Work::kSI;
    constexpr bool kUseArenaWork = (MaxDim > 1 || DerivOrder >= 1);

    const int la_eff = (MaxDim == 0) ? 0 : la;
    const int lb_eff = (MaxDim == 0) ? 0 : lb;
    const int jmax0 = lb_eff + order;
    const Val two_sigma = Val(2.0) * sigma;
    const Val wa_pos = alpha * two_sigma;
    const Val wb_pos = beta * two_sigma;
    const Val two_mu = (Val(2.0) * alpha) * wb_pos;

    auto run_with_work = [&](Work& work) noexcept {
        for (int axis = 0; axis < 3; ++axis) {
            const Val ga = (Val(2.0) * alpha) * pa[axis];
            const Val gb = (Val(2.0) * beta) * pb[axis];

            eval_hermite_e_1d(la_eff, jmax0, sigma, pa[axis], pb[axis], kSI, kSJ, work.E0);
            for (int i = 0; i <= la_eff; ++i) {
                for (int j = 0; j <= jmax0; ++j) {
                    work.mom[axis][0][i][j] = work.E0[i * kSI + j * kSJ];
                }
            }

            if constexpr (DerivOrder >= 1) {
                eval_hermite_e_deriv1_a_1d(
                    la_eff, jmax0, sigma, pa[axis], pb[axis], wa_pos, ga, kSI, work.E0, kSI, kSJ,
                    work.EA);
                eval_hermite_e_deriv1_b_1d(
                    la_eff, jmax0, sigma, pa[axis], pb[axis], wb_pos, gb, kSI, kSJ, work.E0, kSI,
                    kSJ, work.EB);
                for (int i = 0; i <= la_eff; ++i) {
                    for (int j = 0; j <= jmax0; ++j) {
                        work.da[axis][0][i][j] = work.EA[i * kSI + j * kSJ];
                        work.db[axis][0][i][j] = work.EB[i * kSI + j * kSJ];
                    }
                }

                if constexpr (DerivOrder >= 2) {
                    eval_hermite_e_deriv2_aa_1d(
                        la_eff, jmax0, sigma, pa[axis], pb[axis], wa_pos, ga, two_mu,
                        kSI, work.EA, kSI, kSJ, work.EAA);
                    eval_hermite_e_deriv2_bb_1d(
                        la_eff, jmax0, sigma, pa[axis], pb[axis], wb_pos, gb, two_mu,
                        kSI, kSJ, work.EB, kSI, kSJ, work.EBB);
                    eval_hermite_e_mixed_ab_1d(
                        la_eff, jmax0, sigma, pa[axis], pb[axis], wa_pos, wb_pos, ga, two_mu,
                        kSI, kSJ, work.EA, kSI, work.EB, kSI, kSJ, work.EAB);
                    for (int i = 0; i <= la_eff; ++i) {
                        for (int j = 0; j <= jmax0; ++j) {
                            work.daa[axis][0][i][j] = work.EAA[i * kSI + j * kSJ];
                            work.dbb[axis][0][i][j] = work.EBB[i * kSI + j * kSJ];
                            work.dab[axis][0][i][j] = work.EAB[i * kSI + j * kSJ];
                        }
                    }
                }
            }

            const Val vbo(bo[axis]);
            for (int n = 1; n <= order; ++n) {
                const int jlim = jmax0 - n;
                for (int i = 0; i <= la_eff; ++i) {
                    for (int j = 0; j <= jlim; ++j) {
                        work.mom[axis][n][i][j] = simd_fmadd(
                            vbo, work.mom[axis][n - 1][i][j], work.mom[axis][n - 1][i][j + 1]);
                        if constexpr (DerivOrder >= 1) {
                            work.da[axis][n][i][j] = simd_fmadd(
                                vbo, work.da[axis][n - 1][i][j], work.da[axis][n - 1][i][j + 1]);
                            work.db[axis][n][i][j] = simd_fmadd(
                                vbo, work.db[axis][n - 1][i][j],
                                work.db[axis][n - 1][i][j + 1] + work.mom[axis][n - 1][i][j]);
                        }
                        if constexpr (DerivOrder >= 2) {
                            work.daa[axis][n][i][j] = simd_fmadd(
                                vbo, work.daa[axis][n - 1][i][j], work.daa[axis][n - 1][i][j + 1]);
                            work.dbb[axis][n][i][j] = simd_fmadd(
                                vbo, work.dbb[axis][n - 1][i][j],
                                work.dbb[axis][n - 1][i][j + 1] +
                                    Val(2.0) * work.db[axis][n - 1][i][j]);
                            work.dab[axis][n][i][j] = simd_fmadd(
                                vbo, work.dab[axis][n - 1][i][j],
                                work.dab[axis][n - 1][i][j + 1] + work.da[axis][n - 1][i][j]);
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

                    const Val mx = work.mom[0][kx][ix][jx];
                    const Val my = work.mom[1][ky][iy][jy];
                    const Val mz = work.mom[2][kz][iz][jz];

                    if constexpr (DerivOrder == 0) {
                        write_slot(0, m, elem, pref * (mx * my * mz));
                    } else if constexpr (DerivOrder == 1) {
                        const Val ax = work.da[0][kx][ix][jx];
                        const Val ay = work.da[1][ky][iy][jy];
                        const Val az = work.da[2][kz][iz][jz];
                        const Val bx = work.db[0][kx][ix][jx];
                        const Val by = work.db[1][ky][iy][jy];
                        const Val bz = work.db[2][kz][iz][jz];
                        write_slot(0, m, elem, pref * (ax * my * mz));
                        write_slot(1, m, elem, pref * (mx * ay * mz));
                        write_slot(2, m, elem, pref * (mx * my * az));
                        write_slot(3, m, elem, pref * (bx * my * mz));
                        write_slot(4, m, elem, pref * (mx * by * mz));
                        write_slot(5, m, elem, pref * (mx * my * bz));
                    } else {
                        const Val ax = work.da[0][kx][ix][jx];
                        const Val ay = work.da[1][ky][iy][jy];
                        const Val az = work.da[2][kz][iz][jz];
                        const Val bx = work.db[0][kx][ix][jx];
                        const Val by = work.db[1][ky][iy][jy];
                        const Val bz = work.db[2][kz][iz][jz];
                        write_slot(0,  m, elem, pref * (work.daa[0][kx][ix][jx] * my * mz));
                        write_slot(1,  m, elem, pref * (ax * ay * mz));
                        write_slot(2,  m, elem, pref * (ax * my * az));
                        write_slot(3,  m, elem, pref * (work.dab[0][kx][ix][jx] * my * mz));
                        write_slot(4,  m, elem, pref * (ax * by * mz));
                        write_slot(5,  m, elem, pref * (ax * my * bz));
                        write_slot(6,  m, elem, pref * (mx * work.daa[1][ky][iy][jy] * mz));
                        write_slot(7,  m, elem, pref * (mx * ay * az));
                        write_slot(8,  m, elem, pref * (bx * ay * mz));
                        write_slot(9,  m, elem, pref * (mx * work.dab[1][ky][iy][jy] * mz));
                        write_slot(10, m, elem, pref * (mx * ay * bz));
                        write_slot(11, m, elem, pref * (mx * my * work.daa[2][kz][iz][jz]));
                        write_slot(12, m, elem, pref * (bx * my * az));
                        write_slot(13, m, elem, pref * (mx * by * az));
                        write_slot(14, m, elem, pref * (mx * my * work.dab[2][kz][iz][jz]));
                        write_slot(15, m, elem, pref * (work.dbb[0][kx][ix][jx] * my * mz));
                        write_slot(16, m, elem, pref * (bx * by * mz));
                        write_slot(17, m, elem, pref * (bx * my * bz));
                        write_slot(18, m, elem, pref * (mx * work.dbb[1][ky][iy][jy] * mz));
                        write_slot(19, m, elem, pref * (mx * by * bz));
                        write_slot(20, m, elem, pref * (mx * my * work.dbb[2][kz][iz][jz]));
                    }
                }
            }
        }
    };

    if constexpr (kUseArenaWork) {
        run_with_work(*arena_work);
    } else {
        Work stack_work;
        run_with_work(stack_work);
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
    double* out, std::size_t stride,
    ScratchArena& arena)
{
    constexpr int kNDeriv = (DerivOrder == 0) ? 1 : (DerivOrder == 1 ? 6 : 21);
    const int nsets = kNDeriv * nmom;
    constexpr bool kUseArenaWork = (MaxDim > 1 || DerivOrder >= 1);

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
        const auto mark1 = arena.mark();
        MultipoleWork<DerivOrder, MaxDim, double>* work1 = nullptr;
        if constexpr (kUseArenaWork) {
            work1 = arena.alloc_uninit<MultipoleWork<DerivOrder, MaxDim, double>>(1u);
        }
        eval_multipoles_batch_dim<DerivOrder, MaxDim, /*Overwrite=*/true, double>(
            la, lb, na, nb, order, nmom, pref, sigma, va, vb, pa, pb, bo, out, stride, work1);
        arena.rewind(mark1);
        return;
    }

    auto run_chunk = [&]<SimdReal Val>(
                         Val va, Val vb, Val vc, Val* __restrict__ acc_buf,
                         MultipoleWork<DerivOrder, MaxDim, Val>* work) noexcept {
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
            la, lb, na, nb, order, nmom, pref, sigma, va, vb, pa, pb, bo, acc_buf, block, work);
    };

    const std::size_t total_acc = static_cast<std::size_t>(nsets) * block;
    constexpr std::size_t kInlineAcc = (DerivOrder == 0 && MaxDim <= 1) ? (35u * 9u) : 1u;
    const auto mark_acc = arena.mark();
    SmallScratchBuffer<Simd, kInlineAcc> acc4_buf(total_acc, arena);
    SmallScratchBuffer<Vec8d, kInlineAcc> acc8_buf(npairs >= 8 ? total_acc : 0u, arena);
    Simd* const acc4 = acc4_buf.data();
    Vec8d* const acc8 = acc8_buf.data();

    for (std::size_t k = 0; k < total_acc; ++k) acc4[k] = Simd(0.0);

    int p0 = 0;
    if (npairs >= 8) {
        const auto mark8 = arena.mark();
        MultipoleWork<DerivOrder, MaxDim, Vec8d>* work8 = nullptr;
        if constexpr (kUseArenaWork) {
            work8 = arena.alloc_uninit<MultipoleWork<DerivOrder, MaxDim, Vec8d>>(1u);
        }
        for (std::size_t k = 0; k < total_acc; ++k) acc8[k] = Vec8d(0.0);
        for (; p0 + 8 <= npairs; p0 += 8) {
            run_chunk(
                Vec8d::loadu(alpha_raw + p0),
                Vec8d::loadu(beta_raw + p0),
                Vec8d::loadu(cacb_raw + p0),
                acc8,
                work8);
        }
        for (std::size_t k = 0; k < total_acc; ++k) {
            acc4[k] += acc8[k].lo() + acc8[k].hi();
        }
        arena.rewind(mark8);
    }

    if (p0 < npairs) {
        const auto mark4 = arena.mark();
        MultipoleWork<DerivOrder, MaxDim, Vec4d>* work4 = nullptr;
        if constexpr (kUseArenaWork) {
            work4 = arena.alloc_uninit<MultipoleWork<DerivOrder, MaxDim, Vec4d>>(1u);
        }
        for (; p0 + 4 <= npairs; p0 += 4) {
            run_chunk(
                Vec4d::loadu(alpha_raw + p0),
                Vec4d::loadu(beta_raw + p0),
                Vec4d::loadu(cacb_raw + p0),
                acc4,
                work4);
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
            run_chunk(Vec4d::load(a_tail), Vec4d::load(b_tail), Vec4d::load(c_tail), acc4, work4);
        }
        arena.rewind(mark4);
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
    arena.rewind(mark_acc);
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

    ScratchArenaScope arena_scope;
    SmallScratchBuffer<double, 192u> prim_buf;
    double* alpha_raw = nullptr;
    double* beta_raw = nullptr;
    double* cacb_raw = nullptr;
    const int npairs = flatten_primitive_pairs<64u>(
        a, b, prim_buf, arena_scope.arena(), alpha_raw, beta_raw, cacb_raw);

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

    constexpr int kHighMaxDim = kMaxAngularMomentum - DerivOrder;
    if (a.l == 0 && b.l == 0) {
        compute_multipoles_impl<DerivOrder, 0>(
            0, 0, 1, 1, 1, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2, bo, out,
            stride, arena_scope.arena());
        return;
    }
    if (a.l <= 1 && b.l <= 1) {
        compute_multipoles_impl<DerivOrder, 1>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride, arena_scope.arena());
        return;
    }
    if (a.l <= 2 && b.l <= 2) {
        compute_multipoles_impl<DerivOrder, 2>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride, arena_scope.arena());
    } else {
        compute_multipoles_impl<DerivOrder, kHighMaxDim>(
            a.l, b.l, na, nb, block, order, nmom, npairs, alpha_raw, beta_raw, cacb_raw, ab, ab2,
            bo, out, stride, arena_scope.arena());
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
