// SPDX-License-Identifier: Apache-2.0
//
// Direct Rys coordinate frames, primitive-pair preparation, pre-normalized
// RSH / general-kernel Rys root & weight builders, and shared 8/4/1-ket SIMD
// group packers and dispatch helpers.

#pragma once

#include "boys_exact_simd.hpp"
#include "engine_scratch.hpp"
#include "engine_types.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "simd.hpp"
#include "simd512.hpp"
#include "two_body_core.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace libaoint::engine::detail {

template <class Fn>
inline decltype(auto) dispatch_bool_pair(bool b0, bool b1, Fn&& fn)
{
    if (b0) {
        if (b1) return fn(std::true_type{}, std::true_type{});
        return fn(std::true_type{}, std::false_type{});
    }
    if (b1) return fn(std::false_type{}, std::true_type{});
    return fn(std::false_type{}, std::false_type{});
}

inline void rotate_point_to_ph(
    const PhRotation& ph,
    const double origin[3],
    const double point[3],
    double out[3]) noexcept
{
    const double dx = point[0] - origin[0];
    const double dy = point[1] - origin[1];
    const double dz = point[2] - origin[2];
    out[0] = ph.rot[0][0] * dx + ph.rot[0][1] * dy + ph.rot[0][2] * dz;
    out[1] = ph.rot[1][0] * dx + ph.rot[1][1] * dy + ph.rot[1][2] * dz;
    out[2] = ph.rot[2][0] * dx + ph.rot[2][1] * dy + ph.rot[2][2] * dz;
}

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_first[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    PhRotation ph{};
};

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
}

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    for (int k = 0; k < 3; ++k) frame.rotate_origin[k] = A[k];
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

struct DirectRysScratch {
    std::vector<DirectRysPreparedPair> bra;
    std::vector<DirectRysPreparedPair> ket;
    std::vector<Simd> axis_x;
    std::vector<Simd> axis_y;
    std::vector<Simd> axis_z;
    std::vector<Vec8d> axis_x8;
    std::vector<Vec8d> axis_y8;
    std::vector<Vec8d> axis_z8;
    std::vector<Simd> rep_v;
    std::vector<double> rep;
    std::vector<double> rotated;
    std::vector<double> batch_out;
    std::vector<double> cyl_k1;
    std::vector<double> cyl_k2;
    std::vector<double> cyl_rot_pure;
};

DirectRysScratch& direct_rys_scratch();

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double first_minus_second[3],
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    if (dst_pairs.size() < static_cast<std::size_t>(n_src_pairs)) {
        dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    }
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        const double inv_zeta = src.pair.inv_zeta;
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 * inv_zeta;
        dst.pref = src.coef * src.pair.exp_scale * inv_zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        const double w1 = src.ex1 * inv_zeta;
        const double w2 = src.ex2 * inv_zeta;
        for (int k = 0; k < 3; ++k) {
            dst.minus_first[k] = -w2 * first_minus_second[k];
            dst.minus_second[k] = w1 * first_minus_second[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-normalized RSH / general-kernel Rys quadrature root & weight builders.
// ---------------------------------------------------------------------------
struct RysOpConfig {
    const TwoBodyKernel* kernel = nullptr;
    NormalizedRshOp rsh{};

    static RysOpConfig from_quartet_config(const QuartetConfig& cfg) noexcept
    {
        RysOpConfig op{};
        op.kernel = cfg.kernel;
        if (cfg.kernel == nullptr) op.rsh = NormalizedRshOp::from_config(cfg);
        return op;
    }

    static RysOpConfig from_rsh(double full_scale, double erf_scale, double omega) noexcept
    {
        RysOpConfig op{};
        op.rsh = NormalizedRshOp::from_scales(full_scale, erf_scale, omega);
        return op;
    }
};

inline int fill_rys_rsh_roots(
    int nroots, double T, double rho, double base_pref,
    const NormalizedRshOp& rsh,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (rsh.has_full) {
        rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
        const double fp = rsh.full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
        const double lp = rsh.erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

inline bool is_1root_per_term_rys_kernel(const TwoBodyKernel* kernel) noexcept
{
    if (kernel == nullptr || kernel->terms.empty()) return false;
    for (const KernelTerm& term : kernel->terms) {
        if (term.coef == 0.0) continue;
        if (term.kind == KernelKind::gaussian) {
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return false;
        } else if (term.kind != KernelKind::delta) {
            return false;
        }
    }
    return true;
}

inline int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair = false) noexcept
{
    if (invalid_unit_pair || nroots <= 0 || nroots > rys::N_RYS_MAX) return -1;
    if (config.kernel == nullptr) {
        const NormalizedRshOp rsh = NormalizedRshOp::from_config(config);
        return (rsh.has_full ? nroots : 0) + (rsh.has_lr ? nroots : 0);
    }
    int total = 0;
    for (const KernelTerm& term : config.kernel->terms) {
        if (term.coef == 0.0) continue;
        switch (term.kind) {
        case KernelKind::coulomb:
            total += nroots;
            break;
        case KernelKind::erf_coulomb:
            if (std::isnan(term.param)) return -1;
            if (term.param * term.param > 0.0) total += nroots;
            break;
        case KernelKind::gaussian:
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return -1;
            total += 1;
            break;
        case KernelKind::delta:
            total += 1;
            break;
        case KernelKind::gaussian_coulomb:
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return -1;
            total += nroots;
            break;
        default:
            return -1;
        }
        if (total > 2 * rys::N_RYS_MAX) return -1;
    }
    return total;
}

inline int fill_rys_op_roots(
    int nroots, double T, double rho, double base_pref,
    const RysOpConfig& op,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    if (op.kernel == nullptr) [[likely]] {
        return fill_rys_rsh_roots(nroots, T, rho, base_pref, op.rsh, t2_out, prefW_out);
    }
    constexpr double kHalfSqrtPi = 0.886226925452758013649083741670572591399;
    int total = 0;
    for (const KernelTerm& term : op.kernel->terms) {
        const double c = term.coef;
        if (c == 0.0) continue;
        switch (term.kind) {
        case KernelKind::coulomb: {
            rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
            const double fp = c * base_pref;
            for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
            total += nroots;
            break;
        }
        case KernelKind::erf_coulomb: {
            const double w2 = term.param * term.param;
            if (!(w2 > 0.0)) break;
            const double sign = (term.param < 0.0) ? -c : c;
            if (!std::isfinite(w2)) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double fp = sign * base_pref;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
                total += nroots;
                break;
            }
            const double theta2 = w2 / (w2 + rho);
            rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
            const double lp = sign * std::sqrt(theta2) * base_pref;
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] *= theta2;
                prefW_out[total + r] *= lp;
            }
            total += nroots;
            break;
        }
        case KernelKind::gaussian: {
            if (term.param == 0.0) {
                t2_out[total] = 0.0;
                prefW_out[total] = base_pref * (c * kHalfSqrtPi / std::sqrt(rho));
                total += 1;
                break;
            }
            const double sum = rho + term.param;
            const double inv_sum = 1.0 / sum;
            const double x = term.param * inv_sum;
            t2_out[total] = x;
            prefW_out[total] = base_pref * (c * kHalfSqrtPi * rho * inv_sum *
                                            std::sqrt(inv_sum) *
                                            fast_exp_scalar(-T * x));
            total += 1;
            break;
        }
        case KernelKind::delta: {
            t2_out[total] = 1.0;
            prefW_out[total] = base_pref * (c * rho * (0.5 / kPi) * fast_exp_scalar(-T));
            total += 1;
            break;
        }
        case KernelKind::gaussian_coulomb: {
            if (term.param == 0.0) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double gp = base_pref * c;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= gp;
                total += nroots;
                break;
            }
            const double sum = rho + term.param;
            const double inv_sum = 1.0 / sum;
            const double x = term.param * inv_sum;
            const double y = rho * inv_sum;
            rys::roots_weights(nroots, y * T, t2_out + total, prefW_out + total);
            const double gp = base_pref * (c * y * fast_exp_scalar(-T * x));
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] = x + y * t2_out[total + r];
                prefW_out[total + r] *= gp;
            }
            total += nroots;
            break;
        }
        default:
            break;
        }
    }
    return total;
}

inline int pad_rys_root_batches4(
    int total,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
}

// ---------------------------------------------------------------------------
// Shared 8-ket (Vec8d), 4-ket (Vec4d), and 1-ket (4-root Vec4d) group packers.
// ---------------------------------------------------------------------------
template <typename VecT>
struct RysKetGroupParams {
    VecT ex41h;
    VecT k_half_inv;
    VecT b10t;
    VecT bp01t;
    VecT k_m1[3];
    VecT k_m2[3];
    VecT c[3];
    VecT cp[3];
    VecT two_a[4];
};

template <bool NeedTwoA, int Width>
inline void prepare_rys_ket_group_n(
    const DirectRysPreparedPair& bp,
    const DirectRysPreparedPair* ket_group,
    int nroots,
    const RysOpConfig& op,
    RysKetGroupParams<std::conditional_t<Width == 8, Vec8d, Simd>>& out,
    double (&t2_lane)[Width][2 * rys::N_RYS_MAX],
    double (&prefW_lane)[Width][2 * rys::N_RYS_MAX]) noexcept
{
    using VecT = std::conditional_t<Width == 8, Vec8d, Simd>;
    alignas(64) double ex41h_l[Width], k_hinv_l[Width], b10t_l[Width], bp01t_l[Width];
    alignas(64) double km1_l[3][Width], km2_l[3][Width];
    alignas(64) double c_l[3][Width], cp_l[3][Width];
    alignas(64) double k_2ex1[Width], k_2ex2[Width];

    for (int lane = 0; lane < Width; ++lane) {
        const auto& kp = ket_group[lane];
        const double pqx = bp.center[0] - kp.center[0];
        const double pqy = bp.center[1] - kp.center[1];
        const double pqz = bp.center[2] - kp.center[2];
        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
        const double rho = bp.zeta * kp.zeta * ex41;
        const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
        const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

        fill_rys_op_roots(nroots, T, rho, base_pref, op, t2_lane[lane], prefW_lane[lane]);

        ex41h_l[lane] = 0.5 * ex41;
        k_hinv_l[lane] = kp.half_inv;
        b10t_l[lane] = bp.zeta * kp.half_inv * ex41;
        bp01t_l[lane] = kp.zeta * bp.half_inv * ex41;
        for (int k = 0; k < 3; ++k) {
            km1_l[k][lane] = kp.minus_first[k];
            km2_l[k][lane] = kp.minus_second[k];
        }
        c_l[0][lane] = bp.zeta * pqx * ex41;
        c_l[1][lane] = bp.zeta * pqy * ex41;
        c_l[2][lane] = bp.zeta * pqz * ex41;
        cp_l[0][lane] = kp.zeta * pqx * ex41;
        cp_l[1][lane] = kp.zeta * pqy * ex41;
        cp_l[2][lane] = kp.zeta * pqz * ex41;
        if constexpr (NeedTwoA) {
            k_2ex1[lane] = 2.0 * kp.ex1;
            k_2ex2[lane] = 2.0 * kp.ex2;
        }
    }

    out.ex41h = VecT::load(ex41h_l);
    out.k_half_inv = VecT::load(k_hinv_l);
    out.b10t = VecT::load(b10t_l);
    out.bp01t = VecT::load(bp01t_l);
    for (int k = 0; k < 3; ++k) {
        out.k_m1[k] = VecT::load(km1_l[k]);
        out.k_m2[k] = VecT::load(km2_l[k]);
        out.c[k] = VecT::load(c_l[k]);
        out.cp[k] = VecT::load(cp_l[k]);
    }
    if constexpr (NeedTwoA) {
        out.two_a[0] = VecT(2.0 * bp.ex1);
        out.two_a[1] = VecT(2.0 * bp.ex2);
        out.two_a[2] = VecT::load(k_2ex1);
        out.two_a[3] = VecT::load(k_2ex2);
    }
}

template <bool NeedTwoA>
inline int prepare_rys_ket_group1(
    const DirectRysPreparedPair& bp,
    const DirectRysPreparedPair& kp,
    int nroots,
    const RysOpConfig& op,
    RysKetGroupParams<Simd>& out,
    double (&all_t2)[2 * rys::N_RYS_MAX + 4],
    double (&all_prefW)[2 * rys::N_RYS_MAX + 4]) noexcept
{
    const double pq[3] = {
        bp.center[0] - kp.center[0],
        bp.center[1] - kp.center[1],
        bp.center[2] - kp.center[2],
    };
    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
    const double rho = bp.zeta * kp.zeta * ex41;
    const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);

    const int total = fill_rys_op_roots(nroots, T, rho, base_pref, op, all_t2, all_prefW);
    const int nbatches = pad_rys_root_batches4(total, all_t2, all_prefW);

    out.ex41h = Simd(0.5 * ex41);
    out.k_half_inv = Simd(kp.half_inv);
    out.b10t = Simd(bp.zeta * kp.half_inv * ex41);
    out.bp01t = Simd(kp.zeta * bp.half_inv * ex41);
    for (int k = 0; k < 3; ++k) {
        out.k_m1[k] = Simd(kp.minus_first[k]);
        out.k_m2[k] = Simd(kp.minus_second[k]);
        out.c[k] = Simd(bp.zeta * pq[k] * ex41);
        out.cp[k] = Simd(kp.zeta * pq[k] * ex41);
    }
    if constexpr (NeedTwoA) {
        out.two_a[0] = Simd(2.0 * bp.ex1);
        out.two_a[1] = Simd(2.0 * bp.ex2);
        out.two_a[2] = Simd(2.0 * kp.ex1);
        out.two_a[3] = Simd(2.0 * kp.ex2);
    }
    return nbatches;
}

// Unified 8-ket (Vec8d) -> 4-ket (Simd) -> 1-ket (4-root Simd) SIMD group runner
// shared between undifferentiated Direct Rys and 1-pass Direct Rys derivatives.
template <bool NeedTwoA, class EmitFn>
inline void for_each_rys_ket_simd_group(
    const DirectRysPreparedPair& bp,
    const DirectRysPreparedPair* ket_pairs,
    int n_ket_pairs,
    int nroots,
    int max_ket_batches,
    const RysOpConfig& op,
    EmitFn&& emit_group)
{
    int ikp = 0;
    for (; ikp + 8 <= n_ket_pairs; ikp += 8) {
        alignas(64) double t2_lane[8][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[8][2 * rys::N_RYS_MAX];
        RysKetGroupParams<Vec8d> gp8;
        prepare_rys_ket_group_n<NeedTwoA, 8>(
            bp, ket_pairs + ikp, nroots, op, gp8, t2_lane, prefW_lane);
        emit_group(
            max_ket_batches, gp8,
            [&](int b, Vec8d& v_tr, Vec8d& v_seed) noexcept {
                v_tr = Vec8d::make(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b],
                    t2_lane[4][b], t2_lane[5][b], t2_lane[6][b], t2_lane[7][b]);
                v_seed = Vec8d::make(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b],
                    prefW_lane[4][b], prefW_lane[5][b], prefW_lane[6][b], prefW_lane[7][b]);
            });
    }
    for (; ikp + kSimdW <= n_ket_pairs; ikp += kSimdW) {
        alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
        RysKetGroupParams<Simd> gp4;
        prepare_rys_ket_group_n<NeedTwoA, 4>(
            bp, ket_pairs + ikp, nroots, op, gp4, t2_lane, prefW_lane);
        emit_group(
            max_ket_batches, gp4,
            [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                v_tr = make_simd4(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                v_seed = make_simd4(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
            });
    }
    for (; ikp < n_ket_pairs; ++ikp) {
        alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
        alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
        RysKetGroupParams<Simd> gp1;
        const int nbatches = prepare_rys_ket_group1<NeedTwoA>(
            bp, ket_pairs[ikp], nroots, op, gp1, all_t2, all_prefW);
        emit_group(
            nbatches, gp1,
            [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                v_tr = load_simd(all_t2 + 4 * b);
                v_seed = load_simd(all_prefW + 4 * b);
            });
    }
}

inline std::size_t build_unit_rys_pairs(
    bool u0,
    const md_eri::Shell& rs,
    double precision,
    RysPairWork* dst) noexcept
{
    const std::size_t np = rs.primitives.size();
    std::size_t cnt = 0;
    for (std::size_t p = 0; p < np; ++p) {
        const auto& pr = rs.primitives[p];
        if (!(pr.exponent > 0.0) || !(std::abs(pr.coefficient) >= precision)) continue;
        RysPairWork& w = dst[cnt++];
        w.coef = pr.coefficient;
        w.ex1 = u0 ? 0.0 : pr.exponent;
        w.ex2 = u0 ? pr.exponent : 0.0;
        w.pair.zeta = pr.exponent;
        w.pair.inv_zeta =
            (np == 1u && rs.single_prim_inv_exp > 0.0) ? rs.single_prim_inv_exp
                                                       : (1.0 / pr.exponent);
        w.pair.exp_scale = 1.0;
        w.pair.center[0] = rs.center[0];
        w.pair.center[1] = rs.center[1];
        w.pair.center[2] = rs.center[2];
    }
    return cnt;
}

template <std::size_t InlineCap>
inline std::span<const RysPairWork> get_or_build_rys_pairs_fast(
    const md_eri::Shell& s0,
    const md_eri::Shell& s1,
    double precision,
    SmallScratchBuffer<RysPairWork, InlineCap>& unit_buf,
    ScratchArena& arena)
{
    const bool u0 = is_unit_shell(s0);
    const bool u1 = is_unit_shell(s1);
    if (u0 && u1) return {};
    if (u0 || u1) {
        const md_eri::Shell& rs = u0 ? s1 : s0;
        RysPairWork* dst = unit_buf.acquire(rs.primitives.size(), arena);
        const std::size_t cnt = build_unit_rys_pairs(u0, rs, precision, dst);
        return {dst, cnt};
    }
    return rys_pool(s0, s1, precision);
}

inline std::span<const RysPairWork> get_or_build_rys_pairs_fast(
    const md_eri::Shell& s0,
    const md_eri::Shell& s1,
    double precision,
    RysPairWork* unit_stk,
    std::size_t unit_stk_cap,
    std::vector<RysPairWork>& unit_heap)
{
    const bool u0 = is_unit_shell(s0);
    const bool u1 = is_unit_shell(s1);
    if (u0 && u1) return {};
    if (u0 || u1) {
        const md_eri::Shell& rs = u0 ? s1 : s0;
        const std::size_t np = rs.primitives.size();
        RysPairWork* dst = unit_stk;
        if (np > unit_stk_cap) {
            if (unit_heap.size() < np) unit_heap.resize(np);
            dst = unit_heap.data();
        }
        const std::size_t cnt = build_unit_rys_pairs(u0, rs, precision, dst);
        return {dst, cnt};
    }
    return rys_pool(s0, s1, precision);
}

}  // namespace libaoint::engine::detail
