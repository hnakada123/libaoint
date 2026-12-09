// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helpers shared strictly between rys_direct.cpp and rys_direct_deriv.cpp.

#include "engine_types.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "simd.hpp"
#include "two_body_core.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace libaoint::engine::detail {

using Lxyz = md_eri::AngularIndex;

inline constexpr Lxyz kCartComps[20] = {
    {0, 0, 0},                                                              // s (offset 0)
    {1, 0, 0}, {0, 1, 0}, {0, 0, 1},                                        // p (offset 1)
    {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2},       // d (offset 4)
    {3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1}, {1, 0, 2},       // f (offset 10)
    {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}
};
inline constexpr int kCartOffset[4] = {0, 1, 4, 10};

inline const Lxyz& cart_component(int l, int idx)
{
    if (l <= 3) {
        return kCartComps[kCartOffset[l] + idx];
    }
    return md_eri::cartesian_components(l)[static_cast<std::size_t>(idx)];
}

inline int direct_rys_axis_index(int lc, int mmax, int la,
                                 int l, int k, int j, int i) noexcept
{
    return (((l * (lc + 1) + k) * (mmax + 1) + j) * (la + 1) + i);
}

inline void hadd4_vec4_add(
    Vec4d s0, Vec4d s1, Vec4d s2, Vec4d s3, double* __restrict__ dst) noexcept
{
    (Vec4d::loadu(dst) + hsum4(s0, s1, s2, s3)).storeu(dst);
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

inline Simd rys_fmadd_exact(Simd a, Simd b, Simd c) noexcept
{
#if (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || defined(LIBAOINT_SIMD_NEON)
    return vec4_fmadd(a, b, c);
#else
    alignas(32) double av[4], bv[4], cv[4];
    a.store(av);
    b.store(bv);
    c.store(cv);
    return Simd::make(std::fma(av[0], bv[0], cv[0]),
                      std::fma(av[1], bv[1], cv[1]),
                      std::fma(av[2], bv[2], cv[2]),
                      std::fma(av[3], bv[3], cv[3]));
#endif
}

inline Simd rys_fnmadd_exact(Simd a, Simd b, Simd c) noexcept
{
#if (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || defined(LIBAOINT_SIMD_NEON)
    return vec4_fnmadd(a, b, c);
#else
    alignas(32) double av[4], bv[4], cv[4];
    a.store(av);
    b.store(bv);
    c.store(cv);
    return Simd::make(std::fma(-av[0], bv[0], cv[0]),
                      std::fma(-av[1], bv[1], cv[1]),
                      std::fma(-av[2], bv[2], cv[2]),
                      std::fma(-av[3], bv[3], cv[3]));
#endif
}

template <bool ZeroXYZKL, bool ZeroXYZIJ>
inline void build_direct_rys_axis_simd_seeded_impl(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf) noexcept
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int l, int k, int j, int i) noexcept {
        return direct_rys_axis_index(lc, mmax, la, l, k, j, i);
    };

    const Simd v_xyzkl(ZeroXYZKL ? 0.0 : xyzkl);
    const Simd v_xyzij(ZeroXYZIJ ? 0.0 : xyzij);

    buf[IDX(0, 0, 0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] = rys_fmadd_exact(
                c00, buf[IDX(l - 1, 0, 0, 0)],
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0, 0)]);
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] = rys_fmadd_exact(
                cp00, buf[IDX(0, 0, j - 1, 0)],
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2, 0)]);
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = rys_fmadd_exact(c00, buf[IDX(0, 0, 1, 0)], b00 * seed);
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j, 0)] = rys_fmadd_exact(
                    cp00, buf[IDX(1, 0, j - 1, 0)],
                    rys_fmadd_exact(b00, buf[IDX(0, 0, j - 1, 0)],
                                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2, 0)]));
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j, 0)] = rys_fmadd_exact(
                c00, buf[IDX(l - 1, 0, j, 0)],
                rys_fmadd_exact(Simd(static_cast<double>(j)) * b00, buf[IDX(l - 1, 0, j - 1, 0)],
                                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j, 0)]));
        }
    }

    for (int j = 0; j <= mmax; ++j) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            if constexpr (ZeroXYZKL) {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = buf[IDX(l + 1, k - 1, j, 0)];
                }
            } else {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = rys_fnmadd_exact(
                        v_xyzkl, buf[IDX(l, k - 1, j, 0)], buf[IDX(l + 1, k - 1, j, 0)]);
                }
            }
        }
    }

    for (int i = 1; i <= la; ++i) {
        for (int j = 0; j <= mmax - i; ++j) {
            for (int k = 0; k <= lc; ++k) {
                const int lmax = nmax - k;
                if constexpr (ZeroXYZIJ) {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = buf[IDX(l, k, j + 1, i - 1)];
                    }
                } else {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = rys_fnmadd_exact(
                            v_xyzij, buf[IDX(l, k, j, i - 1)], buf[IDX(l, k, j + 1, i - 1)]);
                    }
                }
            }
        }
    }
}

inline void build_direct_rys_axis_simd_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf) noexcept
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<true, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<true, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<false, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<false, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
}

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double bra_second[3]{};
    double ket_second[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    bool needs_rotate_back = false;
    PhRotation ph{};
};

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.bra_second[k] = B[k];
        frame.ket_second[k] = D[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
}

struct DirectRysScratch {
    std::vector<DirectRysPreparedPair> bra;
    std::vector<DirectRysPreparedPair> ket;
    std::vector<Simd> axis_x;
    std::vector<Simd> axis_y;
    std::vector<Simd> axis_z;
    std::vector<double> rep;
    std::vector<double> rotated;
    // Scratch buffers for CYL representative -> rotated solid-harmonic unpacking.
    std::vector<double> cyl_k1;
    std::vector<double> cyl_k2;
    std::vector<double> cyl_rot_pure;
};

DirectRysScratch& direct_rys_scratch();

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double second[3],
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    if (dst_pairs.size() < static_cast<std::size_t>(n_src_pairs)) {
        dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    }
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 / src.pair.zeta;
        dst.pref = src.coef * src.pair.exp_scale / src.pair.zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        for (int k = 0; k < 3; ++k) dst.minus_second[k] = dst.center[k] - second[k];
    }
}

// Shared Rys root/weight + range-separated Coulomb (full + erf) builder.
inline int fill_rys_rsh_roots(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (has_full) {
        rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
        const double fp = full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (has_lr) {
        const double theta2 = omega2 / (omega2 + rho);
        rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
        const double lp = erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

// Same as above, zero-padding to a multiple of 4 roots and returning `nbatches`.
inline int fill_rys_rsh_root_batches(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int total = fill_rys_rsh_roots(
        nroots, T, rho, base_pref, has_full, full_scale, has_lr, erf_scale, omega2,
        all_t2, all_prefW);
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
}

// Returns true when `kernel` consists purely of 1-root-per-term separable
// Gaussian / Dirac-delta terms (`cgtg`, `delta`).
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

// Returns exact total Rys roots required by `config` (0 if identically zero,
// or -1 if `config.kernel` is not Rys-representable or exceeds `2 * N_RYS_MAX`).
inline int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair = false) noexcept
{
    if (invalid_unit_pair || nroots <= 0 || nroots > rys::N_RYS_MAX) return -1;
    if (config.kernel == nullptr) {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        const bool has_full = (full_scale != 0.0);
        const bool has_lr = (erf_scale != 0.0 && omega2 > 0.0);
        return (has_full ? nroots : 0) + (has_lr ? nroots : 0);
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
            if (term.param != 0.0) total += nroots;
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

inline int fill_rys_config_roots(
    int nroots, double T, double rho, double base_pref,
    const QuartetConfig& config, double omega2,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    if (config.kernel == nullptr) [[likely]] {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double eff_omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        (void)omega2;
        const bool has_full = (full_scale != 0.0);
        const bool has_lr = (erf_scale != 0.0 && eff_omega2 > 0.0);
        return fill_rys_rsh_roots(
            nroots, T, rho, base_pref,
            has_full, full_scale, has_lr, erf_scale, eff_omega2,
            t2_out, prefW_out);
    }
    constexpr double kHalfSqrtPi = 0.886226925452758013649083741670572591399;
    int total = 0;
    for (const KernelTerm& term : config.kernel->terms) {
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
            if (term.param == 0.0) break;
            const double w2 = term.param * term.param;
            if (!std::isfinite(w2)) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double sign = (term.param < 0.0) ? -c : c;
                const double fp = sign * base_pref;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
                total += nroots;
                break;
            }
            const double theta2 = w2 / (w2 + rho);
            rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
            const double sign = (term.param < 0.0) ? -c : c;
            const double lp = sign * std::sqrt(theta2) * base_pref;
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] *= theta2;
                prefW_out[total + r] *= lp;
            }
            total += nroots;
            break;
        }
        case KernelKind::gaussian: {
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
            prefW_out[total] =
                base_pref * (c * rho * (0.5 / kPi) * fast_exp_scalar(-T));
            total += 1;
            break;
        }
        case KernelKind::gaussian_coulomb: {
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

inline int fill_rys_config_root_batches(
    int nroots, double T, double rho, double base_pref,
    const QuartetConfig& config, double omega2,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int total = fill_rys_config_roots(
        nroots, T, rho, base_pref, config, omega2, all_t2, all_prefW);
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
}

}  // namespace libaoint::engine::detail
