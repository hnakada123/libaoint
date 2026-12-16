// SPDX-License-Identifier: Apache-2.0

#include "overlap_3c.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kTableMaxL = 7;  // 7 (d0), 6+1 (d1), 5+2 (d2)
constexpr int kMaxFlat1D = (kTableMaxL + 1) * (kTableMaxL + 1) * (kTableMaxL + 1);  // 512
constexpr int kInlineBase1D = 64;  // covers all (la+1)*(lb+1)*(lc+1) <= 64 on stack

struct Overlap3cScratch {
    std::vector<Vec8d> triplet_soa_vec;
    std::vector<Vec8d> large_1d_vec;
    std::vector<double> cart_buf;
    std::vector<double> c_prim_vec;
    std::vector<double> amp_vec;
};

inline bool is_identity_xl_axis(int l, ShellAxisMode mode) noexcept
{
    return l <= 0 ||
           mode == ShellAxisMode::xl_cartesian ||
           (l == 1 && mode == ShellAxisMode::uniform_cartesian);
}

// Tight analytical upper bound factor for a primitive's 3D polynomial &
// derivative amplitude after splitting 1/16 of its Gaussian exponent:
//   sup_{r in R^3} |partial^d [(r - A)^i exp(-0.0625*alpha*|r - A|^2)]| <= prim_amp_bound(...)
// Combined with (16*pi / (15*eta))^{3/2} < 6.2 * eta^{-3/2} and exp(-0.9375 * arg),
// skipping contributions < 1e-19 guarantees zero loss at IEEE double precision.
inline double prim_amp_bound(double coef, double alpha, int l, int deriv_order) noexcept
{
    const double ac = std::abs(coef);
    if (ac == 0.0) return 0.0;
    if (l == 0 && deriv_order == 0) return ac;
    if (l == 0 && deriv_order == 2) return ac * std::max(1.0, alpha) * 32.0;

    const double inv_sqrt_a = 1.0 / std::sqrt(alpha);
    double a_pow = 1.0;
    for (int k = 0; k < l; ++k) a_pow *= inv_sqrt_a;
    double d_factor = 1.0;
    if (deriv_order == 1) {
        d_factor = std::max(1.0, alpha * inv_sqrt_a);
    } else if (deriv_order >= 2) {
        const double sqrt_a = alpha * inv_sqrt_a;
        d_factor = std::max(1.0, std::max(sqrt_a, alpha));
    }
    static constexpr double kTightConst[3][8] = {
        {1.0, 2.2, 7.5, 33.0, 175.0, 1050.0, 6800.0, 48500.0},
        {4.5, 16.0, 72.0, 380.0, 2250.0, 14800.0, 105000.0, 820000.0},
        {32.0, 145.0, 760.0, 4500.0, 29500.0, 210000.0, 1600000.0, 13500000.0},
    };
    return ac * a_pow * d_factor * kTightConst[deriv_order][l];
}

inline void neg_sum_blocks(
    const double* __restrict__ b0,
    const double* __restrict__ b1,
    double* __restrict__ dst,
    std::size_t n) noexcept
{
    std::size_t u = 0;
    for (; u + 8 <= n; u += 8) {
        (-(Vec8d::loadu(b0 + u) + Vec8d::loadu(b1 + u))).storeu(dst + u);
    }
    for (; u + 4 <= n; u += 4) {
        (-(Vec4d::loadu(b0 + u) + Vec4d::loadu(b1 + u))).storeu(dst + u);
    }
    for (; u < n; ++u) {
        dst[u] = -(b0[u] + b1[u]);
    }
}

// ---------------------------------------------------------------------------
// 64-byte-aligned SoA primitive triplet buffer with inline stack storage and
// single-spill fallback to `Overlap3cScratch` for deeply contracted triplets.
// ---------------------------------------------------------------------------
struct TripletSoA {
    static constexpr std::size_t kCols = 13;
    static constexpr std::size_t kInlineCap = 64;  // multiple of 8

    std::size_t n = 0;
    std::size_t cap = kInlineCap;

    double* pref = nullptr;
    double* sigma = nullptr;
    double* ga[3]{};
    double* gb[3]{};
    double* gc[3]{};
    double* two_aX = nullptr;
    double* two_aY = nullptr;

    alignas(64) double inline_buf[kCols * kInlineCap];

    TripletSoA() noexcept { bind(inline_buf, kInlineCap); }

    void bind(double* base, std::size_t c) noexcept
    {
        cap = c;
        pref   = base + 0 * c;
        sigma  = base + 1 * c;
        ga[0]  = base + 2 * c;
        ga[1]  = base + 3 * c;
        ga[2]  = base + 4 * c;
        gb[0]  = base + 5 * c;
        gb[1]  = base + 6 * c;
        gb[2]  = base + 7 * c;
        gc[0]  = base + 8 * c;
        gc[1]  = base + 9 * c;
        gc[2]  = base + 10 * c;
        two_aX = base + 11 * c;
        two_aY = base + 12 * c;
    }

    void spill_to_scratch(std::size_t needed)
    {
        constexpr std::size_t kMaxSoaCap =
            ((std::numeric_limits<std::size_t>::max() / kCols) - 8u) & ~std::size_t(7u);
        if (needed > kMaxSoaCap) {
            throw std::overflow_error(
                "libaoint::engine::overlap_3c: primitive triplet buffer capacity overflow");
        }
        const bool was_inline = (pref == inline_buf);
        const std::size_t old_cap = cap;
        const std::size_t grown = (old_cap <= kMaxSoaCap / 2u) ? (old_cap * 2u) : kMaxSoaCap;
        const std::size_t new_cap = (std::max(grown, needed) + 7u) & ~std::size_t(7u);
        auto& scr = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>();
        scr.triplet_soa_vec.resize((new_cap / 8u) * kCols);
        auto* new_base = reinterpret_cast<double*>(scr.triplet_soa_vec.data());
        if (n > 0) {
            if (was_inline) {
                for (std::size_t col = 0; col < kCols; ++col) {
                    std::memcpy(new_base + col * new_cap,
                                inline_buf + col * old_cap,
                                n * sizeof(double));
                }
            } else {
                for (std::size_t col = kCols - 1; col > 0; --col) {
                    std::memmove(new_base + col * new_cap,
                                 new_base + col * old_cap,
                                 n * sizeof(double));
                }
            }
        }
        bind(new_base, new_cap);
    }

    inline void ensure_room(std::size_t add)
    {
        if (add > std::numeric_limits<std::size_t>::max() - n) {
            throw std::overflow_error(
                "libaoint::engine::overlap_3c: primitive triplet count overflow");
        }
        if (n + add > cap) [[unlikely]] {
            spill_to_scratch(n + add);
        }
    }

    inline void zero_pad_tail(bool need_gc, bool need_deriv) noexcept
    {
        const std::size_t n_pad = (n + 7u) & ~std::size_t(7u);
        for (std::size_t t = n; t < n_pad; ++t) {
            pref[t] = 0.0;
            sigma[t] = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                ga[ax][t] = 0.0;
                gb[ax][t] = 0.0;
                if (need_gc) gc[ax][t] = 0.0;
            }
            if (need_deriv) {
                two_aX[t] = 0.0;
                two_aY[t] = 0.0;
            }
        }
    }
};

// Collects all primitive triplets of (a, b, c) surviving analytical amplitude
// screening (< 1e-19) into 64-byte-aligned SoA arrays, using exact relative
// displacements (G - A), (G - B), (G - C) so coincident centers evaluate to
// exact bit-zero independent of coordinate origin.
bool collect_screened_triplets_3c(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    int deriv_order,
    int X,
    int Y,
    bool need_gc,
    TripletSoA& soa)
{
    soa.n = 0;
    const std::size_t ka = a.primitives.size();
    const std::size_t kb = b.primitives.size();
    const std::size_t kc = c.primitives.size();
    if (ka == 0 || kb == 0 || kc == 0) return false;

    double stack_cg[64], stack_cc[64];
    double* c_gamma = stack_cg;
    double* c_coef = stack_cc;
    if (kc > 64) [[unlikely]] {
        if (kc > std::numeric_limits<std::size_t>::max() / 2u) {
            throw std::overflow_error(
                "libaoint::engine::overlap_3c: shell primitive count overflow");
        }
        auto& c_vec = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>().c_prim_vec;
        if (c_vec.size() < 2 * kc) c_vec.resize(2 * kc);
        c_gamma = c_vec.data();
        c_coef = c_gamma + kc;
    }
    std::size_t kc_nz = 0;
    double max_c_gamma = 0.0;
    double max_abs_cc = 0.0;
    for (std::size_t ic = 0; ic < kc; ++ic) {
        const double cc = c.primitives[ic].coefficient;
        if (cc == 0.0) continue;
        const double g = c.primitives[ic].exponent;
        c_gamma[kc_nz] = g;
        c_coef[kc_nz] = cc;
        if (g > max_c_gamma) max_c_gamma = g;
        const double acc = std::abs(cc);
        if (acc > max_abs_cc) max_abs_cc = acc;
        ++kc_nz;
    }
    if (kc_nz == 0) return false;

    const double ba[3] = {
        b.center[0] - a.center[0],
        b.center[1] - a.center[1],
        b.center[2] - a.center[2],
    };
    const double ca_d[3] = {
        c.center[0] - a.center[0],
        c.center[1] - a.center[1],
        c.center[2] - a.center[2],
    };
    const double cb_d[3] = {
        c.center[0] - b.center[0],
        c.center[1] - b.center[1],
        c.center[2] - b.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    double stack_amp[64];
    double *amp_a = nullptr, *amp_b = nullptr, *amp_c = nullptr;
    double max_amp_c_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() {
        if (amps_ready) return;
        amps_ready = true;
        if (ka > std::numeric_limits<std::size_t>::max() - kb ||
            ka + kb > std::numeric_limits<std::size_t>::max() - kc_nz) {
            throw std::overflow_error(
                "libaoint::engine::overlap_3c: amplitude buffer size overflow");
        }
        const std::size_t tot = ka + kb + kc_nz;
        double* base = stack_amp;
        if (tot > 64) [[unlikely]] {
            auto& amp_vec =
                engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>().amp_vec;
            if (amp_vec.size() < tot) amp_vec.resize(tot);
            base = amp_vec.data();
        }
        amp_a = base;
        amp_b = base + ka;
        amp_c = base + ka + kb;
        for (std::size_t i = 0; i < ka; ++i) {
            amp_a[i] = prim_amp_bound(a.primitives[i].coefficient, a.primitives[i].exponent, a.l, deriv_order);
        }
        for (std::size_t i = 0; i < kb; ++i) {
            amp_b[i] = prim_amp_bound(b.primitives[i].coefficient, b.primitives[i].exponent, b.l, deriv_order);
        }
        double max_c = 0.0;
        for (std::size_t i = 0; i < kc_nz; ++i) {
            amp_c[i] = prim_amp_bound(c_coef[i], c_gamma[i], c.l, deriv_order);
            max_c = std::max(max_c, amp_c[i]);
        }
        max_amp_c_scaled = max_c * static_cast<double>(kc_nz) * 6.2;
    };

    const bool need_deriv = (deriv_order > 0);

    for (std::size_t ia = 0; ia < ka; ++ia) {
        const double alpha = a.primitives[ia].exponent;
        const double ca = a.primitives[ia].coefficient;
        if (ca == 0.0) continue;

        for (std::size_t ib = 0; ib < kb; ++ib) {
            const double beta = b.primitives[ib].exponent;
            const double cb = b.primitives[ib].coefficient;
            if (cb == 0.0) continue;

            const double p = alpha + beta;
            const double cacb = ca * cb;
            if (!std::isfinite(p) || !std::isfinite(p + max_c_gamma) ||
                !std::isfinite(cacb) || !std::isfinite(std::abs(cacb) * max_abs_cc)) {
                throw std::invalid_argument(
                    "libaoint: 3-center overlap primitive exponent or coefficient overflowed");
            }
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            if (!all_colocated && arg_ab > 40.0) {
                ensure_amps();
                const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
            const double kab = exp_ab * cacb;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            // Since arg_pc = p * gamma / (p + gamma) * pc2 < p * pc2, when
            // arg_ab + p * pc2 <= 40 every c-primitive survives screening and
            // can be packed via SIMD without per-primitive branch checks.
            if (all_colocated || (arg_ab + p * pc2 <= 40.0)) {
                soa.ensure_room(kc_nz);
                auto pack_vec = [&]<SimdReal Val>(std::size_t ic) noexcept {
                    const Val vg = simd_loadu<Val>(c_gamma + ic);
                    const Val vc = simd_loadu<Val>(c_coef + ic);
                    const Val inv_eta = Val(1.0) / (Val(p) + vg);
                    const Val exp_pc = (pc2 == 0.0)
                                           ? Val(1.0)
                                           : simd_exp(Val(-p * pc2) * vg * inv_eta);
                    const Val pi_eta = Val(kPi) * inv_eta;
                    const Val pref = pi_eta * simd_sqrt(pi_eta) * (Val(kab) * vc * exp_pc);
                    const Val sig = Val(0.5) * inv_eta;

                    simd_storeu(soa.pref + soa.n, pref);
                    simd_storeu(soa.sigma + soa.n, sig);
                    for (int ax = 0; ax < 3; ++ax) {
                        simd_storeu(soa.ga[ax] + soa.n,
                                    simd_fmadd(vg, Val(ca_d[ax]), Val(beta_ba[ax])) * inv_eta);
                        simd_storeu(soa.gb[ax] + soa.n,
                                    simd_fmadd(vg, Val(cb_d[ax]), Val(neg_alpha_ba[ax])) * inv_eta);
                        if (need_gc) {
                            simd_storeu(soa.gc[ax] + soa.n, Val(num_gc[ax]) * inv_eta);
                        }
                    }
                    if (need_deriv) {
                        const Val two_exps[3] = {Val(2.0 * alpha), Val(2.0 * beta), Val(2.0) * vg};
                        simd_storeu(soa.two_aX + soa.n, two_exps[X]);
                        simd_storeu(soa.two_aY + soa.n, two_exps[Y]);
                    }
                    soa.n += static_cast<std::size_t>(simd_width_v<Val>);
                };

                std::size_t ic = 0;
                for (; ic + 8 <= kc_nz; ic += 8) pack_vec.template operator()<Vec8d>(ic);
                for (; ic + 4 <= kc_nz; ic += 4) pack_vec.template operator()<Vec4d>(ic);
                for (; ic < kc_nz; ++ic) pack_vec.template operator()<double>(ic);
                continue;
            }

            for (std::size_t ic = 0; ic < kc_nz; ++ic) {
                const double gamma = c_gamma[ic];
                const double cc = c_coef[ic];
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if ((arg_ab + arg_pc) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                const double kabc = kab * cc * exp_pc;
                if (kabc == 0.0) continue;

                soa.ensure_room(1);
                const std::size_t t = soa.n++;
                const double pi_eta = kPi * inv_eta;
                soa.pref[t] = pi_eta * std::sqrt(pi_eta) * kabc;
                soa.sigma[t] = 0.5 * inv_eta;
                for (int ax = 0; ax < 3; ++ax) {
                    soa.ga[ax][t] = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                    soa.gb[ax][t] = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                    if (need_gc) soa.gc[ax][t] = num_gc[ax] * inv_eta;
                }
                if (need_deriv) {
                    const double two_exps[3] = {2.0 * alpha, 2.0 * beta, 2.0 * gamma};
                    soa.two_aX[t] = two_exps[X];
                    soa.two_aY[t] = two_exps[Y];
                }
            }
        }
    }

    if (soa.n == 0) return false;
    soa.zero_pad_tail(need_gc, need_deriv);
    return true;
}

// ---------------------------------------------------------------------------
// Register-only closed-form evaluator for (s | s | s) d0, d1, d2 over TripletSoA.
// ---------------------------------------------------------------------------
void compute_overlap_3c_sss(
    int deriv_order,
    const md_eri::Shell& a_in,
    const md_eri::Shell& b_in,
    const md_eri::Shell& c_in,
    double prescale,
    double* out)
{
    const md_eri::Shell* pa = &a_in;
    const md_eri::Shell* pb = &b_in;
    const md_eri::Shell* pc = &c_in;
    if (deriv_order == 0) {
        if (pa->primitives.size() > pc->primitives.size() &&
            pa->primitives.size() >= pb->primitives.size()) {
            std::swap(pa, pc);
        } else if (pb->primitives.size() > pc->primitives.size()) {
            std::swap(pb, pc);
        }
    }

    TripletSoA soa;
    if (!collect_screened_triplets_3c(*pa, *pb, *pc, deriv_order, 0, 1, false, soa)) {
        std::fill_n(out, overlap_3c_set_count(deriv_order), 0.0);
        return;
    }

    const std::size_t n = soa.n;
    const std::size_t n_pad8 = (n + 7u) & ~std::size_t(7u);

    if (deriv_order == 0) {
        Vec8d vsum(0.0);
        for (std::size_t t = 0; t < n_pad8; t += 8) {
            vsum += Vec8d::load(soa.pref + t);
        }
        out[0] = prescale * hsum(vsum);
        return;
    }

    if (deriv_order == 1) {
        Vec8d vdA[3] = {Vec8d(0.0), Vec8d(0.0), Vec8d(0.0)};
        Vec8d vdB[3] = {Vec8d(0.0), Vec8d(0.0), Vec8d(0.0)};
        for (std::size_t t = 0; t < n_pad8; t += 8) {
            const Vec8d p2a = Vec8d::load(soa.pref + t) * Vec8d::load(soa.two_aX + t);
            const Vec8d p2b = Vec8d::load(soa.pref + t) * Vec8d::load(soa.two_aY + t);
            for (int ax = 0; ax < 3; ++ax) {
                vdA[ax] = simd_fmadd(p2a, Vec8d::load(soa.ga[ax] + t), vdA[ax]);
                vdB[ax] = simd_fmadd(p2b, Vec8d::load(soa.gb[ax] + t), vdB[ax]);
            }
        }
        for (int ax = 0; ax < 3; ++ax) {
            out[ax] = prescale * hsum(vdA[ax]);
            out[3 + ax] = prescale * hsum(vdB[ax]);
            out[6 + ax] = -(out[ax] + out[3 + ax]);
        }
        return;
    }

    // deriv_order == 2 on (s|s|s): X = 0 (A), Y = 1 (B), Z = 2 (C).
    Vec8d vhxx[6], vhyy[6], vhxy[9];
    for (int k = 0; k < 6; ++k) {
        vhxx[k] = Vec8d(0.0);
        vhyy[k] = Vec8d(0.0);
    }
    for (int k = 0; k < 9; ++k) vhxy[k] = Vec8d(0.0);

    for (std::size_t t = 0; t < n_pad8; t += 8) {
        const Vec8d pref = Vec8d::load(soa.pref + t);
        const Vec8d sig  = Vec8d::load(soa.sigma + t);
        const Vec8d v2a  = Vec8d::load(soa.two_aX + t);
        const Vec8d v2b  = Vec8d::load(soa.two_aY + t);

        const Vec8d gx0 = v2a * Vec8d::load(soa.ga[0] + t);
        const Vec8d gx1 = v2a * Vec8d::load(soa.ga[1] + t);
        const Vec8d gx2 = v2a * Vec8d::load(soa.ga[2] + t);
        const Vec8d gy0 = v2b * Vec8d::load(soa.gb[0] + t);
        const Vec8d gy1 = v2b * Vec8d::load(soa.gb[1] + t);
        const Vec8d gy2 = v2b * Vec8d::load(soa.gb[2] + t);

        const Vec8d c_xx = v2a * simd_fmsub(v2a, sig, Vec8d(1.0));
        const Vec8d c_yy = v2b * simd_fmsub(v2b, sig, Vec8d(1.0));
        const Vec8d c_xy = (v2a * v2b) * sig;

        vhxx[0] = simd_fmadd(pref, simd_fmadd(gx0, gx0, c_xx), vhxx[0]);
        vhxx[1] = simd_fmadd(pref, gx0 * gx1, vhxx[1]);
        vhxx[2] = simd_fmadd(pref, gx0 * gx2, vhxx[2]);
        vhxx[3] = simd_fmadd(pref, simd_fmadd(gx1, gx1, c_xx), vhxx[3]);
        vhxx[4] = simd_fmadd(pref, gx1 * gx2, vhxx[4]);
        vhxx[5] = simd_fmadd(pref, simd_fmadd(gx2, gx2, c_xx), vhxx[5]);

        vhyy[0] = simd_fmadd(pref, simd_fmadd(gy0, gy0, c_yy), vhyy[0]);
        vhyy[1] = simd_fmadd(pref, gy0 * gy1, vhyy[1]);
        vhyy[2] = simd_fmadd(pref, gy0 * gy2, vhyy[2]);
        vhyy[3] = simd_fmadd(pref, simd_fmadd(gy1, gy1, c_yy), vhyy[3]);
        vhyy[4] = simd_fmadd(pref, gy1 * gy2, vhyy[4]);
        vhyy[5] = simd_fmadd(pref, simd_fmadd(gy2, gy2, c_yy), vhyy[5]);

        vhxy[0] = simd_fmadd(pref, simd_fmadd(gx0, gy0, c_xy), vhxy[0]);
        vhxy[1] = simd_fmadd(pref, gx0 * gy1, vhxy[1]);
        vhxy[2] = simd_fmadd(pref, gx0 * gy2, vhxy[2]);
        vhxy[3] = simd_fmadd(pref, gy0 * gx1, vhxy[3]);
        vhxy[4] = simd_fmadd(pref, simd_fmadd(gx1, gy1, c_xy), vhxy[4]);
        vhxy[5] = simd_fmadd(pref, gx1 * gy2, vhxy[5]);
        vhxy[6] = simd_fmadd(pref, gy0 * gx2, vhxy[6]);
        vhxy[7] = simd_fmadd(pref, gy1 * gx2, vhxy[7]);
        vhxy[8] = simd_fmadd(pref, simd_fmadd(gx2, gy2, c_xy), vhxy[8]);
    }

    auto hslot = [&](int P, int Q) -> double& {
        if (P > Q) std::swap(P, Q);
        return out[tri_index(9, P, Q)];
    };
    int kxx = 0, kyy = 0, kxy = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            hslot(i, j) = prescale * hsum(vhxx[kxx++]);
            hslot(3 + i, 3 + j) = prescale * hsum(vhyy[kyy++]);
        }
        for (int j = 0; j < 3; ++j) {
            hslot(i, 3 + j) = prescale * hsum(vhxy[kxy++]);
        }
    }
    for (int ctr = 0; ctr < 2; ++ctr) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                hslot(3 * ctr + i, 6 + j) = -(hslot(3 * ctr + i, j) + hslot(3 * ctr + i, 3 + j));
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            hslot(6 + i, 6 + j) = -(hslot(i, 6 + j) + hslot(3 + i, 6 + j));
        }
    }
}

// ---------------------------------------------------------------------------
// Unified SIMD 1D Obara-Saika recurrence and 1D derivative operators.
// Automatically skips the j loop when jmax == 0 and the k loop when kmax == 0.
// ---------------------------------------------------------------------------
template <SimdReal Val>
inline void compute_overlap_3c_1d_flat(
    int imax, int jmax, int kmax,
    Val seed, Val sigma, Val ga, Val gb, Val gc,
    Val* __restrict__ s) noexcept
{
    const int sj = kmax + 1;
    const int si = (jmax + 1) * sj;
    s[0] = seed;
    for (int i = 0; i < imax; ++i) {
        Val v = ga * s[i * si];
        if (i > 0) v = simd_fmadd(sigma * Val(static_cast<double>(i)), s[(i - 1) * si], v);
        s[(i + 1) * si] = v;
    }
    if (jmax > 0) {
        for (int i = 0; i <= imax; ++i) {
            Val* si_cur = s + i * si;
            const Val* si_prev = si_cur - si;
            const Val fi = sigma * Val(static_cast<double>(i));
            for (int j = 0; j < jmax; ++j) {
                Val v = gb * si_cur[j * sj];
                if (i > 0) v = simd_fmadd(fi, si_prev[j * sj], v);
                if (j > 0) v = simd_fmadd(sigma * Val(static_cast<double>(j)), si_cur[(j - 1) * sj], v);
                si_cur[(j + 1) * sj] = v;
            }
        }
    }
    if (kmax > 0) {
        for (int i = 0; i <= imax; ++i) {
            Val* si_cur = s + i * si;
            const Val* si_prev = si_cur - si;
            const Val fi = sigma * Val(static_cast<double>(i));
            for (int j = 0; j <= jmax; ++j) {
                Val* sij_cur = si_cur + j * sj;
                const Val* sij_iprev = si_prev + j * sj;
                const Val* sij_jprev = sij_cur - sj;
                const Val fj = sigma * Val(static_cast<double>(j));
                for (int k = 0; k < kmax; ++k) {
                    Val v = gc * sij_cur[k];
                    if (i > 0) v = simd_fmadd(fi, sij_iprev[k], v);
                    if (j > 0) v = simd_fmadd(fj, sij_jprev[k], v);
                    if (k > 0) v = simd_fmadd(sigma * Val(static_cast<double>(k)), sij_cur[k - 1], v);
                    sij_cur[k + 1] = v;
                }
            }
        }
    }
}

template <SimdReal Val>
inline Val d1_1d(const Val* __restrict__ s_base, int step, int idx, Val two_a) noexcept
{
    Val v = two_a * s_base[step];
    if (idx > 0) v = simd_fnmadd(Val(static_cast<double>(idx)), s_base[-step], v);
    return v;
}

template <SimdReal Val>
inline Val d2_same_1d(
    const Val* __restrict__ s_base, int step, int idx, Val two_a, Val four_a2) noexcept
{
    Val v = simd_fnmadd(two_a * Val(static_cast<double>(2 * idx + 1)), s_base[0],
                        four_a2 * s_base[2 * step]);
    if (idx >= 2) {
        v = simd_fmadd(Val(static_cast<double>(idx * (idx - 1))), s_base[-2 * step], v);
    }
    return v;
}

template <SimdReal Val>
inline Val d2_cross_1d(
    const Val* __restrict__ s_base,
    int step1, int idx1, Val two_a1,
    int step2, int idx2, Val two_a2,
    Val four_a12) noexcept
{
    Val v = four_a12 * s_base[step1 + step2];
    if (idx2 > 0) v = simd_fnmadd(two_a1 * Val(static_cast<double>(idx2)), s_base[step1 - step2], v);
    if (idx1 > 0) v = simd_fnmadd(two_a2 * Val(static_cast<double>(idx1)), s_base[-step1 + step2], v);
    if (idx1 > 0 && idx2 > 0) {
        v = simd_fmadd(Val(static_cast<double>(idx1 * idx2)), s_base[-step1 - step2], v);
    }
    return v;
}

// 4-way horizontal SIMD stream reducer writing directly into output blocks.
template <SimdReal Val, bool First>
struct StreamReducer {
    double* __restrict__ dst = nullptr;
    Val buf[4];
    int count = 0;

    inline void push(Val v) noexcept
    {
        if constexpr (std::is_same_v<Val, double>) {
            if constexpr (First) *dst = v;
            else *dst += v;
            ++dst;
        } else {
            buf[count++] = v;
            if (count == 4) {
                Vec4d sum;
                if constexpr (std::is_same_v<Val, Vec8d>) {
                    sum = hsum4(buf[0].lo() + buf[0].hi(),
                                buf[1].lo() + buf[1].hi(),
                                buf[2].lo() + buf[2].hi(),
                                buf[3].lo() + buf[3].hi());
                } else {
                    sum = hsum4(buf[0], buf[1], buf[2], buf[3]);
                }
                if constexpr (First) sum.storeu(dst);
                else (Vec4d::loadu(dst) + sum).storeu(dst);
                dst += 4;
                count = 0;
            }
        }
    }

    inline void flush() noexcept
    {
        if constexpr (!std::is_same_v<Val, double>) {
            for (int i = 0; i < count; ++i) {
                const double s = hsum(buf[i]);
                if constexpr (First) dst[i] = s;
                else dst[i] += s;
            }
            dst += count;
            count = 0;
        }
    }
};

// ---------------------------------------------------------------------------
// Single unified SIMD primitive-triplet batch kernel for d0, d1, and d2.
// ---------------------------------------------------------------------------
template <int DerivOrder, SimdReal Val, bool First>
PHMD_NOINLINE void eval_overlap_3c_batch(
    int la, int lb, int lc,
    int X, int Y, int Z,
    const TripletSoA& soa,
    std::size_t t,
    double* const* out_ptrs)
{
    static_assert(DerivOrder == 0 || DerivOrder == 1 || DerivOrder == 2);
    constexpr int kActiveSets = (DerivOrder == 0) ? 1 : ((DerivOrder == 1) ? 6 : 21);
    constexpr int kTablesPerAxis = (DerivOrder == 0) ? 1 : ((DerivOrder == 1) ? 3 : 6);

    const int imax = la + (DerivOrder > 0 && Z != 0 ? DerivOrder : 0);
    const int jmax = lb + (DerivOrder > 0 && Z != 1 ? DerivOrder : 0);
    const int kmax = lc + (DerivOrder > 0 && Z != 2 ? DerivOrder : 0);

    const int dj = lc + 1;
    const int di = (lb + 1) * dj;
    const int n_base_1d = (la + 1) * di;

    const Val pref  = simd_load<Val>(soa.pref + t);
    const Val sigma = simd_load<Val>(soa.sigma + t);

    // For d0, `sb[ax]` holds `s_raw` directly (size n_base_1d <= 512).
    // For d1/d2, `s_raw` is computed per axis and sliced into compact `n_base_1d` tables.
    Val inline_tables[3 * kTablesPerAxis * kInlineBase1D];
    Val* tables_base = inline_tables;
    if (n_base_1d > kInlineBase1D) [[unlikely]] {
        auto& scr = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>();
        const std::size_t need_bytes =
            static_cast<std::size_t>(3 * kTablesPerAxis * n_base_1d) * sizeof(Val);
        const std::size_t need_vec8 = (need_bytes + sizeof(Vec8d) - 1u) / sizeof(Vec8d);
        if (scr.large_1d_vec.size() < need_vec8) scr.large_1d_vec.resize(need_vec8);
        tables_base = reinterpret_cast<Val*>(scr.large_1d_vec.data());
    }

    auto table_ptr = [&](int tbl, int ax) noexcept -> Val* {
        return tables_base + (tbl * 3 + ax) * n_base_1d;
    };

    Val* sb[3] = {table_ptr(0, 0), table_ptr(0, 1), table_ptr(0, 2)};
    Val *d1x[3]{}, *d1y[3]{}, *d2xx[3]{}, *d2yy[3]{}, *d2xy[3]{};
    if constexpr (DerivOrder >= 1) {
        for (int ax = 0; ax < 3; ++ax) {
            d1x[ax] = table_ptr(1, ax);
            d1y[ax] = table_ptr(2, ax);
        }
    }
    if constexpr (DerivOrder == 2) {
        for (int ax = 0; ax < 3; ++ax) {
            d2xx[ax] = table_ptr(3, ax);
            d2yy[ax] = table_ptr(4, ax);
            d2xy[ax] = table_ptr(5, ax);
        }
    }

    if constexpr (DerivOrder == 0) {
        for (int ax = 0; ax < 3; ++ax) {
            const Val seed = (ax == 0) ? pref : Val(1.0);
            const Val ga = simd_load<Val>(soa.ga[ax] + t);
            const Val gb = simd_load<Val>(soa.gb[ax] + t);
            const Val gc = (kmax > 0) ? simd_load<Val>(soa.gc[ax] + t) : Val(0.0);
            compute_overlap_3c_1d_flat(imax, jmax, kmax, seed, sigma, ga, gb, gc, sb[ax]);
        }
    } else {
        const int sj_raw = kmax + 1;
        const int si_raw = (jmax + 1) * sj_raw;
        const int steps[3] = {si_raw, sj_raw, 1};
        const int stepX = steps[X];
        const int stepY = steps[Y];
        const Val two_aX = simd_load<Val>(soa.two_aX + t);
        const Val two_aY = simd_load<Val>(soa.two_aY + t);
        Val four_aX2{}, four_aY2{}, four_aXY{};
        if constexpr (DerivOrder == 2) {
            four_aX2 = two_aX * two_aX;
            four_aY2 = two_aY * two_aY;
            four_aXY = two_aX * two_aY;
        }

        Val s_raw[kMaxFlat1D];
        for (int ax = 0; ax < 3; ++ax) {
            const Val seed = (ax == 0) ? pref : Val(1.0);
            const Val ga = simd_load<Val>(soa.ga[ax] + t);
            const Val gb = simd_load<Val>(soa.gb[ax] + t);
            const Val gc = (kmax > 0) ? simd_load<Val>(soa.gc[ax] + t) : Val(0.0);
            compute_overlap_3c_1d_flat(imax, jmax, kmax, seed, sigma, ga, gb, gc, s_raw);

            int u = 0;
            int idx[3];
            for (idx[0] = 0; idx[0] <= la; ++idx[0]) {
                for (idx[1] = 0; idx[1] <= lb; ++idx[1]) {
                    for (idx[2] = 0; idx[2] <= lc; ++idx[2], ++u) {
                        const Val* s_base = s_raw + (idx[0] * si_raw + idx[1] * sj_raw + idx[2]);
                        sb[ax][u]  = s_base[0];
                        d1x[ax][u] = d1_1d(s_base, stepX, idx[X], two_aX);
                        d1y[ax][u] = d1_1d(s_base, stepY, idx[Y], two_aY);
                        if constexpr (DerivOrder == 2) {
                            d2xx[ax][u] = d2_same_1d(s_base, stepX, idx[X], two_aX, four_aX2);
                            d2yy[ax][u] = d2_same_1d(s_base, stepY, idx[Y], two_aY, four_aY2);
                            d2xy[ax][u] = d2_cross_1d(
                                s_base, stepX, idx[X], two_aX, stepY, idx[Y], two_aY, four_aXY);
                        }
                    }
                }
            }
        }
    }

    StreamReducer<Val, First> out_s[kActiveSets];
    for (int m = 0; m < kActiveSets; ++m) out_s[m].dst = out_ptrs[m];

    const auto ca_span = cca_components(la);
    const auto cb_span = cca_components(lb);
    const auto cc_span = cca_components(lc);

    for (const auto& ca : ca_span) {
        const int ax_off = static_cast<int>(ca.lx) * di;
        const int ay_off = static_cast<int>(ca.ly) * di;
        const int az_off = static_cast<int>(ca.lz) * di;
        for (const auto& cb : cb_span) {
            const int abx = ax_off + static_cast<int>(cb.lx) * dj;
            const int aby = ay_off + static_cast<int>(cb.ly) * dj;
            const int abz = az_off + static_cast<int>(cb.lz) * dj;
            for (const auto& cc : cc_span) {
                const int ix = abx + static_cast<int>(cc.lx);
                const int iy = aby + static_cast<int>(cc.ly);
                const int iz = abz + static_cast<int>(cc.lz);

                const Val sx = sb[0][ix];
                const Val sy = sb[1][iy];
                const Val sz = sb[2][iz];

                if constexpr (DerivOrder == 0) {
                    out_s[0].push((sx * sy) * sz);
                } else if constexpr (DerivOrder == 1) {
                    const Val syz = sy * sz;
                    const Val sxz = sx * sz;
                    const Val sxy = sx * sy;
                    out_s[0].push(d1x[0][ix] * syz);
                    out_s[1].push(d1x[1][iy] * sxz);
                    out_s[2].push(d1x[2][iz] * sxy);
                    out_s[3].push(d1y[0][ix] * syz);
                    out_s[4].push(d1y[1][iy] * sxz);
                    out_s[5].push(d1y[2][iz] * sxy);
                } else {
                    const Val gx0 = d1x[0][ix], gx1 = d1x[1][iy], gx2 = d1x[2][iz];
                    const Val gy0 = d1y[0][ix], gy1 = d1y[1][iy], gy2 = d1y[2][iz];
                    const Val syz = sy * sz, sxz = sx * sz, sxy = sx * sy;

                    out_s[0].push(d2xx[0][ix] * syz);
                    out_s[1].push((gx0 * gx1) * sz);
                    out_s[2].push((gx0 * sy) * gx2);
                    out_s[3].push(d2xx[1][iy] * sxz);
                    out_s[4].push((sx * gx1) * gx2);
                    out_s[5].push(d2xx[2][iz] * sxy);

                    out_s[6].push(d2yy[0][ix] * syz);
                    out_s[7].push((gy0 * gy1) * sz);
                    out_s[8].push((gy0 * sy) * gy2);
                    out_s[9].push(d2yy[1][iy] * sxz);
                    out_s[10].push((sx * gy1) * gy2);
                    out_s[11].push(d2yy[2][iz] * sxy);

                    out_s[12].push(d2xy[0][ix] * syz);
                    out_s[13].push((gx0 * gy1) * sz);
                    out_s[14].push((gx0 * sy) * gy2);
                    out_s[15].push((gy0 * gx1) * sz);
                    out_s[16].push(d2xy[1][iy] * sxz);
                    out_s[17].push((sx * gx1) * gy2);
                    out_s[18].push((gy0 * sy) * gx2);
                    out_s[19].push((sx * gy1) * gx2);
                    out_s[20].push(d2xy[2][iz] * sxy);
                }
            }
        }
    }

    for (int m = 0; m < kActiveSets; ++m) out_s[m].flush();
}

template <int DerivOrder>
bool compute_overlap_3c_active_xl(
    const md_eri::Shell& a_in,
    const md_eri::Shell& b_in,
    const md_eri::Shell& c_in,
    int X, int Y, int Z,
    double* const* out_ptrs)
{
    const md_eri::Shell* pa = &a_in;
    const md_eri::Shell* pb = &b_in;
    const md_eri::Shell* pc = &c_in;

    // For d0, moving any s-shells (l == 0) to the right preserves row-major
    // Cartesian output layout while skipping the k (and j) 1D Obara-Saika loops.
    if constexpr (DerivOrder == 0) {
        const int la = pa->l, lb = pb->l, lc = pc->l;
        if (la > 0 && lb == 0 && lc == 0) {
            if (pb->primitives.size() > pc->primitives.size()) std::swap(pb, pc);
        } else if (la == 0 && lb > 0 && lc == 0) {
            std::swap(pa, pb);
            if (pb->primitives.size() > pc->primitives.size()) std::swap(pb, pc);
        } else if (la == 0 && lb == 0 && lc > 0) {
            const md_eri::Shell* s0 = pa;
            const md_eri::Shell* s1 = pb;
            pa = pc;
            if (s0->primitives.size() > s1->primitives.size()) {
                pb = s1;
                pc = s0;
            } else {
                pb = s0;
                pc = s1;
            }
        } else if (la == 0 && lb > 0 && lc > 0) {
            const md_eri::Shell* s0 = pa;
            pa = pb;
            pb = pc;
            pc = s0;
        } else if (la > 0 && lb == 0 && lc > 0) {
            std::swap(pb, pc);
        }
    }

    const int la = pa->l, lb = pb->l, lc = pc->l;
    const bool need_gc = (lc + (DerivOrder > 0 && Z != 2 ? DerivOrder : 0)) > 0;

    TripletSoA soa;
    if (!collect_screened_triplets_3c(*pa, *pb, *pc, DerivOrder, X, Y, need_gc, soa)) {
        return false;
    }

    bool first = true;
    std::size_t t = 0;
    for (; t + 8 <= soa.n; t += 8) {
        if (first) {
            eval_overlap_3c_batch<DerivOrder, Vec8d, true>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
            first = false;
        } else {
            eval_overlap_3c_batch<DerivOrder, Vec8d, false>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
        }
    }
    const std::size_t rem = soa.n - t;
    if (rem >= 5) {
        if (first) eval_overlap_3c_batch<DerivOrder, Vec8d, true>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
        else       eval_overlap_3c_batch<DerivOrder, Vec8d, false>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
    } else if (rem >= 2) {
        if (first) eval_overlap_3c_batch<DerivOrder, Vec4d, true>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
        else       eval_overlap_3c_batch<DerivOrder, Vec4d, false>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
    } else if (rem == 1) {
        if (first) eval_overlap_3c_batch<DerivOrder, double, true>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
        else       eval_overlap_3c_batch<DerivOrder, double, false>(la, lb, lc, X, Y, Z, soa, t, out_ptrs);
    }
    return true;
}

}  // namespace

std::size_t overlap_3c_set_count(int deriv_order)
{
    switch (deriv_order) {
    case 0: return 1;
    case 1: return 9;
    case 2: return 45;
    default:
        throw std::invalid_argument("overlap_3c: deriv_order must be 0, 1 or 2");
    }
}

void compute_overlap_3c_validated(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const Overlap3cParams& params,
    double* out)
{
    const std::size_t nsets = overlap_3c_set_count(deriv_order);

    const std::size_t out_block =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1])) *
        static_cast<std::size_t>(axis_output_dim(c.l, params.axis_modes[2]));

    if (params.prescale == 0.0) {
        std::fill_n(out, nsets * out_block, 0.0);
        return;
    }

    if (a.l == 0 && b.l == 0 && c.l == 0) {
        compute_overlap_3c_sss(deriv_order, a, b, c, params.prescale, out);
        return;
    }

    const int la = a.l, lb = b.l, lc = c.l;
    const std::size_t cart_block =
        static_cast<std::size_t>(ncart(la)) * ncart(lb) * ncart(lc);

    const bool all_identity_axes =
        is_identity_xl_axis(la, params.axis_modes[0]) &&
        is_identity_xl_axis(lb, params.axis_modes[1]) &&
        is_identity_xl_axis(lc, params.axis_modes[2]);

    const std::array<int, 4> l_arr{la, lb, lc, 0};
    const std::array<ShellAxisMode, 4> modes{
        params.axis_modes[0],
        params.axis_modes[1],
        params.axis_modes[2],
        ShellAxisMode::xl_cartesian,
    };

    if (deriv_order == 0) {
        if (all_identity_axes) {
            double* out_ptrs[1] = {out};
            if (!compute_overlap_3c_active_xl<0>(a, b, c, 0, 1, 2, out_ptrs)) {
                std::fill_n(out, out_block, 0.0);
                return;
            }
            if (params.prescale != 1.0) {
                for (std::size_t u = 0; u < out_block; ++u) out[u] *= params.prescale;
            }
            return;
        }
        double stack_cart[512];
        double* cart_ptr = stack_cart;
        if (cart_block > 512) {
            auto& scr = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>();
            scr.cart_buf.resize(cart_block);
            cart_ptr = scr.cart_buf.data();
        }
        double* out_ptrs[1] = {cart_ptr};
        if (!compute_overlap_3c_active_xl<0>(a, b, c, 0, 1, 2, out_ptrs)) {
            std::fill_n(out, out_block, 0.0);
            return;
        }
        apply_global_xl_transform_to_modes(l_arr, modes, params.prescale, cart_ptr, out);
        return;
    }

    // Choose omitted center Z (largest angular momentum) for translational invariance.
    int Z = 0;
    if (lb > la && lb >= lc) Z = 1;
    else if (lc > la && lc > lb) Z = 2;
    int act[2];
    {
        int ka = 0;
        for (int m = 0; m < 3; ++m) {
            if (m != Z) act[ka++] = m;
        }
    }
    const int X = act[0];
    const int Y = act[1];  // X < Y

    if (deriv_order == 1) {
        if (all_identity_axes && params.prescale == 1.0) {
            double* dX = out + static_cast<std::size_t>(3 * X) * out_block;
            double* dY = out + static_cast<std::size_t>(3 * Y) * out_block;
            double* dZ = out + static_cast<std::size_t>(3 * Z) * out_block;
            double* out_ptrs[6] = {
                dX, dX + out_block, dX + 2 * out_block,
                dY, dY + out_block, dY + 2 * out_block,
            };
            if (!compute_overlap_3c_active_xl<1>(a, b, c, X, Y, Z, out_ptrs)) {
                std::fill_n(out, nsets * out_block, 0.0);
                return;
            }
            neg_sum_blocks(dX, dY, dZ, 3 * out_block);
            return;
        }

        double stack_cart[6 * 256];
        double* cart_ptr = stack_cart;
        if (cart_block > 256) {
            auto& scr = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>();
            scr.cart_buf.resize(6 * cart_block);
            cart_ptr = scr.cart_buf.data();
        }
        double* out_ptrs[6];
        for (int m = 0; m < 6; ++m) {
            out_ptrs[m] = cart_ptr + static_cast<std::size_t>(m) * cart_block;
        }
        if (!compute_overlap_3c_active_xl<1>(a, b, c, X, Y, Z, out_ptrs)) {
            std::fill_n(out, nsets * out_block, 0.0);
            return;
        }

        double* out_X = out + static_cast<std::size_t>(3 * X) * out_block;
        double* out_Y = out + static_cast<std::size_t>(3 * Y) * out_block;
        double* out_Z = out + static_cast<std::size_t>(3 * Z) * out_block;
        apply_global_xl_transform_batch_to_modes(l_arr, modes, 3, params.prescale, cart_ptr, out_X);
        apply_global_xl_transform_batch_to_modes(
            l_arr, modes, 3, params.prescale, cart_ptr + 3 * cart_block, out_Y);
        neg_sum_blocks(out_X, out_Y, out_Z, 3 * out_block);
        return;
    }

    // deriv_order == 2: transform ONLY 21 active sets, reconstruct 24 omitted sets in output space.
    auto hess_out_slot = [&](int P, int Q) -> double* {
        if (P > Q) std::swap(P, Q);
        return out + static_cast<std::size_t>(tri_index(9, P, Q)) * out_block;
    };

    if (all_identity_axes && params.prescale == 1.0) {
        double* out_ptrs[21] = {
            hess_out_slot(3 * X + 0, 3 * X + 0), hess_out_slot(3 * X + 0, 3 * X + 1),
            hess_out_slot(3 * X + 0, 3 * X + 2), hess_out_slot(3 * X + 1, 3 * X + 1),
            hess_out_slot(3 * X + 1, 3 * X + 2), hess_out_slot(3 * X + 2, 3 * X + 2),
            hess_out_slot(3 * Y + 0, 3 * Y + 0), hess_out_slot(3 * Y + 0, 3 * Y + 1),
            hess_out_slot(3 * Y + 0, 3 * Y + 2), hess_out_slot(3 * Y + 1, 3 * Y + 1),
            hess_out_slot(3 * Y + 1, 3 * Y + 2), hess_out_slot(3 * Y + 2, 3 * Y + 2),
            hess_out_slot(3 * X + 0, 3 * Y + 0), hess_out_slot(3 * X + 0, 3 * Y + 1),
            hess_out_slot(3 * X + 0, 3 * Y + 2), hess_out_slot(3 * X + 1, 3 * Y + 0),
            hess_out_slot(3 * X + 1, 3 * Y + 1), hess_out_slot(3 * X + 1, 3 * Y + 2),
            hess_out_slot(3 * X + 2, 3 * Y + 0), hess_out_slot(3 * X + 2, 3 * Y + 1),
            hess_out_slot(3 * X + 2, 3 * Y + 2),
        };
        if (!compute_overlap_3c_active_xl<2>(a, b, c, X, Y, Z, out_ptrs)) {
            std::fill_n(out, nsets * out_block, 0.0);
            return;
        }
    } else {
        double stack_buf[21 * 64 * 2];
        double* cart_ptr = nullptr;
        double* act_out = nullptr;
        if (cart_block <= 64 && out_block <= 64) {
            cart_ptr = stack_buf;
            act_out = stack_buf + 21 * cart_block;
        } else {
            auto& scr = engine_scratch_slot<ScratchSlot::Overlap3c, Overlap3cScratch>();
            scr.cart_buf.resize(21 * (cart_block + out_block));
            cart_ptr = scr.cart_buf.data();
            act_out = cart_ptr + 21 * cart_block;
        }
        double* out_ptrs[21];
        for (int s = 0; s < 21; ++s) {
            out_ptrs[s] = cart_ptr + static_cast<std::size_t>(s) * cart_block;
        }
        if (!compute_overlap_3c_active_xl<2>(a, b, c, X, Y, Z, out_ptrs)) {
            std::fill_n(out, nsets * out_block, 0.0);
            return;
        }
        apply_global_xl_transform_batch_to_modes(l_arr, modes, 21, params.prescale, cart_ptr, act_out);

        const std::size_t bytes = out_block * sizeof(double);
        int kxx = 0, kyy = 6, kxy = 12;
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                std::memcpy(hess_out_slot(3 * X + i, 3 * X + j),
                            act_out + static_cast<std::size_t>(kxx++) * out_block, bytes);
                std::memcpy(hess_out_slot(3 * Y + i, 3 * Y + j),
                            act_out + static_cast<std::size_t>(kyy++) * out_block, bytes);
            }
            for (int j = 0; j < 3; ++j) {
                std::memcpy(hess_out_slot(3 * X + i, 3 * Y + j),
                            act_out + static_cast<std::size_t>(kxy++) * out_block, bytes);
            }
        }
    }

    // Reconstruct the 24 Z-center Hessian blocks in the smaller output space.
    for (int ia = 0; ia < 2; ++ia) {
        const int ctr = act[ia];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                neg_sum_blocks(
                    hess_out_slot(3 * ctr + i, 3 * X + j),
                    hess_out_slot(3 * ctr + i, 3 * Y + j),
                    hess_out_slot(3 * ctr + i, 3 * Z + j),
                    out_block);
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            neg_sum_blocks(
                hess_out_slot(3 * X + i, 3 * Z + j),
                hess_out_slot(3 * Y + i, 3 * Z + j),
                hess_out_slot(3 * Z + i, 3 * Z + j),
                out_block);
        }
    }
}

}  // namespace libaoint::engine
