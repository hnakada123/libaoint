// SPDX-License-Identifier: Apache-2.0

#include "overlap_3c.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kTableMaxL = 7;  // 7 (d0), 6+1 (d1), 5+2 (d2)
constexpr int kMaxFlat1D = (kTableMaxL + 1) * (kTableMaxL + 1) * (kTableMaxL + 1);  // 512

void validate_shell_3c(const md_eri::Shell& s, int max_l)
{
    if (s.l < 0 || s.l > max_l) {
        throw std::invalid_argument(
            "overlap_3c: shell angular momentum " + std::to_string(s.l) +
            " is outside [0, " + std::to_string(max_l) + "]");
    }
    if (s.primitives.empty()) {
        throw std::invalid_argument("overlap_3c: shell must contain at least one primitive");
    }
    if (!std::isfinite(s.center[0]) || !std::isfinite(s.center[1]) ||
        !std::isfinite(s.center[2])) {
        throw std::invalid_argument("overlap_3c: shell center coordinates must be finite");
    }
    for (const auto& p : s.primitives) {
        if (!(p.exponent > 0.0) || !std::isfinite(p.exponent)) {
            throw std::invalid_argument(
                "overlap_3c: primitive exponents must be positive and finite");
        }
        if (!std::isfinite(p.coefficient)) {
            throw std::invalid_argument("overlap_3c: primitive coefficients must be finite");
        }
    }
}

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

struct TripletAxisIdx {
    std::uint16_t ix;
    std::uint16_t iy;
    std::uint16_t iz;
};

constexpr int kPrecompIdxMaxL = 4;

struct PrecompTripletIdxTable {
    int offset[kPrecompIdxMaxL + 1][kPrecompIdxMaxL + 1][kPrecompIdxMaxL + 1]{};
    std::vector<TripletAxisIdx> data;
};

const PrecompTripletIdxTable& precomp_triplet_idx_table()
{
    static const PrecompTripletIdxTable tbl = []() {
        PrecompTripletIdxTable t;
        t.data.reserve(42875);
        for (int la = 0; la <= kPrecompIdxMaxL; ++la) {
            const auto& ca_vec = md_eri::cartesian_components(la);
            const int na = ncart(la);
            for (int lb = 0; lb <= kPrecompIdxMaxL; ++lb) {
                const auto& cb_vec = md_eri::cartesian_components(lb);
                const int nb = ncart(lb);
                for (int lc = 0; lc <= kPrecompIdxMaxL; ++lc) {
                    const auto& cc_vec = md_eri::cartesian_components(lc);
                    const int nc = ncart(lc);
                    const int dj = lc + 1;
                    const int di = (lb + 1) * dj;
                    t.offset[la][lb][lc] = static_cast<int>(t.data.size());
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = ca_vec[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = cb_vec[static_cast<std::size_t>(ib)];
                            for (int ic = 0; ic < nc; ++ic) {
                                const auto& cc = cc_vec[static_cast<std::size_t>(ic)];
                                t.data.push_back({
                                    static_cast<std::uint16_t>(ca.lx * di + cb.lx * dj + cc.lx),
                                    static_cast<std::uint16_t>(ca.ly * di + cb.ly * dj + cc.ly),
                                    static_cast<std::uint16_t>(ca.lz * di + cb.lz * dj + cc.lz),
                                });
                            }
                        }
                    }
                }
            }
        }
        return t;
    }();
    return tbl;
}

const TripletAxisIdx* build_or_get_triplet_idx(
    int la, int lb, int lc,
    std::vector<TripletAxisIdx>& fallback)
{
    if (la <= kPrecompIdxMaxL && lb <= kPrecompIdxMaxL && lc <= kPrecompIdxMaxL) [[likely]] {
        const auto& tbl = precomp_triplet_idx_table();
        return tbl.data.data() + tbl.offset[la][lb][lc];
    }
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
    const int dj = lc + 1;
    const int di = (lb + 1) * dj;
    fallback.resize(static_cast<std::size_t>(na) * nb * nc);
    const auto& ca_vec = md_eri::cartesian_components(la);
    const auto& cb_vec = md_eri::cartesian_components(lb);
    const auto& cc_vec = md_eri::cartesian_components(lc);
    std::size_t pos = 0;
    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = ca_vec[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = cb_vec[static_cast<std::size_t>(ib)];
            for (int ic = 0; ic < nc; ++ic) {
                const auto& cc = cc_vec[static_cast<std::size_t>(ic)];
                fallback[pos++] = {
                    static_cast<std::uint16_t>(ca.lx * di + cb.lx * dj + cc.lx),
                    static_cast<std::uint16_t>(ca.ly * di + cb.ly * dj + cc.ly),
                    static_cast<std::uint16_t>(ca.lz * di + cb.lz * dj + cc.lz),
                };
            }
        }
    }
    return fallback.data();
}

// Compact flat 1D Obara-Saika 3-center overlap table s[(i*(jmax+1) + j)*(kmax+1) + k].
inline void compute_overlap_3c_1d_flat(
    int imax, int jmax, int kmax,
    double sigma, double ga, double gb, double gc,
    double* __restrict__ s) noexcept
{
    const int sj = kmax + 1;
    const int si = (jmax + 1) * sj;
    s[0] = 1.0;
    for (int i = 0; i < imax; ++i) {
        double v = ga * s[i * si];
        if (i > 0) v += sigma * static_cast<double>(i) * s[(i - 1) * si];
        s[(i + 1) * si] = v;
    }
    for (int i = 0; i <= imax; ++i) {
        double* si_cur = s + i * si;
        const double* si_prev = si_cur - si;
        const double fi = sigma * static_cast<double>(i);
        for (int j = 0; j < jmax; ++j) {
            double v = gb * si_cur[j * sj];
            if (i > 0) v += fi * si_prev[j * sj];
            if (j > 0) v += sigma * static_cast<double>(j) * si_cur[(j - 1) * sj];
            si_cur[(j + 1) * sj] = v;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        double* si_cur = s + i * si;
        const double* si_prev = si_cur - si;
        const double fi = sigma * static_cast<double>(i);
        for (int j = 0; j <= jmax; ++j) {
            double* sij_cur = si_cur + j * sj;
            const double* sij_iprev = si_prev + j * sj;
            const double* sij_jprev = sij_cur - sj;
            const double fj = sigma * static_cast<double>(j);
            for (int k = 0; k < kmax; ++k) {
                double v = gc * sij_cur[k];
                if (i > 0) v += fi * sij_iprev[k];
                if (j > 0) v += fj * sij_jprev[k];
                if (k > 0) v += sigma * static_cast<double>(k) * sij_cur[k - 1];
                sij_cur[k + 1] = v;
            }
        }
    }
}

// 2D Obara-Saika table s[i*(jmax+1) + j] when kmax == 0 (3rd shell is s).
template <class Val>
inline void compute_overlap_2c_1d_flat(
    int imax, int jmax,
    const Val& seed,
    const Val& sigma,
    const Val& ga,
    const Val& gb,
    Val* __restrict__ s) noexcept
{
    const int sj = jmax + 1;
    s[0] = seed;
    for (int i = 0; i < imax; ++i) {
        Val v = ga * s[i * sj];
        if (i > 0) v += (sigma * Val(static_cast<double>(i))) * s[(i - 1) * sj];
        s[(i + 1) * sj] = v;
    }
    for (int i = 0; i <= imax; ++i) {
        Val* cur = s + i * sj;
        const Val* prev = cur - sj;
        const Val fi = sigma * Val(static_cast<double>(i));
        for (int j = 0; j < jmax; ++j) {
            Val v = gb * cur[j];
            if (i > 0) v += fi * prev[j];
            if (j > 0) v += (sigma * Val(static_cast<double>(j))) * cur[j - 1];
            cur[j + 1] = v;
        }
    }
}

inline double d1_center_flat(
    const double* __restrict__ s, int si, int sj,
    int ctr, double two_a, int i, int j, int k) noexcept
{
    const int base = i * si + j * sj + k;
    if (ctr == 0) {
        double v = two_a * s[base + si];
        if (i > 0) v -= static_cast<double>(i) * s[base - si];
        return v;
    }
    if (ctr == 1) {
        double v = two_a * s[base + sj];
        if (j > 0) v -= static_cast<double>(j) * s[base - sj];
        return v;
    }
    double v = two_a * s[base + 1];
    if (k > 0) v -= static_cast<double>(k) * s[base - 1];
    return v;
}

inline double d2_same_center_flat(
    const double* __restrict__ s, int si, int sj,
    int ctr, double two_a, int i, int j, int k) noexcept
{
    const double four_a2 = two_a * two_a;
    const int base = i * si + j * sj + k;
    if (ctr == 0) {
        double v = four_a2 * s[base + 2 * si] - two_a * static_cast<double>(2 * i + 1) * s[base];
        if (i >= 2) v += static_cast<double>(i * (i - 1)) * s[base - 2 * si];
        return v;
    }
    if (ctr == 1) {
        double v = four_a2 * s[base + 2 * sj] - two_a * static_cast<double>(2 * j + 1) * s[base];
        if (j >= 2) v += static_cast<double>(j * (j - 1)) * s[base - 2 * sj];
        return v;
    }
    double v = four_a2 * s[base + 2] - two_a * static_cast<double>(2 * k + 1) * s[base];
    if (k >= 2) v += static_cast<double>(k * (k - 1)) * s[base - 2];
    return v;
}

inline double d2_cross_center_flat(
    const double* __restrict__ s, int si, int sj,
    int c1, int c2, double two_a1, double two_a2, int i, int j, int k) noexcept
{
    const double four_a12 = two_a1 * two_a2;
    const int base = i * si + j * sj + k;
    if (c1 == 0 && c2 == 1) {
        double v = four_a12 * s[base + si + sj];
        if (j > 0) v -= two_a1 * static_cast<double>(j) * s[base + si - sj];
        if (i > 0) v -= two_a2 * static_cast<double>(i) * s[base - si + sj];
        if (i > 0 && j > 0) v += static_cast<double>(i * j) * s[base - si - sj];
        return v;
    }
    if (c1 == 0 && c2 == 2) {
        double v = four_a12 * s[base + si + 1];
        if (k > 0) v -= two_a1 * static_cast<double>(k) * s[base + si - 1];
        if (i > 0) v -= two_a2 * static_cast<double>(i) * s[base - si + 1];
        if (i > 0 && k > 0) v += static_cast<double>(i * k) * s[base - si - 1];
        return v;
    }
    // c1 == 1 && c2 == 2
    double v = four_a12 * s[base + sj + 1];
    if (k > 0) v -= two_a1 * static_cast<double>(k) * s[base + sj - 1];
    if (j > 0) v -= two_a2 * static_cast<double>(j) * s[base - sj + 1];
    if (j > 0 && k > 0) v += static_cast<double>(j * k) * s[base - sj - 1];
    return v;
}

inline void neg_sum_blocks(
    const double* __restrict__ b0,
    const double* __restrict__ b1,
    double* __restrict__ dst,
    std::size_t n) noexcept
{
    std::size_t u = 0;
    for (; u + 4 <= n; u += 4) {
        (-(Vec4d::loadu(b0 + u) + Vec4d::loadu(b1 + u))).storeu(dst + u);
    }
    for (; u < n; ++u) {
        dst[u] = -(b0[u] + b1[u]);
    }
}

// Register-only closed-form fast path for (s | s | s) d0, d1, d2.
void compute_overlap_3c_sss(
    int deriv_order,
    const md_eri::Shell& a_in,
    const md_eri::Shell& b_in,
    const md_eri::Shell& c_in,
    double prescale,
    double* out) noexcept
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
    const md_eri::Shell& a = *pa;
    const md_eri::Shell& b = *pb;
    const md_eri::Shell& c = *pc;

    const double abx = a.center[0] - b.center[0];
    const double aby = a.center[1] - b.center[1];
    const double abz = a.center[2] - b.center[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;
    const double bcx = b.center[0] - c.center[0];
    const double bcy = b.center[1] - c.center[1];
    const double bcz = b.center[2] - c.center[2];
    const bool all_colocated = (ab2 == 0.0) && (bcx * bcx + bcy * bcy + bcz * bcz == 0.0);

    const std::size_t ka = a.primitives.size();
    const std::size_t kb = b.primitives.size();
    const std::size_t kc = c.primitives.size();

    double stack_amp[64];
    std::vector<double> heap_amp;
    double* amp_a = nullptr;
    double* amp_b = nullptr;
    double* amp_c = nullptr;
    double max_amp_c_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() noexcept {
        if (amps_ready) return;
        amps_ready = true;
        const std::size_t tot = ka + kb + kc;
        double* base = stack_amp;
        if (tot > 64) {
            heap_amp.resize(tot);
            base = heap_amp.data();
        }
        amp_a = base;
        amp_b = base + ka;
        amp_c = base + ka + kb;
        for (std::size_t i = 0; i < ka; ++i) {
            amp_a[i] = prim_amp_bound(a.primitives[i].coefficient, a.primitives[i].exponent, 0, deriv_order);
        }
        for (std::size_t i = 0; i < kb; ++i) {
            amp_b[i] = prim_amp_bound(b.primitives[i].coefficient, b.primitives[i].exponent, 0, deriv_order);
        }
        double max_c = 0.0;
        for (std::size_t i = 0; i < kc; ++i) {
            amp_c[i] = prim_amp_bound(c.primitives[i].coefficient, c.primitives[i].exponent, 0, deriv_order);
            max_c = std::max(max_c, amp_c[i]);
        }
        max_amp_c_scaled = max_c * static_cast<double>(kc) * 6.2;
    };

    if (deriv_order == 0) {
        double gamma_arr[64], cc_arr[64];
        std::vector<double> heap_c;
        double *g_ptr = gamma_arr, *c_ptr = cc_arr;
        if (kc > 64) {
            heap_c.resize(2 * kc);
            g_ptr = heap_c.data();
            c_ptr = g_ptr + kc;
        }
        for (std::size_t ic = 0; ic < kc; ++ic) {
            g_ptr[ic] = c.primitives[ic].exponent;
            c_ptr[ic] = c.primitives[ic].coefficient;
        }

        double sum = 0.0;
        Vec4d vsum(0.0);
        for (std::size_t ia = 0; ia < ka; ++ia) {
            const double alpha = a.primitives[ia].exponent;
            const double ca = a.primitives[ia].coefficient;
            if (ca == 0.0) continue;
            for (std::size_t ib = 0; ib < kb; ++ib) {
                const double beta = b.primitives[ib].exponent;
                const double cb = b.primitives[ib].coefficient;
                if (cb == 0.0) continue;
                const double p = alpha + beta;
                const double inv_p = 1.0 / p;
                const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
                const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
                const double kab = exp_ab * ca * cb;
                if (kab == 0.0) continue;
                if (!all_colocated && arg_ab > 36.0) {
                    ensure_amps();
                    if (std::abs(kab) * max_amp_c_scaled * (inv_p * std::sqrt(inv_p)) < 1.0e-19) {
                        continue;
                    }
                }

                const double Px = (alpha * a.center[0] + beta * b.center[0]) * inv_p;
                const double Py = (alpha * a.center[1] + beta * b.center[1]) * inv_p;
                const double Pz = (alpha * a.center[2] + beta * b.center[2]) * inv_p;
                const double pcx = Px - c.center[0];
                const double pcy = Py - c.center[1];
                const double pcz = Pz - c.center[2];
                const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

                std::size_t ic = 0;
                if (kc >= 4) {
                    const Vec4d vp(p);
                    const Vec4d vkab(kab);
                    const Vec4d vpi(kPi);
                    const Vec4d v_neg_ppc2(-p * pc2);
                    for (; ic + 4 <= kc; ic += 4) {
                        const Vec4d vg = Vec4d::loadu(g_ptr + ic);
                        const Vec4d vc = Vec4d::loadu(c_ptr + ic);
                        const Vec4d inv_eta = Vec4d(1.0) / (vp + vg);
                        const Vec4d exp_pc = (pc2 == 0.0) ? Vec4d(1.0) : vec4_exp(v_neg_ppc2 * vg * inv_eta);
                        const Vec4d pi_eta = vpi * inv_eta;
                        vsum += pi_eta * vec4_sqrt(pi_eta) * (vkab * vc * exp_pc);
                    }
                }
                for (; ic < kc; ++ic) {
                    const double gamma = g_ptr[ic];
                    const double cc = c_ptr[ic];
                    if (cc == 0.0) continue;
                    const double inv_eta = 1.0 / (p + gamma);
                    const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                    if (!all_colocated && (arg_ab + arg_pc) > 42.0 && arg_pc > 6.0) {
                        if (std::abs(kab * cc) * 6.2 * (inv_eta * std::sqrt(inv_eta)) *
                            fast_exp_scalar(-arg_pc) < 1.0e-19) {
                            continue;
                        }
                    }
                    const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                    const double kabc = kab * cc * exp_pc;
                    if (kabc == 0.0) continue;
                    const double pi_over_eta = kPi * inv_eta;
                    sum += pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                }
            }
        }
        out[0] = prescale * (sum + hsum(vsum));
        return;
    }

    if (deriv_order == 1) {
        double gamma_arr[64], cc_arr[64];
        std::vector<double> heap_c;
        double *g_ptr = gamma_arr, *c_ptr = cc_arr;
        if (kc > 64) {
            heap_c.resize(2 * kc);
            g_ptr = heap_c.data();
            c_ptr = g_ptr + kc;
        }
        for (std::size_t ic = 0; ic < kc; ++ic) {
            g_ptr[ic] = c.primitives[ic].exponent;
            c_ptr[ic] = c.primitives[ic].coefficient;
        }

        double dA0 = 0.0, dA1 = 0.0, dA2 = 0.0;
        double dB0 = 0.0, dB1 = 0.0, dB2 = 0.0;
        Vec4d vdA0(0.0), vdA1(0.0), vdA2(0.0);
        Vec4d vdB0(0.0), vdB1(0.0), vdB2(0.0);
        for (std::size_t ia = 0; ia < ka; ++ia) {
            const double alpha = a.primitives[ia].exponent;
            const double ca = a.primitives[ia].coefficient;
            if (ca == 0.0) continue;
            const double two_a = 2.0 * alpha;
            for (std::size_t ib = 0; ib < kb; ++ib) {
                const double beta = b.primitives[ib].exponent;
                const double cb = b.primitives[ib].coefficient;
                if (cb == 0.0) continue;
                const double two_b = 2.0 * beta;
                const double p = alpha + beta;
                const double inv_p = 1.0 / p;
                const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
                if (!all_colocated && arg_ab > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                       (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
                const double kab = exp_ab * ca * cb;
                if (kab == 0.0) continue;

                const double pPx = alpha * a.center[0] + beta * b.center[0];
                const double pPy = alpha * a.center[1] + beta * b.center[1];
                const double pPz = alpha * a.center[2] + beta * b.center[2];
                const double pcx = pPx * inv_p - c.center[0];
                const double pcy = pPy * inv_p - c.center[1];
                const double pcz = pPz * inv_p - c.center[2];
                const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

                std::size_t ic = 0;
                if (kc >= 4) {
                    const Vec4d vp(p), vkab(kab), vpi(kPi), v_neg_ppc2(-p * pc2);
                    const Vec4d vpPx(pPx), vpPy(pPy), vpPz(pPz);
                    const Vec4d vc0(c.center[0]), vc1(c.center[1]), vc2(c.center[2]);
                    const Vec4d va0(a.center[0]), va1(a.center[1]), va2(a.center[2]);
                    const Vec4d vb0(b.center[0]), vb1(b.center[1]), vb2(b.center[2]);
                    const Vec4d v2a(two_a), v2b(two_b);
                    for (; ic + 4 <= kc; ic += 4) {
                        const Vec4d vg = Vec4d::loadu(g_ptr + ic);
                        const Vec4d vc = Vec4d::loadu(c_ptr + ic);
                        const Vec4d inv_eta = Vec4d(1.0) / (vp + vg);
                        const Vec4d exp_pc = (pc2 == 0.0) ? Vec4d(1.0) : vec4_exp(v_neg_ppc2 * vg * inv_eta);
                        const Vec4d pi_eta = vpi * inv_eta;
                        const Vec4d pref = pi_eta * vec4_sqrt(pi_eta) * (vkab * vc * exp_pc);
                        const Vec4d Gx = (vpPx + vg * vc0) * inv_eta;
                        const Vec4d Gy = (vpPy + vg * vc1) * inv_eta;
                        const Vec4d Gz = (vpPz + vg * vc2) * inv_eta;
                        vdA0 += pref * (v2a * (Gx - va0));
                        vdA1 += pref * (v2a * (Gy - va1));
                        vdA2 += pref * (v2a * (Gz - va2));
                        vdB0 += pref * (v2b * (Gx - vb0));
                        vdB1 += pref * (v2b * (Gy - vb1));
                        vdB2 += pref * (v2b * (Gz - vb2));
                    }
                }
                for (; ic < kc; ++ic) {
                    const double gamma = g_ptr[ic];
                    const double cc = c_ptr[ic];
                    if (cc == 0.0) continue;
                    const double inv_eta = 1.0 / (p + gamma);
                    const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                    if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                        ensure_amps();
                        const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                           (inv_eta * std::sqrt(inv_eta)) *
                                           fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                        if (bnd < 1.0e-19) continue;
                    }
                    const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                    const double kabc = kab * cc * exp_pc;
                    if (kabc == 0.0) continue;

                    const double pi_over_eta = kPi * inv_eta;
                    const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                    const double Gx = (pPx + gamma * c.center[0]) * inv_eta;
                    const double Gy = (pPy + gamma * c.center[1]) * inv_eta;
                    const double Gz = (pPz + gamma * c.center[2]) * inv_eta;
                    dA0 += pref * (two_a * (Gx - a.center[0]));
                    dA1 += pref * (two_a * (Gy - a.center[1]));
                    dA2 += pref * (two_a * (Gz - a.center[2]));
                    dB0 += pref * (two_b * (Gx - b.center[0]));
                    dB1 += pref * (two_b * (Gy - b.center[1]));
                    dB2 += pref * (two_b * (Gz - b.center[2]));
                }
            }
        }
        out[0] = prescale * (dA0 + hsum(vdA0));
        out[1] = prescale * (dA1 + hsum(vdA1));
        out[2] = prescale * (dA2 + hsum(vdA2));
        out[3] = prescale * (dB0 + hsum(vdB0));
        out[4] = prescale * (dB1 + hsum(vdB1));
        out[5] = prescale * (dB2 + hsum(vdB2));
        out[6] = -(out[0] + out[3]);
        out[7] = -(out[1] + out[4]);
        out[8] = -(out[2] + out[5]);
        return;
    }

    // deriv_order == 2 on (s|s|s): X = 0 (A), Y = 1 (B), Z = 2 (C).
    double gamma_arr[64], cc_arr[64];
    std::vector<double> heap_c;
    double *g_ptr = gamma_arr, *c_ptr = cc_arr;
    if (kc > 64) {
        heap_c.resize(2 * kc);
        g_ptr = heap_c.data();
        c_ptr = g_ptr + kc;
    }
    for (std::size_t ic = 0; ic < kc; ++ic) {
        g_ptr[ic] = c.primitives[ic].exponent;
        c_ptr[ic] = c.primitives[ic].coefficient;
    }

    double hxx[6]{}, hyy[6]{}, hxy[9]{};
    Vec4d vhxx[6], vhyy[6], vhxy[9];
    for (int k = 0; k < 6; ++k) {
        vhxx[k] = Vec4d(0.0);
        vhyy[k] = Vec4d(0.0);
    }
    for (int k = 0; k < 9; ++k) vhxy[k] = Vec4d(0.0);

    for (std::size_t ia = 0; ia < ka; ++ia) {
        const double alpha = a.primitives[ia].exponent;
        const double ca = a.primitives[ia].coefficient;
        if (ca == 0.0) continue;
        const double two_a = 2.0 * alpha;
        for (std::size_t ib = 0; ib < kb; ++ib) {
            const double beta = b.primitives[ib].exponent;
            const double cb = b.primitives[ib].coefficient;
            if (cb == 0.0) continue;
            const double two_b = 2.0 * beta;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            if (!all_colocated && arg_ab > 40.0) {
                ensure_amps();
                const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
            const double kab = exp_ab * ca * cb;
            if (kab == 0.0) continue;

            const double pPx = alpha * a.center[0] + beta * b.center[0];
            const double pPy = alpha * a.center[1] + beta * b.center[1];
            const double pPz = alpha * a.center[2] + beta * b.center[2];
            const double pcx = pPx * inv_p - c.center[0];
            const double pcy = pPy * inv_p - c.center[1];
            const double pcz = pPz * inv_p - c.center[2];
            const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

            std::size_t ic = 0;
            if (kc >= 4) {
                const Vec4d vp(p), vkab(kab), vpi(kPi), v_neg_ppc2(-p * pc2);
                const Vec4d vpPx(pPx), vpPy(pPy), vpPz(pPz);
                const Vec4d vc0(c.center[0]), vc1(c.center[1]), vc2(c.center[2]);
                const Vec4d va0(a.center[0]), va1(a.center[1]), va2(a.center[2]);
                const Vec4d vb0(b.center[0]), vb1(b.center[1]), vb2(b.center[2]);
                const Vec4d valpha(alpha), vbeta(beta), v2a(two_a), v2b(two_b), v2ab(two_a * beta);
                for (; ic + 4 <= kc; ic += 4) {
                    const Vec4d vg = Vec4d::loadu(g_ptr + ic);
                    const Vec4d vc = Vec4d::loadu(c_ptr + ic);
                    const Vec4d inv_eta = Vec4d(1.0) / (vp + vg);
                    const Vec4d exp_pc = (pc2 == 0.0) ? Vec4d(1.0) : vec4_exp(v_neg_ppc2 * vg * inv_eta);
                    const Vec4d pi_eta = vpi * inv_eta;
                    const Vec4d pref = pi_eta * vec4_sqrt(pi_eta) * (vkab * vc * exp_pc);
                    const Vec4d Gx = (vpPx + vg * vc0) * inv_eta;
                    const Vec4d Gy = (vpPy + vg * vc1) * inv_eta;
                    const Vec4d Gz = (vpPz + vg * vc2) * inv_eta;

                    const Vec4d gx0 = v2a * (Gx - va0);
                    const Vec4d gx1 = v2a * (Gy - va1);
                    const Vec4d gx2 = v2a * (Gz - va2);
                    const Vec4d gy0 = v2b * (Gx - vb0);
                    const Vec4d gy1 = v2b * (Gy - vb1);
                    const Vec4d gy2 = v2b * (Gz - vb2);

                    const Vec4d c_xx = v2a * (valpha * inv_eta - Vec4d(1.0));
                    const Vec4d c_yy = v2b * (vbeta * inv_eta - Vec4d(1.0));
                    const Vec4d c_xy = v2ab * inv_eta;

                    vhxx[0] += pref * (gx0 * gx0 + c_xx);
                    vhxx[1] += pref * (gx0 * gx1);
                    vhxx[2] += pref * (gx0 * gx2);
                    vhxx[3] += pref * (gx1 * gx1 + c_xx);
                    vhxx[4] += pref * (gx1 * gx2);
                    vhxx[5] += pref * (gx2 * gx2 + c_xx);

                    vhyy[0] += pref * (gy0 * gy0 + c_yy);
                    vhyy[1] += pref * (gy0 * gy1);
                    vhyy[2] += pref * (gy0 * gy2);
                    vhyy[3] += pref * (gy1 * gy1 + c_yy);
                    vhyy[4] += pref * (gy1 * gy2);
                    vhyy[5] += pref * (gy2 * gy2 + c_yy);

                    vhxy[0] += pref * (gx0 * gy0 + c_xy);
                    vhxy[1] += pref * (gx0 * gy1);
                    vhxy[2] += pref * (gx0 * gy2);
                    vhxy[3] += pref * (gy0 * gx1);
                    vhxy[4] += pref * (gx1 * gy1 + c_xy);
                    vhxy[5] += pref * (gx1 * gy2);
                    vhxy[6] += pref * (gy0 * gx2);
                    vhxy[7] += pref * (gy1 * gx2);
                    vhxy[8] += pref * (gx2 * gy2 + c_xy);
                }
            }

            for (; ic < kc; ++ic) {
                const double gamma = g_ptr[ic];
                const double cc = c_ptr[ic];
                if (cc == 0.0) continue;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                const double kabc = kab * cc * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                const double Gx = (pPx + gamma * c.center[0]) * inv_eta;
                const double Gy = (pPy + gamma * c.center[1]) * inv_eta;
                const double Gz = (pPz + gamma * c.center[2]) * inv_eta;

                const double gx0 = two_a * (Gx - a.center[0]);
                const double gx1 = two_a * (Gy - a.center[1]);
                const double gx2 = two_a * (Gz - a.center[2]);
                const double gy0 = two_b * (Gx - b.center[0]);
                const double gy1 = two_b * (Gy - b.center[1]);
                const double gy2 = two_b * (Gz - b.center[2]);

                const double c_xx = two_a * (alpha * inv_eta - 1.0);
                const double c_yy = two_b * (beta * inv_eta - 1.0);
                const double c_xy = (two_a * beta) * inv_eta;

                hxx[0] += pref * (gx0 * gx0 + c_xx);
                hxx[1] += pref * (gx0 * gx1);
                hxx[2] += pref * (gx0 * gx2);
                hxx[3] += pref * (gx1 * gx1 + c_xx);
                hxx[4] += pref * (gx1 * gx2);
                hxx[5] += pref * (gx2 * gx2 + c_xx);

                hyy[0] += pref * (gy0 * gy0 + c_yy);
                hyy[1] += pref * (gy0 * gy1);
                hyy[2] += pref * (gy0 * gy2);
                hyy[3] += pref * (gy1 * gy1 + c_yy);
                hyy[4] += pref * (gy1 * gy2);
                hyy[5] += pref * (gy2 * gy2 + c_yy);

                hxy[0] += pref * (gx0 * gy0 + c_xy);
                hxy[1] += pref * (gx0 * gy1);
                hxy[2] += pref * (gx0 * gy2);
                hxy[3] += pref * (gy0 * gx1);
                hxy[4] += pref * (gx1 * gy1 + c_xy);
                hxy[5] += pref * (gx1 * gy2);
                hxy[6] += pref * (gy0 * gx2);
                hxy[7] += pref * (gy1 * gx2);
                hxy[8] += pref * (gx2 * gy2 + c_xy);
            }
        }
    }
    for (int k = 0; k < 6; ++k) {
        hxx[k] += hsum(vhxx[k]);
        hyy[k] += hsum(vhyy[k]);
    }
    for (int k = 0; k < 9; ++k) hxy[k] += hsum(vhxy[k]);

    auto hslot = [&](int P, int Q) -> double& {
        if (P > Q) std::swap(P, Q);
        return out[tri_index(9, P, Q)];
    };
    int kxx = 0, kyy = 0, kxy = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            hslot(i, j) = prescale * hxx[kxx++];
            hslot(3 + i, 3 + j) = prescale * hyy[kyy++];
        }
        for (int j = 0; j < 3; ++j) {
            hslot(i, 3 + j) = prescale * hxy[kxy++];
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

// Specialized 2D Obara-Saika + Vec4d c-primitive evaluator for <u | v | s> (s.l == 0, lu <= 4, lv <= 4).
PHMD_NOINLINE bool compute_overlap_3c_uvs_xl_d0(
    const md_eri::Shell& u,
    const md_eri::Shell& v,
    const md_eri::Shell& s_sh,
    std::size_t block,
    double* __restrict__ dst)
{
    const int lu = u.l;
    const int lv = v.l;
    const int n1d = (lu + 1) * (lv + 1);

    const double uvx = u.center[0] - v.center[0];
    const double uvy = u.center[1] - v.center[1];
    const double uvz = u.center[2] - v.center[2];
    const double uv2 = uvx * uvx + uvy * uvy + uvz * uvz;
    const double vsx = v.center[0] - s_sh.center[0];
    const double vsy = v.center[1] - s_sh.center[1];
    const double vsz = v.center[2] - s_sh.center[2];
    const bool all_colocated = (uv2 == 0.0) && (vsx * vsx + vsy * vsy + vsz * vsz == 0.0);

    const std::size_t ku = u.primitives.size();
    const std::size_t kv = v.primitives.size();
    const std::size_t ks = s_sh.primitives.size();
    if (ku == 0 || kv == 0 || ks == 0) return false;

    alignas(32) double stack_gs[68];
    alignas(32) double stack_cs[68];
    std::vector<double> heap_s;
    double* g_ptr = stack_gs;
    double* c_ptr = stack_cs;
    const std::size_t ks_alloc = (ks + 3u) & ~std::size_t(3u);
    if (ks_alloc > 64u) {
        heap_s.resize(2 * ks_alloc);
        g_ptr = heap_s.data();
        c_ptr = g_ptr + ks_alloc;
    }
    std::size_t ks_nz = 0;
    for (std::size_t ic = 0; ic < ks; ++ic) {
        const double cc = s_sh.primitives[ic].coefficient;
        if (cc == 0.0) continue;
        g_ptr[ks_nz] = s_sh.primitives[ic].exponent;
        c_ptr[ks_nz] = cc;
        ++ks_nz;
    }
    if (ks_nz == 0) return false;
    const std::size_t ks_pad = (ks_nz + 3u) & ~std::size_t(3u);
    for (std::size_t ic = ks_nz; ic < ks_pad; ++ic) {
        g_ptr[ic] = g_ptr[0];
        c_ptr[ic] = 0.0;
    }

    double stack_amp[64];
    std::vector<double> heap_amp;
    double *amp_u = nullptr, *amp_v = nullptr;
    double max_amp_s_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() noexcept {
        if (amps_ready) return;
        amps_ready = true;
        const std::size_t tot = ku + kv;
        double* base = stack_amp;
        if (tot > 64) {
            heap_amp.resize(tot);
            base = heap_amp.data();
        }
        amp_u = base;
        amp_v = base + ku;
        for (std::size_t i = 0; i < ku; ++i) {
            amp_u[i] = prim_amp_bound(u.primitives[i].coefficient, u.primitives[i].exponent, lu, 0);
        }
        for (std::size_t i = 0; i < kv; ++i) {
            amp_v[i] = prim_amp_bound(v.primitives[i].coefficient, v.primitives[i].exponent, lv, 0);
        }
        double max_s = 0.0;
        for (std::size_t i = 0; i < ks_nz; ++i) max_s = std::max(max_s, std::abs(c_ptr[i]));
        max_amp_s_scaled = max_s * static_cast<double>(ks_nz) * 6.2;
    };

    std::vector<TripletAxisIdx> fallback_idx;
    const TripletAxisIdx* idx_map = build_or_get_triplet_idx(lu, lv, 0, fallback_idx);

    if (ks_nz >= 2 && lu <= 4 && lv <= 4) {
        // Vec4d vectorization across 4 s-primitives simultaneously (block <= 15*15 = 225).
        Vec4d vacc[225];
        bool any_prim = false;
        const Vec4d vpi(kPi);
        const Vec4d one(1.0);
        const Vec4d vs0(s_sh.center[0]), vs1(s_sh.center[1]), vs2(s_sh.center[2]);
        const Vec4d vu0(u.center[0]), vu1(u.center[1]), vu2(u.center[2]);
        const Vec4d vv0(v.center[0]), vv1(v.center[1]), vv2(v.center[2]);

        for (std::size_t iu = 0; iu < ku; ++iu) {
            const double alpha = u.primitives[iu].exponent;
            const double cu = u.primitives[iu].coefficient;
            if (cu == 0.0) continue;
            for (std::size_t iv = 0; iv < kv; ++iv) {
                const double beta = v.primitives[iv].exponent;
                const double cv = v.primitives[iv].coefficient;
                if (cv == 0.0) continue;
                const double p = alpha + beta;
                const double inv_p = 1.0 / p;
                const double arg_uv = (uv2 == 0.0) ? 0.0 : (alpha * beta * inv_p * uv2);
                if (!all_colocated && arg_uv > 40.0) {
                    ensure_amps();
                    const double bnd = amp_u[iu] * amp_v[iv] * max_amp_s_scaled *
                                       (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_uv);
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_uv = (uv2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_uv);
                const double kuv = exp_uv * cu * cv;
                if (kuv == 0.0) continue;

                const double pPx = alpha * u.center[0] + beta * v.center[0];
                const double pPy = alpha * u.center[1] + beta * v.center[1];
                const double pPz = alpha * u.center[2] + beta * v.center[2];
                const double psx = pPx * inv_p - s_sh.center[0];
                const double psy = pPy * inv_p - s_sh.center[1];
                const double psz = pPz * inv_p - s_sh.center[2];
                const double ps2 = psx * psx + psy * psy + psz * psz;

                const Vec4d vp(p), vkuv(kuv), v_neg_pps2(-p * ps2);
                const Vec4d vpPx(pPx), vpPy(pPy), vpPz(pPz);

                for (std::size_t ic = 0; ic < ks_pad; ic += 4) {
                    const Vec4d vg = Vec4d::loadu(g_ptr + ic);
                    const Vec4d vc = Vec4d::loadu(c_ptr + ic);
                    const Vec4d inv_eta = one / (vp + vg);
                    const Vec4d exp_ps = (ps2 == 0.0) ? one : vec4_exp(v_neg_pps2 * vg * inv_eta);
                    const Vec4d pi_eta = vpi * inv_eta;
                    const Vec4d pref = pi_eta * vec4_sqrt(pi_eta) * (vkuv * vc * exp_ps);
                    const Vec4d sigma = Vec4d(0.5) * inv_eta;

                    const Vec4d Gx = (vpPx + vg * vs0) * inv_eta;
                    const Vec4d Gy = (vpPy + vg * vs1) * inv_eta;
                    const Vec4d Gz = (vpPz + vg * vs2) * inv_eta;

                    Vec4d sx[25], sy[25], sz[25];
                    compute_overlap_2c_1d_flat(lu, lv, pref, sigma, Gx - vu0, Gx - vv0, sx);
                    compute_overlap_2c_1d_flat(lu, lv, one,  sigma, Gy - vu1, Gy - vv1, sy);
                    compute_overlap_2c_1d_flat(lu, lv, one,  sigma, Gz - vu2, Gz - vv2, sz);

                    if (!any_prim) {
                        for (std::size_t e = 0; e < block; ++e) {
                            const auto& m = idx_map[e];
                            vacc[e] = sx[m.ix] * sy[m.iy] * sz[m.iz];
                        }
                        any_prim = true;
                    } else {
                        for (std::size_t e = 0; e < block; ++e) {
                            const auto& m = idx_map[e];
                            vacc[e] = vec4_fmadd(sx[m.ix] * sy[m.iy], sz[m.iz], vacc[e]);
                        }
                    }
                }
            }
        }
        if (!any_prim) return false;
        for (std::size_t e = 0; e < block; ++e) dst[e] = hsum(vacc[e]);
        return true;
    }

    // Scalar 2D Obara-Saika fast path (ks_nz == 1 or lu/lv > 4).
    double s2d[3][64];
    bool first_prim = true;
    for (std::size_t iu = 0; iu < ku; ++iu) {
        const double alpha = u.primitives[iu].exponent;
        const double cu = u.primitives[iu].coefficient;
        if (cu == 0.0) continue;
        for (std::size_t iv = 0; iv < kv; ++iv) {
            const double beta = v.primitives[iv].exponent;
            const double cv = v.primitives[iv].coefficient;
            if (cv == 0.0) continue;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_uv = (uv2 == 0.0) ? 0.0 : (alpha * beta * inv_p * uv2);
            if (!all_colocated && arg_uv > 40.0) {
                ensure_amps();
                const double bnd = amp_u[iu] * amp_v[iv] * max_amp_s_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_uv);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_uv = (uv2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_uv);
            const double kuv = exp_uv * cu * cv;
            if (kuv == 0.0) continue;

            const double pPx = alpha * u.center[0] + beta * v.center[0];
            const double pPy = alpha * u.center[1] + beta * v.center[1];
            const double pPz = alpha * u.center[2] + beta * v.center[2];
            const double psx = pPx * inv_p - s_sh.center[0];
            const double psy = pPy * inv_p - s_sh.center[1];
            const double psz = pPz * inv_p - s_sh.center[2];
            const double ps2 = psx * psx + psy * psy + psz * psz;

            for (std::size_t ic = 0; ic < ks_nz; ++ic) {
                const double gamma = g_ptr[ic];
                const double cc = c_ptr[ic];
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_ps = (ps2 == 0.0) ? 0.0 : (p * gamma * inv_eta * ps2);
                if (!all_colocated && (arg_uv + arg_ps) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_u[iu] * amp_v[iv] * std::abs(cc) * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_uv + arg_ps));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_ps = (ps2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ps);
                const double kuvs = kuv * cc * exp_ps;
                if (kuvs == 0.0) continue;

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kuvs;
                const double sigma = 0.5 * inv_eta;
                const double G0 = (pPx + gamma * s_sh.center[0]) * inv_eta;
                const double G1 = (pPy + gamma * s_sh.center[1]) * inv_eta;
                const double G2 = (pPz + gamma * s_sh.center[2]) * inv_eta;

                compute_overlap_2c_1d_flat(lu, lv, pref, sigma, G0 - u.center[0], G0 - v.center[0], s2d[0]);
                compute_overlap_2c_1d_flat(lu, lv, 1.0,  sigma, G1 - u.center[1], G1 - v.center[1], s2d[1]);
                compute_overlap_2c_1d_flat(lu, lv, 1.0,  sigma, G2 - u.center[2], G2 - v.center[2], s2d[2]);
                (void)n1d;

                const double* __restrict__ s0 = s2d[0];
                const double* __restrict__ s1 = s2d[1];
                const double* __restrict__ s2 = s2d[2];
                std::size_t e = 0;
                if (first_prim) {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(s0[m0.ix], s0[m1.ix], s0[m2.ix], s0[m3.ix]);
                        const Vec4d sy = Vec4d::make(s1[m0.iy], s1[m1.iy], s1[m2.iy], s1[m3.iy]);
                        const Vec4d sz = Vec4d::make(s2[m0.iz], s2[m1.iz], s2[m2.iz], s2[m3.iz]);
                        (sx * sy * sz).storeu(dst + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        dst[e] = s0[m.ix] * s1[m.iy] * s2[m.iz];
                    }
                    first_prim = false;
                } else {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(s0[m0.ix], s0[m1.ix], s0[m2.ix], s0[m3.ix]);
                        const Vec4d sy = Vec4d::make(s1[m0.iy], s1[m1.iy], s1[m2.iy], s1[m3.iy]);
                        const Vec4d sz = Vec4d::make(s2[m0.iz], s2[m1.iz], s2[m2.iz], s2[m3.iz]);
                        (Vec4d::loadu(dst + e) + sx * sy * sz).storeu(dst + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        dst[e] += s0[m.ix] * s1[m.iy] * s2[m.iz];
                    }
                }
            }
        }
    }
    return !first_prim;
}

// Evaluates ONLY the active derivative sets (1 for d0, 6 for d1, 21 for d2)
// in global x^l-normalized Cartesian space into `active_dst` [n_active * cart_block].
// Returns false if zero primitive triplets survived screening (caller fills `out` with 0).
PHMD_NOINLINE bool compute_overlap_3c_active_xl_d0(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    std::size_t block,
    double* __restrict__ dst)
{
    const int la = a.l, lb = b.l, lc = c.l;
    if (la == 0 || lb == 0 || lc == 0) {
        if (la > 0 && lb == 0 && lc == 0) {
            return (c.primitives.size() >= b.primitives.size())
                       ? compute_overlap_3c_uvs_xl_d0(a, b, c, block, dst)
                       : compute_overlap_3c_uvs_xl_d0(a, c, b, block, dst);
        }
        if (la == 0 && lb > 0 && lc == 0) {
            return (c.primitives.size() >= a.primitives.size())
                       ? compute_overlap_3c_uvs_xl_d0(b, a, c, block, dst)
                       : compute_overlap_3c_uvs_xl_d0(b, c, a, block, dst);
        }
        if (la == 0 && lb == 0 && lc > 0) {
            return (b.primitives.size() >= a.primitives.size())
                       ? compute_overlap_3c_uvs_xl_d0(c, a, b, block, dst)
                       : compute_overlap_3c_uvs_xl_d0(c, b, a, block, dst);
        }
        if (lc == 0) return compute_overlap_3c_uvs_xl_d0(a, b, c, block, dst);
        if (la == 0) return compute_overlap_3c_uvs_xl_d0(b, c, a, block, dst);
        return compute_overlap_3c_uvs_xl_d0(a, c, b, block, dst);
    }
    const int dj = lc + 1;
    const int di = (lb + 1) * dj;
    const int n1d = (la + 1) * di;

    const double abx = a.center[0] - b.center[0];
    const double aby = a.center[1] - b.center[1];
    const double abz = a.center[2] - b.center[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;
    const double bcx = b.center[0] - c.center[0];
    const double bcy = b.center[1] - c.center[1];
    const double bcz = b.center[2] - c.center[2];
    const bool all_colocated = (ab2 == 0.0) && (bcx * bcx + bcy * bcy + bcz * bcz == 0.0);

    const std::size_t ka = a.primitives.size();
    const std::size_t kb = b.primitives.size();
    const std::size_t kc = c.primitives.size();

    double stack_amp[64];
    std::vector<double> heap_amp;
    double *amp_a = nullptr, *amp_b = nullptr, *amp_c = nullptr;
    double max_amp_c_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() noexcept {
        if (amps_ready) return;
        amps_ready = true;
        const std::size_t tot = ka + kb + kc;
        double* base = stack_amp;
        if (tot > 64) {
            heap_amp.resize(tot);
            base = heap_amp.data();
        }
        amp_a = base;
        amp_b = base + ka;
        amp_c = base + ka + kb;
        for (std::size_t i = 0; i < ka; ++i) {
            amp_a[i] = prim_amp_bound(a.primitives[i].coefficient, a.primitives[i].exponent, la, 0);
        }
        for (std::size_t i = 0; i < kb; ++i) {
            amp_b[i] = prim_amp_bound(b.primitives[i].coefficient, b.primitives[i].exponent, lb, 0);
        }
        double max_c = 0.0;
        for (std::size_t i = 0; i < kc; ++i) {
            amp_c[i] = prim_amp_bound(c.primitives[i].coefficient, c.primitives[i].exponent, lc, 0);
            max_c = std::max(max_c, amp_c[i]);
        }
        max_amp_c_scaled = max_c * static_cast<double>(kc) * 6.2;
    };

    std::vector<TripletAxisIdx> fallback_idx;
    const TripletAxisIdx* idx_map = nullptr;

    double s[3][kMaxFlat1D];
    bool first_prim = true;

    for (std::size_t ia = 0; ia < ka; ++ia) {
        const double alpha = a.primitives[ia].exponent;
        const double ca = a.primitives[ia].coefficient;
        if (ca == 0.0) continue;
        for (std::size_t ib = 0; ib < kb; ++ib) {
            const double beta = b.primitives[ib].exponent;
            const double cb = b.primitives[ib].coefficient;
            if (cb == 0.0) continue;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            if (!all_colocated && arg_ab > 40.0) {
                ensure_amps();
                const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
            const double kab = exp_ab * ca * cb;
            if (kab == 0.0) continue;

            const double pPx = alpha * a.center[0] + beta * b.center[0];
            const double pPy = alpha * a.center[1] + beta * b.center[1];
            const double pPz = alpha * a.center[2] + beta * b.center[2];
            const double pcx = pPx * inv_p - c.center[0];
            const double pcy = pPy * inv_p - c.center[1];
            const double pcz = pPz * inv_p - c.center[2];
            const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

            for (std::size_t ic = 0; ic < kc; ++ic) {
                const double gamma = c.primitives[ic].exponent;
                const double cc = c.primitives[ic].coefficient;
                if (cc == 0.0) continue;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                const double kabc = kab * cc * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double G[3] = {
                    (pPx + gamma * c.center[0]) * inv_eta,
                    (pPy + gamma * c.center[1]) * inv_eta,
                    (pPz + gamma * c.center[2]) * inv_eta,
                };

                for (int ax = 0; ax < 3; ++ax) {
                    const auto axs = static_cast<std::size_t>(ax);
                    compute_overlap_3c_1d_flat(
                        la, lb, lc, sigma,
                        G[ax] - a.center[axs], G[ax] - b.center[axs], G[ax] - c.center[axs],
                        s[ax]);
                }
                for (int u = 0; u < n1d; ++u) s[0][u] *= pref;

                if (lc >= 2 && la <= 4 && lb <= 4 && lc <= 4) {
                    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
                    const auto& ca_vec = md_eri::cartesian_components(la);
                    const auto& cb_vec = md_eri::cartesian_components(lb);
                    const auto& cc_vec = md_eri::cartesian_components(lc);
                    alignas(32) double vx[5][5][16];
                    alignas(32) double vy[5][5][16];
                    alignas(32) double vz[5][5][16];
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            const double* bx = s[0] + (i * di + j * dj);
                            const double* by = s[1] + (i * di + j * dj);
                            const double* bz = s[2] + (i * di + j * dj);
                            double* dx = vx[i][j];
                            double* dy = vy[i][j];
                            double* dz = vz[i][j];
                            for (int q = 0; q < nc; ++q) {
                                const auto& cc_q = cc_vec[static_cast<std::size_t>(q)];
                                dx[q] = bx[cc_q.lx];
                                dy[q] = by[cc_q.ly];
                                dz[q] = bz[cc_q.lz];
                            }
                        }
                    }
                    double* row = dst;
                    if (first_prim) {
                        for (int ia_c = 0; ia_c < na; ++ia_c) {
                            const auto& ca_c = ca_vec[static_cast<std::size_t>(ia_c)];
                            for (int ib_c = 0; ib_c < nb; ++ib_c, row += nc) {
                                const auto& cb_c = cb_vec[static_cast<std::size_t>(ib_c)];
                                const double* rx = vx[ca_c.lx][cb_c.lx];
                                const double* ry = vy[ca_c.ly][cb_c.ly];
                                const double* rz = vz[ca_c.lz][cb_c.lz];
                                int q = 0;
                                for (; q + 4 <= nc; q += 4) {
                                    (Vec4d::load(rx + q) * Vec4d::load(ry + q) * Vec4d::load(rz + q))
                                        .storeu(row + q);
                                }
                                for (; q < nc; ++q) row[q] = rx[q] * ry[q] * rz[q];
                            }
                        }
                        first_prim = false;
                    } else {
                        for (int ia_c = 0; ia_c < na; ++ia_c) {
                            const auto& ca_c = ca_vec[static_cast<std::size_t>(ia_c)];
                            for (int ib_c = 0; ib_c < nb; ++ib_c, row += nc) {
                                const auto& cb_c = cb_vec[static_cast<std::size_t>(ib_c)];
                                const double* rx = vx[ca_c.lx][cb_c.lx];
                                const double* ry = vy[ca_c.ly][cb_c.ly];
                                const double* rz = vz[ca_c.lz][cb_c.lz];
                                int q = 0;
                                for (; q + 4 <= nc; q += 4) {
                                    (Vec4d::loadu(row + q) +
                                     Vec4d::load(rx + q) * Vec4d::load(ry + q) * Vec4d::load(rz + q))
                                        .storeu(row + q);
                                }
                                for (; q < nc; ++q) row[q] += rx[q] * ry[q] * rz[q];
                            }
                        }
                    }
                    continue;
                }

                if (idx_map == nullptr) {
                    idx_map = build_or_get_triplet_idx(la, lb, lc, fallback_idx);
                }

                const double* __restrict__ s0 = s[0];
                const double* __restrict__ s1 = s[1];
                const double* __restrict__ s2 = s[2];

                std::size_t e = 0;
                if (first_prim) {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(s0[m0.ix], s0[m1.ix], s0[m2.ix], s0[m3.ix]);
                        const Vec4d sy = Vec4d::make(s1[m0.iy], s1[m1.iy], s1[m2.iy], s1[m3.iy]);
                        const Vec4d sz = Vec4d::make(s2[m0.iz], s2[m1.iz], s2[m2.iz], s2[m3.iz]);
                        (sx * sy * sz).storeu(dst + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        dst[e] = s0[m.ix] * s1[m.iy] * s2[m.iz];
                    }
                    first_prim = false;
                } else {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(s0[m0.ix], s0[m1.ix], s0[m2.ix], s0[m3.ix]);
                        const Vec4d sy = Vec4d::make(s1[m0.iy], s1[m1.iy], s1[m2.iy], s1[m3.iy]);
                        const Vec4d sz = Vec4d::make(s2[m0.iz], s2[m1.iz], s2[m2.iz], s2[m3.iz]);
                        (Vec4d::loadu(dst + e) + sx * sy * sz).storeu(dst + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        dst[e] += s0[m.ix] * s1[m.iy] * s2[m.iz];
                    }
                }
            }
        }
    }
    return !first_prim;
}

PHMD_NOINLINE bool compute_overlap_3c_active_xl_d1(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    int X, int Y, int Z,
    std::size_t block,
    double* __restrict__ dX0,
    double* __restrict__ dY0)
{
    const int la = a.l, lb = b.l, lc = c.l;
    const int imax = la + (Z != 0 ? 1 : 0);
    const int jmax = lb + (Z != 1 ? 1 : 0);
    const int kmax = lc + (Z != 2 ? 1 : 0);
    const int sj = kmax + 1;
    const int si = (jmax + 1) * sj;
    constexpr int kMaxBase1D = 7 * 7 * 7;  // l <= 6

    const double abx = a.center[0] - b.center[0];
    const double aby = a.center[1] - b.center[1];
    const double abz = a.center[2] - b.center[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;
    const double bcx = b.center[0] - c.center[0];
    const double bcy = b.center[1] - c.center[1];
    const double bcz = b.center[2] - c.center[2];
    const bool all_colocated = (ab2 == 0.0) && (bcx * bcx + bcy * bcy + bcz * bcz == 0.0);

    const std::size_t ka = a.primitives.size();
    const std::size_t kb = b.primitives.size();
    const std::size_t kc = c.primitives.size();

    double stack_amp[64];
    std::vector<double> heap_amp;
    double *amp_a = nullptr, *amp_b = nullptr, *amp_c = nullptr;
    double max_amp_c_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() noexcept {
        if (amps_ready) return;
        amps_ready = true;
        const std::size_t tot = ka + kb + kc;
        double* base = stack_amp;
        if (tot > 64) {
            heap_amp.resize(tot);
            base = heap_amp.data();
        }
        amp_a = base;
        amp_b = base + ka;
        amp_c = base + ka + kb;
        for (std::size_t i = 0; i < ka; ++i) {
            amp_a[i] = prim_amp_bound(a.primitives[i].coefficient, a.primitives[i].exponent, la, 1);
        }
        for (std::size_t i = 0; i < kb; ++i) {
            amp_b[i] = prim_amp_bound(b.primitives[i].coefficient, b.primitives[i].exponent, lb, 1);
        }
        double max_c = 0.0;
        for (std::size_t i = 0; i < kc; ++i) {
            amp_c[i] = prim_amp_bound(c.primitives[i].coefficient, c.primitives[i].exponent, lc, 1);
            max_c = std::max(max_c, amp_c[i]);
        }
        max_amp_c_scaled = max_c * static_cast<double>(kc) * 6.2;
    };

    std::vector<TripletAxisIdx> fallback_idx;
    const TripletAxisIdx* idx_map = nullptr;

    double s_raw[kMaxFlat1D];
    double sb[3][kMaxBase1D];
    double d1x[3][kMaxBase1D];
    double d1y[3][kMaxBase1D];

    double* __restrict__ dX1 = dX0 + block;
    double* __restrict__ dX2 = dX0 + 2 * block;
    double* __restrict__ dY1 = dY0 + block;
    double* __restrict__ dY2 = dY0 + 2 * block;
    bool first_prim = true;

    for (std::size_t ia = 0; ia < ka; ++ia) {
        const double alpha = a.primitives[ia].exponent;
        const double ca = a.primitives[ia].coefficient;
        if (ca == 0.0) continue;
        for (std::size_t ib = 0; ib < kb; ++ib) {
            const double beta = b.primitives[ib].exponent;
            const double cb = b.primitives[ib].coefficient;
            if (cb == 0.0) continue;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            if (!all_colocated && arg_ab > 40.0) {
                ensure_amps();
                const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
            const double kab = exp_ab * ca * cb;
            if (kab == 0.0) continue;

            const double pPx = alpha * a.center[0] + beta * b.center[0];
            const double pPy = alpha * a.center[1] + beta * b.center[1];
            const double pPz = alpha * a.center[2] + beta * b.center[2];
            const double pcx = pPx * inv_p - c.center[0];
            const double pcy = pPy * inv_p - c.center[1];
            const double pcz = pPz * inv_p - c.center[2];
            const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

            for (std::size_t ic = 0; ic < kc; ++ic) {
                const double gamma = c.primitives[ic].exponent;
                const double cc = c.primitives[ic].coefficient;
                if (cc == 0.0) continue;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                const double kabc = kab * cc * exp_pc;
                if (kabc == 0.0) continue;

                if (idx_map == nullptr) {
                    idx_map = build_or_get_triplet_idx(la, lb, lc, fallback_idx);
                }

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double exps[3] = {alpha, beta, gamma};
                const double two_aX = 2.0 * exps[X];
                const double two_aY = 2.0 * exps[Y];
                const double G[3] = {
                    (pPx + gamma * c.center[0]) * inv_eta,
                    (pPy + gamma * c.center[1]) * inv_eta,
                    (pPz + gamma * c.center[2]) * inv_eta,
                };

                for (int ax = 0; ax < 3; ++ax) {
                    const auto axs = static_cast<std::size_t>(ax);
                    compute_overlap_3c_1d_flat(
                        imax, jmax, kmax, sigma,
                        G[ax] - a.center[axs], G[ax] - b.center[axs], G[ax] - c.center[axs],
                        s_raw);
                    const double sc = (ax == 0) ? pref : 1.0;
                    int u = 0;
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            for (int k = 0; k <= lc; ++k, ++u) {
                                sb[ax][u] = sc * s_raw[i * si + j * sj + k];
                                d1x[ax][u] = sc * d1_center_flat(s_raw, si, sj, X, two_aX, i, j, k);
                                d1y[ax][u] = sc * d1_center_flat(s_raw, si, sj, Y, two_aY, i, j, k);
                            }
                        }
                    }
                }

                std::size_t e = 0;
                if (first_prim) {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(sb[0][m0.ix], sb[0][m1.ix], sb[0][m2.ix], sb[0][m3.ix]);
                        const Vec4d sy = Vec4d::make(sb[1][m0.iy], sb[1][m1.iy], sb[1][m2.iy], sb[1][m3.iy]);
                        const Vec4d sz = Vec4d::make(sb[2][m0.iz], sb[2][m1.iz], sb[2][m2.iz], sb[2][m3.iz]);
                        const Vec4d gx0 = Vec4d::make(d1x[0][m0.ix], d1x[0][m1.ix], d1x[0][m2.ix], d1x[0][m3.ix]);
                        const Vec4d gx1 = Vec4d::make(d1x[1][m0.iy], d1x[1][m1.iy], d1x[1][m2.iy], d1x[1][m3.iy]);
                        const Vec4d gx2 = Vec4d::make(d1x[2][m0.iz], d1x[2][m1.iz], d1x[2][m2.iz], d1x[2][m3.iz]);
                        const Vec4d gy0 = Vec4d::make(d1y[0][m0.ix], d1y[0][m1.ix], d1y[0][m2.ix], d1y[0][m3.ix]);
                        const Vec4d gy1 = Vec4d::make(d1y[1][m0.iy], d1y[1][m1.iy], d1y[1][m2.iy], d1y[1][m3.iy]);
                        const Vec4d gy2 = Vec4d::make(d1y[2][m0.iz], d1y[2][m1.iz], d1y[2][m2.iz], d1y[2][m3.iz]);

                        const Vec4d syz = sy * sz;
                        const Vec4d sxz = sx * sz;
                        const Vec4d sxy = sx * sy;
                        (gx0 * syz).storeu(dX0 + e);
                        (gx1 * sxz).storeu(dX1 + e);
                        (gx2 * sxy).storeu(dX2 + e);
                        (gy0 * syz).storeu(dY0 + e);
                        (gy1 * sxz).storeu(dY1 + e);
                        (gy2 * sxy).storeu(dY2 + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        const double sx = sb[0][m.ix], sy = sb[1][m.iy], sz = sb[2][m.iz];
                        const double syz = sy * sz, sxz = sx * sz, sxy = sx * sy;
                        dX0[e] = d1x[0][m.ix] * syz;
                        dX1[e] = d1x[1][m.iy] * sxz;
                        dX2[e] = d1x[2][m.iz] * sxy;
                        dY0[e] = d1y[0][m.ix] * syz;
                        dY1[e] = d1y[1][m.iy] * sxz;
                        dY2[e] = d1y[2][m.iz] * sxy;
                    }
                    first_prim = false;
                } else {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(sb[0][m0.ix], sb[0][m1.ix], sb[0][m2.ix], sb[0][m3.ix]);
                        const Vec4d sy = Vec4d::make(sb[1][m0.iy], sb[1][m1.iy], sb[1][m2.iy], sb[1][m3.iy]);
                        const Vec4d sz = Vec4d::make(sb[2][m0.iz], sb[2][m1.iz], sb[2][m2.iz], sb[2][m3.iz]);
                        const Vec4d gx0 = Vec4d::make(d1x[0][m0.ix], d1x[0][m1.ix], d1x[0][m2.ix], d1x[0][m3.ix]);
                        const Vec4d gx1 = Vec4d::make(d1x[1][m0.iy], d1x[1][m1.iy], d1x[1][m2.iy], d1x[1][m3.iy]);
                        const Vec4d gx2 = Vec4d::make(d1x[2][m0.iz], d1x[2][m1.iz], d1x[2][m2.iz], d1x[2][m3.iz]);
                        const Vec4d gy0 = Vec4d::make(d1y[0][m0.ix], d1y[0][m1.ix], d1y[0][m2.ix], d1y[0][m3.ix]);
                        const Vec4d gy1 = Vec4d::make(d1y[1][m0.iy], d1y[1][m1.iy], d1y[1][m2.iy], d1y[1][m3.iy]);
                        const Vec4d gy2 = Vec4d::make(d1y[2][m0.iz], d1y[2][m1.iz], d1y[2][m2.iz], d1y[2][m3.iz]);

                        const Vec4d syz = sy * sz;
                        const Vec4d sxz = sx * sz;
                        const Vec4d sxy = sx * sy;
                        (Vec4d::loadu(dX0 + e) + gx0 * syz).storeu(dX0 + e);
                        (Vec4d::loadu(dX1 + e) + gx1 * sxz).storeu(dX1 + e);
                        (Vec4d::loadu(dX2 + e) + gx2 * sxy).storeu(dX2 + e);
                        (Vec4d::loadu(dY0 + e) + gy0 * syz).storeu(dY0 + e);
                        (Vec4d::loadu(dY1 + e) + gy1 * sxz).storeu(dY1 + e);
                        (Vec4d::loadu(dY2 + e) + gy2 * sxy).storeu(dY2 + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        const double sx = sb[0][m.ix], sy = sb[1][m.iy], sz = sb[2][m.iz];
                        const double syz = sy * sz, sxz = sx * sz, sxy = sx * sy;
                        dX0[e] += d1x[0][m.ix] * syz;
                        dX1[e] += d1x[1][m.iy] * sxz;
                        dX2[e] += d1x[2][m.iz] * sxy;
                        dY0[e] += d1y[0][m.ix] * syz;
                        dY1[e] += d1y[1][m.iy] * sxz;
                        dY2[e] += d1y[2][m.iz] * sxy;
                    }
                }
            }
        }
    }
    return !first_prim;
}

PHMD_NOINLINE bool compute_overlap_3c_active_xl_d2(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    int X, int Y, int Z,
    std::size_t block,
    double* const h_xx[6],
    double* const h_yy[6],
    double* const h_xy[9])
{
    const int la = a.l, lb = b.l, lc = c.l;
    const int imax = la + (Z != 0 ? 2 : 0);
    const int jmax = lb + (Z != 1 ? 2 : 0);
    const int kmax = lc + (Z != 2 ? 2 : 0);
    const int sj = kmax + 1;
    const int si = (jmax + 1) * sj;
    constexpr int kMaxBase1D = 6 * 6 * 6;  // l <= 5

    const double abx = a.center[0] - b.center[0];
    const double aby = a.center[1] - b.center[1];
    const double abz = a.center[2] - b.center[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;
    const double bcx = b.center[0] - c.center[0];
    const double bcy = b.center[1] - c.center[1];
    const double bcz = b.center[2] - c.center[2];
    const bool all_colocated = (ab2 == 0.0) && (bcx * bcx + bcy * bcy + bcz * bcz == 0.0);

    const std::size_t ka = a.primitives.size();
    const std::size_t kb = b.primitives.size();
    const std::size_t kc = c.primitives.size();

    double stack_amp[64];
    std::vector<double> heap_amp;
    double *amp_a = nullptr, *amp_b = nullptr, *amp_c = nullptr;
    double max_amp_c_scaled = 0.0;
    bool amps_ready = false;
    auto ensure_amps = [&]() noexcept {
        if (amps_ready) return;
        amps_ready = true;
        const std::size_t tot = ka + kb + kc;
        double* base = stack_amp;
        if (tot > 64) {
            heap_amp.resize(tot);
            base = heap_amp.data();
        }
        amp_a = base;
        amp_b = base + ka;
        amp_c = base + ka + kb;
        for (std::size_t i = 0; i < ka; ++i) {
            amp_a[i] = prim_amp_bound(a.primitives[i].coefficient, a.primitives[i].exponent, la, 2);
        }
        for (std::size_t i = 0; i < kb; ++i) {
            amp_b[i] = prim_amp_bound(b.primitives[i].coefficient, b.primitives[i].exponent, lb, 2);
        }
        double max_c = 0.0;
        for (std::size_t i = 0; i < kc; ++i) {
            amp_c[i] = prim_amp_bound(c.primitives[i].coefficient, c.primitives[i].exponent, lc, 2);
            max_c = std::max(max_c, amp_c[i]);
        }
        max_amp_c_scaled = max_c * static_cast<double>(kc) * 6.2;
    };

    std::vector<TripletAxisIdx> fallback_idx;
    const TripletAxisIdx* idx_map = nullptr;

    double s_raw[kMaxFlat1D];
    double sb[3][kMaxBase1D];
    double d1x[3][kMaxBase1D], d1y[3][kMaxBase1D];
    double d2xx[3][kMaxBase1D], d2yy[3][kMaxBase1D], d2xy[3][kMaxBase1D];
    bool first_prim = true;

    for (std::size_t ia = 0; ia < ka; ++ia) {
        const double alpha = a.primitives[ia].exponent;
        const double ca = a.primitives[ia].coefficient;
        if (ca == 0.0) continue;
        for (std::size_t ib = 0; ib < kb; ++ib) {
            const double beta = b.primitives[ib].exponent;
            const double cb = b.primitives[ib].coefficient;
            if (cb == 0.0) continue;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            if (!all_colocated && arg_ab > 40.0) {
                ensure_amps();
                const double bnd = amp_a[ia] * amp_b[ib] * max_amp_c_scaled *
                                   (inv_p * std::sqrt(inv_p)) * fast_exp_scalar(-0.9375 * arg_ab);
                if (bnd < 1.0e-19) continue;
            }
            const double exp_ab = (ab2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_ab);
            const double kab = exp_ab * ca * cb;
            if (kab == 0.0) continue;

            const double pPx = alpha * a.center[0] + beta * b.center[0];
            const double pPy = alpha * a.center[1] + beta * b.center[1];
            const double pPz = alpha * a.center[2] + beta * b.center[2];
            const double pcx = pPx * inv_p - c.center[0];
            const double pcy = pPy * inv_p - c.center[1];
            const double pcz = pPz * inv_p - c.center[2];
            const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

            for (std::size_t ic = 0; ic < kc; ++ic) {
                const double gamma = c.primitives[ic].exponent;
                const double cc = c.primitives[ic].coefficient;
                if (cc == 0.0) continue;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    ensure_amps();
                    const double bnd = amp_a[ia] * amp_b[ib] * amp_c[ic] * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       fast_exp_scalar(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : fast_exp_scalar(-arg_pc);
                const double kabc = kab * cc * exp_pc;
                if (kabc == 0.0) continue;

                if (idx_map == nullptr) {
                    idx_map = build_or_get_triplet_idx(la, lb, lc, fallback_idx);
                }

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double exps[3] = {alpha, beta, gamma};
                const double two_aX = 2.0 * exps[X];
                const double two_aY = 2.0 * exps[Y];
                const double G[3] = {
                    (pPx + gamma * c.center[0]) * inv_eta,
                    (pPy + gamma * c.center[1]) * inv_eta,
                    (pPz + gamma * c.center[2]) * inv_eta,
                };

                for (int ax = 0; ax < 3; ++ax) {
                    const auto axs = static_cast<std::size_t>(ax);
                    compute_overlap_3c_1d_flat(
                        imax, jmax, kmax, sigma,
                        G[ax] - a.center[axs], G[ax] - b.center[axs], G[ax] - c.center[axs],
                        s_raw);
                    const double sc = (ax == 0) ? pref : 1.0;
                    int u = 0;
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            for (int k = 0; k <= lc; ++k, ++u) {
                                sb[ax][u] = sc * s_raw[i * si + j * sj + k];
                                d1x[ax][u] = sc * d1_center_flat(s_raw, si, sj, X, two_aX, i, j, k);
                                d1y[ax][u] = sc * d1_center_flat(s_raw, si, sj, Y, two_aY, i, j, k);
                                d2xx[ax][u] = sc * d2_same_center_flat(s_raw, si, sj, X, two_aX, i, j, k);
                                d2yy[ax][u] = sc * d2_same_center_flat(s_raw, si, sj, Y, two_aY, i, j, k);
                                d2xy[ax][u] = sc * d2_cross_center_flat(s_raw, si, sj, X, Y, two_aX, two_aY, i, j, k);
                            }
                        }
                    }
                }

                std::size_t e = 0;
                if (first_prim) {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(sb[0][m0.ix], sb[0][m1.ix], sb[0][m2.ix], sb[0][m3.ix]);
                        const Vec4d sy = Vec4d::make(sb[1][m0.iy], sb[1][m1.iy], sb[1][m2.iy], sb[1][m3.iy]);
                        const Vec4d sz = Vec4d::make(sb[2][m0.iz], sb[2][m1.iz], sb[2][m2.iz], sb[2][m3.iz]);

                        const Vec4d gx0 = Vec4d::make(d1x[0][m0.ix], d1x[0][m1.ix], d1x[0][m2.ix], d1x[0][m3.ix]);
                        const Vec4d gx1 = Vec4d::make(d1x[1][m0.iy], d1x[1][m1.iy], d1x[1][m2.iy], d1x[1][m3.iy]);
                        const Vec4d gx2 = Vec4d::make(d1x[2][m0.iz], d1x[2][m1.iz], d1x[2][m2.iz], d1x[2][m3.iz]);
                        const Vec4d gy0 = Vec4d::make(d1y[0][m0.ix], d1y[0][m1.ix], d1y[0][m2.ix], d1y[0][m3.ix]);
                        const Vec4d gy1 = Vec4d::make(d1y[1][m0.iy], d1y[1][m1.iy], d1y[1][m2.iy], d1y[1][m3.iy]);
                        const Vec4d gy2 = Vec4d::make(d1y[2][m0.iz], d1y[2][m1.iz], d1y[2][m2.iz], d1y[2][m3.iz]);

                        const Vec4d xx0 = Vec4d::make(d2xx[0][m0.ix], d2xx[0][m1.ix], d2xx[0][m2.ix], d2xx[0][m3.ix]);
                        const Vec4d xx1 = Vec4d::make(d2xx[1][m0.iy], d2xx[1][m1.iy], d2xx[1][m2.iy], d2xx[1][m3.iy]);
                        const Vec4d xx2 = Vec4d::make(d2xx[2][m0.iz], d2xx[2][m1.iz], d2xx[2][m2.iz], d2xx[2][m3.iz]);
                        const Vec4d yy0 = Vec4d::make(d2yy[0][m0.ix], d2yy[0][m1.ix], d2yy[0][m2.ix], d2yy[0][m3.ix]);
                        const Vec4d yy1 = Vec4d::make(d2yy[1][m0.iy], d2yy[1][m1.iy], d2yy[1][m2.iy], d2yy[1][m3.iy]);
                        const Vec4d yy2 = Vec4d::make(d2yy[2][m0.iz], d2yy[2][m1.iz], d2yy[2][m2.iz], d2yy[2][m3.iz]);
                        const Vec4d xy0 = Vec4d::make(d2xy[0][m0.ix], d2xy[0][m1.ix], d2xy[0][m2.ix], d2xy[0][m3.ix]);
                        const Vec4d xy1 = Vec4d::make(d2xy[1][m0.iy], d2xy[1][m1.iy], d2xy[1][m2.iy], d2xy[1][m3.iy]);
                        const Vec4d xy2 = Vec4d::make(d2xy[2][m0.iz], d2xy[2][m1.iz], d2xy[2][m2.iz], d2xy[2][m3.iz]);

                        const Vec4d syz = sy * sz;
                        const Vec4d sxz = sx * sz;
                        const Vec4d sxy = sx * sy;

                        (xx0 * syz).storeu(h_xx[0] + e);
                        (gx0 * gx1 * sz).storeu(h_xx[1] + e);
                        (gx0 * sy * gx2).storeu(h_xx[2] + e);
                        (xx1 * sxz).storeu(h_xx[3] + e);
                        (sx * gx1 * gx2).storeu(h_xx[4] + e);
                        (xx2 * sxy).storeu(h_xx[5] + e);

                        (yy0 * syz).storeu(h_yy[0] + e);
                        (gy0 * gy1 * sz).storeu(h_yy[1] + e);
                        (gy0 * sy * gy2).storeu(h_yy[2] + e);
                        (yy1 * sxz).storeu(h_yy[3] + e);
                        (sx * gy1 * gy2).storeu(h_yy[4] + e);
                        (yy2 * sxy).storeu(h_yy[5] + e);

                        (xy0 * syz).storeu(h_xy[0] + e);
                        (gx0 * gy1 * sz).storeu(h_xy[1] + e);
                        (gx0 * sy * gy2).storeu(h_xy[2] + e);
                        (gy0 * gx1 * sz).storeu(h_xy[3] + e);
                        (xy1 * sxz).storeu(h_xy[4] + e);
                        (sx * gx1 * gy2).storeu(h_xy[5] + e);
                        (gy0 * sy * gx2).storeu(h_xy[6] + e);
                        (sx * gy1 * gx2).storeu(h_xy[7] + e);
                        (xy2 * sxy).storeu(h_xy[8] + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        const double sx = sb[0][m.ix], sy = sb[1][m.iy], sz = sb[2][m.iz];
                        const double gx0 = d1x[0][m.ix], gx1 = d1x[1][m.iy], gx2 = d1x[2][m.iz];
                        const double gy0 = d1y[0][m.ix], gy1 = d1y[1][m.iy], gy2 = d1y[2][m.iz];
                        const double syz = sy * sz, sxz = sx * sz, sxy = sx * sy;

                        h_xx[0][e] = d2xx[0][m.ix] * syz;
                        h_xx[1][e] = gx0 * gx1 * sz;
                        h_xx[2][e] = gx0 * sy * gx2;
                        h_xx[3][e] = d2xx[1][m.iy] * sxz;
                        h_xx[4][e] = sx * gx1 * gx2;
                        h_xx[5][e] = d2xx[2][m.iz] * sxy;

                        h_yy[0][e] = d2yy[0][m.ix] * syz;
                        h_yy[1][e] = gy0 * gy1 * sz;
                        h_yy[2][e] = gy0 * sy * gy2;
                        h_yy[3][e] = d2yy[1][m.iy] * sxz;
                        h_yy[4][e] = sx * gy1 * gy2;
                        h_yy[5][e] = d2yy[2][m.iz] * sxy;

                        h_xy[0][e] = d2xy[0][m.ix] * syz;
                        h_xy[1][e] = gx0 * gy1 * sz;
                        h_xy[2][e] = gx0 * sy * gy2;
                        h_xy[3][e] = gy0 * gx1 * sz;
                        h_xy[4][e] = d2xy[1][m.iy] * sxz;
                        h_xy[5][e] = sx * gx1 * gy2;
                        h_xy[6][e] = gy0 * sy * gx2;
                        h_xy[7][e] = sx * gy1 * gx2;
                        h_xy[8][e] = d2xy[2][m.iz] * sxy;
                    }
                    first_prim = false;
                } else {
                    for (; e + 4 <= block; e += 4) {
                        const auto& m0 = idx_map[e + 0];
                        const auto& m1 = idx_map[e + 1];
                        const auto& m2 = idx_map[e + 2];
                        const auto& m3 = idx_map[e + 3];
                        const Vec4d sx = Vec4d::make(sb[0][m0.ix], sb[0][m1.ix], sb[0][m2.ix], sb[0][m3.ix]);
                        const Vec4d sy = Vec4d::make(sb[1][m0.iy], sb[1][m1.iy], sb[1][m2.iy], sb[1][m3.iy]);
                        const Vec4d sz = Vec4d::make(sb[2][m0.iz], sb[2][m1.iz], sb[2][m2.iz], sb[2][m3.iz]);

                        const Vec4d gx0 = Vec4d::make(d1x[0][m0.ix], d1x[0][m1.ix], d1x[0][m2.ix], d1x[0][m3.ix]);
                        const Vec4d gx1 = Vec4d::make(d1x[1][m0.iy], d1x[1][m1.iy], d1x[1][m2.iy], d1x[1][m3.iy]);
                        const Vec4d gx2 = Vec4d::make(d1x[2][m0.iz], d1x[2][m1.iz], d1x[2][m2.iz], d1x[2][m3.iz]);
                        const Vec4d gy0 = Vec4d::make(d1y[0][m0.ix], d1y[0][m1.ix], d1y[0][m2.ix], d1y[0][m3.ix]);
                        const Vec4d gy1 = Vec4d::make(d1y[1][m0.iy], d1y[1][m1.iy], d1y[1][m2.iy], d1y[1][m3.iy]);
                        const Vec4d gy2 = Vec4d::make(d1y[2][m0.iz], d1y[2][m1.iz], d1y[2][m2.iz], d1y[2][m3.iz]);

                        const Vec4d xx0 = Vec4d::make(d2xx[0][m0.ix], d2xx[0][m1.ix], d2xx[0][m2.ix], d2xx[0][m3.ix]);
                        const Vec4d xx1 = Vec4d::make(d2xx[1][m0.iy], d2xx[1][m1.iy], d2xx[1][m2.iy], d2xx[1][m3.iy]);
                        const Vec4d xx2 = Vec4d::make(d2xx[2][m0.iz], d2xx[2][m1.iz], d2xx[2][m2.iz], d2xx[2][m3.iz]);
                        const Vec4d yy0 = Vec4d::make(d2yy[0][m0.ix], d2yy[0][m1.ix], d2yy[0][m2.ix], d2yy[0][m3.ix]);
                        const Vec4d yy1 = Vec4d::make(d2yy[1][m0.iy], d2yy[1][m1.iy], d2yy[1][m2.iy], d2yy[1][m3.iy]);
                        const Vec4d yy2 = Vec4d::make(d2yy[2][m0.iz], d2yy[2][m1.iz], d2yy[2][m2.iz], d2yy[2][m3.iz]);
                        const Vec4d xy0 = Vec4d::make(d2xy[0][m0.ix], d2xy[0][m1.ix], d2xy[0][m2.ix], d2xy[0][m3.ix]);
                        const Vec4d xy1 = Vec4d::make(d2xy[1][m0.iy], d2xy[1][m1.iy], d2xy[1][m2.iy], d2xy[1][m3.iy]);
                        const Vec4d xy2 = Vec4d::make(d2xy[2][m0.iz], d2xy[2][m1.iz], d2xy[2][m2.iz], d2xy[2][m3.iz]);

                        const Vec4d syz = sy * sz;
                        const Vec4d sxz = sx * sz;
                        const Vec4d sxy = sx * sy;

                        (Vec4d::loadu(h_xx[0] + e) + xx0 * syz).storeu(h_xx[0] + e);
                        (Vec4d::loadu(h_xx[1] + e) + gx0 * gx1 * sz).storeu(h_xx[1] + e);
                        (Vec4d::loadu(h_xx[2] + e) + gx0 * sy * gx2).storeu(h_xx[2] + e);
                        (Vec4d::loadu(h_xx[3] + e) + xx1 * sxz).storeu(h_xx[3] + e);
                        (Vec4d::loadu(h_xx[4] + e) + sx * gx1 * gx2).storeu(h_xx[4] + e);
                        (Vec4d::loadu(h_xx[5] + e) + xx2 * sxy).storeu(h_xx[5] + e);

                        (Vec4d::loadu(h_yy[0] + e) + yy0 * syz).storeu(h_yy[0] + e);
                        (Vec4d::loadu(h_yy[1] + e) + gy0 * gy1 * sz).storeu(h_yy[1] + e);
                        (Vec4d::loadu(h_yy[2] + e) + gy0 * sy * gy2).storeu(h_yy[2] + e);
                        (Vec4d::loadu(h_yy[3] + e) + yy1 * sxz).storeu(h_yy[3] + e);
                        (Vec4d::loadu(h_yy[4] + e) + sx * gy1 * gy2).storeu(h_yy[4] + e);
                        (Vec4d::loadu(h_yy[5] + e) + yy2 * sxy).storeu(h_yy[5] + e);

                        (Vec4d::loadu(h_xy[0] + e) + xy0 * syz).storeu(h_xy[0] + e);
                        (Vec4d::loadu(h_xy[1] + e) + gx0 * gy1 * sz).storeu(h_xy[1] + e);
                        (Vec4d::loadu(h_xy[2] + e) + gx0 * sy * gy2).storeu(h_xy[2] + e);
                        (Vec4d::loadu(h_xy[3] + e) + gy0 * gx1 * sz).storeu(h_xy[3] + e);
                        (Vec4d::loadu(h_xy[4] + e) + xy1 * sxz).storeu(h_xy[4] + e);
                        (Vec4d::loadu(h_xy[5] + e) + sx * gx1 * gy2).storeu(h_xy[5] + e);
                        (Vec4d::loadu(h_xy[6] + e) + gy0 * sy * gx2).storeu(h_xy[6] + e);
                        (Vec4d::loadu(h_xy[7] + e) + sx * gy1 * gx2).storeu(h_xy[7] + e);
                        (Vec4d::loadu(h_xy[8] + e) + xy2 * sxy).storeu(h_xy[8] + e);
                    }
                    for (; e < block; ++e) {
                        const auto& m = idx_map[e];
                        const double sx = sb[0][m.ix], sy = sb[1][m.iy], sz = sb[2][m.iz];
                        const double gx0 = d1x[0][m.ix], gx1 = d1x[1][m.iy], gx2 = d1x[2][m.iz];
                        const double gy0 = d1y[0][m.ix], gy1 = d1y[1][m.iy], gy2 = d1y[2][m.iz];
                        const double syz = sy * sz, sxz = sx * sz, sxy = sx * sy;

                        h_xx[0][e] += d2xx[0][m.ix] * syz;
                        h_xx[1][e] += gx0 * gx1 * sz;
                        h_xx[2][e] += gx0 * sy * gx2;
                        h_xx[3][e] += d2xx[1][m.iy] * sxz;
                        h_xx[4][e] += sx * gx1 * gx2;
                        h_xx[5][e] += d2xx[2][m.iz] * sxy;

                        h_yy[0][e] += d2yy[0][m.ix] * syz;
                        h_yy[1][e] += gy0 * gy1 * sz;
                        h_yy[2][e] += gy0 * sy * gy2;
                        h_yy[3][e] += d2yy[1][m.iy] * sxz;
                        h_yy[4][e] += sx * gy1 * gy2;
                        h_yy[5][e] += d2yy[2][m.iz] * sxy;

                        h_xy[0][e] += d2xy[0][m.ix] * syz;
                        h_xy[1][e] += gx0 * gy1 * sz;
                        h_xy[2][e] += gx0 * sy * gy2;
                        h_xy[3][e] += gy0 * gx1 * sz;
                        h_xy[4][e] += d2xy[1][m.iy] * sxz;
                        h_xy[5][e] += sx * gx1 * gy2;
                        h_xy[6][e] += gy0 * sy * gx2;
                        h_xy[7][e] += sx * gy1 * gx2;
                        h_xy[8][e] += d2xy[2][m.iz] * sxy;
                    }
                }
            }
        }
    }
    return !first_prim;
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

void compute_overlap_3c(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const Overlap3cParams& params,
    double* out)
{
    (void)overlap_3c_set_count(deriv_order);
    const int max_l = overlap_3c_max_l(deriv_order);
    validate_shell_3c(a, max_l);
    validate_shell_3c(b, max_l);
    validate_shell_3c(c, max_l);
    compute_overlap_3c_validated(deriv_order, a, b, c, params, out);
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
            if (!compute_overlap_3c_active_xl_d0(a, b, c, cart_block, out)) {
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
            auto& scratch = engine_scratch_slot<ScratchSlot::Overlap3c, std::vector<double>>();
            scratch.resize(cart_block);
            cart_ptr = scratch.data();
        }
        if (!compute_overlap_3c_active_xl_d0(a, b, c, cart_block, cart_ptr)) {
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
            if (!compute_overlap_3c_active_xl_d1(a, b, c, X, Y, Z, cart_block, dX, dY)) {
                std::fill_n(out, nsets * out_block, 0.0);
                return;
            }
            neg_sum_blocks(dX, dY, dZ, 3 * out_block);
            return;
        }

        double stack_cart[6 * 256];
        double* cart_ptr = stack_cart;
        if (6 * cart_block > 6 * 256) {
            auto& scratch = engine_scratch_slot<ScratchSlot::Overlap3c, std::vector<double>>();
            scratch.resize(6 * cart_block);
            cart_ptr = scratch.data();
        }
        double* cart_X = cart_ptr;
        double* cart_Y = cart_ptr + 3 * cart_block;
        if (!compute_overlap_3c_active_xl_d1(a, b, c, X, Y, Z, cart_block, cart_X, cart_Y)) {
            std::fill_n(out, nsets * out_block, 0.0);
            return;
        }

        double* out_X = out + static_cast<std::size_t>(3 * X) * out_block;
        double* out_Y = out + static_cast<std::size_t>(3 * Y) * out_block;
        double* out_Z = out + static_cast<std::size_t>(3 * Z) * out_block;
        apply_global_xl_transform_batch_to_modes(l_arr, modes, 3, params.prescale, cart_X, out_X);
        apply_global_xl_transform_batch_to_modes(l_arr, modes, 3, params.prescale, cart_Y, out_Y);
        neg_sum_blocks(out_X, out_Y, out_Z, 3 * out_block);
        return;
    }

    // deriv_order == 2: transform ONLY 21 active sets, reconstruct 24 omitted sets in output space.
    auto hess_out_slot = [&](int P, int Q) -> double* {
        if (P > Q) std::swap(P, Q);
        return out + static_cast<std::size_t>(tri_index(9, P, Q)) * out_block;
    };

    if (all_identity_axes && params.prescale == 1.0) {
        double* h_xx[6] = {
            hess_out_slot(3 * X + 0, 3 * X + 0), hess_out_slot(3 * X + 0, 3 * X + 1),
            hess_out_slot(3 * X + 0, 3 * X + 2), hess_out_slot(3 * X + 1, 3 * X + 1),
            hess_out_slot(3 * X + 1, 3 * X + 2), hess_out_slot(3 * X + 2, 3 * X + 2),
        };
        double* h_yy[6] = {
            hess_out_slot(3 * Y + 0, 3 * Y + 0), hess_out_slot(3 * Y + 0, 3 * Y + 1),
            hess_out_slot(3 * Y + 0, 3 * Y + 2), hess_out_slot(3 * Y + 1, 3 * Y + 1),
            hess_out_slot(3 * Y + 1, 3 * Y + 2), hess_out_slot(3 * Y + 2, 3 * Y + 2),
        };
        double* h_xy[9] = {
            hess_out_slot(3 * X + 0, 3 * Y + 0), hess_out_slot(3 * X + 0, 3 * Y + 1),
            hess_out_slot(3 * X + 0, 3 * Y + 2), hess_out_slot(3 * X + 1, 3 * Y + 0),
            hess_out_slot(3 * X + 1, 3 * Y + 1), hess_out_slot(3 * X + 1, 3 * Y + 2),
            hess_out_slot(3 * X + 2, 3 * Y + 0), hess_out_slot(3 * X + 2, 3 * Y + 1),
            hess_out_slot(3 * X + 2, 3 * Y + 2),
        };
        if (!compute_overlap_3c_active_xl_d2(a, b, c, X, Y, Z, cart_block, h_xx, h_yy, h_xy)) {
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
            auto& scratch = engine_scratch_slot<ScratchSlot::Overlap3c, std::vector<double>>();
            scratch.resize(21 * (cart_block + out_block));
            cart_ptr = scratch.data();
            act_out = cart_ptr + 21 * cart_block;
        }
        double* h_xx[6];
        double* h_yy[6];
        double* h_xy[9];
        for (int s = 0; s < 6; ++s) h_xx[s] = cart_ptr + static_cast<std::size_t>(s) * cart_block;
        for (int s = 0; s < 6; ++s) h_yy[s] = cart_ptr + static_cast<std::size_t>(6 + s) * cart_block;
        for (int s = 0; s < 9; ++s) h_xy[s] = cart_ptr + static_cast<std::size_t>(12 + s) * cart_block;

        if (!compute_overlap_3c_active_xl_d2(a, b, c, X, Y, Z, cart_block, h_xx, h_yy, h_xy)) {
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
