// SPDX-License-Identifier: Apache-2.0

#include "md_1e.hpp"

// Vec4d / Simd / load_simd / hsum and Boys evaluation. The Boys function is
// read from the shared Chebyshev grid (F_0 .. F_15); one-electron integrals
// need at most F_12.
#include "boys_eval.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace libaoint::engine::md_1e {

namespace {

constexpr int kMaxAngularMomentum = md_eri::kMaxAngularMomentum;  // 6 (i shell)

// One-dimensional overlaps: the kinetic energy needs j up to lb + 2.
constexpr int kMaxJ = kMaxAngularMomentum + 2;                    // 8

// Hermite expansion coefficients E^{ij}_t, i, j <= 6, t <= 12.
constexpr int kMaxESize =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) * (2 * kMaxAngularMomentum + 1);  // 637

// Hermite Coulomb integrals R_tuv with t + u + v <= la + lb.
constexpr int kMaxLTotal = 2 * kMaxAngularMomentum;               // 12

constexpr int num_hermite(int order)
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

constexpr int kMaxHermite = num_hermite(kMaxLTotal);              // 455

// ---------------------------------------------------------------------------
// Normalization
// ---------------------------------------------------------------------------

const double* component_norm_corr(int l)
{
    return cartesian_component_corrections(l);
}

// The primitive loops accumulate integrals carrying the x^l primitive
// normalization; the per-component ratios N(lx,ly,lz)/N(l,0,0) do not depend
// on the primitives and are applied to the contracted result.
void apply_component_normalization(int la, int lb, double* values)
{
    if (la < 2 && lb < 2) return;  // all factors are 1 for s and p shells
    const double* shape_a = component_norm_corr(la);
    const double* shape_b = component_norm_corr(lb);
    const int na = ncart(la);
    const int nb = ncart(lb);
    for (int ia = 0; ia < na; ++ia) {
        const double fa = shape_a[ia];
        double* row = values + static_cast<std::size_t>(ia) * nb;
        for (int ib = 0; ib < nb; ++ib) {
            row[ib] *= fa * shape_b[ib];
        }
    }
}

// ---------------------------------------------------------------------------
// Shell validation
// ---------------------------------------------------------------------------

void validate_shell(const Shell& shell)
{
    if (shell.l < 0 || shell.l > kMaxAngularMomentum) {
        throw std::invalid_argument("md_1e: angular momentum out of range (max i=6)");
    }
    if (shell.primitives.empty()) {
        throw std::invalid_argument("md_1e: shell must contain at least one primitive");
    }
    if (!std::isfinite(shell.center[0]) || !std::isfinite(shell.center[1]) ||
        !std::isfinite(shell.center[2])) {
        throw std::invalid_argument("md_1e: shell center coordinates must be finite");
    }
    for (const auto& p : shell.primitives) {
        if (!(p.exponent > 0.0) || !std::isfinite(p.exponent)) {
            throw std::invalid_argument("md_1e: primitive exponents must be positive and finite");
        }
        if (!std::isfinite(p.coefficient)) {
            throw std::invalid_argument("md_1e: primitive coefficients must be finite");
        }
    }
}

void validate_charges(const PointCharge* charges, std::size_t ncharges)
{
    if (ncharges > 0 && charges == nullptr) {
        throw std::invalid_argument("md_1e: charges pointer must not be null when ncharges > 0");
    }
    for (std::size_t i = 0; i < ncharges; ++i) {
        if (!std::isfinite(charges[i].charge) || !std::isfinite(charges[i].center[0]) ||
            !std::isfinite(charges[i].center[1]) || !std::isfinite(charges[i].center[2])) {
            throw std::invalid_argument("md_1e: point charges and coordinates must be finite");
        }
        if (std::isnan(charges[i].zeta) || charges[i].zeta < 0.0) {
            throw std::invalid_argument(
                "md_1e: Gaussian nuclear exponent zeta must be non-negative (0 or +inf for point charge)");
        }
    }
}

void validate_nuclear_deriv(
    const Shell& a,
    const Shell& b,
    int deriv_order,
    const PointCharge* charges,
    std::size_t ncharges)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);
    if (a.l + b.l + deriv_order > kMaxLTotal ||
        std::min(a.l, b.l) + deriv_order > kMaxAngularMomentum) {
        throw std::length_error(
            "md_1e: nuclear derivative exceeds supported angular momentum");
    }
}

// ---------------------------------------------------------------------------
// E coefficient computation (McMurchie-Davidson recursion)
// ---------------------------------------------------------------------------

// Hermite expansion coefficients E^{ij}_t of the 1D Gaussian product
// x_A^i x_B^j exp(-alpha x_A^2) exp(-beta x_B^2), without the factor
// exp(-mu X_AB^2), which is kept in the primitive-pair prefactor:
//   E^{00}_0   = 1
//   E^{i+1,j}_t = sigma E^{ij}_{t-1} + X_PA E^{ij}_t + (t + 1) E^{ij}_{t+1}
//   E^{i,j+1}_t = sigma E^{ij}_{t-1} + X_PB E^{ij}_t + (t + 1) E^{ij}_{t+1}
// with sigma = 1 / (2 zeta).  Layout: E[(i * (jmax + 1) + j) * (imax + jmax
// + 1) + t]; only the entries with t <= i + j are set (and read).
void compute_e_coefficients(
    int imax, int jmax, double sigma,
    double XPA, double XPB, double* E)
{
    const int stride_j = imax + jmax + 1;
    const int stride_i = (jmax + 1) * stride_j;

    auto idx = [stride_i, stride_j](int i, int j, int t) {
        return i * stride_i + j * stride_j + t;
    };

    E[idx(0, 0, 0)] = 1.0;

    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double value = 0.0;
            if (t > 0) value += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) value += XPA * E[idx(i, 0, t)];
            if (t + 1 <= i) value += (t + 1.0) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = value;
        }
    }

    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                double value = 0.0;
                if (t > 0) value += sigma * E[idx(i, j, t - 1)];
                if (t <= i + j) value += XPB * E[idx(i, j, t)];
                if (t + 1 <= i + j) value += (t + 1.0) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = value;
            }
        }
    }
}

// The t = 0 coefficients alone, s[i][j] = E^{ij}_0: the one-dimensional
// overlap integrals of the Gaussian product in units of its s-type overlap.
// Eliminating E^{ij}_1 from the recursion above with
//   t E^{ij}_t = sigma (i E^{i-1,j}_{t-1} + j E^{i,j-1}_{t-1})
// gives a recursion in i and j only,
//   s[i+1][j] = X_PA s[i][j] + sigma (i s[i-1][j] + j s[i][j-1])
//   s[i][j+1] = X_PB s[i][j] + sigma (i s[i-1][j] + j s[i][j-1]),
// which is all that the overlap and kinetic-energy integrals need.
using Overlap1D = double[kMaxAngularMomentum + 1][kMaxJ + 1];

template <std::size_t NCols>
void compute_overlap_1d(
    int imax, int jmax, double sigma,
    double XPA, double XPB,
    double (&s)[kMaxAngularMomentum + 1][NCols])
{
    s[0][0] = 1.0;
    for (int i = 0; i < imax; ++i) {
        double value = XPA * s[i][0];
        if (i > 0) value += sigma * i * s[i - 1][0];
        s[i + 1][0] = value;
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            double value = XPB * s[i][j];
            if (i > 0) value += sigma * i * s[i - 1][j];
            if (j > 0) value += sigma * j * s[i][j - 1];
            s[i][j + 1] = value;
        }
    }
}

// ---------------------------------------------------------------------------
// Primitive pairs
// ---------------------------------------------------------------------------

struct Scratch {
    std::array<std::array<double, kMaxESize>, 3> e;
    std::array<std::array<double, kMaxESize>, 3> de1;
    std::array<std::array<double, kMaxESize>, 3> de2;
    std::array<Simd, kMaxHermite> r_a;
    std::array<Simd, kMaxHermite> r_b;
    std::array<Simd, kMaxHermite> r_sum;
};

Scratch& scratch()
{
    static thread_local Scratch s;
    return s;
}

struct PrimitivePair {
    double zeta = 0.0;   // alpha + beta
    double alpha = 0.0;  // exponent of the left primitive
    double beta = 0.0;   // exponent of the right primitive (kinetic energy)
    double sigma = 0.0;  // 1 / (2 zeta)
    double scale = 0.0;  // exp(-mu |AB|^2) c_a N_a c_b N_b (shell-common N)
    std::array<double, 3> center{};  // P = (alpha A + beta B) / zeta
    std::array<double, 3> pa{};      // P - A
    std::array<double, 3> pb{};      // P - B
};

// Calls body(pair) for every primitive pair.
template <class Body>
void for_each_primitive_pair(const Shell& a, const Shell& b, Body&& body)
{
    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();

    const std::array<double, 3> ab{
        a.center[0] - b.center[0],
        a.center[1] - b.center[1],
        a.center[2] - b.center[2]};
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double alpha = a.primitives[ipa].exponent;
        const double ca = a.primitives[ipa].coefficient;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double beta = b.primitives[ipb].exponent;
            PrimitivePair pair;
            pair.zeta = alpha + beta;
            pair.alpha = alpha;
            pair.beta = beta;
            const double inv_zeta = 1.0 / pair.zeta;
            pair.sigma = 0.5 * inv_zeta;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_zeta * ab2);
            pair.scale = exp_ab * ca * b.primitives[ipb].coefficient;
            // P - A = -(beta / zeta) (A - B),  P - B = (alpha / zeta) (A - B)
            const double wa = -beta * inv_zeta;
            const double wb = alpha * inv_zeta;
            for (int axis = 0; axis < 3; ++axis) {
                const auto x = static_cast<std::size_t>(axis);
                pair.center[x] =
                    (alpha * a.center[x] + beta * b.center[x]) * inv_zeta;
                pair.pa[x] = wa * ab[x];
                pair.pb[x] = wb * ab[x];
            }
            body(pair);
        }
    }
}

// Hermite expansion coefficients of the three axes of a primitive pair, for
// i <= la and j <= lb, in the scratch tables.
inline void compute_pair_e_coefficients(const PrimitivePair& pair, int la, int lb, Scratch& scr)
{
    for (std::size_t x = 0; x < 3; ++x) {
        compute_e_coefficients(la, lb, pair.sigma, pair.pa[x], pair.pb[x], scr.e[x].data());
    }
}

// ---------------------------------------------------------------------------
// R integrals for nuclear attraction (Hermite Coulomb integrals)
// ---------------------------------------------------------------------------

// Hermite indices (t, u, v) are stored by increasing order t + u + v, so that
// the indices up to a given order form a prefix of the list.  Each entry of
// order >= 1 is obtained from lower entries along one axis:
//   R^m_{t+1,u,v} = X_PC R^{m+1}_{tuv} + t R^{m+1}_{t-1,u,v}   (same for u, v).
struct HermiteTables {
    std::array<short, kMaxHermite> lower1{};        // (t,u,v) - e_axis
    std::array<short, kMaxHermite> lower2{};        // (t,u,v) - 2 e_axis
    std::array<unsigned char, kMaxHermite> axis{};
    std::array<double, kMaxHermite> coef{};         // factor of the lower2 term
    short index[kMaxLTotal + 1][kMaxLTotal + 1][kMaxLTotal + 1] = {};
    short shift1[3][kMaxHermite] = {};              // (t,u,v) + e_i
    short shift2[6][kMaxHermite] = {};              // (t,u,v) + e_i + e_j (i <= j)
};

const HermiteTables& hermite_tables()
{
    static const HermiteTables tables = [] {
        HermiteTables h;
        int pos = 0;
        for (int order = 0; order <= kMaxLTotal; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    h.index[t][u][order - t - u] = static_cast<short>(pos++);
                }
            }
        }
        for (int order = 0; order < kMaxLTotal; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    const int v = order - t - u;
                    const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                    h.shift1[0][p] = h.index[t + 1][u][v];
                    h.shift1[1][p] = h.index[t][u + 1][v];
                    h.shift1[2][p] = h.index[t][u][v + 1];
                    if (order + 2 <= kMaxLTotal) {
                        h.shift2[0][p] = h.index[t + 2][u][v];
                        h.shift2[1][p] = h.index[t + 1][u + 1][v];
                        h.shift2[2][p] = h.index[t + 1][u][v + 1];
                        h.shift2[3][p] = h.index[t][u + 2][v];
                        h.shift2[4][p] = h.index[t][u + 1][v + 1];
                        h.shift2[5][p] = h.index[t][u][v + 2];
                    }
                }
            }
        }
        for (int order = 1; order <= kMaxLTotal; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    const int v = order - t - u;
                    const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                    int axis = 2;
                    int power = v;
                    std::array<int, 3> low{t, u, v};
                    if (t > 0) {
                        axis = 0;
                        power = t;
                    } else if (u > 0) {
                        axis = 1;
                        power = u;
                    }
                    low[static_cast<std::size_t>(axis)] -= 1;
                    h.axis[p] = static_cast<unsigned char>(axis);
                    h.lower1[p] = h.index[low[0]][low[1]][low[2]];
                    h.coef[p] = static_cast<double>(power - 1);
                    if (power > 1) {
                        low[static_cast<std::size_t>(axis)] -= 1;
                        h.lower2[p] = h.index[low[0]][low[1]][low[2]];
                    } else {
                        h.lower2[p] = 0;  // multiplied by coef = 0
                    }
                }
            }
        }
        return h;
    }();
    return tables;
}

// Boys function F_0(T) .. F_L(T).
//
// For T in [kBoysTMax, kBoysExactMidRangeTMax), boys_func_exact_scalar uses the
// exact upward recurrence with exp(-T) so higher orders (m <= 12) remain full
// double precision across the transition region.

// Hermite Coulomb integrals R^0_tuv (t + u + v <= L) of one primitive pair
// for kSimdW point charges at once, one charge per SIMD lane, each scaled by
// minus its charge:
//   R^m_000 = -q (-2 zeta)^m F_m(zeta |P - C|^2)
// for the Coulomb potential, followed by the recursion of HermiteTables,
// level by level from m = L - 1 down to m = 0.  Lanes beyond `nvalid` are
// evaluated with zero charge.
//
// The long-range potential erf(omega r)/r is the Coulomb potential of a
// Gaussian charge distribution of exponent omega^2; folding it into the
// Gaussian product gives the same integrals with zeta replaced by
// theta^2 zeta in the Boys function and its derivatives,
//   R^m_000 = -q theta (-2 theta^2 zeta)^m F_m(theta^2 zeta |P - C|^2),
//   theta^2 = omega^2 / (omega^2 + zeta).
const Simd* compute_r_integrals(
    int L, double zeta,
    const std::array<double, 3>& P,
    const PointCharge* charges,
    int nvalid,
    const Attenuation& v,
    Scratch& scr)
{
    const HermiteTables& H = hermite_tables();

    // theta^2 = 1 / (1 + zeta / omega^2): 0 for omega = 0, 1 for omega = inf
    const bool has_global_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double inv_omega2 = has_global_erf ? (1.0 / (v.omega * v.omega)) : 0.0;
    const double theta2 = has_global_erf ? 1.0 / (1.0 + zeta * inv_omega2) : 0.0;
    const bool with_erf = has_global_erf && (theta2 > 0.0);
    const bool with_full = v.full != 0.0;

    bool any_gauss = false;
    for (int lane = 0; lane < nvalid; ++lane) {
        if (charges[lane].zeta > 0.0 && std::isfinite(charges[lane].zeta)) {
            any_gauss = true;
            break;
        }
    }

    alignas(32) double pc[3][kSimdW];
    alignas(32) double T_arr[kSimdW];
    alignas(32) double mq_arr[kSimdW];
    alignas(32) double tf2_arr[kSimdW];
    alignas(32) double stf_arr[kSimdW];
    alignas(32) double te2_arr[kSimdW];
    alignas(32) double ste_arr[kSimdW];
    // Unused lanes (lane >= nvalid) mirror charges[0] with mq = 0, so the
    // 4-lane SIMD Boys path is valid for partial batches as well.
    bool simd_boys_ok = true;
    for (int lane = 0; lane < kSimdW; ++lane) {
        const PointCharge& c = charges[lane < nvalid ? lane : 0];
        const double x = P[0] - c.center[0];
        const double y = P[1] - c.center[1];
        const double z = P[2] - c.center[2];
        pc[0][lane] = x;
        pc[1][lane] = y;
        pc[2][lane] = z;
        const double T = zeta * (x * x + y * y + z * z);
        T_arr[lane] = T;
        mq_arr[lane] = lane < nvalid ? -c.charge : 0.0;

        if (!any_gauss) {
            if (lane < nvalid) {
                if (with_full && T >= kBoysTMax && T < kBoysExactMidRangeTMax) {
                    simd_boys_ok = false;
                }
                if (with_erf) {
                    const double Te = theta2 * T;
                    if (Te >= kBoysTMax && Te < kBoysExactMidRangeTMax) simd_boys_ok = false;
                }
            }
        } else {
            const bool is_g = (c.zeta > 0.0 && std::isfinite(c.zeta));
            const double inv_zc = is_g ? (1.0 / c.zeta) : 0.0;
            const double tf2 = is_g ? 1.0 / (1.0 + zeta * inv_zc) : 1.0;
            const double te2 = with_erf ? 1.0 / (1.0 + zeta * (inv_zc + inv_omega2)) : 0.0;
            tf2_arr[lane] = tf2;
            stf_arr[lane] = is_g ? std::sqrt(tf2) : 1.0;
            te2_arr[lane] = te2;
            ste_arr[lane] = with_erf ? std::sqrt(te2) : 0.0;
            if (lane < nvalid) {
                if (with_full) {
                    const double Tf = tf2 * T;
                    if (Tf >= kBoysTMax && Tf < kBoysExactMidRangeTMax) simd_boys_ok = false;
                }
                if (with_erf) {
                    const double Te = te2 * T;
                    if (Te >= kBoysTMax && Te < kBoysExactMidRangeTMax) simd_boys_ok = false;
                }
            }
        }
    }

    const Simd pcv[3] = {load_simd(pc[0]), load_simd(pc[1]), load_simd(pc[2])};
    Simd r000_v[kMaxLTotal + 1]{};

    if (simd_boys_ok) {
        const Simd Tv = load_simd(T_arr);
        const Simd mqv = load_simd(mq_arr);
        for (int m = 0; m <= L; ++m) r000_v[m] = Simd(0.0);
        Simd Fv[kBoysMaxM + 1];
        if (!any_gauss) {
            if (with_full) {
                boys_func_vec4(Tv, L, Fv);
                Simd factor = mqv * v.full;
                const double neg2z = -2.0 * zeta;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] += factor * Fv[m];
                    factor *= neg2z;
                }
            }
            if (with_erf) {
                boys_func_vec4(theta2 * Tv, L, Fv);
                Simd factor = mqv * (v.erf * std::sqrt(theta2));
                const double neg2z = -2.0 * zeta * theta2;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] += factor * Fv[m];
                    factor *= neg2z;
                }
            }
        } else {
            if (with_full) {
                const Simd tf2v = load_simd(tf2_arr);
                const Simd stfv = load_simd(stf_arr);
                boys_func_vec4(tf2v * Tv, L, Fv);
                Simd factor = mqv * (Simd(v.full) * stfv);
                const Simd neg2zv = Simd(-2.0 * zeta) * tf2v;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] += factor * Fv[m];
                    factor = factor * neg2zv;
                }
            }
            if (with_erf) {
                const Simd te2v = load_simd(te2_arr);
                const Simd stev = load_simd(ste_arr);
                boys_func_vec4(te2v * Tv, L, Fv);
                Simd factor = mqv * (Simd(v.erf) * stev);
                const Simd neg2zv = Simd(-2.0 * zeta) * te2v;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] += factor * Fv[m];
                    factor = factor * neg2zv;
                }
            }
        }
    } else {
        alignas(32) double r000[kMaxLTotal + 1][kSimdW];
        for (int m = 0; m <= L; ++m) {
            for (int lane = 0; lane < kSimdW; ++lane) r000[m][lane] = 0.0;
        }
        for (int lane = 0; lane < nvalid; ++lane) {
            const double T = T_arr[lane];
            const double minus_q = mq_arr[lane];
            const double tf2 = any_gauss ? tf2_arr[lane] : 1.0;
            const double stf = any_gauss ? stf_arr[lane] : 1.0;
            const double te2 = any_gauss ? te2_arr[lane] : theta2;
            const double ste = any_gauss ? ste_arr[lane] : (with_erf ? std::sqrt(theta2) : 0.0);
            double boys[kMaxLTotal + 1];
            if (with_full) {
                boys_func_exact_scalar(tf2 * T, L, boys);
                double factor = minus_q * v.full * stf;
                const double neg2z = -2.0 * zeta * tf2;
                for (int m = 0; m <= L; ++m) {
                    r000[m][lane] += factor * boys[m];
                    factor *= neg2z;
                }
            }
            if (with_erf) {
                boys_func_exact_scalar(te2 * T, L, boys);
                double factor = minus_q * v.erf * ste;
                const double neg2z = -2.0 * zeta * te2;
                for (int m = 0; m <= L; ++m) {
                    r000[m][lane] += factor * boys[m];
                    factor *= neg2z;
                }
            }
        }
        for (int m = 0; m <= L; ++m) r000_v[m] = load_simd(r000[m]);
    }

    Simd* cur = scr.r_a.data();
    Simd* nxt = scr.r_b.data();
    cur[0] = r000_v[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = r000_v[m];
        const int n = num_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const auto p = static_cast<std::size_t>(h);
            nxt[h] = pcv[H.axis[p]] * cur[H.lower1[p]] +
                     Simd(H.coef[p]) * cur[H.lower2[p]];
        }
        std::swap(cur, nxt);
    }
    return cur;
}

// sum_{tuv} E^{ax,bx}_t E^{ay,by}_u E^{az,bz}_v R_tuv for one pair of
// Cartesian components; ex/ey/ez point at the t = 0 entries.
template <class Value>
inline Value contract_hermite(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Value* R,
    const HermiteTables& H)
{
    Value sum(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* index = H.index[t][u];
            Value inner(0.0);
            for (int v = 0; v <= vmax; ++v) {
                inner += Value(ez[v]) * R[index[v]];
            }
            sum += Value(etu) * inner;
        }
    }
    return sum;
}

}  // anonymous namespace

// ===========================================================================
// Public API
// ===========================================================================

// S_ab = sum_pairs (pi/zeta)^{3/2} * scale * N_a * N_b *
//        E^{ax,bx}_0 * E^{ay,by}_0 * E^{az,bz}_0
void compute_overlap(const Shell& a, const Shell& b, double* out)
{
    validate_shell(a);
    validate_shell(b);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);

    std::fill(out, out + static_cast<std::size_t>(na) * nb, 0.0);

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double x = kPi / pair.zeta;
        const double prefactor = x * std::sqrt(x) * pair.scale;

        Overlap1D sx, sy, sz;
        compute_overlap_1d(a.l, b.l, pair.sigma, pair.pa[0], pair.pb[0], sx);
        compute_overlap_1d(a.l, b.l, pair.sigma, pair.pa[1], pair.pb[1], sy);
        compute_overlap_1d(a.l, b.l, pair.sigma, pair.pa[2], pair.pb[2], sz);

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            const double* sxa = sx[ca.lx];
            const double* sya = sy[ca.ly];
            const double* sza = sz[ca.lz];
            double* row = out + static_cast<std::size_t>(ia) * nb;

            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                row[ib] += prefactor * sxa[cb.lx] * sya[cb.ly] * sza[cb.lz];
            }
        }
    });

    apply_component_normalization(a.l, b.l, out);
}

// T_ab = -1/2 * sum_pairs (pi/zeta)^{3/2} * scale * N_a * N_b *
//   [ Dx * Sy * Sz + Sx * Dy * Sz + Sx * Sy * Dz ]
//
// where Sx = E^{ax,bx}_0 (1D overlap) and
// Dx = bx(bx-1) E^{ax,bx-2}_0 - 2*beta*(2*bx+1) E^{ax,bx}_0
//      + 4*beta^2 E^{ax,bx+2}_0
// (second derivative of the right Gaussian in x)
void compute_kinetic(const Shell& a, const Shell& b, double* out)
{
    validate_shell(a);
    validate_shell(b);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);

    std::fill(out, out + static_cast<std::size_t>(na) * nb, 0.0);

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double x = kPi / pair.zeta;
        const double prefactor = -0.5 * x * std::sqrt(x) * pair.scale;
        const double beta = pair.beta;
        const double beta2 = beta * beta;

        // 1D overlaps s[axis][i][j], j <= lb + 2, and the second derivatives
        // of the right function d[axis][i][j], j <= lb
        Overlap1D s[3];
        double d[3][kMaxAngularMomentum + 1][kMaxAngularMomentum + 1];
        for (int axis = 0; axis < 3; ++axis) {
            const auto xs = static_cast<std::size_t>(axis);
            compute_overlap_1d(a.l, b.l + 2, pair.sigma, pair.pa[xs], pair.pb[xs], s[axis]);
            for (int i = 0; i <= a.l; ++i) {
                const double* si = s[axis][i];
                for (int j = 0; j <= b.l; ++j) {
                    double d2 = -2.0 * beta * (2.0 * j + 1.0) * si[j] + 4.0 * beta2 * si[j + 2];
                    if (j >= 2) d2 += static_cast<double>(j * (j - 1)) * si[j - 2];
                    d[axis][i][j] = d2;
                }
            }
        }

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            double* row = out + static_cast<std::size_t>(ia) * nb;

            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const double sx = s[0][ca.lx][cb.lx];
                const double sy = s[1][ca.ly][cb.ly];
                const double sz = s[2][ca.lz][cb.lz];
                const double dx = d[0][ca.lx][cb.lx];
                const double dy = d[1][ca.ly][cb.ly];
                const double dz = d[2][ca.lz][cb.lz];
                row[ib] += prefactor * (dx * sy * sz + sx * dy * sz + sx * sy * dz);
            }
        }
    });

    apply_component_normalization(a.l, b.l, out);
}

// M_ab = sum_pairs (pi/zeta)^{3/2} * scale * N_a * N_b * mx^i * my^j * mz^k,
// where m^n[ia][ib] = <ia| x_O^n |ib> are the one-dimensional moment
// integrals in units of the s-type overlap.  With x_O = x_B + (B - O)_x,
//   m^n[i][j] = m^{n-1}[i][j+1] + (B - O)_x m^{n-1}[i][j],   m^0 = s,
// so the moments of order n need the 1D overlaps up to j = lb + n.
void compute_multipoles(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    std::size_t stride)
{
    validate_shell(a);
    validate_shell(b);
    if (order < 0 || order > kMaxMultipoleOrder) {
        throw std::invalid_argument("md_1e: multipole order out of range (max 4)");
    }

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t block = static_cast<std::size_t>(na) * nb;
    const int nmom = num_multipoles(order);
    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);

    for (int m = 0; m < nmom; ++m) {
        double* dst = out + static_cast<std::size_t>(m) * stride;
        std::fill(dst, dst + block, 0.0);
    }

    constexpr int kMaxJm = kMaxAngularMomentum + kMaxMultipoleOrder;  // 10
    using Table = double[kMaxAngularMomentum + 1][kMaxJm + 1];

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double x = kPi / pair.zeta;
        const double prefactor = x * std::sqrt(x) * pair.scale;

        // mom[axis][n][i][j], j <= lb + order - n
        Table mom[3][kMaxMultipoleOrder + 1];
        for (int axis = 0; axis < 3; ++axis) {
            const auto xs = static_cast<std::size_t>(axis);
            const int jmax = b.l + order;
            compute_overlap_1d(a.l, jmax, pair.sigma, pair.pa[xs], pair.pb[xs], mom[axis][0]);
            const double bo = b.center[xs] - origin[xs];
            for (int n = 1; n <= order; ++n) {
                for (int i = 0; i <= a.l; ++i) {
                    for (int j = 0; j <= jmax - n; ++j) {
                        mom[axis][n][i][j] =
                            mom[axis][n - 1][i][j + 1] + bo * mom[axis][n - 1][i][j];
                    }
                }
            }
        }

        int m = 0;
        for (int n = 0; n <= order; ++n) {
            for (int kx = n; kx >= 0; --kx) {
                for (int ky = n - kx; ky >= 0; --ky, ++m) {
                    const int kz = n - kx - ky;
                    const Table& mx = mom[0][kx];
                    const Table& my = mom[1][ky];
                    const Table& mz = mom[2][kz];
                    double* dst = out + static_cast<std::size_t>(m) * stride;
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        const double* mxa = mx[ca.lx];
                        const double* mya = my[ca.ly];
                        const double* mza = mz[ca.lz];
                        double* row = dst + static_cast<std::size_t>(ia) * nb;
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            row[ib] += prefactor * mxa[cb.lx] * mya[cb.ly] * mza[cb.lz];
                        }
                    }
                }
            }
        }
    });

    for (int m = 0; m < nmom; ++m) {
        apply_component_normalization(a.l, b.l, out + static_cast<std::size_t>(m) * stride);
    }
}

// V_ab = sum_pairs (2*pi/zeta) * scale * N_a * N_b *
//   sum_{tuv} E^{ax,bx}_t * E^{ay,by}_u * E^{az,bz}_v *
//   sum_c -q_c R^0_{tuv}(zeta, P - C_c)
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
    const int nherm = num_hermite(L_tot);
    const HermiteTables& H = hermite_tables();
    Scratch& scr = scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        compute_pair_e_coefficients(pair, a.l, b.l, scr);

        // R integrals of all the charges, kSimdW charges per pass
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);
        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_tot, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
        }
        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            double* row = out + static_cast<std::size_t>(ia) * nb;

            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const double sum = contract_hermite<double>(
                    ex + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                    ey + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                    ez + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                    R_buf, H);
                row[ib] += prefactor * sum;
            }
        }
    });

    apply_component_normalization(a.l, b.l, out);
}

namespace {

inline void contract_hermite_3shift(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Simd* R,
    const HermiteTables& H,
    Simd out3[3])
{
    Simd s0(0.0), s1(0.0), s2(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* base_idx = H.index[t][u];
            Simd in0(0.0), in1(0.0), in2(0.0);
            for (int v = 0; v <= vmax; ++v) {
                const Simd ezv(ez[v]);
                const auto h = static_cast<std::size_t>(base_idx[v]);
                in0 += ezv * R[H.shift1[0][h]];
                in1 += ezv * R[H.shift1[1][h]];
                in2 += ezv * R[H.shift1[2][h]];
            }
            const Simd vetu(etu);
            s0 += vetu * in0;
            s1 += vetu * in1;
            s2 += vetu * in2;
        }
    }
    out3[0] = s0;
    out3[1] = s1;
    out3[2] = s2;
}

inline void contract_hermite_6shift(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Simd* R,
    const HermiteTables& H,
    Simd out6[6])
{
    Simd s0(0.0), s1(0.0), s2(0.0), s3(0.0), s4(0.0), s5(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* base_idx = H.index[t][u];
            Simd in0(0.0), in1(0.0), in2(0.0), in3(0.0), in4(0.0), in5(0.0);
            for (int v = 0; v <= vmax; ++v) {
                const Simd ezv(ez[v]);
                const auto h = static_cast<std::size_t>(base_idx[v]);
                in0 += ezv * R[H.shift2[0][h]];
                in1 += ezv * R[H.shift2[1][h]];
                in2 += ezv * R[H.shift2[2][h]];
                in3 += ezv * R[H.shift2[3][h]];
                in4 += ezv * R[H.shift2[4][h]];
                in5 += ezv * R[H.shift2[5][h]];
            }
            const Simd vetu(etu);
            s0 += vetu * in0; s1 += vetu * in1; s2 += vetu * in2;
            s3 += vetu * in3; s4 += vetu * in4; s5 += vetu * in5;
        }
    }
    out6[0] = s0; out6[1] = s1; out6[2] = s2;
    out6[3] = s3; out6[4] = s4; out6[5] = s5;
}

inline void build_1d_shell_deriv_e(
    int la, int lb, int X, int max_order, double alpha_X,
    int stride_i, int stride_j,
    const double* E, double* dE1, double* dE2)
{
    const double two_a = 2.0 * alpha_X;
    const double four_a2 = 4.0 * alpha_X * alpha_X;
    for (int ia = 0; ia <= la; ++ia) {
        for (int ib = 0; ib <= lb; ++ib) {
            const int base = ia * stride_i + ib * stride_j;
            const int lsum = ia + ib;
            if (X == 0) {
                const double* ep1 = E + (ia + 1) * stride_i + ib * stride_j;
                const double* em1 = (ia > 0) ? (E + (ia - 1) * stride_i + ib * stride_j) : nullptr;
                for (int t = 0; t <= lsum + 1; ++t) {
                    double v1 = two_a * ep1[t];
                    if (ia > 0 && t <= lsum - 1) v1 -= static_cast<double>(ia) * em1[t];
                    dE1[base + t] = v1;
                }
                if (max_order >= 2 && dE2 != nullptr) {
                    const double* ep2 = E + (ia + 2) * stride_i + ib * stride_j;
                    const double* e0 = E + base;
                    const double* em2 = (ia >= 2) ? (E + (ia - 2) * stride_i + ib * stride_j) : nullptr;
                    const double mid_c = two_a * static_cast<double>(2 * ia + 1);
                    const double low_c = static_cast<double>(ia * (ia - 1));
                    for (int t = 0; t <= lsum + 2; ++t) {
                        double v2 = four_a2 * ep2[t];
                        if (t <= lsum) v2 -= mid_c * e0[t];
                        if (ia >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                        dE2[base + t] = v2;
                    }
                }
            } else {
                const double* ep1 = E + ia * stride_i + (ib + 1) * stride_j;
                const double* em1 = (ib > 0) ? (E + ia * stride_i + (ib - 1) * stride_j) : nullptr;
                for (int t = 0; t <= lsum + 1; ++t) {
                    double v1 = two_a * ep1[t];
                    if (ib > 0 && t <= lsum - 1) v1 -= static_cast<double>(ib) * em1[t];
                    dE1[base + t] = v1;
                }
                if (max_order >= 2 && dE2 != nullptr) {
                    const double* ep2 = E + ia * stride_i + (ib + 2) * stride_j;
                    const double* e0 = E + base;
                    const double* em2 = (ib >= 2) ? (E + ia * stride_i + (ib - 2) * stride_j) : nullptr;
                    const double mid_c = two_a * static_cast<double>(2 * ib + 1);
                    const double low_c = static_cast<double>(ib * (ib - 1));
                    for (int t = 0; t <= lsum + 2; ++t) {
                        double v2 = four_a2 * ep2[t];
                        if (t <= lsum) v2 -= mid_c * e0[t];
                        if (ib >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                        dE2[base + t] = v2;
                    }
                }
            }
        }
    }
}

}  // namespace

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
    Scratch& scr = scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();
    const double* const dex = scr.de1[0].data();
    const double* const dey = scr.de1[1].data();
    const double* const dez = scr.de1[2].data();

    double* const dX = out + static_cast<std::size_t>(3 * X) * set;
    double* const dY = out + static_cast<std::size_t>(3 * Y) * set;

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
        const double neg_pref = -prefactor;
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];

            double* const c_base = out + (6 + 3 * c0) * set;
            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    Simd s3[3];
                    contract_hermite_3shift(
                        ex + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                        ey + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                        ez + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                        R, H, s3);
                    const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                    for (int ax = 0; ax < 3; ++ax) {
                        alignas(32) double lanes[kSimdW];
                        s3[ax].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            c_base[static_cast<std::size_t>(3 * lane + ax) * set + elem] +=
                                neg_pref * lanes[lane];
                        }
                    }
                }
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const int ox = ca.lx * stride_i + cb.lx * stride_j;
                const int oy = ca.ly * stride_i + cb.ly * stride_j;
                const int oz = ca.lz * stride_i + cb.lz * stride_j;
                const int tx = ca.lx + cb.lx, ty = ca.ly + cb.ly, tz = ca.lz + cb.lz;
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                dX[0 * set + elem] += prefactor * contract_hermite<double>(
                    dex + ox, tx + 1, ey + oy, ty, ez + oz, tz, R_buf, H);
                dX[1 * set + elem] += prefactor * contract_hermite<double>(
                    ex + ox, tx, dey + oy, ty + 1, ez + oz, tz, R_buf, H);
                dX[2 * set + elem] += prefactor * contract_hermite<double>(
                    ex + ox, tx, ey + oy, ty, dez + oz, tz + 1, R_buf, H);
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
    Scratch& scr = scratch();
    const double* const e_ax[3] = {scr.e[0].data(), scr.e[1].data(), scr.e[2].data()};
    const double* const de1_ax[3] = {scr.de1[0].data(), scr.de1[1].data(), scr.de1[2].data()};
    const double* const de2_ax[3] = {scr.de2[0].data(), scr.de2[1].data(), scr.de2[2].data()};

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
    };
    auto charge_set = [&](std::size_t c, int k) {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set;
    };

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
        const double neg_pref = -prefactor;
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];

            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    const int off[3] = {
                        ca.lx * stride_i + cb.lx * stride_j,
                        ca.ly * stride_i + cb.ly * stride_j,
                        ca.lz * stride_i + cb.lz * stride_j,
                    };
                    const int tmax[3] = {ca.lx + cb.lx, ca.ly + cb.ly, ca.lz + cb.lz};
                    const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                    // CC_c(i, j), i <= j (6 blocks): +R_{(t,u,v)+e_i+e_j}
                    Simd cc6[6];
                    contract_hermite_6shift(
                        e_ax[0] + off[0], tmax[0],
                        e_ax[1] + off[1], tmax[1],
                        e_ax[2] + off[2], tmax[2],
                        R, H, cc6);
                    for (int uv = 0; uv < 6; ++uv) {
                        alignas(32) double lanes[kSimdW];
                        cc6[uv].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            charge_set(c0 + static_cast<std::size_t>(lane), 18 + uv)[elem] +=
                                prefactor * lanes[lane];
                        }
                    }

                    // XC_c(i, j), i, j in 0..2 (9 blocks): dE1_X[i] with -R_{(t,u,v)+e_j}
                    for (int i = 0; i < 3; ++i) {
                        Simd xc3[3];
                        contract_hermite_3shift(
                            (i == 0 ? de1_ax[0] : e_ax[0]) + off[0], tmax[0] + (i == 0 ? 1 : 0),
                            (i == 1 ? de1_ax[1] : e_ax[1]) + off[1], tmax[1] + (i == 1 ? 1 : 0),
                            (i == 2 ? de1_ax[2] : e_ax[2]) + off[2], tmax[2] + (i == 2 ? 1 : 0),
                            R, H, xc3);
                        for (int j = 0; j < 3; ++j) {
                            alignas(32) double lanes[kSimdW];
                            xc3[j].store(lanes);
                            for (int lane = 0; lane < nvalid; ++lane) {
                                charge_set(c0 + static_cast<std::size_t>(lane),
                                           9 * X + 3 * i + j)[elem] += neg_pref * lanes[lane];
                            }
                        }
                    }
                }
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        // H_XX(i, j), i <= j (6 scalar contractions against R_sum)
        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const int off[3] = {
                    ca.lx * stride_i + cb.lx * stride_j,
                    ca.ly * stride_i + cb.ly * stride_j,
                    ca.lz * stride_i + cb.lz * stride_j,
                };
                const int tmax[3] = {ca.lx + cb.lx, ca.ly + cb.ly, ca.lz + cb.lz};
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const double* ex_use = e_ax[0] + off[0];
                        const double* ey_use = e_ax[1] + off[1];
                        const double* ez_use = e_ax[2] + off[2];
                        int tx = tmax[0], ty = tmax[1], tz = tmax[2];
                        if (i == j) {
                            if (i == 0) { ex_use = de2_ax[0] + off[0]; tx += 2; }
                            if (i == 1) { ey_use = de2_ax[1] + off[1]; ty += 2; }
                            if (i == 2) { ez_use = de2_ax[2] + off[2]; tz += 2; }
                        } else {
                            if (i == 0 || j == 0) { ex_use = de1_ax[0] + off[0]; tx += 1; }
                            if (i == 1 || j == 1) { ey_use = de1_ax[1] + off[1]; ty += 1; }
                            if (i == 2 || j == 2) { ez_use = de1_ax[2] + off[2]; tz += 1; }
                        }
                        shell_set(3 * X + i, 3 * X + j)[elem] +=
                            prefactor * contract_hermite<double>(
                                ex_use, tx, ey_use, ty, ez_use, tz, R_buf, H);
                    }
                }
            }
        }
    });

    // Apply Cartesian component normalizations to computed blocks.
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
        // Per-charge translational invariance: YC_c(i, j) = -XC_c(i, j) - CC_c(min, max)
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* xc = charge_set(c, 9 * X + 3 * i + j);
                const double* cc = charge_set(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    // Total translational invariance for H_AB and H_YY:
    //   H_XY(i, j) = -H_XX(min(i,j), max(i,j)) - sum_c XC_c(i, j)
    //   H_YY(i, j) = -H_XY(j, i) - sum_c YC_c(i, j)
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

void compute_grid_potential(
    const Shell& a,
    const Shell& b,
    int deriv_order,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const Attenuation& v,
    double* out)
{
    validate_shell(a);
    validate_shell(b);
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::invalid_argument("md_1e: grid potential deriv_order must be 0, 1 or 2");
    }
    if (a.l + b.l + deriv_order > kMaxLTotal ||
        std::min(a.l, b.l) + deriv_order > kMaxAngularMomentum) {
        throw std::length_error(
            "md_1e: grid potential derivative exceeds supported angular momentum");
    }
    if (ngrids > 0 && grids == nullptr) {
        throw std::invalid_argument("md_1e: grids pointer must not be null when ngrids > 0");
    }
    for (std::size_t g = 0; g < ngrids; ++g) {
        if (!std::isfinite(grids[g][0]) || !std::isfinite(grids[g][1]) ||
            !std::isfinite(grids[g][2])) {
            throw std::invalid_argument("md_1e: grid coordinates must be finite");
        }
    }
    if (ngrids == 0) return;

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t nsets = deriv_order == 0 ? 1u : (deriv_order == 1 ? 9u : 45u);
    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    Scratch& scr = scratch();

    auto grid_slot = [&](std::size_t d, std::size_t g) -> double* {
        return out + (d * ngrids + g) * set;
    };
    auto hess_slot = [&](int P, int Q, std::size_t g) -> double* {
        const int p = std::min(P, Q);
        const int q = std::max(P, Q);
        return grid_slot(static_cast<std::size_t>(tri_index(9, p, q)), g);
    };

    const int X = (a.l <= b.l) ? 0 : 1;
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? deriv_order : 0);
    const int jmax = b.l + (X == 1 ? deriv_order : 0);
    const int L_ext = a.l + b.l + deriv_order;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;

    constexpr std::size_t kGridChunk = 64;
    for (std::size_t g_chunk = 0; g_chunk < ngrids; g_chunk += kGridChunk) {
        const std::size_t chunk_n = std::min(kGridChunk, ngrids - g_chunk);
        for (std::size_t d = 0; d < nsets; ++d) {
            std::fill_n(grid_slot(d, g_chunk), chunk_n * set, 0.0);
        }

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
            for (int ax = 0; ax < 3; ++ax) {
                const auto axs = static_cast<std::size_t>(ax);
                compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs],
                                       scr.e[axs].data());
                if (deriv_order >= 1) {
                    build_1d_shell_deriv_e(
                        a.l, b.l, X, deriv_order, alpha_X, stride_i, stride_j,
                        scr.e[axs].data(), scr.de1[axs].data(),
                        deriv_order >= 2 ? scr.de2[axs].data() : nullptr);
                }
            }

            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            const double neg_pref = -prefactor;
            const double* const e_ax[3] = {scr.e[0].data(), scr.e[1].data(), scr.e[2].data()};
            const double* const de1_ax[3] = {scr.de1[0].data(), scr.de1[1].data(), scr.de1[2].data()};
            const double* const de2_ax[3] = {scr.de2[0].data(), scr.de2[1].data(), scr.de2[2].data()};

            for (std::size_t g0 = 0; g0 < chunk_n; g0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, chunk_n - g0));
                PointCharge batch[kSimdW];
                for (int lane = 0; lane < nvalid; ++lane) {
                    // charge = -1.0 -> -charge = +1.0 for positive <a| v(|r - R_g|) |b>
                    batch[lane] = {-1.0, grids[g_chunk + g0 + static_cast<std::size_t>(lane)], 0.0};
                }
                const Simd* R = compute_r_integrals(
                    L_ext, pair.zeta, pair.center, batch, nvalid, v, scr);

                if (deriv_order == 0) {
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const Simd val = contract_hermite<Simd>(
                                e_ax[0] + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                                e_ax[1] + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                                e_ax[2] + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                                R, H);
                            alignas(32) double lanes[kSimdW];
                            val.store(lanes);
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            for (int lane = 0; lane < nvalid; ++lane) {
                                grid_slot(0, g_chunk + g0 + static_cast<std::size_t>(lane))[elem] +=
                                    prefactor * lanes[lane];
                            }
                        }
                    }
                } else if (deriv_order == 1) {
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int ox = ca.lx * stride_i + cb.lx * stride_j;
                            const int oy = ca.ly * stride_i + cb.ly * stride_j;
                            const int oz = ca.lz * stride_i + cb.lz * stride_j;
                            const int tx = ca.lx + cb.lx, ty = ca.ly + cb.ly, tz = ca.lz + cb.lz;
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                            // d/dG_0..2
                            Simd dg3[3];
                            contract_hermite_3shift(
                                e_ax[0] + ox, tx, e_ax[1] + oy, ty, e_ax[2] + oz, tz, R, H, dg3);
                            // d/dX_0..2
                            Simd dx3[3];
                            dx3[0] = contract_hermite<Simd>(
                                de1_ax[0] + ox, tx + 1, e_ax[1] + oy, ty, e_ax[2] + oz, tz, R, H);
                            dx3[1] = contract_hermite<Simd>(
                                e_ax[0] + ox, tx, de1_ax[1] + oy, ty + 1, e_ax[2] + oz, tz, R, H);
                            dx3[2] = contract_hermite<Simd>(
                                e_ax[0] + ox, tx, e_ax[1] + oy, ty, de1_ax[2] + oz, tz + 1, R, H);

                            for (int ax = 0; ax < 3; ++ax) {
                                alignas(32) double gl[kSimdW], xl[kSimdW];
                                dg3[ax].store(gl);
                                dx3[ax].store(xl);
                                for (int lane = 0; lane < nvalid; ++lane) {
                                    const std::size_t gg =
                                        g_chunk + g0 + static_cast<std::size_t>(lane);
                                    grid_slot(static_cast<std::size_t>(6 + ax), gg)[elem] +=
                                        neg_pref * gl[lane];
                                    grid_slot(static_cast<std::size_t>(3 * X + ax), gg)[elem] +=
                                        prefactor * xl[lane];
                                }
                            }
                        }
                    }
                } else {
                    // deriv_order == 2: GG (6), XG (9), XX (6) per grid in SIMD
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int off[3] = {
                                ca.lx * stride_i + cb.lx * stride_j,
                                ca.ly * stride_i + cb.ly * stride_j,
                                ca.lz * stride_i + cb.lz * stride_j,
                            };
                            const int tmax[3] = {ca.lx + cb.lx, ca.ly + cb.ly, ca.lz + cb.lz};
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                            // GG(i, j), i <= j
                            Simd gg6[6];
                            contract_hermite_6shift(
                                e_ax[0] + off[0], tmax[0],
                                e_ax[1] + off[1], tmax[1],
                                e_ax[2] + off[2], tmax[2],
                                R, H, gg6);
                            int uv = 0;
                            for (int i = 0; i < 3; ++i) {
                                for (int j = i; j < 3; ++j, ++uv) {
                                    alignas(32) double lanes[kSimdW];
                                    gg6[uv].store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(6 + i, 6 + j, gg)[elem] +=
                                            prefactor * lanes[lane];
                                    }
                                }
                            }

                            // XG(i, j)
                            for (int i = 0; i < 3; ++i) {
                                Simd xg3[3];
                                contract_hermite_3shift(
                                    (i == 0 ? de1_ax[0] : e_ax[0]) + off[0],
                                    tmax[0] + (i == 0 ? 1 : 0),
                                    (i == 1 ? de1_ax[1] : e_ax[1]) + off[1],
                                    tmax[1] + (i == 1 ? 1 : 0),
                                    (i == 2 ? de1_ax[2] : e_ax[2]) + off[2],
                                    tmax[2] + (i == 2 ? 1 : 0),
                                    R, H, xg3);
                                for (int j = 0; j < 3; ++j) {
                                    alignas(32) double lanes[kSimdW];
                                    xg3[j].store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(3 * X + i, 6 + j, gg)[elem] +=
                                            neg_pref * lanes[lane];
                                    }
                                }
                            }

                            // XX(i, j), i <= j
                            for (int i = 0; i < 3; ++i) {
                                for (int j = i; j < 3; ++j) {
                                    const double* ex_use = e_ax[0] + off[0];
                                    const double* ey_use = e_ax[1] + off[1];
                                    const double* ez_use = e_ax[2] + off[2];
                                    int tx = tmax[0], ty = tmax[1], tz = tmax[2];
                                    if (i == j) {
                                        if (i == 0) { ex_use = de2_ax[0] + off[0]; tx += 2; }
                                        if (i == 1) { ey_use = de2_ax[1] + off[1]; ty += 2; }
                                        if (i == 2) { ez_use = de2_ax[2] + off[2]; tz += 2; }
                                    } else {
                                        if (i == 0 || j == 0) { ex_use = de1_ax[0] + off[0]; tx += 1; }
                                        if (i == 1 || j == 1) { ey_use = de1_ax[1] + off[1]; ty += 1; }
                                        if (i == 2 || j == 2) { ez_use = de1_ax[2] + off[2]; tz += 1; }
                                    }
                                    const Simd xxv = contract_hermite<Simd>(
                                        ex_use, tx, ey_use, ty, ez_use, tz, R, H);
                                    alignas(32) double lanes[kSimdW];
                                    xxv.store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(3 * X + i, 3 * X + j, gg)[elem] +=
                                            prefactor * lanes[lane];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        // Component normalization and translational invariance for this chunk
        for (std::size_t g0 = 0; g0 < chunk_n; ++g0) {
            const std::size_t g = g_chunk + g0;
            if (deriv_order == 0) {
                apply_component_normalization(a.l, b.l, grid_slot(0, g));
            } else if (deriv_order == 1) {
                for (int ax = 0; ax < 3; ++ax) {
                    apply_component_normalization(a.l, b.l, grid_slot(static_cast<std::size_t>(3 * X + ax), g));
                    apply_component_normalization(a.l, b.l, grid_slot(static_cast<std::size_t>(6 + ax), g));
                    const double* dx = grid_slot(static_cast<std::size_t>(3 * X + ax), g);
                    const double* dg = grid_slot(static_cast<std::size_t>(6 + ax), g);
                    double* dy = grid_slot(static_cast<std::size_t>(3 * Y + ax), g);
                    for (std::size_t k = 0; k < set; ++k) dy[k] = -(dx[k] + dg[k]);
                }
            } else {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        apply_component_normalization(a.l, b.l, hess_slot(6 + i, 6 + j, g));
                        apply_component_normalization(a.l, b.l, hess_slot(3 * X + i, 3 * X + j, g));
                    }
                    for (int j = 0; j < 3; ++j) {
                        apply_component_normalization(a.l, b.l, hess_slot(3 * X + i, 6 + j, g));
                    }
                }
                // YG(i, j) = -XG(i, j) - GG(min, max)
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const double* xg = hess_slot(3 * X + i, 6 + j, g);
                        const double* gg = hess_slot(6 + i, 6 + j, g);
                        double* yg = hess_slot(3 * Y + i, 6 + j, g);
                        for (std::size_t k = 0; k < set; ++k) yg[k] = -xg[k] - gg[k];
                    }
                }
                // XY(i, j) = -XX(i, j) - XG(i, j)
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const double* xx = hess_slot(3 * X + i, 3 * X + j, g);
                        const double* xg = hess_slot(3 * X + i, 6 + j, g);
                        double* xy = hess_slot(3 * X + i, 3 * Y + j, g);
                        for (std::size_t k = 0; k < set; ++k) xy[k] = -xx[k] - xg[k];
                    }
                }
                // YY(i, j) = -XY(j, i) - YG(i, j)
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const double* xy_ji = hess_slot(3 * X + j, 3 * Y + i, g);
                        const double* yg = hess_slot(3 * Y + i, 6 + j, g);
                        double* yy = hess_slot(3 * Y + i, 3 * Y + j, g);
                        for (std::size_t k = 0; k < set; ++k) yy[k] = -xy_ji[k] - yg[k];
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
