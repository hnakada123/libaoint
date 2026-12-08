// SPDX-License-Identifier: Apache-2.0

#include "md_1e.hpp"

// Vec4d / Simd / load_simd / hsum and Boys evaluation. The Boys function is
// read from the shared Chebyshev grid (F_0 .. F_15); one-electron integrals
// need at most F_12.
#include "boys_eval.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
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

struct CartTriple1e {
    unsigned char lx, ly, lz;
};

struct CartShellTable1e {
    CartTriple1e comps[kMaxAngularMomentum + 1][(kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2];
};

constexpr CartShellTable1e kCartComps1e = [] {
    CartShellTable1e t{};
    for (int l = 0; l <= kMaxAngularMomentum; ++l) {
        int idx = 0;
        for (int lx = l; lx >= 0; --lx) {
            for (int ly = l - lx; ly >= 0; --ly) {
                t.comps[l][idx++] = {
                    static_cast<unsigned char>(lx),
                    static_cast<unsigned char>(ly),
                    static_cast<unsigned char>(l - lx - ly)};
            }
        }
    }
    return t;
}();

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

template <class Val, std::size_t NCols>
inline void compute_overlap_1d_t(
    int imax, int jmax, Val sigma,
    Val XPA, Val XPB,
    Val (&s)[kMaxAngularMomentum + 1][NCols]) noexcept
{
    compute_overlap_1d_dim_t<Val, kMaxAngularMomentum + 1, NCols>(imax, jmax, sigma, XPA, XPB, s);
}

template <std::size_t NCols>
void compute_overlap_1d(
    int imax, int jmax, double sigma,
    double XPA, double XPB,
    double (&s)[kMaxAngularMomentum + 1][NCols])
{
    compute_overlap_1d_t<double, NCols>(imax, jmax, sigma, XPA, XPB, s);
}

// ---------------------------------------------------------------------------
// Primitive pairs
// ---------------------------------------------------------------------------

constexpr int kMaxT1Size =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) *
    (kMaxLTotal + 1) * (kMaxLTotal + 1);  // 8281
constexpr int kMaxPairCartSize =
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2) *
    ((kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 2) / 2);  // 784

struct Scratch {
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
    std::array<std::array<Simd, kMaxPairCartSize>, 6> pair_acc_simd;
    std::array<std::array<Vec8d, kMaxPairCartSize>, 6> pair_acc_simd8;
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

// Calls body(pair) for every non-underflowing primitive pair.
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
        if (ca == 0.0) continue;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double cb = b.primitives[ipb].coefficient;
            if (cb == 0.0) continue;
            const double beta = b.primitives[ipb].exponent;
            const double zeta = alpha + beta;
            const double inv_zeta = 1.0 / zeta;
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-alpha * beta * inv_zeta * ab2);
            const double scale = exp_ab * ca * cb;
            if (scale == 0.0) continue;

            PrimitivePair pair;
            pair.zeta = zeta;
            pair.alpha = alpha;
            pair.beta = beta;
            pair.sigma = 0.5 * inv_zeta;
            pair.scale = scale;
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

// 8-lane Vec8d (AVX-512 / dual-AVX2) Hermite Coulomb integrals R^0_tuv for 8
// full point/Gaussian charges or grid points at once (`nvalid == 8`).
const Vec8d* compute_r_integrals8(
    int L, double zeta,
    const std::array<double, 3>& P,
    const PointCharge* charges,
    const Attenuation& v,
    Scratch& scr)
{
    const HermiteTables& H = hermite_tables();
    const bool has_global_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double inv_omega2 = has_global_erf ? (1.0 / (v.omega * v.omega)) : 0.0;
    const double theta2 = has_global_erf ? 1.0 / (1.0 + zeta * inv_omega2) : 0.0;
    const bool with_erf = has_global_erf && (theta2 > 0.0);
    const bool with_full = v.full != 0.0;

    bool any_gauss = false;
    for (int lane = 0; lane < 8; ++lane) {
        if (charges[lane].zeta > 0.0 && std::isfinite(charges[lane].zeta)) {
            any_gauss = true;
            break;
        }
    }

    alignas(64) double pc[3][8];
    alignas(64) double T_arr[8];
    alignas(64) double mq_arr[8];
    alignas(64) double tf2_arr[8];
    alignas(64) double stf_arr[8];
    alignas(64) double te2_arr[8];
    alignas(64) double ste_arr[8];
    bool simd_boys_ok = true;
    for (int lane = 0; lane < 8; ++lane) {
        const PointCharge& c = charges[lane];
        const double x = P[0] - c.center[0];
        const double y = P[1] - c.center[1];
        const double z = P[2] - c.center[2];
        pc[0][lane] = x;
        pc[1][lane] = y;
        pc[2][lane] = z;
        const double T = zeta * (x * x + y * y + z * z);
        T_arr[lane] = T;
        mq_arr[lane] = -c.charge;

        if (!any_gauss) {
            if (with_full && T >= kBoysTMax && T < kBoysExactMidRangeTMax) simd_boys_ok = false;
            if (with_erf) {
                const double Te = theta2 * T;
                if (Te >= kBoysTMax && Te < kBoysExactMidRangeTMax) simd_boys_ok = false;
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

    const Vec8d pcv[3] = {Vec8d::load(pc[0]), Vec8d::load(pc[1]), Vec8d::load(pc[2])};
    Vec8d r000_v[kMaxLTotal + 1]{};

    if (simd_boys_ok) [[likely]] {
        const Vec8d Tv = Vec8d::load(T_arr);
        const Vec8d mqv = Vec8d::load(mq_arr);
        for (int m = 0; m <= L; ++m) r000_v[m] = Vec8d(0.0);
        Vec8d Fv[kBoysMaxM + 1];
        if (!any_gauss) {
            if (with_full) {
                boys_func_vec8(Tv, L, Fv);
                Vec8d factor = mqv * Vec8d(v.full);
                const Vec8d neg2z(-2.0 * zeta);
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = vec8_fmadd(factor, Fv[m], r000_v[m]);
                    factor *= neg2z;
                }
            }
            if (with_erf) {
                boys_func_vec8(Vec8d(theta2) * Tv, L, Fv);
                Vec8d factor = mqv * Vec8d(v.erf * std::sqrt(theta2));
                const Vec8d neg2z(-2.0 * zeta * theta2);
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = vec8_fmadd(factor, Fv[m], r000_v[m]);
                    factor *= neg2z;
                }
            }
        } else {
            if (with_full) {
                const Vec8d tf2v = Vec8d::load(tf2_arr);
                const Vec8d stfv = Vec8d::load(stf_arr);
                boys_func_vec8(tf2v * Tv, L, Fv);
                Vec8d factor = mqv * (Vec8d(v.full) * stfv);
                const Vec8d neg2zv = Vec8d(-2.0 * zeta) * tf2v;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = vec8_fmadd(factor, Fv[m], r000_v[m]);
                    factor *= neg2zv;
                }
            }
            if (with_erf) {
                const Vec8d te2v = Vec8d::load(te2_arr);
                const Vec8d stev = Vec8d::load(ste_arr);
                boys_func_vec8(te2v * Tv, L, Fv);
                Vec8d factor = mqv * (Vec8d(v.erf) * stev);
                const Vec8d neg2zv = Vec8d(-2.0 * zeta) * te2v;
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = vec8_fmadd(factor, Fv[m], r000_v[m]);
                    factor *= neg2zv;
                }
            }
        }
    } else {
        alignas(64) double r000[kMaxLTotal + 1][8]{};
        for (int lane = 0; lane < 8; ++lane) {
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
        for (int m = 0; m <= L; ++m) r000_v[m] = Vec8d::load(r000[m]);
    }

    Vec8d* cur = scr.r8_a.data();
    Vec8d* nxt = scr.r8_b.data();
    cur[0] = r000_v[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = r000_v[m];
        const int n = num_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const auto p = static_cast<std::size_t>(h);
            nxt[h] = vec8_fmadd(pcv[H.axis[p]], cur[H.lower1[p]],
                                Vec8d(H.coef[p]) * cur[H.lower2[p]]);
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

namespace {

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
    Val pref, Val sigma, Val alpha_X, Val beta,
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

    constexpr int kMaxSRow = MaxDim + DerivOrder;
    constexpr int kMaxSCol = MaxDim + DerivOrder + (IsKinetic ? 2 : 0);

    const int imax = la + (X == 0 ? DerivOrder : 0);
    const int jmax_d = lb + (X == 1 ? DerivOrder : 0);
    const int jmax_s = jmax_d + (IsKinetic ? 2 : 0);

    using Table = Val[MaxDim + 1][MaxDim + 1];
    Table S0[3];
    std::conditional_t<(DerivOrder >= 1), Table, Unused1eTable> S1[3];
    std::conditional_t<(DerivOrder >= 2), Table, Unused1eTable> S2[3];
    std::conditional_t<IsKinetic, Table, Unused1eTable> D0[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Table, Unused1eTable> D1[3];
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Table, Unused1eTable> D2[3];

    const Val two_b = Val(2.0) * beta;
    const Val four_b2 = two_b * two_b;

    for (int ax = 0; ax < 3; ++ax) {
        Val s[kMaxSRow + 1][kMaxSCol + 1];
        compute_overlap_1d_dim_t(imax, jmax_s, sigma, pa[ax], pb[ax], s);
        build_1d_shell_deriv_from_table_dim<Val, DerivOrder, MaxDim>(
            la, lb, X, alpha_X, s, S0[ax], S1[ax], S2[ax]);

        if constexpr (IsKinetic) {
            Val d_raw[kMaxSRow + 1][MaxDim + DerivOrder + 1];
            for (int i = 0; i <= imax; ++i) {
                for (int j = 0; j <= jmax_d; ++j) {
                    Val dv = four_b2 * s[i][j + 2] -
                             two_b * Val(static_cast<double>(2 * j + 1)) * s[i][j];
                    if (j >= 2) dv += Val(static_cast<double>(j * (j - 1))) * s[i][j - 2];
                    d_raw[i][j] = dv;
                }
            }
            build_1d_shell_deriv_from_table_dim<Val, DerivOrder, MaxDim>(
                la, lb, X, alpha_X, d_raw, D0[ax], D1[ax], D2[ax]);
        }
    }

    const CartTriple1e* __restrict__ comps_a = kCartComps1e.comps[la];
    const CartTriple1e* __restrict__ comps_b = kCartComps1e.comps[lb];

    for (int ia = 0; ia < na; ++ia) {
        const auto ca = comps_a[ia];
        const int ix = ca.lx, iy = ca.ly, iz = ca.lz;
        const std::size_t row_off = static_cast<std::size_t>(ia) * nb;

        for (int ib = 0; ib < nb; ++ib) {
            const auto cb = comps_b[ib];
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
    constexpr double kKinScale = IsKinetic ? -0.5 : 1.0;

    auto eval_scalar_one = [&](int idx) noexcept {
        const double alpha = alpha_raw[idx];
        const double beta = beta_raw[idx];
        const double inv_zeta = 1.0 / (alpha + beta);
        const double exp_ab =
            (ab2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-alpha * beta * inv_zeta * ab2);
        const double scale = exp_ab * cacb_raw[idx];
        if (scale == 0.0) return;
        const double x = kPi * inv_zeta;
        const double pref = kKinScale * x * std::sqrt(x) * scale;
        const double sigma = 0.5 * inv_zeta;
        const double alpha_X = (X == 0) ? alpha : beta;
        const double wa = -beta * inv_zeta;
        const double wb = alpha * inv_zeta;
        const double pa[3] = {wa * ab[0], wa * ab[1], wa * ab[2]};
        const double pb[3] = {wb * ab[0], wb * ab[1], wb * ab[2]};
        eval_ovlp_kin_batch_dim<IsKinetic, DerivOrder, MaxDim, double>(
            a.l, b.l, na, nb, X, pref, sigma, alpha_X, beta, pa, pb, primary_dst);
    };

    if (npairs == 1) {
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            std::fill_n(primary_dst[b_idx], set, 0.0);
        }
        eval_scalar_one(0);
        return;
    }

    // Ultra-fast closed-form (s|s) overlap d0 path without Scratch TLS lookup.
    if constexpr (!IsKinetic && DerivOrder == 0 && MaxDim <= 2) {
        if (a.l == 0 && b.l == 0) {
            Vec4d acc4(0.0);
            int p0 = 0;
            const Vec8d v8_pi(kPi);
            const Vec8d v8_nab2(-ab2);
            for (; p0 + 8 <= npairs; p0 += 8) {
                const Vec8d va = Vec8d::loadu(alpha_raw + p0);
                const Vec8d vb = Vec8d::loadu(beta_raw + p0);
                const Vec8d vc = Vec8d::loadu(cacb_raw + p0);
                const Vec8d inv_z = Vec8d(1.0) / (va + vb);
                const Vec8d scale = (ab2 == 0.0) ? vc : (vc * vec8_exp((va * vb) * inv_z * v8_nab2));
                const Vec8d x = v8_pi * inv_z;
                const Vec8d pref = x * vec8_sqrt(x) * scale;
                acc4 += pref.lo() + pref.hi();
            }
            const Vec4d v4_pi(kPi);
            const Vec4d v4_nab2(-ab2);
            for (; p0 + 4 <= npairs; p0 += 4) {
                const Vec4d va = Vec4d::loadu(alpha_raw + p0);
                const Vec4d vb = Vec4d::loadu(beta_raw + p0);
                const Vec4d vc = Vec4d::loadu(cacb_raw + p0);
                const Vec4d inv_z = Vec4d(1.0) / (va + vb);
                const Vec4d scale = (ab2 == 0.0) ? vc : (vc * vec4_exp((va * vb) * inv_z * v4_nab2));
                const Vec4d x = v4_pi * inv_z;
                acc4 += x * vec4_sqrt(x) * scale;
            }
            double sum = hsum(acc4);
            for (; p0 < npairs; ++p0) {
                const double alpha = alpha_raw[p0];
                const double beta = beta_raw[p0];
                const double inv_z = 1.0 / (alpha + beta);
                const double exp_ab =
                    (ab2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-alpha * beta * inv_z * ab2);
                const double x = kPi * inv_z;
                sum += x * std::sqrt(x) * (cacb_raw[p0] * exp_ab);
            }
            primary_dst[0][0] = sum;
            return;
        }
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
        Scratch& scr = scratch();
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
        const Vec8d v_ab[3] = {Vec8d(ab[0]), Vec8d(ab[1]), Vec8d(ab[2])};
        const Vec8d v_nab2(-ab2);
        const Vec8d v_pi(kPi);
        const Vec8d v_kscale(kKinScale);
        for (; p0 + 8 <= npairs; p0 += 8) {
            const Vec8d va = Vec8d::loadu(alpha_raw + p0);
            const Vec8d vb = Vec8d::loadu(beta_raw + p0);
            const Vec8d vc = Vec8d::loadu(cacb_raw + p0);
            const Vec8d inv_z = Vec8d(1.0) / (va + vb);
            const Vec8d scale = (ab2 == 0.0) ? vc : (vc * vec8_exp((va * vb) * inv_z * v_nab2));
            const Vec8d x = v_pi * inv_z;
            const Vec8d pref = v_kscale * (x * vec8_sqrt(x)) * scale;
            const Vec8d sigma = Vec8d(0.5) * inv_z;
            const Vec8d ax_v = (X == 0) ? va : vb;
            const Vec8d wa = -vb * inv_z;
            const Vec8d wb = va * inv_z;
            const Vec8d pa_v[3] = {wa * v_ab[0], wa * v_ab[1], wa * v_ab[2]};
            const Vec8d pb_v[3] = {wb * v_ab[0], wb * v_ab[1], wb * v_ab[2]};
            eval_ovlp_kin_batch_dim<IsKinetic, DerivOrder, MaxDim, Vec8d>(
                a.l, b.l, na, nb, X, pref, sigma, ax_v, vb, pa_v, pb_v, simd8_dst);
        }
        for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
            for (std::size_t k = 0; k < set; ++k) {
                simd_dst[b_idx][k] += simd8_dst[b_idx][k].lo() + simd8_dst[b_idx][k].hi();
            }
        }
    }

    const Vec4d v4_ab[3] = {Vec4d(ab[0]), Vec4d(ab[1]), Vec4d(ab[2])};
    const Vec4d v4_nab2(-ab2);
    const Vec4d v4_pi(kPi);
    const Vec4d v4_kscale(kKinScale);
    for (; p0 + 4 <= npairs; p0 += 4) {
        const Vec4d va = Vec4d::loadu(alpha_raw + p0);
        const Vec4d vb = Vec4d::loadu(beta_raw + p0);
        const Vec4d vc = Vec4d::loadu(cacb_raw + p0);
        const Vec4d inv_z = Vec4d(1.0) / (va + vb);
        const Vec4d scale = (ab2 == 0.0) ? vc : (vc * vec4_exp((va * vb) * inv_z * v4_nab2));
        const Vec4d x = v4_pi * inv_z;
        const Vec4d pref = v4_kscale * (x * vec4_sqrt(x)) * scale;
        const Vec4d sigma = Vec4d(0.5) * inv_z;
        const Vec4d ax_v = (X == 0) ? va : vb;
        const Vec4d wa = -vb * inv_z;
        const Vec4d wb = va * inv_z;
        const Vec4d pa_v[3] = {wa * v4_ab[0], wa * v4_ab[1], wa * v4_ab[2]};
        const Vec4d pb_v[3] = {wb * v4_ab[0], wb * v4_ab[1], wb * v4_ab[2]};
        eval_ovlp_kin_batch_dim<IsKinetic, DerivOrder, MaxDim, Vec4d>(
            a.l, b.l, na, nb, X, pref, sigma, ax_v, vb, pa_v, pb_v, simd_dst);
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
        const Vec4d va = Vec4d::load(a_tail);
        const Vec4d vb = Vec4d::load(b_tail);
        const Vec4d vc = Vec4d::load(c_tail);
        const Vec4d inv_z = Vec4d(1.0) / (va + vb);
        const Vec4d scale = (ab2 == 0.0) ? vc : (vc * vec4_exp((va * vb) * inv_z * v4_nab2));
        const Vec4d x = v4_pi * inv_z;
        const Vec4d pref = v4_kscale * (x * vec4_sqrt(x)) * scale;
        const Vec4d sigma = Vec4d(0.5) * inv_z;
        const Vec4d ax_v = (X == 0) ? va : vb;
        const Vec4d wa = -vb * inv_z;
        const Vec4d wb = va * inv_z;
        const Vec4d pa_v[3] = {wa * v4_ab[0], wa * v4_ab[1], wa * v4_ab[2]};
        const Vec4d pb_v[3] = {wb * v4_ab[0], wb * v4_ab[1], wb * v4_ab[2]};
        eval_ovlp_kin_batch_dim<IsKinetic, DerivOrder, MaxDim, Vec4d>(
            a.l, b.l, na, nb, X, pref, sigma, ax_v, vb, pa_v, pb_v, simd_dst);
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
void compute_ovlp_kin_unified(const Shell& a, const Shell& b, double* out)
{
    validate_shell(a);
    validate_shell(b);
    if constexpr (DerivOrder > 0) {
        if (std::min(a.l, b.l) + DerivOrder > kMaxAngularMomentum) {
            throw std::length_error(
                "md_1e: overlap/kinetic derivative exceeds supported angular momentum");
        }
    }

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const int X = (a.l <= b.l) ? 0 : 1;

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

    for (int b_idx = 0; b_idx < kPrimarySets; ++b_idx) {
        apply_component_normalization(a.l, b.l, primary_dst[b_idx]);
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

void compute_overlap(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<false, 0>(a, b, out);
}

void compute_overlap_deriv1(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<false, 1>(a, b, out);
}

void compute_overlap_deriv2(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<false, 2>(a, b, out);
}

void compute_kinetic(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<true, 0>(a, b, out);
}

void compute_kinetic_deriv1(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<true, 1>(a, b, out);
}

void compute_kinetic_deriv2(const Shell& a, const Shell& b, double* out)
{
    compute_ovlp_kin_unified<true, 2>(a, b, out);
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

namespace {

// Stage-1 z-contraction for 3-stage Hermite sum-factorization (O(l^7) -> O(l^5)):
//   T1[(iz * jz_stride + jz) * tu_stride + t * u_stride + u]
//     = sum_{v = 0}^{iz + jz + dv_extra} ez(iz, jz)[v] * R[H.index[t][u][v + r_vshift]]
// evaluated over 0 <= iz <= la, 0 <= jz <= lb, t + u <= (la - iz) + (lb - jz) + tu_extra.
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
    const int u_stride = L_tot + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    const int nherm = num_hermite(L_tot);
    const HermiteTables& H = hermite_tables();
    Scratch& scr = scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();
    double* const T1 = scr.t1_scalar[0].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        compute_pair_e_coefficients(pair, a.l, b.l, scr);

        // R integrals of all the charges, 8 charges (Vec8d) or 4 charges (Vec4d) per pass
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

        // H_XX(i, j), i <= j (6 scalar contractions against R_sum)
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

            std::size_t g0 = 0;
            if (deriv_order == 0) {
                for (; g0 + 8 <= chunk_n; g0 += 8) {
                    PointCharge batch8[8];
                    for (int lane = 0; lane < 8; ++lane) {
                        batch8[lane] = {-1.0, grids[g_chunk + g0 + static_cast<std::size_t>(lane)], 0.0};
                    }
                    const Vec8d* R8 = compute_r_integrals8(
                        L_ext, pair.zeta, pair.center, batch8, v, scr);
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const Vec8d val = contract_hermite<Vec8d>(
                                e_ax[0] + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                                e_ax[1] + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                                e_ax[2] + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                                R8, H);
                            alignas(64) double lanes[8];
                            val.store(lanes);
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            for (int lane = 0; lane < 8; ++lane) {
                                grid_slot(0, g_chunk + g0 + static_cast<std::size_t>(lane))[elem] +=
                                    prefactor * lanes[lane];
                            }
                        }
                    }
                }
            }
            for (; g0 < chunk_n; g0 += kSimdW) {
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
