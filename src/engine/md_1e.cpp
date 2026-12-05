// SPDX-License-Identifier: Apache-2.0

#include "md_1e.hpp"

// Simd / load_simd / hsum and boys_func_scalar.  The Boys function is read
// from the same compile-time Chebyshev grid as in the two-electron PH+MD
// kernels (F_0 .. F_15); one-electron integrals need at most F_12.  See
// boys_values() below for the range beyond the grid.
#include "md_eri_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gtoint::engine::md_1e {

namespace {

constexpr int kMaxAngularMomentum = md_eri::kMaxAngularMomentum;  // 6 (i shell)
constexpr int kMaxCartesian = md_eri::kMaxCartesian;              // 28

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

constexpr int num_cart(int l) { return (l + 1) * (l + 2) / 2; }

// ---------------------------------------------------------------------------
// Normalization
// ---------------------------------------------------------------------------

inline int double_factorial_minus_one_int(int n)
{
    if (n <= 0) return 1;
    int result = 1;
    for (int k = 2 * n - 1; k >= 1; k -= 2) result *= k;
    return result;
}

// 1 / sqrt((2lx-1)!! (2ly-1)!! (2lz-1)!!): the component-dependent part of
// the normalization of a Cartesian Gaussian.  The exponent-dependent part,
// md_eri::shell_common_normalization, is common to the shell.
double component_norm_shape(const md_eri::AngularIndex& c)
{
    const double df =
        static_cast<double>(double_factorial_minus_one_int(c.lx)) *
        static_cast<double>(double_factorial_minus_one_int(c.ly)) *
        static_cast<double>(double_factorial_minus_one_int(c.lz));
    return 1.0 / std::sqrt(df);
}

const std::array<double, kMaxCartesian>& component_norm_shapes(int l)
{
    static const auto table = [] {
        std::array<std::array<double, kMaxCartesian>, kMaxAngularMomentum + 1> t{};
        for (int am = 0; am <= kMaxAngularMomentum; ++am) {
            const auto& comps = md_eri::cartesian_components(am);
            for (std::size_t i = 0; i < comps.size(); ++i) {
                t[static_cast<std::size_t>(am)][i] = component_norm_shape(comps[i]);
            }
        }
        return t;
    }();
    return table[static_cast<std::size_t>(l)];
}

// The primitive loops accumulate integrals that carry only the shell-common
// normalization; the component-dependent factors do not depend on the
// primitives and are applied to the contracted result.
void apply_component_normalization(int la, int lb, double* values)
{
    if (la < 2 && lb < 2) return;  // all factors are 1 for s and p shells
    const auto& shape_a = component_norm_shapes(la);
    const auto& shape_b = component_norm_shapes(lb);
    const int na = num_cart(la);
    const int nb = num_cart(lb);
    for (int ia = 0; ia < na; ++ia) {
        const double fa = shape_a[static_cast<std::size_t>(ia)];
        double* row = values + static_cast<std::size_t>(ia) * nb;
        for (int ib = 0; ib < nb; ++ib) {
            row[ib] *= fa * shape_b[static_cast<std::size_t>(ib)];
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
    for (const auto& p : shell.primitives) {
        if (!(p.exponent > 0.0)) {
            throw std::invalid_argument("md_1e: primitive exponents must be positive");
        }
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

void compute_overlap_1d(
    int imax, int jmax, double sigma,
    double XPA, double XPB, Overlap1D s)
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
    std::vector<double> coef_a;
    std::vector<double> coef_b;
    std::array<std::array<double, kMaxESize>, 3> e;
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
    Scratch& scr = scratch();
    const std::size_t nprim_a = a.primitives.size();
    const std::size_t nprim_b = b.primitives.size();
    scr.coef_a.resize(nprim_a);
    scr.coef_b.resize(nprim_b);
    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        scr.coef_a[ipa] = a.primitives[ipa].coefficient *
            md_eri::shell_common_normalization(a.primitives[ipa].exponent, a.l);
    }
    for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
        scr.coef_b[ipb] = b.primitives[ipb].coefficient *
            md_eri::shell_common_normalization(b.primitives[ipb].exponent, b.l);
    }

    const std::array<double, 3> ab{
        a.center[0] - b.center[0],
        a.center[1] - b.center[1],
        a.center[2] - b.center[2]};
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

    for (std::size_t ipa = 0; ipa < nprim_a; ++ipa) {
        const double alpha = a.primitives[ipa].exponent;
        for (std::size_t ipb = 0; ipb < nprim_b; ++ipb) {
            const double beta = b.primitives[ipb].exponent;
            PrimitivePair pair;
            pair.zeta = alpha + beta;
            pair.beta = beta;
            const double inv_zeta = 1.0 / pair.zeta;
            pair.sigma = 0.5 * inv_zeta;
            pair.scale =
                std::exp(-alpha * beta * inv_zeta * ab2) *
                scr.coef_a[ipa] * scr.coef_b[ipb];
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
// Beyond its grid (T >= kBoysTMax = 40) boys_func_scalar uses the asymptotic
// form F_m = (2m - 1)!! / (2T)^m * sqrt(pi / T) / 2, i.e. the upward
// recursion F_{m+1} = ((2m + 1) F_m - exp(-T)) / (2T) without its exp(-T)
// term.  Relative to F_m that term is ~ exp(-T) T^(m - 1/2) 2^m / (2m - 1)!!,
// which for the orders needed here (m <= 12) is 1e-7 at T = 40 and falls
// below 1e-16 only near T = 66.  The exact recursion is therefore used up to
// kBoysExactTMax; it is stable in this range ((2m + 1) / (2T) < 1), and F_0
// is exact since erf(sqrt(T)) = 1 to machine precision for T >= 40.
constexpr double kBoysExactTMax = 72.0;

inline void boys_values(double T, int L, double* F)
{
    if (T >= kBoysTMax && T < kBoysExactTMax) {
        const double inv2T = 0.5 / T;
        const double exp_mT = std::exp(-T);
        F[0] = 0.5 * std::sqrt(kPi / T);
        for (int m = 0; m < L; ++m) {
            F[m + 1] = ((2 * m + 1) * F[m] - exp_mT) * inv2T;
        }
        return;
    }
    boys_func_scalar(T, L, F);
}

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
    const double theta2 =
        v.erf != 0.0 && v.omega != 0.0 ? 1.0 / (1.0 + zeta / (v.omega * v.omega)) : 0.0;
    const bool with_erf = theta2 > 0.0;
    const bool with_full = v.full != 0.0;

    double pc[3][kSimdW];
    double r000[kMaxLTotal + 1][kSimdW];
    for (int lane = 0; lane < kSimdW; ++lane) {
        const PointCharge& c = charges[lane < nvalid ? lane : 0];
        const double x = P[0] - c.center[0];
        const double y = P[1] - c.center[1];
        const double z = P[2] - c.center[2];
        pc[0][lane] = x;
        pc[1][lane] = y;
        pc[2][lane] = z;
        const double T = zeta * (x * x + y * y + z * z);
        const double minus_q = lane < nvalid ? -c.charge : 0.0;

        for (int m = 0; m <= L; ++m) r000[m][lane] = 0.0;
        double boys[kMaxLTotal + 1];
        if (with_full) {
            boys_values(T, L, boys);
            double factor = minus_q * v.full;
            const double neg2z = -2.0 * zeta;
            for (int m = 0; m <= L; ++m) {
                r000[m][lane] += factor * boys[m];
                factor *= neg2z;
            }
        }
        if (with_erf) {
            boys_values(theta2 * T, L, boys);
            double factor = minus_q * v.erf * std::sqrt(theta2);
            const double neg2z = -2.0 * zeta * theta2;
            for (int m = 0; m <= L; ++m) {
                r000[m][lane] += factor * boys[m];
                factor *= neg2z;
            }
        }
    }
    const Simd pcv[3] = {load_simd(pc[0]), load_simd(pc[1]), load_simd(pc[2])};

    Simd* cur = scr.r_a.data();
    Simd* nxt = scr.r_b.data();
    cur[0] = load_simd(r000[L]);
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = load_simd(r000[m]);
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

    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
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

    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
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

    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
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
            Table& s = mom[axis][0];
            const int jmax = b.l + order;
            const double XPA = pair.pa[xs];
            const double XPB = pair.pb[xs];
            s[0][0] = 1.0;
            for (int i = 0; i < a.l; ++i) {
                double value = XPA * s[i][0];
                if (i > 0) value += pair.sigma * i * s[i - 1][0];
                s[i + 1][0] = value;
            }
            for (int i = 0; i <= a.l; ++i) {
                for (int j = 0; j < jmax; ++j) {
                    double value = XPB * s[i][j];
                    if (i > 0) value += pair.sigma * i * s[i - 1][j];
                    if (j > 0) value += pair.sigma * j * s[i][j - 1];
                    s[i][j + 1] = value;
                }
            }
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

    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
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

void compute_nuclear_attraction_many(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    std::size_t stride)
{
    validate_shell(a);
    validate_shell(b);

    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t block = static_cast<std::size_t>(na) * nb;
    for (std::size_t c = 0; c < ncharges; ++c) {
        std::fill(out + c * stride, out + c * stride + block, 0.0);
    }
    if (ncharges == 0) return;

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const int L_tot = a.l + b.l;
    const int stride_j = L_tot + 1;
    const int stride_i = (b.l + 1) * stride_j;
    const HermiteTables& H = hermite_tables();
    Scratch& scr = scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        compute_pair_e_coefficients(pair, a.l, b.l, scr);
        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;

        for (std::size_t c0 = 0; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_tot, pair.zeta, pair.center, charges + c0, nvalid, v, scr);
            double* const base = out + c0 * stride;

            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];

                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    const Simd sum = contract_hermite<Simd>(
                        ex + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                        ey + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                        ez + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                        R, H);
                    double lanes[kSimdW];
                    sum.copy_to(lanes, sx::element_aligned);
                    const std::size_t element = static_cast<std::size_t>(ia) * nb + ib;
                    for (int lane = 0; lane < nvalid; ++lane) {
                        base[static_cast<std::size_t>(lane) * stride + element] +=
                            prefactor * lanes[lane];
                    }
                }
            }
        }
    });

    for (std::size_t c = 0; c < ncharges; ++c) {
        apply_component_normalization(a.l, b.l, out + c * stride);
    }
}

}  // namespace gtoint::engine::md_1e
