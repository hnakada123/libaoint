// SPDX-License-Identifier: Apache-2.0

#include "overlap_3c.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kTableMaxL = 7;  // 7 (d0), 6+1 (d1), 5+2 (d2)
using Table3D = double[kTableMaxL + 1][kTableMaxL + 1][kTableMaxL + 1];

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

// 1D 3-center overlap table s[i][j][k] = (eta/pi)^(1/2) *
//   int (x - A)^i (x - B)^j (x - C)^k exp(-eta (x - G)^2) dx
// using the exact Obara-Saika 3-center recurrence about the 3-center centroid G.
void compute_overlap_3c_1d(
    int imax, int jmax, int kmax,
    double sigma, double ga, double gb, double gc,
    Table3D& s) noexcept
{
    s[0][0][0] = 1.0;
    for (int i = 0; i < imax; ++i) {
        double v = ga * s[i][0][0];
        if (i > 0) v += sigma * static_cast<double>(i) * s[i - 1][0][0];
        s[i + 1][0][0] = v;
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            double v = gb * s[i][j][0];
            if (i > 0) v += sigma * static_cast<double>(i) * s[i - 1][j][0];
            if (j > 0) v += sigma * static_cast<double>(j) * s[i][j - 1][0];
            s[i][j + 1][0] = v;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j <= jmax; ++j) {
            for (int k = 0; k < kmax; ++k) {
                double v = gc * s[i][j][k];
                if (i > 0) v += sigma * static_cast<double>(i) * s[i - 1][j][k];
                if (j > 0) v += sigma * static_cast<double>(j) * s[i][j - 1][k];
                if (k > 0) v += sigma * static_cast<double>(k) * s[i][j][k - 1];
                s[i][j][k + 1] = v;
            }
        }
    }
}

void apply_component_normalization_3c(int la, int lb, int lc, double* values) noexcept
{
    if (la < 2 && lb < 2 && lc < 2) return;
    const double* fa = cartesian_component_corrections(la);
    const double* fb = cartesian_component_corrections(lb);
    const double* fc = cartesian_component_corrections(lc);
    const int na = ncart(la);
    const int nb = ncart(lb);
    const int nc = ncart(lc);
    for (int ia = 0; ia < na; ++ia) {
        const double sa = fa[ia];
        for (int ib = 0; ib < nb; ++ib) {
            const double sab = sa * fb[ib];
            double* row = values + static_cast<std::size_t>(ia * nb + ib) * nc;
            for (int ic = 0; ic < nc; ++ic) {
                row[ic] *= sab * fc[ic];
            }
        }
    }
}

// 1D first derivative with respect to center `ctr` (0=A, 1=B, 2=C)
inline double d1_center(const Table3D& s, int ctr, double alpha_c, int i, int j, int k) noexcept
{
    const double two_a = 2.0 * alpha_c;
    if (ctr == 0) {
        double v = two_a * s[i + 1][j][k];
        if (i > 0) v -= static_cast<double>(i) * s[i - 1][j][k];
        return v;
    }
    if (ctr == 1) {
        double v = two_a * s[i][j + 1][k];
        if (j > 0) v -= static_cast<double>(j) * s[i][j - 1][k];
        return v;
    }
    double v = two_a * s[i][j][k + 1];
    if (k > 0) v -= static_cast<double>(k) * s[i][j][k - 1];
    return v;
}

// 1D second derivative with respect to the same center `ctr` twice
inline double d2_same_center(const Table3D& s, int ctr, double alpha_c, int i, int j, int k) noexcept
{
    const double two_a = 2.0 * alpha_c;
    const double four_a2 = two_a * two_a;
    if (ctr == 0) {
        double v = four_a2 * s[i + 2][j][k] - two_a * static_cast<double>(2 * i + 1) * s[i][j][k];
        if (i >= 2) v += static_cast<double>(i * (i - 1)) * s[i - 2][j][k];
        return v;
    }
    if (ctr == 1) {
        double v = four_a2 * s[i][j + 2][k] - two_a * static_cast<double>(2 * j + 1) * s[i][j][k];
        if (j >= 2) v += static_cast<double>(j * (j - 1)) * s[i][j - 2][k];
        return v;
    }
    double v = four_a2 * s[i][j][k + 2] - two_a * static_cast<double>(2 * k + 1) * s[i][j][k];
    if (k >= 2) v += static_cast<double>(k * (k - 1)) * s[i][j][k - 2];
    return v;
}

// 1D mixed second derivative with respect to centers (c1 < c2) along the same axis
inline double d2_cross_center(
    const Table3D& s, int c1, int c2, double a1, double a2, int i, int j, int k) noexcept
{
    const double two_a1 = 2.0 * a1;
    const double two_a2 = 2.0 * a2;
    const double four_a12 = two_a1 * two_a2;
    if (c1 == 0 && c2 == 1) {
        double v = four_a12 * s[i + 1][j + 1][k];
        if (j > 0) v -= two_a1 * static_cast<double>(j) * s[i + 1][j - 1][k];
        if (i > 0) v -= two_a2 * static_cast<double>(i) * s[i - 1][j + 1][k];
        if (i > 0 && j > 0) v += static_cast<double>(i * j) * s[i - 1][j - 1][k];
        return v;
    }
    if (c1 == 0 && c2 == 2) {
        double v = four_a12 * s[i + 1][j][k + 1];
        if (k > 0) v -= two_a1 * static_cast<double>(k) * s[i + 1][j][k - 1];
        if (i > 0) v -= two_a2 * static_cast<double>(i) * s[i - 1][j][k + 1];
        if (i > 0 && k > 0) v += static_cast<double>(i * k) * s[i - 1][j][k - 1];
        return v;
    }
    // c1 == 1 && c2 == 2
    double v = four_a12 * s[i][j + 1][k + 1];
    if (k > 0) v -= two_a1 * static_cast<double>(k) * s[i][j + 1][k - 1];
    if (j > 0) v -= two_a2 * static_cast<double>(j) * s[i][j - 1][k + 1];
    if (j > 0 && k > 0) v += static_cast<double>(j * k) * s[i][j - 1][k - 1];
    return v;
}

void compute_overlap_3c_cartesian(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    double* out)
{
    const int la = a.l, lb = b.l, lc = c.l;
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
    const std::size_t block = static_cast<std::size_t>(na) * nb * nc;
    const std::size_t nsets = overlap_3c_set_count(deriv_order);
    std::fill_n(out, nsets * block, 0.0);

    const auto& comps_a = md_eri::cartesian_components(la);
    const auto& comps_b = md_eri::cartesian_components(lb);
    const auto& comps_c = md_eri::cartesian_components(lc);

    // Choose omitted center Z (largest angular momentum) for translational invariance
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

    const int imax = la + (deriv_order > 0 && Z != 0 ? deriv_order : 0);
    const int jmax = lb + (deriv_order > 0 && Z != 1 ? deriv_order : 0);
    const int kmax = lc + (deriv_order > 0 && Z != 2 ? deriv_order : 0);

    auto hess_slot = [&](int P, int Q) -> double* {
        const int p = std::min(P, Q);
        const int q = std::max(P, Q);
        return out + static_cast<std::size_t>(tri_index(9, p, q)) * block;
    };

    const double abx = a.center[0] - b.center[0];
    const double aby = a.center[1] - b.center[1];
    const double abz = a.center[2] - b.center[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;

    Table3D s[3];
    Table3D d1x[3], d1y[3];
    Table3D d2xx[3], d2yy[3], d2xy[3];

    for (const auto& pa : a.primitives) {
        const double alpha = pa.exponent;
        for (const auto& pb : b.primitives) {
            const double beta = pb.exponent;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_p * ab2);
            const double kab = exp_ab * pa.coefficient * pb.coefficient;
            if (kab == 0.0) continue;

            const double Px = (alpha * a.center[0] + beta * b.center[0]) * inv_p;
            const double Py = (alpha * a.center[1] + beta * b.center[1]) * inv_p;
            const double Pz = (alpha * a.center[2] + beta * b.center[2]) * inv_p;
            const double pcx = Px - c.center[0];
            const double pcy = Py - c.center[1];
            const double pcz = Pz - c.center[2];
            const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

            for (const auto& pc : c.primitives) {
                const double gamma = pc.exponent;
                const double eta = p + gamma;
                const double inv_eta = 1.0 / eta;
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-p * gamma * inv_eta * pc2);
                const double kabc = kab * pc.coefficient * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_over_eta = kPi * inv_eta;
                const double pref = pi_over_eta * std::sqrt(pi_over_eta) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double exps[3] = {alpha, beta, gamma};
                const double aX = exps[X];
                const double aY = exps[Y];

                const double G[3] = {
                    (p * Px + gamma * c.center[0]) * inv_eta,
                    (p * Py + gamma * c.center[1]) * inv_eta,
                    (p * Pz + gamma * c.center[2]) * inv_eta,
                };

                for (int ax = 0; ax < 3; ++ax) {
                    const auto axs = static_cast<std::size_t>(ax);
                    compute_overlap_3c_1d(
                        imax, jmax, kmax, sigma,
                        G[ax] - a.center[axs], G[ax] - b.center[axs], G[ax] - c.center[axs],
                        s[ax]);
                    if (deriv_order >= 1) {
                        for (int i = 0; i <= la; ++i)
                        for (int j = 0; j <= lb; ++j)
                        for (int k = 0; k <= lc; ++k) {
                            d1x[ax][i][j][k] = d1_center(s[ax], X, aX, i, j, k);
                            d1y[ax][i][j][k] = d1_center(s[ax], Y, aY, i, j, k);
                            if (deriv_order >= 2) {
                                d2xx[ax][i][j][k] = d2_same_center(s[ax], X, aX, i, j, k);
                                d2yy[ax][i][j][k] = d2_same_center(s[ax], Y, aY, i, j, k);
                                d2xy[ax][i][j][k] = d2_cross_center(s[ax], X, Y, aX, aY, i, j, k);
                            }
                        }
                    }
                }

                if (deriv_order == 0) {
                    std::size_t elem = 0;
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const double* sx_ab = s[0][ca.lx][cb.lx];
                            const double* sy_ab = s[1][ca.ly][cb.ly];
                            const double* sz_ab = s[2][ca.lz][cb.lz];
                            for (int ic = 0; ic < nc; ++ic, ++elem) {
                                const auto& cc = comps_c[static_cast<std::size_t>(ic)];
                                out[elem] += pref * sx_ab[cc.lx] * sy_ab[cc.ly] * sz_ab[cc.lz];
                            }
                        }
                    }
                } else if (deriv_order == 1) {
                    double* dX0 = out + static_cast<std::size_t>(3 * X + 0) * block;
                    double* dX1 = out + static_cast<std::size_t>(3 * X + 1) * block;
                    double* dX2 = out + static_cast<std::size_t>(3 * X + 2) * block;
                    double* dY0 = out + static_cast<std::size_t>(3 * Y + 0) * block;
                    double* dY1 = out + static_cast<std::size_t>(3 * Y + 1) * block;
                    double* dY2 = out + static_cast<std::size_t>(3 * Y + 2) * block;
                    std::size_t elem = 0;
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            for (int ic = 0; ic < nc; ++ic, ++elem) {
                                const auto& cc = comps_c[static_cast<std::size_t>(ic)];
                                const double sx = s[0][ca.lx][cb.lx][cc.lx];
                                const double sy = s[1][ca.ly][cb.ly][cc.ly];
                                const double sz = s[2][ca.lz][cb.lz][cc.lz];
                                const double px = pref * sy * sz;
                                const double py = pref * sx * sz;
                                const double pz = pref * sx * sy;
                                dX0[elem] += px * d1x[0][ca.lx][cb.lx][cc.lx];
                                dX1[elem] += py * d1x[1][ca.ly][cb.ly][cc.ly];
                                dX2[elem] += pz * d1x[2][ca.lz][cb.lz][cc.lz];
                                dY0[elem] += px * d1y[0][ca.lx][cb.lx][cc.lx];
                                dY1[elem] += py * d1y[1][ca.ly][cb.ly][cc.ly];
                                dY2[elem] += pz * d1y[2][ca.lz][cb.lz][cc.lz];
                            }
                        }
                    }
                } else {
                    // deriv_order == 2: accumulate XX (6), YY (6), XY (9)
                    double* h_xx[6] = {
                        hess_slot(3 * X + 0, 3 * X + 0), hess_slot(3 * X + 0, 3 * X + 1),
                        hess_slot(3 * X + 0, 3 * X + 2), hess_slot(3 * X + 1, 3 * X + 1),
                        hess_slot(3 * X + 1, 3 * X + 2), hess_slot(3 * X + 2, 3 * X + 2),
                    };
                    double* h_yy[6] = {
                        hess_slot(3 * Y + 0, 3 * Y + 0), hess_slot(3 * Y + 0, 3 * Y + 1),
                        hess_slot(3 * Y + 0, 3 * Y + 2), hess_slot(3 * Y + 1, 3 * Y + 1),
                        hess_slot(3 * Y + 1, 3 * Y + 2), hess_slot(3 * Y + 2, 3 * Y + 2),
                    };
                    double* h_xy[9] = {
                        hess_slot(3 * X + 0, 3 * Y + 0), hess_slot(3 * X + 0, 3 * Y + 1),
                        hess_slot(3 * X + 0, 3 * Y + 2), hess_slot(3 * X + 1, 3 * Y + 0),
                        hess_slot(3 * X + 1, 3 * Y + 1), hess_slot(3 * X + 1, 3 * Y + 2),
                        hess_slot(3 * X + 2, 3 * Y + 0), hess_slot(3 * X + 2, 3 * Y + 1),
                        hess_slot(3 * X + 2, 3 * Y + 2),
                    };

                    std::size_t elem = 0;
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            for (int ic = 0; ic < nc; ++ic, ++elem) {
                                const auto& cc = comps_c[static_cast<std::size_t>(ic)];
                                const double sx = s[0][ca.lx][cb.lx][cc.lx];
                                const double sy = s[1][ca.ly][cb.ly][cc.ly];
                                const double sz = s[2][ca.lz][cb.lz][cc.lz];

                                const double gx0 = d1x[0][ca.lx][cb.lx][cc.lx];
                                const double gx1 = d1x[1][ca.ly][cb.ly][cc.ly];
                                const double gx2 = d1x[2][ca.lz][cb.lz][cc.lz];
                                const double gy0 = d1y[0][ca.lx][cb.lx][cc.lx];
                                const double gy1 = d1y[1][ca.ly][cb.ly][cc.ly];
                                const double gy2 = d1y[2][ca.lz][cb.lz][cc.lz];

                                const double p_sx = pref * sx;
                                const double p_sy = pref * sy;
                                const double p_sz = pref * sz;
                                const double p_syz = p_sy * sz;
                                const double p_sxz = p_sx * sz;
                                const double p_sxy = p_sx * sy;

                                // XX
                                h_xx[0][elem] += p_syz * d2xx[0][ca.lx][cb.lx][cc.lx];
                                h_xx[1][elem] += p_sz * gx0 * gx1;
                                h_xx[2][elem] += p_sy * gx0 * gx2;
                                h_xx[3][elem] += p_sxz * d2xx[1][ca.ly][cb.ly][cc.ly];
                                h_xx[4][elem] += p_sx * gx1 * gx2;
                                h_xx[5][elem] += p_sxy * d2xx[2][ca.lz][cb.lz][cc.lz];

                                // YY
                                h_yy[0][elem] += p_syz * d2yy[0][ca.lx][cb.lx][cc.lx];
                                h_yy[1][elem] += p_sz * gy0 * gy1;
                                h_yy[2][elem] += p_sy * gy0 * gy2;
                                h_yy[3][elem] += p_sxz * d2yy[1][ca.ly][cb.ly][cc.ly];
                                h_yy[4][elem] += p_sx * gy1 * gy2;
                                h_yy[5][elem] += p_sxy * d2yy[2][ca.lz][cb.lz][cc.lz];

                                // XY (i, j)
                                h_xy[0][elem] += p_syz * d2xy[0][ca.lx][cb.lx][cc.lx];
                                h_xy[1][elem] += p_sz * gx0 * gy1;
                                h_xy[2][elem] += p_sy * gx0 * gy2;
                                h_xy[3][elem] += p_sz * gy0 * gx1;
                                h_xy[4][elem] += p_sxz * d2xy[1][ca.ly][cb.ly][cc.ly];
                                h_xy[5][elem] += p_sx * gx1 * gy2;
                                h_xy[6][elem] += p_sy * gy0 * gx2;
                                h_xy[7][elem] += p_sx * gy1 * gx2;
                                h_xy[8][elem] += p_sxy * d2xy[2][ca.lz][cb.lz][cc.lz];
                            }
                        }
                    }
                }
            }
        }
    }

    if (deriv_order == 0) {
        apply_component_normalization_3c(la, lb, lc, out);
        return;
    }

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            double* dx = out + static_cast<std::size_t>(3 * X + ax) * block;
            double* dy = out + static_cast<std::size_t>(3 * Y + ax) * block;
            double* dz = out + static_cast<std::size_t>(3 * Z + ax) * block;
            apply_component_normalization_3c(la, lb, lc, dx);
            apply_component_normalization_3c(la, lb, lc, dy);
            for (std::size_t u = 0; u < block; ++u) dz[u] = -(dx[u] + dy[u]);
        }
        return;
    }

    // deriv_order == 2: normalize 21 computed sets, reconstruct remaining 24 via translational invariance
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            apply_component_normalization_3c(la, lb, lc, hess_slot(3 * X + i, 3 * X + j));
            apply_component_normalization_3c(la, lb, lc, hess_slot(3 * Y + i, 3 * Y + j));
        }
        for (int j = 0; j < 3; ++j) {
            apply_component_normalization_3c(la, lb, lc, hess_slot(3 * X + i, 3 * Y + j));
        }
    }
    for (int ia = 0; ia < 2; ++ia) {
        const int ctr = act[ia];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* h0 = hess_slot(3 * ctr + i, 3 * X + j);
                const double* h1 = hess_slot(3 * ctr + i, 3 * Y + j);
                double* dst = hess_slot(3 * ctr + i, 3 * Z + j);
                for (std::size_t u = 0; u < block; ++u) dst[u] = -(h0[u] + h1[u]);
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            const double* h0 = hess_slot(3 * X + i, 3 * Z + j);
            const double* h1 = hess_slot(3 * Y + i, 3 * Z + j);
            double* dst = hess_slot(3 * Z + i, 3 * Z + j);
            for (std::size_t u = 0; u < block; ++u) dst[u] = -(h0[u] + h1[u]);
        }
    }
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
    const std::size_t nsets = overlap_3c_set_count(deriv_order);
    const int max_l = overlap_3c_max_l(deriv_order);
    validate_shell_3c(a, max_l);
    validate_shell_3c(b, max_l);
    validate_shell_3c(c, max_l);

    const bool direct_out =
        params.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        params.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        params.axis_modes[2] == ShellAxisMode::uniform_cartesian &&
        params.prescale == 1.0;

    if (direct_out) {
        compute_overlap_3c_cartesian(deriv_order, a, b, c, out);
        return;
    }

    const std::size_t cart_block =
        static_cast<std::size_t>(ncart(a.l)) * ncart(b.l) * ncart(c.l);
    const std::size_t out_block =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1])) *
        static_cast<std::size_t>(axis_output_dim(c.l, params.axis_modes[2]));

    auto& cart_buf = engine_scratch_slot<ScratchSlot::Overlap3c, std::vector<double>>();
    cart_buf.resize(nsets * cart_block);
    compute_overlap_3c_cartesian(deriv_order, a, b, c, cart_buf.data());

    const std::array<int, 4> l_arr{a.l, b.l, c.l, 0};
    const std::array<ShellAxisMode, 4> modes{
        params.axis_modes[0],
        params.axis_modes[1],
        params.axis_modes[2],
        ShellAxisMode::uniform_cartesian,
    };
    for (std::size_t d = 0; d < nsets; ++d) {
        convert_uniform_cart_quartet_to_modes(
            l_arr, modes, params.prescale,
            cart_buf.data() + d * cart_block,
            out + d * out_block);
    }
}

}  // namespace libaoint::engine
