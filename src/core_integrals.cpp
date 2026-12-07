// SPDX-License-Identifier: Apache-2.0
//
// Core integrals of the two-body kernels for the public evaluators of
// gtoint/boys.h (TennoGmEval, GaussianGmEval, GenericGmEval), and the two
// representations of a Slater function by Gaussians.  The core integrals
// themselves are those of the engine's general path (engine/md_general.cpp).

#include "gtoint/boys.h"

#include "engine/md_general.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gtoint::detail {

namespace {

using engine::KernelKind;
using engine::KernelTerm;
using engine::TwoBodyKernel;

void check_arguments(double rho, double T, int mmax)
{
    if (!(rho > 0.0) || !(T >= 0.0) || mmax < 0 || mmax > boys_max_m) {
        throw std::invalid_argument(
            "gtoint: core integrals need rho > 0, T >= 0 and 0 <= m <= 128");
    }
}

void evaluate(KernelKind kind, double param, double rho, double T, int mmax, double* G)
{
    check_arguments(rho, T, mmax);
    static thread_local TwoBodyKernel kernel{{KernelTerm{}}};
    kernel.terms.resize(1);
    kernel.terms[0] = KernelTerm{kind, 1.0, param};
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

}  // namespace

void yukawa_core_integrals(double zeta, double rho, double T, int mmax, double* G)
{
    if (!(zeta >= 0.0)) throw std::invalid_argument("gtoint: the Yukawa kernel needs zeta >= 0");
    evaluate(KernelKind::yukawa, zeta, rho, T, mmax, G);
}

void slater_core_integrals(double zeta, double rho, double T, int mmax, double* G)
{
    if (!(zeta >= 0.0)) throw std::invalid_argument("gtoint: the Slater kernel needs zeta >= 0");
    evaluate(KernelKind::slater, zeta, rho, T, mmax, G);
}

void geminal_core_integrals(int k, std::size_t n, const double* exponents,
                            const double* coefficients, double rho, double T, int mmax,
                            double* G)
{
    check_arguments(rho, T, mmax);
    if (k != -1 && k != 0 && k != 2) {
        throw std::invalid_argument("gtoint: Gaussian geminal kernels r12^k need k = -1, 0 or 2");
    }
    const KernelKind kind = k == -1  ? KernelKind::gaussian_coulomb
                            : k == 0 ? KernelKind::gaussian
                                     : KernelKind::r2_gaussian;
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(exponents[i] >= 0.0)) {
            throw std::invalid_argument("gtoint: Gaussian geminals need exponents >= 0");
        }
        kernel.terms[i] = KernelTerm{kind, coefficients[i], exponents[i]};
    }
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

void delta_core_integrals(double rho, double T, int mmax, double* G)
{
    evaluate(KernelKind::delta, 0.0, rho, T, mmax, G);
}

void r12_core_integrals(double rho, double T, int mmax, double* G)
{
    evaluate(KernelKind::r12, 0.0, rho, T, mmax, G);
}

void erfx_coulomb_core_integrals(double omega, double lambda, double sigma, double rho, double T,
                                 int mmax, double* G)
{
    check_arguments(rho, T, mmax);
    if (!(omega >= 0.0)) throw std::invalid_argument("gtoint: erf kernels need omega >= 0");
    // (lambda erf + sigma erfc) / r = ((lambda - sigma) erf + sigma) / r
    static thread_local TwoBodyKernel kernel;
    kernel.terms.resize(2);
    kernel.terms[0] = KernelTerm{KernelKind::erf_coulomb, lambda - sigma, omega};
    kernel.terms[1] = KernelTerm{KernelKind::coulomb, sigma, 0.0};
    engine::kernel_core_integrals(kernel, rho, T, mmax, G);
}

// ---------------------------------------------------------------------------
// exp(-zeta r) as an integral over Gaussians,
//     exp(-zeta r) = zeta / (2 sqrt(pi)) int_0^inf t^(-3/2) exp(-zeta^2 / (4 t)) exp(-t r^2) dt
//                  = zeta / (2 sqrt(pi)) int exp(-s/2 - zeta^2 exp(-s) / 4 - r^2 exp(s)) ds,
// discretized by the trapezoidal rule in s = ln t.  The integrand is analytic
// in the strip |Im s| < pi/2, so the rule with step h is in error by about
// exp(-pi^2 / h); the ends are cut where the neglected tails are below eps:
//   * small exponents: the tail below s is at most erfc(zeta exp(-s/2) / 2)
//     for every r;
//   * large exponents: the tail above s is at most
//     zeta / (2 sqrt(pi)) exp(-s/2) min(2, exp(-lo^2 e^s) / (lo^2 e^s))
//     for r >= lo.
// ---------------------------------------------------------------------------
namespace {

std::vector<std::pair<double, double>> slater_as_gaussians_trapezoidal(
    double zeta, double lo, double hi, double eps)
{
    (void)hi;
    const double pi = std::acos(-1.0);
    const double prefactor = zeta / (2.0 * std::sqrt(pi));
    const double h = pi * pi / (std::log(1.0 / eps) + 4.0);
    const double tail = 0.25 * eps;

    long first = 0;
    while (std::erfc(0.5 * zeta * std::exp(-0.5 * (static_cast<double>(first) * h))) > tail) --first;
    while (std::erfc(0.5 * zeta * std::exp(-0.5 * (static_cast<double>(first + 1) * h))) <= tail) {
        ++first;
    }
    const auto upper_tail = [&](long k) {
        const double s = static_cast<double>(k) * h;
        const double x = lo * lo * std::exp(s);
        const double decay = x > 0.0 ? std::min(2.0, std::exp(-x) / x) : 2.0;
        return prefactor * std::exp(-0.5 * s) * decay;
    };
    long last = std::max(first, 0L);
    while (upper_tail(last) > tail) ++last;

    std::vector<std::pair<double, double>> gaussians;
    gaussians.reserve(static_cast<std::size_t>(last - first + 1));
    for (long k = first; k <= last; ++k) {
        const double s = static_cast<double>(k) * h;
        const double coefficient =
            h * prefactor * std::exp(-0.5 * s - 0.25 * zeta * zeta * std::exp(-s));
        gaussians.emplace_back(std::exp(s), coefficient);
    }
    return gaussians;
}

// Column-major column-pivoted Householder QR with O(cols^3) Givens ridge solver.
struct ColPivHouseholder {
    std::size_t cols = 0;
    std::size_t rank = 0;
    std::vector<std::size_t> perm;
    std::vector<double> R;
    std::vector<double> qtb;

    void factor(std::vector<double>& A_cm, std::vector<double>& b,
                std::size_t rows, std::size_t ncols)
    {
        cols = ncols;
        rank = 0;
        perm.resize(cols);
        std::vector<double> col_n2(cols, 0.0);
        for (std::size_t c = 0; c < cols; ++c) {
            perm[c] = c;
            const double* col = A_cm.data() + c * rows;
            double s = 0.0;
            for (std::size_t i = 0; i < rows; ++i) s += col[i] * col[i];
            col_n2[c] = s;
        }
        const std::size_t kmax = std::min(rows, cols);
        std::vector<double> diag(kmax, 0.0);
        double r00_abs = 0.0;

        for (std::size_t j = 0; j < kmax; ++j) {
            std::size_t best_c = j;
            double best_n2 = col_n2[j];
            for (std::size_t c = j + 1; c < cols; ++c) {
                if (col_n2[c] > best_n2) {
                    best_n2 = col_n2[c];
                    best_c = c;
                }
            }
            if (best_c != j) {
                std::swap(perm[j], perm[best_c]);
                std::swap(col_n2[j], col_n2[best_c]);
                double* cj = A_cm.data() + j * rows;
                double* cb = A_cm.data() + best_c * rows;
                for (std::size_t i = 0; i < rows; ++i) std::swap(cj[i], cb[i]);
            }
            double* vj = A_cm.data() + j * rows;
            double exact_n2 = 0.0;
            for (std::size_t i = j; i < rows; ++i) exact_n2 += vj[i] * vj[i];
            const double norm = std::sqrt(exact_n2);
            if (j == 0) r00_abs = norm;
            if (norm == 0.0 || norm <= 1e-14 * r00_abs) break;

            const double ajj = vj[j];
            const double alpha = (ajj > 0.0) ? -norm : norm;
            const double v0 = ajj - alpha;
            vj[j] = v0;
            const double vtv = exact_n2 - ajj * ajj + v0 * v0;
            if (vtv > 0.0) {
                const double two_inv = 2.0 / vtv;
                for (std::size_t c = j + 1; c < cols; ++c) {
                    double* vc = A_cm.data() + c * rows;
                    double dot = 0.0;
                    for (std::size_t i = j; i < rows; ++i) dot += vj[i] * vc[i];
                    const double f = dot * two_inv;
                    for (std::size_t i = j; i < rows; ++i) vc[i] -= f * vj[i];
                    col_n2[c] = std::max(0.0, col_n2[c] - vc[j] * vc[j]);
                }
                double dot = 0.0;
                for (std::size_t i = j; i < rows; ++i) dot += vj[i] * b[i];
                const double f = dot * two_inv;
                for (std::size_t i = j; i < rows; ++i) b[i] -= f * vj[i];
            }
            diag[j] = alpha;
            ++rank;
        }

        R.assign(rank * cols, 0.0);
        qtb.resize(rank);
        for (std::size_t r = 0; r < rank; ++r) {
            R[r * cols + r] = diag[r];
            for (std::size_t c = r + 1; c < cols; ++c) R[r * cols + c] = A_cm[c * rows + r];
            qtb[r] = b[r];
        }
    }

    void solve_undamped(std::vector<double>& y) const
    {
        std::vector<double> yp(cols, 0.0);
        for (std::size_t jj = rank; jj-- > 0;) {
            double sum = qtb[jj];
            const double* rrow = R.data() + jj * cols;
            for (std::size_t c = jj + 1; c < rank; ++c) sum -= rrow[c] * yp[c];
            yp[jj] = sum / rrow[jj];
        }
        y.assign(cols, 0.0);
        for (std::size_t j = 0; j < cols; ++j) y[perm[j]] = yp[j];
    }

    void solve_damped(const std::vector<double>& diag_orig, double sqrt_damp,
                      std::vector<double>& y, std::vector<double>& Rw,
                      std::vector<double>& rhs_w, std::vector<double>& row_buf) const
    {
        Rw.assign(cols * cols, 0.0);
        rhs_w.assign(cols, 0.0);
        for (std::size_t r = 0; r < rank; ++r) {
            std::copy(R.data() + r * cols, R.data() + (r + 1) * cols, Rw.data() + r * cols);
            rhs_w[r] = qtb[r];
        }
        row_buf.resize(cols);
        for (std::size_t j = 0; j < cols; ++j) {
            const double dj = sqrt_damp * diag_orig[perm[j]];
            if (dj == 0.0) continue;
            std::fill(row_buf.begin() + static_cast<std::ptrdiff_t>(j), row_buf.end(), 0.0);
            row_buf[j] = dj;
            double r_rhs = 0.0;
            for (std::size_t k = j; k < cols; ++k) {
                const double wk = row_buf[k];
                if (wk == 0.0) continue;
                double* rrow = Rw.data() + k * cols;
                const double rk = rrow[k];
                const double hypot = std::hypot(rk, wk);
                const double cs = rk / hypot;
                const double sn = wk / hypot;
                rrow[k] = hypot;
                for (std::size_t c = k + 1; c < cols; ++c) {
                    const double rc = rrow[c], wc = row_buf[c];
                    rrow[c] = cs * rc + sn * wc;
                    row_buf[c] = -sn * rc + cs * wc;
                }
                const double qk = rhs_w[k];
                rhs_w[k] = cs * qk + sn * r_rhs;
                r_rhs = -sn * qk + cs * r_rhs;
            }
        }
        double max_d = 0.0;
        for (std::size_t j = 0; j < cols; ++j) max_d = std::max(max_d, std::abs(Rw[j * cols + j]));
        std::vector<double> yp(cols, 0.0);
        for (std::size_t jj = cols; jj-- > 0;) {
            const double* rrow = Rw.data() + jj * cols;
            if (std::abs(rrow[jj]) <= 1e-14 * max_d) continue;
            double sum = rhs_w[jj];
            for (std::size_t c = jj + 1; c < cols; ++c) sum -= rrow[c] * yp[c];
            yp[jj] = sum / rrow[jj];
        }
        y.assign(cols, 0.0);
        for (std::size_t j = 0; j < cols; ++j) y[perm[j]] = yp[j];
    }
};

// Real parts of eigenvalues of an n x n row-major real matrix via Householder
// Hessenberg reduction followed by Francis implicit double-shift QR.
void real_eigenvalues_francis(std::vector<double> H, int n, std::vector<double>& eig_re)
{
    eig_re.clear();
    if (n <= 0) return;
    if (n == 1) {
        eig_re.push_back(H[0]);
        return;
    }
    auto at = [n](int r, int c) -> std::size_t {
        return static_cast<std::size_t>(r) * static_cast<std::size_t>(n) + static_cast<std::size_t>(c);
    };
    std::vector<double> v(static_cast<std::size_t>(n));
    for (int k = 0; k < n - 2; ++k) {
        double scale = 0.0;
        for (int i = k + 1; i < n; ++i) scale += std::abs(H[at(i, k)]);
        if (scale == 0.0) continue;
        double n2 = 0.0;
        for (int i = k + 1; i < n; ++i) {
            v[static_cast<std::size_t>(i)] = H[at(i, k)] / scale;
            n2 += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
        }
        double g = std::sqrt(n2);
        if (v[static_cast<std::size_t>(k + 1)] > 0.0) g = -g;
        const double vk1 = v[static_cast<std::size_t>(k + 1)];
        const double v0 = vk1 - g;
        const double vtv = n2 - vk1 * vk1 + v0 * v0;
        v[static_cast<std::size_t>(k + 1)] = v0;
        H[at(k + 1, k)] = scale * g;
        for (int i = k + 2; i < n; ++i) H[at(i, k)] = 0.0;
        if (vtv <= 0.0) continue;
        const double two_inv = 2.0 / vtv;
        for (int j = k + 1; j < n; ++j) {
            double dot = 0.0;
            for (int i = k + 1; i < n; ++i) dot += v[static_cast<std::size_t>(i)] * H[at(i, j)];
            const double f = dot * two_inv;
            for (int i = k + 1; i < n; ++i) H[at(i, j)] -= f * v[static_cast<std::size_t>(i)];
        }
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = k + 1; j < n; ++j) dot += H[at(i, j)] * v[static_cast<std::size_t>(j)];
            const double f = dot * two_inv;
            for (int j = k + 1; j < n; ++j) H[at(i, j)] -= f * v[static_cast<std::size_t>(j)];
        }
    }

    eig_re.reserve(static_cast<std::size_t>(n));
    int nn = n - 1;
    int iter = 0;
    const double eps = std::numeric_limits<double>::epsilon();
    double norm = 0.0;
    for (double x : H) norm += std::abs(x);

    while (nn >= 0) {
        int l = nn;
        while (l > 0) {
            double s = std::abs(H[at(l - 1, l - 1)]) + std::abs(H[at(l, l)]);
            if (s == 0.0) s = norm;
            if (std::abs(H[at(l, l - 1)]) <= eps * s) {
                H[at(l, l - 1)] = 0.0;
                break;
            }
            --l;
        }
        if (l == nn) {
            eig_re.push_back(H[at(nn, nn)]);
            --nn;
            iter = 0;
        } else if (l == nn - 1) {
            const double a = H[at(nn - 1, nn - 1)], b = H[at(nn - 1, nn)];
            const double c = H[at(nn, nn - 1)],     d = H[at(nn, nn)];
            const double half_tr = 0.5 * (a + d);
            const double half_diff = 0.5 * (a - d);
            const double disc = half_diff * half_diff + b * c;
            if (disc >= 0.0) {
                const double sd = std::sqrt(disc);
                eig_re.push_back(half_tr + sd);
                eig_re.push_back(half_tr - sd);
            } else {
                eig_re.push_back(half_tr);
                eig_re.push_back(half_tr);
            }
            nn -= 2;
            iter = 0;
        } else {
            if (iter >= 60 * n) {
                for (int i = 0; i <= nn; ++i) eig_re.push_back(H[at(i, i)]);
                break;
            }
            double h00 = H[at(nn - 1, nn - 1)], h01 = H[at(nn - 1, nn)];
            double h10 = H[at(nn, nn - 1)],     h11 = H[at(nn, nn)];
            double tr = h00 + h11;
            double det = h00 * h11 - h01 * h10;
            if (iter == 10 || iter == 20) {
                const double w = std::abs(H[at(nn, nn - 1)]) + std::abs(H[at(nn - 1, nn - 2)]);
                tr = 1.5 * w;
                det = w * w;
            }
            ++iter;
            const double a0 = H[at(l, l)], a1 = H[at(l + 1, l)];
            double x = a0 * a0 + H[at(l, l + 1)] * a1 - tr * a0 + det;
            double y = a1 * (a0 + H[at(l + 1, l + 1)] - tr);
            double z = a1 * H[at(l + 2, l + 1)];

            for (int k = l; k <= nn - 1; ++k) {
                const int nr = (k < nn - 1) ? 3 : 2;
                const double sc = std::abs(x) + std::abs(y) + (nr == 3 ? std::abs(z) : 0.0);
                if (sc > 0.0) {
                    x /= sc;
                    y /= sc;
                    if (nr == 3) z /= sc;
                    const double s2 = x * x + y * y + (nr == 3 ? z * z : 0.0);
                    const double g = std::copysign(std::sqrt(s2), x);
                    const double u0 = x + g;
                    const double tau = 2.0 / (u0 * u0 + y * y + (nr == 3 ? z * z : 0.0));
                    const double q1 = y / u0;
                    const double q2 = (nr == 3) ? (z / u0) : 0.0;
                    const double f0 = tau * u0 * u0;
                    const int j_start = std::max(l, k - 1);
                    for (int j = j_start; j < n; ++j) {
                        const double dot = H[at(k, j)] + q1 * H[at(k + 1, j)] +
                                           (nr == 3 ? q2 * H[at(k + 2, j)] : 0.0);
                        const double p = f0 * dot;
                        H[at(k, j)] -= p;
                        H[at(k + 1, j)] -= p * q1;
                        if (nr == 3) H[at(k + 2, j)] -= p * q2;
                    }
                    const int i_end = std::min(nn, k + 3);
                    for (int i = 0; i <= i_end; ++i) {
                        const double dot = H[at(i, k)] + q1 * H[at(i, k + 1)] +
                                           (nr == 3 ? q2 * H[at(i, k + 2)] : 0.0);
                        const double p = f0 * dot;
                        H[at(i, k)] -= p;
                        H[at(i, k + 1)] -= p * q1;
                        if (nr == 3) H[at(i, k + 2)] -= p * q2;
                    }
                }
                if (k < nn - 1) {
                    x = H[at(k + 1, k)];
                    y = H[at(k + 2, k)];
                    z = (k + 3 <= nn) ? H[at(k + 3, k)] : 0.0;
                }
            }
        }
    }
}

double max_slater_err_grid(double zeta, double lo, double hi,
                           const std::vector<std::pair<double, double>>& gem, int n_pts)
{
    double max_err = 0.0;
    const double llo = std::log(lo), lhi = std::log(hi);
    for (int k = 0; k <= n_pts; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(n_pts);
        const double r1 = std::exp(llo + (lhi - llo) * t);
        const double r2 = lo + (hi - lo) * t;
        for (double r : {r1, r2}) {
            const double u = r * r;
            double approx = 0.0;
            for (const auto& g : gem) approx += g.second * std::exp(-g.first * u);
            max_err = std::max(max_err, std::abs(std::exp(-zeta * r) - approx));
        }
    }
    return max_err;
}

}  // namespace

std::vector<std::pair<double, double>> slater_as_gaussians(double zeta, double lo, double hi,
                                                           double eps)
{
    if (!(zeta > 0.0) || !(lo >= 0.0) || !(hi >= lo) || !(eps > 0.0) || !(eps < 1.0)) {
        throw std::invalid_argument(
            "gtoint: fit_slater needs zeta > 0, 0 <= lo <= hi and 0 < eps < 1");
    }
    auto trap_gaussians = slater_as_gaussians_trapezoidal(zeta, lo, hi, eps);
    if (!(lo > 0.0) || !(hi > lo) || trap_gaussians.size() <= 4 || trap_gaussians.size() > 75) {
        return trap_gaussians;
    }

    const double pi = std::acos(-1.0);
    const double target_eps = 0.85 * eps;
    const double r_eff = std::clamp(std::log(500.0 / eps) / zeta, std::min(lo * 2.0, hi), hi);
    const double fine_eps = std::clamp(eps * 1e-4, 1e-15, 1e-9);
    const auto fine = slater_as_gaussians_trapezoidal(zeta, lo, hi, fine_eps);
    const int N = static_cast<int>(fine.size());
    if (N <= 4) return trap_gaussians;

    std::vector<double> a(static_cast<std::size_t>(N)), b(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        a[ui] = fine[ui].first;
        b[ui] = std::sqrt(std::max(0.0, fine[ui].second));
    }

    // Multi-scale Chebyshev-Lobatto grid in ln(r) on [lo, r_eff] + tail anchors to hi
    const int M_main = 260;
    const int M_tail = (hi > r_eff) ? 20 : 0;
    const int M_grid = M_main + M_tail;
    std::vector<double> r_grid(static_cast<std::size_t>(M_grid));
    const double llo = std::log(lo), lre = std::log(r_eff);
    for (int m = 0; m < M_main; ++m) {
        const double theta =
            pi * static_cast<double>(M_main - 1 - m) / static_cast<double>(M_main - 1);
        const double s = 0.5 * (llo + lre) + 0.5 * (lre - llo) * std::cos(theta);
        r_grid[static_cast<std::size_t>(m)] = std::exp(s);
    }
    for (int m = 0; m < M_tail; ++m) {
        r_grid[static_cast<std::size_t>(M_main + m)] =
            r_eff + (hi - r_eff) * static_cast<double>(m + 1) / static_cast<double>(M_tail);
    }

    // 1. Low-rank square-root factor L_c of Lyapunov Controllability Gramian W_c
    std::vector<double> diag_res(static_cast<std::size_t>(N));
    double trace_wc = 0.0;
    for (int i = 0; i < N; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        diag_res[ui] = (b[ui] * b[ui]) / (2.0 * a[ui]);
        trace_wc += diag_res[ui];
    }
    std::vector<std::vector<double>> Lc_cols;
    Lc_cols.reserve(48);
    for (int r = 0; r < N; ++r) {
        int piv = 0;
        double best_d = diag_res[0];
        for (int i = 1; i < N; ++i) {
            if (diag_res[static_cast<std::size_t>(i)] > best_d) {
                best_d = diag_res[static_cast<std::size_t>(i)];
                piv = i;
            }
        }
        if (!(best_d > 1e-31 * trace_wc)) break;
        const double d = std::sqrt(best_d);
        const auto upiv = static_cast<std::size_t>(piv);
        std::vector<double> col(static_cast<std::size_t>(N), 0.0);
        col[upiv] = d;
        diag_res[upiv] = 0.0;
        for (int i = 0; i < N; ++i) {
            if (i == piv) continue;
            const auto ui = static_cast<std::size_t>(i);
            double sum = (b[ui] * b[upiv]) / (a[ui] + a[upiv]);
            for (const auto& prev_col : Lc_cols) sum -= prev_col[ui] * prev_col[upiv];
            const double val = sum / d;
            col[ui] = val;
            diag_res[ui] = std::max(0.0, diag_res[ui] - val * val);
        }
        Lc_cols.push_back(std::move(col));
    }
    const int rc = static_cast<int>(Lc_cols.size());
    if (rc == 0) return trap_gaussians;

    // 2. Time-weighted observability factor L_o^T and Hankel product H = L_o^T L_c
    std::vector<double> LoT(static_cast<std::size_t>(M_grid) * static_cast<std::size_t>(N));
    const double inv_sqrtM = 1.0 / std::sqrt(static_cast<double>(M_grid));
    std::vector<double> u_grid(static_cast<std::size_t>(M_grid));
    std::vector<double> y_target(static_cast<std::size_t>(M_grid));
    for (int m = 0; m < M_grid; ++m) {
        const auto um = static_cast<std::size_t>(m);
        const double r = r_grid[um];
        const double u = r * r;
        u_grid[um] = u;
        y_target[um] = std::exp(-zeta * r);
        double* row = LoT.data() + um * static_cast<std::size_t>(N);
        for (int i = 0; i < N; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            row[ui] = inv_sqrtM * b[ui] * std::exp(-a[ui] * u);
        }
    }

    std::vector<std::vector<double>> W_cols(
        static_cast<std::size_t>(rc), std::vector<double>(static_cast<std::size_t>(M_grid), 0.0));
    std::vector<std::vector<double>> V_cols(
        static_cast<std::size_t>(rc), std::vector<double>(static_cast<std::size_t>(rc), 0.0));
    for (int c = 0; c < rc; ++c) {
        const auto uc = static_cast<std::size_t>(c);
        V_cols[uc][uc] = 1.0;
        const auto& lc = Lc_cols[uc];
        auto& wc = W_cols[uc];
        for (int m = 0; m < M_grid; ++m) {
            const double* row =
                LoT.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(N);
            double s = 0.0;
            for (int i = 0; i < N; ++i) {
                s += row[static_cast<std::size_t>(i)] * lc[static_cast<std::size_t>(i)];
            }
            wc[static_cast<std::size_t>(m)] = s;
        }
    }

    // 3. One-sided Hestenes-Jacobi Hankel SVD: L_o^T L_c = U Sigma V^T
    for (int sweep = 0; sweep < 16; ++sweep) {
        bool conv = true;
        for (int p = 0; p < rc - 1; ++p) {
            auto& wp = W_cols[static_cast<std::size_t>(p)];
            auto& vp = V_cols[static_cast<std::size_t>(p)];
            for (int q = p + 1; q < rc; ++q) {
                auto& wq = W_cols[static_cast<std::size_t>(q)];
                auto& vq = V_cols[static_cast<std::size_t>(q)];
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int m = 0; m < M_grid; ++m) {
                    const auto um = static_cast<std::size_t>(m);
                    app += wp[um] * wp[um];
                    aqq += wq[um] * wq[um];
                    apq += wp[um] * wq[um];
                }
                if (std::abs(apq) <= 1e-15 * std::sqrt(app * aqq)) continue;
                conv = false;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t =
                    std::copysign(1.0 / (std::abs(tau) + std::sqrt(1.0 + tau * tau)), tau);
                const double cs = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = cs * t;
                for (int m = 0; m < M_grid; ++m) {
                    const auto um = static_cast<std::size_t>(m);
                    const double xp = wp[um], xq = wq[um];
                    wp[um] = cs * xp - sn * xq;
                    wq[um] = sn * xp + cs * xq;
                }
                for (int i = 0; i < rc; ++i) {
                    const auto ui = static_cast<std::size_t>(i);
                    const double xp = vp[ui], xq = vq[ui];
                    vp[ui] = cs * xp - sn * xq;
                    vq[ui] = sn * xp + cs * xq;
                }
            }
        }
        if (conv) break;
    }

    std::vector<double> raw_sig(static_cast<std::size_t>(rc));
    std::vector<int> svd_ord(static_cast<std::size_t>(rc));
    for (int c = 0; c < rc; ++c) {
        const auto uc = static_cast<std::size_t>(c);
        svd_ord[uc] = c;
        double n2 = 0.0;
        for (double x : W_cols[uc]) n2 += x * x;
        raw_sig[uc] = std::sqrt(n2);
    }
    std::sort(svd_ord.begin(), svd_ord.end(), [&](int i, int j) {
        return raw_sig[static_cast<std::size_t>(i)] > raw_sig[static_cast<std::size_t>(j)];
    });

    std::vector<double> hsig(static_cast<std::size_t>(rc));
    std::vector<std::vector<double>> U_cols(static_cast<std::size_t>(rc));
    std::vector<std::vector<double>> V_sorted(static_cast<std::size_t>(rc));
    for (int c = 0; c < rc; ++c) {
        const auto uc = static_cast<std::size_t>(c);
        const auto src = static_cast<std::size_t>(svd_ord[uc]);
        hsig[uc] = raw_sig[src];
        U_cols[uc] = std::move(W_cols[src]);
        if (hsig[uc] > 0.0) {
            const double inv_s = 1.0 / hsig[uc];
            for (double& x : U_cols[uc]) x *= inv_s;
        }
        V_sorted[uc] = std::move(V_cols[src]);
    }

    ColPivHouseholder qr_phi, qr_j;
    std::vector<double> Phi_cm, rhs, J_cm, neg_res, Rw, rhs_w, row_buf, step, eig_re;

    auto build_and_refine = [&](int K) -> std::pair<std::vector<std::pair<double, double>>, double> {
        int rK = std::min(K, rc);
        while (rK > 1 && hsig[static_cast<std::size_t>(rK - 1)] <= 1e-15 * hsig[0]) --rK;

        // Square-root balanced truncation poles: A_red = -(T_L diag(a) T_R)
        std::vector<double> TL(static_cast<std::size_t>(rK) * static_cast<std::size_t>(N), 0.0);
        std::vector<double> TR(static_cast<std::size_t>(N) * static_cast<std::size_t>(rK), 0.0);
        for (int k = 0; k < rK; ++k) {
            const auto uk = static_cast<std::size_t>(k);
            const double inv_sq = 1.0 / std::sqrt(hsig[uk]);
            const auto& ucol = U_cols[uk];
            double* tl_row = TL.data() + uk * static_cast<std::size_t>(N);
            for (int m = 0; m < M_grid; ++m) {
                const double u_m = inv_sq * ucol[static_cast<std::size_t>(m)];
                const double* lot_row =
                    LoT.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(N);
                for (int i = 0; i < N; ++i) {
                    tl_row[static_cast<std::size_t>(i)] += u_m * lot_row[static_cast<std::size_t>(i)];
                }
            }
            const auto& vcol = V_sorted[uk];
            for (int c = 0; c < rc; ++c) {
                const double vc = vcol[static_cast<std::size_t>(c)] * inv_sq;
                const auto& lcol = Lc_cols[static_cast<std::size_t>(c)];
                for (int i = 0; i < N; ++i) {
                    TR[static_cast<std::size_t>(i) * static_cast<std::size_t>(rK) + uk] +=
                        lcol[static_cast<std::size_t>(i)] * vc;
                }
            }
        }

        std::vector<double> A_red(static_cast<std::size_t>(rK) * static_cast<std::size_t>(rK), 0.0);
        for (int p = 0; p < rK; ++p) {
            const double* tl_row = TL.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(N);
            for (int q = 0; q < rK; ++q) {
                double sum = 0.0;
                for (int i = 0; i < N; ++i) {
                    const auto ui = static_cast<std::size_t>(i);
                    sum += tl_row[ui] * a[ui] *
                           TR[ui * static_cast<std::size_t>(rK) + static_cast<std::size_t>(q)];
                }
                A_red[static_cast<std::size_t>(p) * static_cast<std::size_t>(rK) +
                      static_cast<std::size_t>(q)] = -sum;
            }
        }
        real_eigenvalues_francis(std::move(A_red), rK, eig_re);

        std::vector<double> log_alpha;
        log_alpha.reserve(static_cast<std::size_t>(K));
        for (double ev : eig_re) {
            const double re = -ev;
            if (std::isfinite(re) && re > 1e-8 && re < 1e12) log_alpha.push_back(std::log(re));
        }
        std::sort(log_alpha.begin(), log_alpha.end());
        if (static_cast<int>(log_alpha.size()) > K) log_alpha.resize(static_cast<std::size_t>(K));
        while (static_cast<int>(log_alpha.size()) < K) {
            const double t = (static_cast<double>(log_alpha.size()) + 0.5) / static_cast<double>(K);
            log_alpha.push_back(std::log(a.front()) + t * (std::log(a.back()) - std::log(a.front())));
        }
        std::sort(log_alpha.begin(), log_alpha.end());

        // Householder-QR Variable Projection + Lawson IRLS minimax
        const std::size_t uK = static_cast<std::size_t>(K);
        const std::size_t uM = static_cast<std::size_t>(M_grid);
        const std::size_t p_dim = 2 * uK;
        std::vector<double> coeff(uK, 0.0), res(uM, 0.0), cand_c(uK), cand_res(uM), cand_la(uK);
        std::vector<double> w_irls(uM, 1.0), sw(uM, 1.0);
        std::vector<double> col_norm(p_dim), exp_alpha(uK), Phi_saved(uM * uK);

        auto solve_linear = [&](const std::vector<double>& la, std::vector<double>& c_out,
                                std::vector<double>& res_out) -> double {
            Phi_cm.resize(uM * uK);
            rhs.resize(uM);
            for (std::size_t m = 0; m < uM; ++m) rhs[m] = sw[m] * y_target[m];
            for (std::size_t j = 0; j < uK; ++j) {
                const double aj = std::exp(la[j]);
                exp_alpha[j] = aj;
                double* pcol = Phi_cm.data() + j * uM;
                for (std::size_t m = 0; m < uM; ++m) pcol[m] = sw[m] * std::exp(-aj * u_grid[m]);
            }
            Phi_saved = Phi_cm;
            qr_phi.factor(Phi_cm, rhs, uM, uK);
            qr_phi.solve_undamped(c_out);

            res_out.resize(uM);
            for (std::size_t m = 0; m < uM; ++m) res_out[m] = -sw[m] * y_target[m];
            for (std::size_t j = 0; j < uK; ++j) {
                const double cj = c_out[j];
                const double* pcol = Phi_saved.data() + j * uM;
                for (std::size_t m = 0; m < uM; ++m) res_out[m] += cj * pcol[m];
            }
            double obj = 0.0;
            for (double r : res_out) obj += r * r;
            return obj;
        };

        std::vector<std::pair<double, double>> best_gem;
        double best_linf = 1e30;

        for (int irls = 0; irls < 12; ++irls) {
            for (std::size_t m = 0; m < uM; ++m) sw[m] = std::sqrt(w_irls[m]);
            double obj = solve_linear(log_alpha, coeff, res);
            double damping = 1e-4;
            const int max_lm = (irls == 0) ? 80 : 30;

            for (int it = 0; it < max_lm; ++it) {
                J_cm.resize(uM * p_dim);
                std::copy(Phi_saved.begin(), Phi_saved.end(), J_cm.begin());
                for (std::size_t j = 0; j < uK; ++j) {
                    const double aj = std::exp(log_alpha[j]);
                    const double c_aj = -coeff[j] * aj;
                    const double* gcol = Phi_saved.data() + j * uM;
                    double* dcol = J_cm.data() + (uK + j) * uM;
                    for (std::size_t m = 0; m < uM; ++m) dcol[m] = c_aj * u_grid[m] * gcol[m];
                }
                double max_grad = 0.0;
                for (std::size_t j = 0; j < p_dim; ++j) {
                    const double* jcol = J_cm.data() + j * uM;
                    double n2 = 0.0, dot = 0.0;
                    for (std::size_t m = 0; m < uM; ++m) {
                        n2 += jcol[m] * jcol[m];
                        dot += jcol[m] * res[m];
                    }
                    const double cn = std::sqrt(n2);
                    col_norm[j] = cn;
                    if (cn > 0.0) max_grad = std::max(max_grad, std::abs(dot) / cn);
                }
                if (max_grad <= 1e-13 * std::max(std::sqrt(obj), 1e-30)) break;

                neg_res.resize(uM);
                for (std::size_t m = 0; m < uM; ++m) neg_res[m] = -res[m];
                qr_j.factor(J_cm, neg_res, uM, p_dim);

                bool accepted = false;
                for (int sub = 0; sub < 20; ++sub) {
                    qr_j.solve_damped(col_norm, std::sqrt(damping), step, Rw, rhs_w, row_buf);
                    bool finite_ok = true;
                    for (std::size_t j = 0; j < uK; ++j) {
                        const double dstep = step[uK + j];
                        cand_la[j] = log_alpha[j] + dstep;
                        if (!std::isfinite(cand_la[j]) || std::abs(dstep) >= 2.5) {
                            finite_ok = false;
                            break;
                        }
                    }
                    if (finite_ok) {
                        const double cand_obj = solve_linear(cand_la, cand_c, cand_res);
                        if (std::isfinite(cand_obj) && cand_obj < obj) {
                            const double rel = (obj - cand_obj) / std::max(obj, 1e-30);
                            log_alpha = cand_la;
                            coeff = cand_c;
                            res = cand_res;
                            obj = cand_obj;
                            damping = std::max(damping * 0.25, 1e-14);
                            accepted = true;
                            if (rel < 1e-13) it = max_lm;
                            break;
                        }
                    }
                    damping *= 4.0;
                }
                if (!accepted) break;
            }

            for (std::size_t j = 0; j < uK; ++j) exp_alpha[j] = std::exp(log_alpha[j]);
            std::vector<double> raw_err(uM, 0.0);
            for (std::size_t m = 0; m < uM; ++m) raw_err[m] = -y_target[m];
            for (std::size_t j = 0; j < uK; ++j) {
                const double cj = coeff[j], aj = exp_alpha[j];
                for (std::size_t m = 0; m < uM; ++m) raw_err[m] += cj * std::exp(-aj * u_grid[m]);
            }
            double grid_max = 0.0;
            for (double& e : raw_err) {
                e = std::abs(e);
                grid_max = std::max(grid_max, e);
            }

            if (grid_max < best_linf * 1.2 || irls == 11 || grid_max <= eps) {
                std::vector<std::pair<double, double>> cand_gem(uK);
                for (std::size_t j = 0; j < uK; ++j) cand_gem[j] = {exp_alpha[j], coeff[j]};
                std::sort(cand_gem.begin(), cand_gem.end());
                const double dense_err = max_slater_err_grid(zeta, lo, hi, cand_gem, 500);
                if (dense_err < best_linf) {
                    best_linf = dense_err;
                    best_gem = std::move(cand_gem);
                }
                if (best_linf <= 0.76 * eps) break;
            }
            if (grid_max == 0.0) break;
            double mean_w = 0.0;
            for (std::size_t m = 0; m < uM; ++m) {
                const double ratio = std::max(raw_err[m] / grid_max, 0.08);
                w_irls[m] *= std::pow(ratio, 1.15);
                mean_w += w_irls[m];
            }
            mean_w /= static_cast<double>(uM);
            if (mean_w > 0.0) {
                for (std::size_t m = 0; m < uM; ++m) {
                    w_irls[m] = std::clamp(w_irls[m] / mean_w, 1e-5, 1e5);
                }
            }
        }
        return {best_gem, best_linf};
    };

    const int trap_K = static_cast<int>(trap_gaussians.size());
    int K_est = 1;
    while (K_est < rc && hsig[static_cast<std::size_t>(K_est)] > 0.25 * target_eps) ++K_est;
    int K_lo = std::max(1, K_est - 4);
    int K_hi = std::min(trap_K - 1, K_est + 4);
    if (K_lo > K_hi) return trap_gaussians;

    std::vector<std::pair<double, double>> best_valid;
    bool found_valid = false;
    while (K_hi < trap_K) {
        auto [gem, err] = build_and_refine(K_hi);
        if (!gem.empty() && err <= target_eps) {
            best_valid = std::move(gem);
            found_valid = true;
            break;
        }
        if (K_hi == trap_K - 1) break;
        K_lo = K_hi + 1;
        K_hi = std::min(trap_K - 1, K_hi + 6);
    }
    if (!found_valid) return trap_gaussians;

    while (K_lo < K_hi) {
        const int mid = (K_lo + K_hi) / 2;
        auto [gem, err] = build_and_refine(mid);
        if (!gem.empty() && err <= target_eps) {
            best_valid = std::move(gem);
            K_hi = mid;
        } else {
            K_lo = mid + 1;
        }
    }

    std::sort(best_valid.begin(), best_valid.end());
    if (best_valid.empty() || best_valid.size() >= trap_gaussians.size() ||
        max_slater_err_grid(zeta, lo, hi, best_valid, 500) > 0.85 * eps) {
        return trap_gaussians;
    }
    return best_valid;
}

// ---------------------------------------------------------------------------
// Least-squares fit of -exp(-zeta x) / zeta by n Gaussians.
// ---------------------------------------------------------------------------
namespace {

// Minimizes |A y - b| for the rows x cols matrix A (row-major, overwritten)
// by Householder reflections; b is overwritten, y has `cols` elements.
// Columns that turn out linearly dependent get y = 0.
void least_squares(std::vector<double>& A, std::vector<double>& b, std::size_t rows,
                   std::size_t cols, std::vector<double>& y)
{
    std::vector<double> diagonal(cols, 0.0);
    double largest = 0.0;
    for (std::size_t j = 0; j < cols; ++j) {
        double norm2 = 0.0;
        for (std::size_t i = j; i < rows; ++i) norm2 += A[i * cols + j] * A[i * cols + j];
        const double norm = std::sqrt(norm2);
        if (norm == 0.0) continue;
        const double alpha = A[j * cols + j] > 0.0 ? -norm : norm;
        // v = column - alpha e_j, kept in the column; H = 1 - 2 v v^T / (v^T v)
        A[j * cols + j] -= alpha;
        const double vtv = norm2 - alpha * (A[j * cols + j] + alpha) ;
        if (vtv > 0.0) {
            for (std::size_t c = j + 1; c < cols; ++c) {
                double dot = 0.0;
                for (std::size_t i = j; i < rows; ++i) dot += A[i * cols + j] * A[i * cols + c];
                const double f = dot / vtv;
                for (std::size_t i = j; i < rows; ++i) A[i * cols + c] -= f * A[i * cols + j];
            }
            double dot = 0.0;
            for (std::size_t i = j; i < rows; ++i) dot += A[i * cols + j] * b[i];
            const double f = dot / vtv;
            for (std::size_t i = j; i < rows; ++i) b[i] -= f * A[i * cols + j];
        }
        diagonal[j] = alpha;
        largest = std::max(largest, std::abs(alpha));
    }
    y.assign(cols, 0.0);
    for (std::size_t jj = cols; jj-- > 0;) {
        if (std::abs(diagonal[jj]) <= 1e-14 * largest) continue;
        double sum = b[jj];
        for (std::size_t c = jj + 1; c < cols; ++c) sum -= A[jj * cols + c] * y[c];
        y[jj] = sum / diagonal[jj];
    }
}

struct SlaterFit {
    std::vector<double> x2;      // squares of the grid points
    std::vector<double> sqrt_w;  // square roots of the weights
    std::vector<double> target;  // sqrt(w) * (-exp(-zeta x) / zeta)

    // the best coefficients for the exponents exp(b) and the weighted error
    double project(const std::vector<double>& b, std::vector<double>& c) const
    {
        const std::size_t n = b.size();
        const std::size_t m = x2.size();
        std::vector<double> A(m * n), rhs(target);
        for (std::size_t i = 0; i < n; ++i) {
            const double a = std::exp(b[i]);
            for (std::size_t k = 0; k < m; ++k) A[k * n + i] = sqrt_w[k] * std::exp(-a * x2[k]);
        }
        least_squares(A, rhs, m, n, c);
        return error(b, c);
    }

    double error(const std::vector<double>& b, const std::vector<double>& c) const
    {
        double sum = 0.0;
        for (std::size_t k = 0; k < x2.size(); ++k) {
            double value = -target[k];
            for (std::size_t i = 0; i < b.size(); ++i) {
                value += sqrt_w[k] * c[i] * std::exp(-std::exp(b[i]) * x2[k]);
            }
            sum += value * value;
        }
        return sum;
    }

    // Levenberg-Marquardt in (c, b = ln a), the coefficients re-optimized
    // after every step; returns whether it converged
    bool minimize(std::vector<double>& b, std::vector<double>& c) const
    {
        const std::size_t n = b.size();
        const std::size_t m = x2.size();
        const std::size_t p = 2 * n;
        double err = project(b, c);
        double damping = 1e-3;
        std::vector<double> J((m + p) * p), rhs(m + p), step, trial_b(n), trial_c(n);
        std::vector<double> column_scale(p);
        for (int iteration = 0; iteration < 2000; ++iteration) {
            // the Jacobian and the residual
            std::vector<double> jac(m * p), residual(m);
            for (std::size_t k = 0; k < m; ++k) {
                double value = -target[k];
                for (std::size_t i = 0; i < n; ++i) {
                    const double a = std::exp(b[i]);
                    const double g = sqrt_w[k] * std::exp(-a * x2[k]);
                    jac[k * p + i] = g;
                    jac[k * p + n + i] = -c[i] * a * x2[k] * g;
                    value += c[i] * g;
                }
                residual[k] = value;
            }
            double gradient = 0.0;
            for (std::size_t j = 0; j < p; ++j) {
                double dot = 0.0, norm2 = 0.0;
                for (std::size_t k = 0; k < m; ++k) {
                    dot += jac[k * p + j] * residual[k];
                    norm2 += jac[k * p + j] * jac[k * p + j];
                }
                column_scale[j] = std::sqrt(norm2);
                if (norm2 > 0.0) gradient = std::max(gradient, std::abs(dot) / std::sqrt(norm2));
            }
            // residual orthogonal to the tangent space to rounding accuracy
            if (gradient <= 1e-12 * std::max(std::sqrt(err), 1e-30)) return true;

            bool improved = false;
            for (int attempt = 0; attempt < 60; ++attempt) {
                // [J; sqrt(damping) D] step = [-residual; 0]
                std::fill(J.begin(), J.end(), 0.0);
                std::copy(jac.begin(), jac.end(), J.begin());
                for (std::size_t k = 0; k < m; ++k) rhs[k] = -residual[k];
                for (std::size_t j = 0; j < p; ++j) {
                    J[(m + j) * p + j] = std::sqrt(damping) * column_scale[j];
                    rhs[m + j] = 0.0;
                }
                least_squares(J, rhs, m + p, p, step);
                bool usable = true;
                for (std::size_t i = 0; i < n; ++i) {
                    trial_b[i] = b[i] + step[n + i];
                    if (!std::isfinite(trial_b[i]) || std::abs(step[n + i]) > 3.0) usable = false;
                }
                if (usable) {
                    const double trial = project(trial_b, trial_c);
                    if (std::isfinite(trial) && trial < err) {
                        const double gain = err - trial;
                        b = trial_b;
                        c = trial_c;
                        err = trial;
                        damping = std::max(damping / 5.0, 1e-12);
                        improved = true;
                        if (gain <= 1e-30 * err && damping <= 1e-12) return true;
                        break;
                    }
                }
                damping *= 4.0;
            }
            if (!improved) {
                // no step lowers the error any more: at a minimum within
                // rounding if the gradient is small, stuck otherwise
                return gradient <= 1e-7 * std::max(std::sqrt(err), 1e-30);
            }
        }
        return false;
    }
};

}  // namespace

void fit_slater_least_squares(unsigned int n, double zeta, double xmin, double xmax,
                              unsigned int npts, std::pair<double, double>* geminal)
{
    if (n == 0) return;
    if (!(zeta > 0.0) || !(xmax > xmin) || !(xmin >= 0.0) || npts < 2 * n) {
        throw std::invalid_argument("gtoint: stg_ng_fit needs zeta > 0, 0 <= xmin < xmax "
                                    "and at least 2 n grid points");
    }
    SlaterFit fit;
    fit.x2.resize(npts);
    fit.sqrt_w.resize(npts);
    fit.target.resize(npts);
    for (unsigned int k = 0; k < npts; ++k) {
        const double x = xmin + (xmax - xmin) * k / (npts - 1);
        const double x2 = x * x;
        fit.x2[k] = x2;
        fit.sqrt_w[k] = std::exp(-0.0025 * x2 * x2 * x2);  // w = exp(-0.005 x^6)
        fit.target[k] = fit.sqrt_w[k] * (-std::exp(-zeta * x) / zeta);
    }

    // one Gaussian: scan the exponent, then refine; each further Gaussian
    // starts above the largest exponent of the fit before
    std::vector<double> b(1), c(1);
    {
        double best = std::numeric_limits<double>::infinity();
        std::vector<double> trial_b(1), trial_c(1);
        for (int k = 0; k <= 120; ++k) {
            trial_b[0] = std::log(1e-4) + k * (std::log(1e4) - std::log(1e-4)) / 120.0;
            const double err = fit.project(trial_b, trial_c);
            if (err < best) {
                best = err;
                b = trial_b;
            }
        }
    }
    bool converged = fit.minimize(b, c);
    for (unsigned int size = 2; size <= n; ++size) {
        b.push_back(b.back() + std::log(6.0));
        c.push_back(0.0);
        converged = fit.minimize(b, c);
    }
    if (!converged) {
        throw std::runtime_error("gtoint: stg_ng_fit did not converge");
    }
    // by increasing exponent
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&b](std::size_t i, std::size_t j) { return b[i] < b[j]; });
    for (std::size_t i = 0; i < n; ++i) {
        geminal[i] = std::make_pair(std::exp(b[order[i]]), c[order[i]]);
    }
}

}  // namespace gtoint::detail
