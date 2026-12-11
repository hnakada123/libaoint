// SPDX-License-Identifier: Apache-2.0
//
// Independent quadruple-precision (__float128) reference for two-electron
// integrals and their geometrical derivatives, used to validate libaoint.
//
// Method: McMurchie-Davidson (Hermite E coefficients + R_tuv integrals) for
// each primitive quartet, Boys function from its power series (small T) or
// erf + upward recursion (large T), all in __float128.  Derivatives use the
// exact centre-derivative identity of a Cartesian Gaussian,
//   d/dA_i g_a = 2 alpha g_{a+e_i} - a_i g_{a-e_i},
// applied once or twice.  Shells follow libint2's convention (every
// Cartesian component uses the coefficients of the x^l component); solid
// harmonics are formed with libaoint's cart2pure-equivalent coefficients
// passed in by the caller.
//
// Other isotropic two-body kernels g(r12) use the same scheme: only the core
// integrals G_n(rho, T) that seed the R_tuv recursion change (for 1/r12 they
// are the Boys function F_n(T)).  Engine takes them as an optional CoreFn;
// reference_kernels.hpp has the __float128 ones.

#pragma once

#include <libaoint.hpp>

#include <quadmath.h>

#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

namespace ref {

using real = __float128;

struct Shell {
    int l = 0;
    bool pure = false;
    std::array<real, 3> O{};
    std::vector<real> alpha;
    std::vector<real> coeff;  // coefficients of unnormalized primitives
};

inline Shell from_libaoint(const libaoint::Shell& s)
{
    Shell r;
    r.l = s.contr[0].l;
    r.pure = s.contr[0].pure;
    for (int k = 0; k < 3; ++k) r.O[static_cast<std::size_t>(k)] = s.O[static_cast<std::size_t>(k)];
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        r.alpha.push_back(s.alpha[p]);
        r.coeff.push_back(s.contr[0].coeff[p]);
    }
    return r;
}

inline std::vector<std::array<int, 3>> cart_components(int l)
{
    std::vector<std::array<int, 3>> c;
    for (int a = l; a >= 0; --a)
        for (int b = l - a; b >= 0; --b) c.push_back({a, b, l - a - b});
    return c;
}

// Boys function F_n(T), n = 0..nmax
inline void boys(int nmax, real T, std::vector<real>& F)
{
    F.assign(static_cast<std::size_t>(nmax + 1), 0);
    if (T < 30) {
        const real eT = expq(-T);
        for (int n = 0; n <= nmax; ++n) {
            real term = real(1) / (2 * n + 1);
            real sum = term;
            for (int k = 1; k < 2000; ++k) {
                term *= 2 * T / (2 * n + 2 * k + 1);
                sum += term;
                if (term < sum * real(1e-36)) break;
            }
            F[static_cast<std::size_t>(n)] = eT * sum;
        }
    } else {
        const real pi = acosq(real(-1));
        const real eT = expq(-T);
        F[0] = real(0.5) * sqrtq(pi / T) * erfq(sqrtq(T));
        for (int n = 0; n < nmax; ++n) {
            F[static_cast<std::size_t>(n + 1)] =
                ((2 * n + 1) * F[static_cast<std::size_t>(n)] - eT) / (2 * T);
        }
    }
}

// Core integrals of an isotropic two-body kernel g(r):
//   int exp(-rho |r - R|^2) g(r) d^3r = (2 pi / rho) G_0(T),  T = rho R^2,
//   G_n(T) = (-d/dT)^n G_0(T),
// filled for n = 0..nmax.  For g = 1/r, G_n = F_n (the Boys function).
using CoreFn = std::function<void(int nmax, real rho, real T, std::vector<real>& G)>;

// 1D Hermite expansion coefficients E^{ij}_t for a primitive pair
struct E1D {
    int imax = 0, jmax = 0;
    std::vector<real> v;  // [(i*(jmax+1)+j)*(imax+jmax+1)+t]
    real& at(int i, int j, int t)
    {
        return v[static_cast<std::size_t>((i * (jmax + 1) + j) * (imax + jmax + 1) + t)];
    }
    real get(int i, int j, int t) const
    {
        if (t < 0 || t > i + j) return 0;
        return v[static_cast<std::size_t>((i * (jmax + 1) + j) * (imax + jmax + 1) + t)];
    }
    void build(int imax_, int jmax_, real a, real b, real Ax, real Bx)
    {
        imax = imax_;
        jmax = jmax_;
        const int T = imax + jmax + 1;
        v.assign(static_cast<std::size_t>((imax + 1) * (jmax + 1) * T), 0);
        const real p = a + b;
        const real mu = a * b / p;
        const real Px = (a * Ax + b * Bx) / p;
        const real XAB = Ax - Bx;
        const real XPA = Px - Ax;
        const real XPB = Px - Bx;
        const real o2p = 1 / (2 * p);
        at(0, 0, 0) = expq(-mu * XAB * XAB);
        for (int i = 0; i <= imax; ++i) {
            for (int j = 0; j <= jmax; ++j) {
                if (i == 0 && j == 0) continue;
                for (int t = 0; t <= i + j; ++t) {
                    real val;
                    if (i > 0) {
                        val = o2p * get(i - 1, j, t - 1) + XPA * get(i - 1, j, t) +
                              (t + 1) * get(i - 1, j, t + 1);
                    } else {
                        val = o2p * get(i, j - 1, t - 1) + XPB * get(i, j - 1, t) +
                              (t + 1) * get(i, j - 1, t + 1);
                    }
                    at(i, j, t) = val;
                }
            }
        }
    }
};

// Hermite Coulomb integrals R_{tuv} (n = 0) for t+u+v <= L
struct RTensor {
    int L = 0;
    std::vector<real> v;  // [(t*(L+1)+u)*(L+1)+w]
    real get(int t, int u, int w) const
    {
        return v[static_cast<std::size_t>((t * (L + 1) + u) * (L + 1) + w)];
    }
    void build(int L_, real alpha, real X, real Y, real Z, const CoreFn* core = nullptr)
    {
        L = L_;
        const int D = L + 1;
        std::vector<real> F;
        if (core != nullptr && *core) {
            (*core)(L, alpha, alpha * (X * X + Y * Y + Z * Z), F);
        } else {
            boys(L, alpha * (X * X + Y * Y + Z * Z), F);
        }
        // R[n][t][u][w]
        std::vector<real> R(static_cast<std::size_t>(D * D * D * D), 0);
        auto idx = [D](int n, int t, int u, int w) {
            return static_cast<std::size_t>(((n * D + t) * D + u) * D + w);
        };
        real m2a = 1;
        for (int n = 0; n <= L; ++n) {
            R[idx(n, 0, 0, 0)] = m2a * F[static_cast<std::size_t>(n)];
            m2a *= -2 * alpha;
        }
        for (int s = 1; s <= L; ++s) {
            for (int n = 0; n + s <= L; ++n) {
                for (int t = 0; t <= s; ++t) {
                    for (int u = 0; t + u <= s; ++u) {
                        const int w = s - t - u;
                        real val;
                        if (t > 0) {
                            val = X * R[idx(n + 1, t - 1, u, w)] +
                                  (t > 1 ? (t - 1) * R[idx(n + 1, t - 2, u, w)] : 0);
                        } else if (u > 0) {
                            val = Y * R[idx(n + 1, t, u - 1, w)] +
                                  (u > 1 ? (u - 1) * R[idx(n + 1, t, u - 2, w)] : 0);
                        } else {
                            val = Z * R[idx(n + 1, t, u, w - 1)] +
                                  (w > 1 ? (w - 1) * R[idx(n + 1, t, u, w - 2)] : 0);
                        }
                        R[idx(n, t, u, w)] = val;
                    }
                }
            }
        }
        v.assign(static_cast<std::size_t>(D * D * D), 0);
        for (int t = 0; t <= L; ++t)
            for (int u = 0; t + u <= L; ++u)
                for (int w = 0; t + u + w <= L; ++w)
                    v[static_cast<std::size_t>((t * D + u) * D + w)] = R[idx(0, t, u, w)];
    }
};

// A Cartesian Gaussian term produced by differentiating: factor * (2 alpha)^k
// * x^a y^b z^c
struct Term {
    std::array<int, 3> pw;
    real factor;    // integer prefactor (signs, powers)
    int alpha_pow;  // power of (2 alpha) multiplying the term
};

// d/dA_axis applied to a list of terms
inline std::vector<Term> differentiate(const std::vector<Term>& in, int axis)
{
    std::vector<Term> out;
    for (const auto& t : in) {
        Term up = t;
        up.pw[static_cast<std::size_t>(axis)] += 1;
        up.alpha_pow += 1;
        out.push_back(up);
        const int n = t.pw[static_cast<std::size_t>(axis)];
        if (n > 0) {
            Term dn = t;
            dn.pw[static_cast<std::size_t>(axis)] -= 1;
            dn.factor *= -n;
            out.push_back(dn);
        }
    }
    return out;
}

// Reference engine.  unit[pos] marks unit-shell positions.  `core` gives the
// core integrals of the two-body kernel (empty: 1/r12).
class Engine {
public:
    Engine(std::array<Shell, 4> shells, std::array<bool, 4> unit, int max_deriv,
           CoreFn core = {})
        : shells_(std::move(shells)), unit_(unit), max_deriv_(max_deriv), core_(std::move(core))
    {
        for (int p = 0; p < 4; ++p) {
            if (unit_[static_cast<std::size_t>(p)]) {
                Shell u;
                u.l = 0;
                u.O = shells_[p == 1 ? 0 : 2].O;
                u.alpha = {0};
                u.coeff = {1};
                shells_[static_cast<std::size_t>(p)] = u;
            }
        }
    }

    // Contracted Cartesian (libint2 convention) derivative integral.
    // derivs: list of (position, axis) coordinates differentiated.
    real cart(const std::array<int, 4>& comp, const std::vector<std::pair<int, int>>& derivs)
    {
        std::array<std::vector<Term>, 4> terms;
        for (int p = 0; p < 4; ++p) {
            const auto c = cart_components(shells_[static_cast<std::size_t>(p)].l);
            terms[static_cast<std::size_t>(p)] = {
                Term{c[static_cast<std::size_t>(comp[static_cast<std::size_t>(p)])], 1, 0}};
        }
        for (const auto& [pos, axis] : derivs) {
            terms[static_cast<std::size_t>(pos)] =
                differentiate(terms[static_cast<std::size_t>(pos)], axis);
        }
        const auto& A = shells_[0];
        const auto& B = shells_[1];
        const auto& C = shells_[2];
        const auto& D = shells_[3];
        real sum = 0;
        for (std::size_t pa = 0; pa < A.alpha.size(); ++pa)
        for (std::size_t pb = 0; pb < B.alpha.size(); ++pb)
        for (std::size_t pc = 0; pc < C.alpha.size(); ++pc)
        for (std::size_t pd = 0; pd < D.alpha.size(); ++pd) {
            const std::array<real, 4> al{A.alpha[pa], B.alpha[pb], C.alpha[pc], D.alpha[pd]};
            const real coef = A.coeff[pa] * B.coeff[pb] * C.coeff[pc] * D.coeff[pd];
            for (const auto& ta : terms[0])
            for (const auto& tb : terms[1])
            for (const auto& tc : terms[2])
            for (const auto& td : terms[3]) {
                real f = ta.factor * tb.factor * tc.factor * td.factor;
                f *= powq(2 * al[0], ta.alpha_pow) * powq(2 * al[1], tb.alpha_pow) *
                     powq(2 * al[2], tc.alpha_pow) * powq(2 * al[3], td.alpha_pow);
                sum += coef * f *
                       primitive({ta.pw, tb.pw, tc.pw, td.pw}, al, {pa, pb, pc, pd});
            }
        }
        return sum;
    }

private:
    using PairE = std::array<E1D, 3>;

    const PairE& pair_e(int first, std::size_t p1, std::size_t p2)
    {
        auto& cache = first == 0 ? ebra_ : eket_;
        const auto key = std::make_pair(p1, p2);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        const auto& S1 = shells_[static_cast<std::size_t>(first)];
        const auto& S2 = shells_[static_cast<std::size_t>(first + 1)];
        PairE e;
        for (int x = 0; x < 3; ++x) {
            const auto xs = static_cast<std::size_t>(x);
            e[xs].build(S1.l + max_deriv_, S2.l + max_deriv_, S1.alpha[p1], S2.alpha[p2],
                        S1.O[xs], S2.O[xs]);
        }
        return cache.emplace(key, std::move(e)).first->second;
    }

    const RTensor& r_tensor(const std::array<real, 4>& al, const std::array<std::size_t, 4>& pidx)
    {
        auto it = rcache_.find(pidx);
        if (it != rcache_.end()) return it->second;
        const auto& A = shells_[0].O;
        const auto& B = shells_[1].O;
        const auto& C = shells_[2].O;
        const auto& D = shells_[3].O;
        const real p = al[0] + al[1];
        const real q = al[2] + al[3];
        std::array<real, 3> PQ;
        for (int x = 0; x < 3; ++x) {
            const auto xs = static_cast<std::size_t>(x);
            PQ[xs] = (al[0] * A[xs] + al[1] * B[xs]) / p - (al[2] * C[xs] + al[3] * D[xs]) / q;
        }
        int L = max_deriv_;
        for (const auto& s : shells_) L += s.l;
        RTensor R;
        R.build(L, p * q / (p + q), PQ[0], PQ[1], PQ[2], &core_);
        return rcache_.emplace(pidx, std::move(R)).first->second;
    }

    real primitive(const std::array<std::array<int, 3>, 4>& pw, const std::array<real, 4>& al,
                   const std::array<std::size_t, 4>& pidx)
    {
        const PairE& Eab = pair_e(0, pidx[0], pidx[1]);
        const PairE& Ecd = pair_e(2, pidx[2], pidx[3]);
        const RTensor& R = r_tensor(al, pidx);
        const real p = al[0] + al[1];
        const real q = al[2] + al[3];
        real sum = 0;
        const int tx = pw[0][0] + pw[1][0], ty = pw[0][1] + pw[1][1], tz = pw[0][2] + pw[1][2];
        const int sx = pw[2][0] + pw[3][0], sy = pw[2][1] + pw[3][1], sz = pw[2][2] + pw[3][2];
        for (int t = 0; t <= tx; ++t)
        for (int u = 0; u <= ty; ++u)
        for (int v = 0; v <= tz; ++v) {
            const real eab = Eab[0].get(pw[0][0], pw[1][0], t) * Eab[1].get(pw[0][1], pw[1][1], u) *
                             Eab[2].get(pw[0][2], pw[1][2], v);
            if (eab == 0) continue;
            for (int t2 = 0; t2 <= sx; ++t2)
            for (int u2 = 0; u2 <= sy; ++u2)
            for (int v2 = 0; v2 <= sz; ++v2) {
                const real ecd = Ecd[0].get(pw[2][0], pw[3][0], t2) *
                                 Ecd[1].get(pw[2][1], pw[3][1], u2) *
                                 Ecd[2].get(pw[2][2], pw[3][2], v2);
                if (ecd == 0) continue;
                const real sign = ((t2 + u2 + v2) % 2 == 0) ? 1 : -1;
                sum += eab * sign * ecd * R.get(t + t2, u + u2, v + v2);
            }
        }
        const real pi = acosq(real(-1));
        return 2 * powq(pi, real(2.5)) / (p * q * sqrtq(p + q)) * sum;
    }

    std::array<Shell, 4> shells_;
    std::array<bool, 4> unit_;
    int max_deriv_ = 0;
    CoreFn core_;
    std::map<std::pair<std::size_t, std::size_t>, PairE> ebra_, eket_;
    std::map<std::array<std::size_t, 4>, RTensor> rcache_;
};

}  // namespace ref
