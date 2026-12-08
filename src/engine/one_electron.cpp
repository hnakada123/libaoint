// SPDX-License-Identifier: Apache-2.0

#include "one_electron.hpp"

#include "axis_transform.hpp"
#include "derivative_shift.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kMaxL = md_eri::kMaxAngularMomentum;
constexpr int kMaxCart = md_eri::kMaxCartesian;

constexpr int kRaised = 0;
constexpr int kLowered = 1;

constexpr int shifted_l(int l, int variant) noexcept
{
    return variant == kRaised ? l + 1 : l - 1;
}

// ---------------------------------------------------------------------------
// Real spherical multipole projection table (Perez-Jorda & Yang, 1996)
// ---------------------------------------------------------------------------

struct MultipoleTerm {
    int oper;
    int moment;
    double coef;
};

// Spherical multipole moments (libint2's Operator::sphemultipole): the
// real regular solid harmonics of Perez-Jorda and Yang (J. Chem. Phys.
// 104, 8003, 1996), which differ from Racah's normalization by
//   (-1)^|m| / sqrt((1 + delta_{m != 0}) (l+|m|)! (l-|m|)!).
// cart2pure_standard(l) gives them up to a single l-dependent scale fixed by
// the z^l coefficient of m = 0 (which is 1 in Racah's normalization).
const std::vector<MultipoleTerm>& spherical_multipole_terms()
{
    static const std::vector<MultipoleTerm> terms = [] {
        std::vector<MultipoleTerm> t;
        constexpr double factorial[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
        int oper = 0;
        int first_moment = 0;  // index of the first Cartesian moment of order l
        for (int l = 0; l <= md_1e::kMaxMultipoleOrder; ++l) {
            const int nc = ncart(l);
            const auto& C = cart2pure_standard(l);
            // z^l is the last Cartesian function; row l is m = 0
            const double racah = 1.0 / C[static_cast<std::size_t>(l * nc + nc - 1)];
            for (int m = -l; m <= l; ++m, ++oper) {
                const int am = m < 0 ? -m : m;
                const double norm = std::sqrt((m == 0 ? 1.0 : 2.0) * factorial[l + am] *
                                              factorial[l - am]);
                const double scale = (am % 2 == 0 ? 1.0 : -1.0) * racah / norm;
                for (int c = 0; c < nc; ++c) {
                    const double v = C[static_cast<std::size_t>((m + l) * nc + c)];
                    if (v != 0.0) t.push_back({oper, first_moment + c, scale * v});
                }
            }
            first_moment += nc;
        }
        return t;
    }();
    return terms;
}

// ---------------------------------------------------------------------------
// Shift-and-fold tables
// ---------------------------------------------------------------------------

// Centre derivatives of a contracted Cartesian shell (x^l-normalized engine
// convention): after scaling primitive coefficients into the shifted shell via
// make_derivative_shifted_shell(), every component of d/dA_axis is
//     scale_up * (component of the l+1 shell) + scale_down * (component of
//     the l-1 shell),
// where the components and scales depend only on (l, axis).  A ShiftMap
// holds one of the two terms: for each component of the source shell the
// component of the shifted shell it reads (-1: none) and the scale.
struct ShiftMap {
    bool present = false;
    std::array<int, kMaxCart> index{};
    std::array<double, kMaxCart> scale{};
};

struct ShiftTables {
    // first[l][axis][variant]: d/dA_axis of a shell of angular momentum l
    ShiftMap first[kMaxL][3][2];
    // second[l][i][j][v1][v2]: d2/dA_i dA_j, first shift v1 then v2
    ShiftMap second[kMaxL - 1][3][3][2][2];
};

ShiftMap make_shift_map(const DerivativeShiftMap& term, int nsource)
{
    ShiftMap map;
    map.index.fill(-1);
    map.scale.fill(0.0);
    if (!term.present) return map;
    for (int s = 0; s < nsource; ++s) {
        const auto k = static_cast<std::size_t>(s);
        map.index[k] = term.shifted_by_source[k];
        map.scale[k] = term.scale_by_source[k];
        if (map.index[k] >= 0) map.present = true;
    }
    return map;
}

// The shift f1 of a shell with `nsource` components followed by the shift f2
// of the shifted shell.
ShiftMap compose(const ShiftMap& f1, const ShiftMap& f2, int nsource)
{
    ShiftMap map;
    map.index.fill(-1);
    map.scale.fill(0.0);
    if (!f1.present || !f2.present) return map;
    for (int s = 0; s < nsource; ++s) {
        const auto k = static_cast<std::size_t>(s);
        const int s1 = f1.index[k];
        if (s1 < 0) continue;
        const int s2 = f2.index[static_cast<std::size_t>(s1)];
        if (s2 < 0) continue;
        map.index[k] = s2;
        map.scale[k] = f1.scale[k] * f2.scale[static_cast<std::size_t>(s1)];
        map.present = true;
    }
    return map;
}

const ShiftTables& shift_tables()
{
    static const std::unique_ptr<const ShiftTables> tables = [] {
        auto t = std::make_unique<ShiftTables>();
        for (int l = 0; l < kMaxL; ++l) {
            for (int axis = 0; axis < 3; ++axis) {
                const auto& folded = derivative_shift_tables(l, axis);
                t->first[l][axis][kRaised] = make_shift_map(folded.raised, ncart(l));
                t->first[l][axis][kLowered] = make_shift_map(folded.lowered, ncart(l));
            }
        }
        const ShiftMap none = compose(ShiftMap{}, ShiftMap{}, 0);
        for (int l = 0; l < kMaxL - 1; ++l) {
            for (int v1 = 0; v1 < 2; ++v1) {
                const int l1 = shifted_l(l, v1);  // -1: an s shell cannot be lowered
                for (int v2 = 0; v2 < 2; ++v2) {
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            t->second[l][i][j][v1][v2] =
                                l1 < 0 ? none
                                       : compose(t->first[l][i][v1], t->first[l1][j][v2],
                                                 ncart(l));
                        }
                    }
                }
            }
        }
        return t;
    }();
    return *tables;
}

void require_valid_shell_l(int l)
{
    if (l < 0 || l > kMaxL) {
        throw std::invalid_argument(
            "one-electron angular momentum " + std::to_string(l) +
            " is outside [0, " + std::to_string(kMaxL) + "]");
    }
}

void require_shiftable(int l, int deriv_order)
{
    require_valid_shell_l(l);
    if (l + deriv_order > kMaxL) {
        throw std::length_error(
            "one-electron derivative of order " + std::to_string(deriv_order) +
            " of angular momentum " + std::to_string(l) +
            " requires shells beyond the integral engine limit " +
            std::to_string(kMaxL));
    }
}

void require_multipole_order(int order)
{
    if (order < 0 || order > md_1e::kMaxMultipoleOrder) {
        throw std::invalid_argument(
            "multipole order " + std::to_string(order) +
            " is outside [0, " + std::to_string(md_1e::kMaxMultipoleOrder) + "]");
    }
}

// dst[ia * nb + ib] += sa * sb * src[ja * nb_src + jb], where (ja, sa) is
// the image of component ia under map_a and (jb, sb) that of ib under map_b;
// a null map leaves the component unchanged.
void fold(
    const double* src, int nb_src,
    const ShiftMap* map_a, const ShiftMap* map_b,
    int na, int nb, double* dst)
{
    for (int ia = 0; ia < na; ++ia) {
        int ja = ia;
        double sa = 1.0;
        if (map_a != nullptr) {
            ja = map_a->index[static_cast<std::size_t>(ia)];
            if (ja < 0) continue;
            sa = map_a->scale[static_cast<std::size_t>(ia)];
        }
        const double* row = src + static_cast<std::size_t>(ja) * nb_src;
        double* out = dst + static_cast<std::size_t>(ia) * nb;
        if (map_b != nullptr) {
            for (int ib = 0; ib < nb; ++ib) {
                const int jb = map_b->index[static_cast<std::size_t>(ib)];
                if (jb < 0) continue;
                out[ib] += sa * map_b->scale[static_cast<std::size_t>(ib)] * row[jb];
            }
        } else {
            for (int ib = 0; ib < nb; ++ib) out[ib] += sa * row[ib];
        }
    }
}

inline void add_scaled(double* dst, const double* src, std::size_t n, double factor)
{
    for (std::size_t k = 0; k < n; ++k) dst[k] += factor * src[k];
}

// Adds to dst the part of d2/dX_i dX_j (both derivatives on centre X, a
// shell of angular momentum l) that comes from the integrals `src` over the
// shell shifted by `delta` = +2, 0 or -2.  Returns false if there is none.
bool fold_second(
    const ShiftTables& T, int X, int l, int delta, int i, int j,
    const double* src, int nb_src, int na, int nb, double* dst)
{
    bool any = false;
    for (int v1 = 0; v1 < 2; ++v1) {
        for (int v2 = 0; v2 < 2; ++v2) {
            if (shifted_l(shifted_l(l, v1), v2) != l + delta) continue;
            const ShiftMap& map = T.second[l][i][j][v1][v2];
            if (!map.present) continue;
            fold(src, nb_src, X == 0 ? &map : nullptr, X == 0 ? nullptr : &map,
                 na, nb, dst);
            any = true;
        }
    }
    return any;
}

struct PairScratch {
    md_eri::Shell wa;
    md_eri::Shell wb;
    std::vector<double> shifted;
    std::vector<double> tmp;
    std::vector<double> cart;
    std::vector<double> sphe;
};

PairScratch& pair_scratch()
{
    static thread_local PairScratch scratch;
    return scratch;
}

void evaluate(
    OneBodyOperator oper, const md_eri::Shell& a, const md_eri::Shell& b, double* out)
{
    if (oper == OneBodyOperator::overlap) {
        md_1e::compute_overlap(a, b, out);
    } else {
        md_1e::compute_kinetic(a, b, out);
    }
}

// ---------------------------------------------------------------------------
// Overlap and kinetic energy
// ---------------------------------------------------------------------------

// The centre with the lower l is differentiated; its raised shells are the
// cheaper ones.
inline int differentiated_center(const md_eri::Shell& a, const md_eri::Shell& b) noexcept
{
    return a.l <= b.l ? 0 : 1;
}

void compute_pair_deriv1(
    OneBodyOperator oper, const md_eri::Shell& a, const md_eri::Shell& b, double* out)
{
    require_valid_shell_l(a.l);
    require_valid_shell_l(b.l);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const int X = differentiated_center(a, b);
    const md_eri::Shell& sx = X == 0 ? a : b;
    require_shiftable(sx.l, 1);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    md_eri::Shell& w = scr.wa;

    double* dX = out + static_cast<std::size_t>(3 * X) * set;
    double* dY = out + static_cast<std::size_t>(3 * (1 - X)) * set;
    std::fill(dX, dX + 3 * set, 0.0);

    for (int v = 0; v < 2; ++v) {
        if (v == kLowered && sx.l == 0) continue;
        make_derivative_shifted_shell(sx, 1, shifted_l(sx.l, v), w);
        const int nw = ncart(w.l);
        const int nb_src = X == 0 ? nb : nw;
        scr.shifted.resize(static_cast<std::size_t>(X == 0 ? nw : na) * nb_src);
        evaluate(oper, X == 0 ? w : a, X == 0 ? b : w, scr.shifted.data());
        for (int axis = 0; axis < 3; ++axis) {
            const ShiftMap& map = T.first[sx.l][axis][v];
            if (!map.present) continue;
            fold(scr.shifted.data(), nb_src,
                 X == 0 ? &map : nullptr, X == 0 ? nullptr : &map,
                 na, nb, dX + static_cast<std::size_t>(axis) * set);
        }
    }

    // translational invariance
    for (std::size_t k = 0; k < 3 * set; ++k) dY[k] = -dX[k];
}

void compute_pair_deriv2(
    OneBodyOperator oper, const md_eri::Shell& a, const md_eri::Shell& b, double* out)
{
    require_valid_shell_l(a.l);
    require_valid_shell_l(b.l);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const int X = differentiated_center(a, b);
    const md_eri::Shell& sx = X == 0 ? a : b;
    const int l = sx.l;
    require_shiftable(l, 2);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    md_eri::Shell& w = scr.wa;

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
    };

    // H_XX(i, j), i <= j, accumulated in the (A_i, A_j) sets
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* dst = shell_set(i, j);
            std::fill(dst, dst + set, 0.0);
        }
    }
    // two shifts change l by +2, 0 or -2
    for (int delta = 2; delta >= -2; delta -= 2) {
        if (l + delta < 0) continue;
        make_derivative_shifted_shell(sx, 2, l + delta, w);
        const int nw = ncart(w.l);
        const int nb_src = X == 0 ? nb : nw;
        scr.shifted.resize(static_cast<std::size_t>(X == 0 ? nw : na) * nb_src);
        evaluate(oper, X == 0 ? w : a, X == 0 ? b : w, scr.shifted.data());
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                fold_second(T, X, l, delta, i, j, scr.shifted.data(), nb_src,
                            na, nb, shell_set(i, j));
            }
        }
    }

    // translational invariance: H_AB = -H_XX, H_AA = H_BB = H_XX
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double* src = shell_set(std::min(i, j), std::max(i, j));
            double* dst = shell_set(i, 3 + j);
            for (std::size_t k = 0; k < set; ++k) dst[k] = -src[k];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            std::copy(shell_set(i, j), shell_set(i, j) + set, shell_set(3 + i, 3 + j));
        }
    }
}

// ---------------------------------------------------------------------------
// Multipole moments
// ---------------------------------------------------------------------------

// The moments are fixed in space, so both centres are differentiated.  Output
// set d * nmom + m: moment m of derivative d.

void compute_multipole_deriv1(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const std::array<double, 3>& origin, int order, double* out)
{
    require_multipole_order(order);
    require_shiftable(a.l, 1);
    require_shiftable(b.l, 1);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto nmom = static_cast<std::size_t>(md_1e::num_multipoles(order));

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    std::fill(out, out + 6 * nmom * set, 0.0);

    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        md_eri::Shell& w = scr.wa;

        for (int v = 0; v < 2; ++v) {
            if (v == kLowered && sx.l == 0) continue;
            make_derivative_shifted_shell(sx, 1, shifted_l(sx.l, v), w);
            const int nw = ncart(w.l);
            const int nb_src = X == 0 ? nb : nw;
            const std::size_t block = static_cast<std::size_t>(X == 0 ? nw : na) * nb_src;
            scr.shifted.resize(nmom * block);
            md_1e::compute_multipoles(X == 0 ? w : a, X == 0 ? b : w, origin, order,
                                      scr.shifted.data(), block);
            for (int axis = 0; axis < 3; ++axis) {
                const ShiftMap& map = T.first[sx.l][axis][v];
                if (!map.present) continue;
                double* dst = out + static_cast<std::size_t>(3 * X + axis) * nmom * set;
                for (std::size_t m = 0; m < nmom; ++m) {
                    fold(scr.shifted.data() + m * block, nb_src,
                         X == 0 ? &map : nullptr, X == 0 ? nullptr : &map,
                         na, nb, dst + m * set);
                }
            }
        }
    }
}

void compute_multipole_deriv2(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const std::array<double, 3>& origin, int order, double* out)
{
    require_multipole_order(order);
    require_shiftable(a.l, 2);
    require_shiftable(b.l, 2);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto nmom = static_cast<std::size_t>(md_1e::num_multipoles(order));

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    std::fill(out, out + 21 * nmom * set, 0.0);

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * nmom * set;
    };

    // both shifts on the same centre
    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        const int l = sx.l;
        md_eri::Shell& w = scr.wa;

        for (int delta = 2; delta >= -2; delta -= 2) {
            if (l + delta < 0) continue;
            make_derivative_shifted_shell(sx, 2, l + delta, w);
            const int nw = ncart(w.l);
            const int nb_src = X == 0 ? nb : nw;
            const std::size_t block = static_cast<std::size_t>(X == 0 ? nw : na) * nb_src;
            scr.shifted.resize(nmom * block);
            md_1e::compute_multipoles(X == 0 ? w : a, X == 0 ? b : w, origin, order,
                                      scr.shifted.data(), block);
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    double* dst = shell_set(3 * X + i, 3 * X + j);
                    for (std::size_t m = 0; m < nmom; ++m) {
                        fold_second(T, X, l, delta, i, j, scr.shifted.data() + m * block,
                                    nb_src, na, nb, dst + m * set);
                    }
                }
            }
        }
    }

    // one shift on each centre
    md_eri::Shell& wa = scr.wa;
    md_eri::Shell& wb = scr.wb;
    for (int va = 0; va < 2; ++va) {
        if (va == kLowered && a.l == 0) continue;
        make_derivative_shifted_shell(a, 1, shifted_l(a.l, va), wa);
        for (int vb = 0; vb < 2; ++vb) {
            if (vb == kLowered && b.l == 0) continue;
            make_derivative_shifted_shell(b, 1, shifted_l(b.l, vb), wb);
            const int nwb = ncart(wb.l);
            const std::size_t block = static_cast<std::size_t>(ncart(wa.l)) * nwb;
            scr.shifted.resize(nmom * block);
            md_1e::compute_multipoles(wa, wb, origin, order, scr.shifted.data(), block);
            for (int i = 0; i < 3; ++i) {
                const ShiftMap& map_a = T.first[a.l][i][va];
                if (!map_a.present) continue;
                for (int j = 0; j < 3; ++j) {
                    const ShiftMap& map_b = T.first[b.l][j][vb];
                    if (!map_b.present) continue;
                    double* dst = shell_set(i, 3 + j);
                    for (std::size_t m = 0; m < nmom; ++m) {
                        fold(scr.shifted.data() + m * block, nwb, &map_a, &map_b,
                             na, nb, dst + m * set);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// p.Vp and p x Vp
// ---------------------------------------------------------------------------

// With p = -i nabla and after one integration by parts,
//     <a| p_i V p_j |b> = <d a / d r_i | V | d b / d r_j> = t_ij,
// and since a Gaussian depends on r - A only, t_ij = d2 <a|V|b> / dA_i dB_j at
// fixed charges: one shift on each shell.  Because the shift coefficients are
// independent of the nuclear coordinates (A, B, C_c), geometrical derivatives
// of order 0, 1 and 2 of t_ij are obtained by folding the corresponding
// nuclear-attraction derivatives of the shifted shell pairs (wa, wb).
// The four components are
//     p.Vp = t_xx + t_yy + t_zz,   (p x Vp)_k = eps_kij t_ij.
void compute_opvop(
    int deriv_order,
    const md_eri::Shell& a, const md_eri::Shell& b,
    const PointCharge* charges, std::size_t ncharges, const Attenuation& pot, double* out)
{
    require_shiftable(a.l, 1 + deriv_order);
    require_shiftable(b.l, 1 + deriv_order);
    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t nderiv =
        deriv_order == 0 ? 1u
      : deriv_order == 1 ? (6u + 3u * ncharges)
                         : (21u + 24u * ncharges);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    scr.tmp.resize(set);
    double* tmp = scr.tmp.data();
    std::fill(out, out + nderiv * 4u * set, 0.0);

    md_eri::Shell& wa = scr.wa;
    md_eri::Shell& wb = scr.wb;
    for (int va = 0; va < 2; ++va) {
        if (va == kLowered && a.l == 0) continue;
        make_derivative_shifted_shell(a, 1, shifted_l(a.l, va), wa);
        for (int vb = 0; vb < 2; ++vb) {
            if (vb == kLowered && b.l == 0) continue;
            make_derivative_shifted_shell(b, 1, shifted_l(b.l, vb), wb);
            const int nwb = ncart(wb.l);
            const std::size_t block = static_cast<std::size_t>(ncart(wa.l)) * nwb;
            scr.shifted.resize(nderiv * block);
            if (deriv_order == 0) {
                md_1e::compute_nuclear_attraction_sum(wa, wb, charges, ncharges, pot,
                                                      scr.shifted.data());
            } else if (deriv_order == 1) {
                md_1e::compute_nuclear_deriv1_1pass(wa, wb, charges, ncharges, pot,
                                                    scr.shifted.data());
            } else {
                md_1e::compute_nuclear_deriv2_1pass(wa, wb, charges, ncharges, pot,
                                                    scr.shifted.data());
            }
            for (std::size_t d = 0; d < nderiv; ++d) {
                const double* src_d = scr.shifted.data() + d * block;
                double* dst_d = out + d * 4u * set;
                for (int i = 0; i < 3; ++i) {
                    const ShiftMap& map_a = T.first[a.l][i][va];
                    if (!map_a.present) continue;
                    for (int j = 0; j < 3; ++j) {
                        const ShiftMap& map_b = T.first[b.l][j][vb];
                        if (!map_b.present) continue;
                        if (i == j) {
                            fold(src_d, nwb, &map_a, &map_b, na, nb, dst_d);
                            continue;
                        }
                        // (i, j, k) cyclic: + t_ij in component k; anticyclic: -
                        const int k = 3 - i - j;
                        const double sign = (j - i + 3) % 3 == 1 ? 1.0 : -1.0;
                        std::fill(tmp, tmp + set, 0.0);
                        fold(src_d, nwb, &map_a, &map_b, na, nb, tmp);
                        add_scaled(dst_d + static_cast<std::size_t>(1 + k) * set, tmp, set, sign);
                    }
                }
            }
        }
    }
}

void compute_cartesian_pair_raw(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out)
{
    if (oper == OneBodyOperator::nuclear) {
        const PointCharge* charges = params.charges;
        const std::size_t ncharges = params.ncharges;
        switch (deriv_order) {
        case 0:
            md_1e::compute_nuclear_attraction_sum(a, b, charges, ncharges, params.potential,
                                                  out);
            break;
        case 1:
            require_shiftable(a.l, 1);
            require_shiftable(b.l, 1);
            md_1e::compute_nuclear_deriv1_1pass(a, b, charges, ncharges, params.potential, out);
            break;
        default:
            require_shiftable(a.l, 2);
            require_shiftable(b.l, 2);
            md_1e::compute_nuclear_deriv2_1pass(a, b, charges, ncharges, params.potential, out);
            break;
        }
        return;
    }
    if (oper == OneBodyOperator::multipole) {
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_multipole_order(params.multipole_order);
        const std::size_t set =
            static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
        switch (deriv_order) {
        case 0:
            md_1e::compute_multipoles(a, b, params.origin, params.multipole_order, out, set);
            break;
        case 1:
            compute_multipole_deriv1(a, b, params.origin, params.multipole_order, out);
            break;
        default:
            compute_multipole_deriv2(a, b, params.origin, params.multipole_order, out);
            break;
        }
        return;
    }
    if (oper == OneBodyOperator::opVop) {
        compute_opvop(deriv_order, a, b, params.charges, params.ncharges, params.potential, out);
        return;
    }
    switch (deriv_order) {
    case 0:
        evaluate(oper, a, b, out);
        break;
    case 1:
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_shiftable(std::min(a.l, b.l), 1);
        if (oper == OneBodyOperator::overlap) {
            md_1e::compute_overlap_deriv1(a, b, out);
        } else {
            md_1e::compute_kinetic_deriv1(a, b, out);
        }
        break;
    default:
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_shiftable(std::min(a.l, b.l), 2);
        if (oper == OneBodyOperator::overlap) {
            md_1e::compute_overlap_deriv2(a, b, out);
        } else {
            md_1e::compute_kinetic_deriv2(a, b, out);
        }
        break;
    }
}

}  // namespace

std::size_t one_body_pair_component_count(OneBodyOperator oper, const OneBodyParams& params)
{
    switch (oper) {
    case OneBodyOperator::multipole:
        require_multipole_order(params.multipole_order);
        return static_cast<std::size_t>(md_1e::num_multipoles(params.multipole_order));
    case OneBodyOperator::sphemultipole: {
        require_multipole_order(params.multipole_order);
        const auto d = static_cast<std::size_t>(params.multipole_order + 1);
        return d * d;
    }
    case OneBodyOperator::opVop:
        return 4;
    default:
        return 1;
    }
}

std::size_t one_body_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    const OneBodyParams& params)
{
    const std::size_t nc =
        (oper == OneBodyOperator::nuclear || oper == OneBodyOperator::opVop)
            ? params.ncharges
            : 0;
    const std::size_t n = one_body_pair_component_count(oper, params);
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    std::size_t factor = 1;
    switch (deriv_order) {
    case 0:
        factor = 1;
        break;
    case 1:
        if (nc > (kMaxSz - 6) / 3) {
            throw std::overflow_error("one_body_pair_set_count: charge count overflow");
        }
        factor = 6 + 3 * nc;
        break;
    case 2:
        if (nc > (kMaxSz - 21) / 24) {
            throw std::overflow_error("one_body_pair_set_count: charge count overflow");
        }
        factor = 21 + 24 * nc;
        break;
    default:
        throw std::invalid_argument("one-electron derivative order must be 0, 1 or 2");
    }
    if (n != 0 && factor > kMaxSz / n) {
        throw std::overflow_error("one_body_pair_set_count: set count overflow");
    }
    return n * factor;
}

void compute_one_body_pair(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out)
{
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::invalid_argument("one-electron derivative order must be 0, 1 or 2");
    }
    const bool a_id =
        a.l == 0 || params.axis_modes[0] == ShellAxisMode::uniform_cartesian ||
        (a.l == 1 && params.axis_modes[0] == ShellAxisMode::xl_cartesian);
    const bool b_id =
        b.l == 0 || params.axis_modes[1] == ShellAxisMode::uniform_cartesian ||
        (b.l == 1 && params.axis_modes[1] == ShellAxisMode::xl_cartesian);
    const bool direct_out = a_id && b_id && params.prescale == 1.0;

    if (oper != OneBodyOperator::sphemultipole && direct_out) {
        compute_cartesian_pair_raw(oper, deriv_order, a, b, params, out);
        return;
    }

    const std::size_t cart_size =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));

    // Fast stack-allocated path for s/p shell pairs (no PairScratch TLS or CSR transform).
    if (oper != OneBodyOperator::sphemultipole && a.l <= 1 && b.l <= 1) {
        const std::size_t nsets = one_body_pair_set_count(oper, deriv_order, params);
        const std::size_t total_cart = nsets * cart_size;
        alignas(64) double stk_buf[512];
        double* raw = stk_buf;
        if (total_cart > 512) [[unlikely]] {
            PairScratch& scr_sp = pair_scratch();
            scr_sp.cart.resize(total_cart);
            raw = scr_sp.cart.data();
        }
        compute_cartesian_pair_raw(oper, deriv_order, a, b, params, raw);

        auto p_perm = [](ShellAxisMode m) noexcept -> std::array<int, 3> {
            if (m == ShellAxisMode::pure_standard) return {1, 2, 0};  // (y, z, x)
            if (m == ShellAxisMode::pure_gaussian) return {2, 0, 1};  // (z, x, y)
            return {0, 1, 2};
        };
        const auto pa = p_perm(params.axis_modes[0]);
        const auto pb = p_perm(params.axis_modes[1]);
        const int da = (a.l == 0) ? 1 : 3;
        const int db = (b.l == 0) ? 1 : 3;
        const double sc = params.prescale;
        if (a_id && b_id) {
            for (std::size_t k = 0; k < total_cart; ++k) out[k] = sc * raw[k];
            return;
        }
        for (std::size_t s = 0; s < nsets; ++s) {
            const double* src_s = raw + s * cart_size;
            double* dst_s = out + s * out_size;
            for (int i = 0; i < da; ++i) {
                const int si = (a.l == 0) ? 0 : pa[static_cast<std::size_t>(i)];
                for (int j = 0; j < db; ++j) {
                    const int sj = (b.l == 0) ? 0 : pb[static_cast<std::size_t>(j)];
                    dst_s[i * db + j] = sc * src_s[si * db + sj];
                }
            }
        }
        return;
    }

    PairScratch& scr = pair_scratch();

    if (oper == OneBodyOperator::sphemultipole) {
        const std::size_t ncart_comp =
            one_body_pair_component_count(OneBodyOperator::multipole, params);
        const std::size_t ncart_sets =
            one_body_pair_set_count(OneBodyOperator::multipole, deriv_order, params);
        const std::size_t nsphe_comp = one_body_pair_component_count(oper, params);
        const std::size_t nderiv = ncart_sets / ncart_comp;
        const std::size_t nout_sets = nderiv * nsphe_comp;

        scr.cart.resize(ncart_sets * cart_size);
        compute_cartesian_pair_raw(
            OneBodyOperator::multipole, deriv_order, a, b, params, scr.cart.data());

        double* sphe_buf = out;
        if (!direct_out) {
            scr.sphe.resize(nout_sets * cart_size);
            sphe_buf = scr.sphe.data();
        }
        std::fill_n(sphe_buf, nout_sets * cart_size, 0.0);
        for (std::size_t d = 0; d < nderiv; ++d) {
            const double* src = scr.cart.data() + d * ncart_comp * cart_size;
            double* dst = sphe_buf + d * nsphe_comp * cart_size;
            for (const MultipoleTerm& term : spherical_multipole_terms()) {
                if (term.oper >= static_cast<int>(nsphe_comp)) break;
                const double* s = src + static_cast<std::size_t>(term.moment) * cart_size;
                double* t = dst + static_cast<std::size_t>(term.oper) * cart_size;
                for (std::size_t i = 0; i < cart_size; ++i) t[i] += term.coef * s[i];
            }
        }
        if (direct_out) return;
        constexpr std::size_t kBatchLimit = 32768;
        for (std::size_t t0 = 0; t0 < nout_sets; t0 += kBatchLimit) {
            const int batch = static_cast<int>(std::min(kBatchLimit, nout_sets - t0));
            transform_uniform_cart_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1], batch, params.prescale,
                sphe_buf + t0 * cart_size, out + t0 * out_size);
        }
        return;
    }

    const std::size_t nsets = one_body_pair_set_count(oper, deriv_order, params);
    const std::size_t total_cart = nsets * cart_size;
    alignas(64) double stk_cart[2048];
    double* cart_ptr = stk_cart;
    if (total_cart > 2048) {
        scr.cart.resize(total_cart);
        cart_ptr = scr.cart.data();
    }
    compute_cartesian_pair_raw(oper, deriv_order, a, b, params, cart_ptr);
    constexpr std::size_t kBatchLimit = 32768;
    for (std::size_t t0 = 0; t0 < nsets; t0 += kBatchLimit) {
        const int batch = static_cast<int>(std::min(kBatchLimit, nsets - t0));
        transform_uniform_cart_pair_batch_to_modes(
            a.l, b.l, params.axis_modes[0], params.axis_modes[1], batch, params.prescale,
            cart_ptr + t0 * cart_size, out + t0 * out_size);
    }
}

std::size_t grid_potential_deriv_set_count(int deriv_order)
{
    switch (deriv_order) {
    case 0: return 1;
    case 1: return 9;
    case 2: return 45;
    default:
        throw std::invalid_argument("grid potential derivative order must be 0, 1 or 2");
    }
}

void compute_grid_potential_pair(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const GridPotentialParams& params,
    double* out)
{
    const std::size_t nsets = grid_potential_deriv_set_count(deriv_order);
    require_shiftable(a.l, deriv_order);
    require_shiftable(b.l, deriv_order);
    if (ngrids == 0) return;

    const bool direct_out =
        params.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        params.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        params.prescale == 1.0;

    if (direct_out) {
        md_1e::compute_grid_potential(a, b, deriv_order, grids, ngrids, params.potential, out);
        return;
    }

    const std::size_t cart_size =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));

    PairScratch& scr = pair_scratch();
    constexpr std::size_t kChunk = 64;
    for (std::size_t g0 = 0; g0 < ngrids; g0 += kChunk) {
        const std::size_t chunk_n = std::min(kChunk, ngrids - g0);
        scr.cart.resize(nsets * chunk_n * cart_size);
        md_1e::compute_grid_potential(
            a, b, deriv_order, grids + g0, chunk_n, params.potential, scr.cart.data());
        for (std::size_t d = 0; d < nsets; ++d) {
            const double* src = scr.cart.data() + d * chunk_n * cart_size;
            double* dst = out + (d * ngrids + g0) * out_size;
            transform_uniform_cart_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1],
                static_cast<int>(chunk_n), params.prescale, src, dst);
        }
    }
}

}  // namespace libaoint::engine
