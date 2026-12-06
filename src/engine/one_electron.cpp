// SPDX-License-Identifier: Apache-2.0

#include "one_electron.hpp"

#include "derivative_shift.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gtoint::engine {

namespace {

constexpr int kMaxL = md_eri::kMaxAngularMomentum;
constexpr int kMaxCart = md_eri::kMaxCartesian;

constexpr int kRaised = 0;
constexpr int kLowered = 1;

constexpr int num_cart(int l) { return (l + 1) * (l + 2) / 2; }

constexpr int shifted_l(int l, int variant)
{
    return variant == kRaised ? l + 1 : l - 1;
}

// Row-major index of (p, q), p <= q, in the upper triangle of an n x n matrix.
constexpr int tri(int n, int p, int q)
{
    return p * n - p * (p - 1) / 2 + (q - p);
}

// ---------------------------------------------------------------------------
// Shift-and-fold tables
// ---------------------------------------------------------------------------

// Centre derivatives of a contracted Cartesian shell (engine normalization):
// with the primitive coefficients multiplied by sqrt(exponent) once per
// derivative, every component of d/dA_axis is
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

ShiftMap make_shift_map(const DerivativeFoldedShiftTerm& term, int nsource)
{
    ShiftMap map;
    map.index.fill(-1);
    map.scale.fill(0.0);
    if (!term.present) return map;
    for (int s = 0; s < nsource; ++s) {
        const auto k = static_cast<std::size_t>(s);
        map.index[k] = term.shifted_by_source_table[k];
        map.scale[k] = term.scale_by_source_table[k];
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
            md_eri::Shell shell;
            shell.l = l;
            for (int axis = 0; axis < 3; ++axis) {
                const auto folded = make_folded_derivative_shift_source(shell, axis);
                t->first[l][axis][kRaised] = make_shift_map(folded.raised, num_cart(l));
                t->first[l][axis][kLowered] = make_shift_map(folded.lowered, num_cart(l));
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
                                                 num_cart(l));
                        }
                    }
                }
            }
        }
        return t;
    }();
    return *tables;
}

void require_shiftable(int l, int deriv_order)
{
    if (l + deriv_order > kMaxL) {
        throw std::length_error(
            "one-electron derivative of order " + std::to_string(deriv_order) +
            " of angular momentum " + std::to_string(l) +
            " requires shells beyond the integral engine limit " +
            std::to_string(kMaxL));
    }
}

// Copy of `shell` (whose coefficients already carry N(alpha, l, 0, 0))
// shifted to angular momentum `new_l` for `order` (1 or 2) centre derivatives,
// carrying N(alpha, new_l, 0, 0) * alpha^(order/2).
void make_shifted_1e_shell(const md_eri::Shell& shell, int order, int new_l, md_eri::Shell& out)
{
    const int l = shell.l;
    out.l = new_l;
    out.center = shell.center;
    out.is_sp = false;
    out.primitives.resize(shell.primitives.size());
    if (order == 1) {
        if (new_l == l + 1) {
            const double fac = 2.0 / std::sqrt(static_cast<double>(2 * l + 1));
            for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
                const double a = shell.primitives[p].exponent;
                out.primitives[p] = {a, shell.primitives[p].coefficient * (fac * a)};
            }
        } else {
            const double fac = 0.5 * std::sqrt(static_cast<double>(2 * l - 1));
            for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
                const double a = shell.primitives[p].exponent;
                out.primitives[p] = {a, shell.primitives[p].coefficient * fac};
            }
        }
        return;
    }
    // order == 2: new_l is l + 2, l, or l - 2
    if (new_l == l + 2) {
        const double fac = 4.0 / std::sqrt(static_cast<double>((2 * l + 1) * (2 * l + 3)));
        for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
            const double a = shell.primitives[p].exponent;
            out.primitives[p] = {a, shell.primitives[p].coefficient * (fac * a * a)};
        }
    } else if (new_l == l) {
        for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
            const double a = shell.primitives[p].exponent;
            out.primitives[p] = {a, shell.primitives[p].coefficient * a};
        }
    } else {
        const double fac = 0.25 * std::sqrt(static_cast<double>((2 * l - 3) * (2 * l - 1)));
        for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
            const double a = shell.primitives[p].exponent;
            out.primitives[p] = {a, shell.primitives[p].coefficient * fac};
        }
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
inline int differentiated_center(const md_eri::Shell& a, const md_eri::Shell& b)
{
    return a.l <= b.l ? 0 : 1;
}

void compute_pair_deriv1(
    OneBodyOperator oper, const md_eri::Shell& a, const md_eri::Shell& b, double* out)
{
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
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
        make_shifted_1e_shell(sx, 1, shifted_l(sx.l, v), w);
        const int nw = num_cart(w.l);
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
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const int X = differentiated_center(a, b);
    const md_eri::Shell& sx = X == 0 ? a : b;
    const int l = sx.l;
    require_shiftable(l, 2);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    md_eri::Shell& w = scr.wa;

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri(6, p, q)) * set;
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
        make_shifted_1e_shell(sx, 2, l + delta, w);
        const int nw = num_cart(w.l);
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
// Nuclear attraction
// ---------------------------------------------------------------------------

void compute_nuclear_deriv1(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const PointCharge* charges, std::size_t ncharges, const Attenuation& pot, double* out)
{
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    require_shiftable(std::max(a.l, b.l), 1);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    scr.tmp.resize(set);
    double* tmp = scr.tmp.data();

    std::fill(out, out + (6 + 3 * ncharges) * set, 0.0);

    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        md_eri::Shell& w = scr.wa;
        double* dX = out + static_cast<std::size_t>(3 * X) * set;

        for (int v = 0; v < 2; ++v) {
            if (v == kLowered && sx.l == 0) continue;
            make_shifted_1e_shell(sx, 1, shifted_l(sx.l, v), w);
            const int nw = num_cart(w.l);
            const int nb_src = X == 0 ? nb : nw;
            const std::size_t block = static_cast<std::size_t>(X == 0 ? nw : na) * nb_src;
            scr.shifted.resize(ncharges * block);
            md_1e::compute_nuclear_attraction_many(
                X == 0 ? w : a, X == 0 ? b : w, charges, ncharges, pot,
                scr.shifted.data(), block);

            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* src = scr.shifted.data() + c * block;
                double* dC = out + (6 + 3 * c) * set;
                for (int axis = 0; axis < 3; ++axis) {
                    const ShiftMap& map = T.first[sx.l][axis][v];
                    if (!map.present) continue;
                    std::fill(tmp, tmp + set, 0.0);
                    fold(src, nb_src,
                         X == 0 ? &map : nullptr, X == 0 ? nullptr : &map,
                         na, nb, tmp);
                    add_scaled(dX + static_cast<std::size_t>(axis) * set, tmp, set, 1.0);
                    // d/dC = -(d/dA + d/dB) for the contribution of charge c
                    add_scaled(dC + static_cast<std::size_t>(axis) * set, tmp, set, -1.0);
                }
            }
        }
    }
}

void compute_nuclear_deriv2(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const PointCharge* charges, std::size_t ncharges, const Attenuation& pot, double* out)
{
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    require_shiftable(std::max(a.l, b.l), 2);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    scr.tmp.resize(set);
    double* tmp = scr.tmp.data();

    std::fill(out, out + (21 + 24 * ncharges) * set, 0.0);

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri(6, p, q)) * set;
    };
    auto charge_set = [&](std::size_t c, int k) {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set;
    };

    // With V_c the contribution of charge c and XY_c(i, j) = d2 V_c / dX_i dY_j
    // for the shell centres X, Y in {A, B}:
    //   d2 V / dX_i dY_j   = sum_c XY_c(i, j)
    //   d2 V / dX_i dC_j   = -(XA_c(i, j) + XB_c(i, j))
    //   d2 V / dC_i dC_j   = AA_c(i, j) + AB_c(i, j) + BA_c(i, j) + BB_c(i, j)

    // AA_c and BB_c: both shifts on the same centre
    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        const int l = sx.l;
        md_eri::Shell& w = scr.wa;

        for (int delta = 2; delta >= -2; delta -= 2) {
            if (l + delta < 0) continue;
            make_shifted_1e_shell(sx, 2, l + delta, w);
            const int nw = num_cart(w.l);
            const int nb_src = X == 0 ? nb : nw;
            const std::size_t block = static_cast<std::size_t>(X == 0 ? nw : na) * nb_src;
            scr.shifted.resize(ncharges * block);
            md_1e::compute_nuclear_attraction_many(
                X == 0 ? w : a, X == 0 ? b : w, charges, ncharges, pot,
                scr.shifted.data(), block);

            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* src = scr.shifted.data() + c * block;
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        std::fill(tmp, tmp + set, 0.0);
                        if (!fold_second(T, X, l, delta, i, j, src, nb_src, na, nb, tmp)) {
                            continue;
                        }
                        add_scaled(shell_set(3 * X + i, 3 * X + j), tmp, set, 1.0);
                        add_scaled(charge_set(c, 9 * X + 3 * i + j), tmp, set, -1.0);
                        if (i != j) {
                            add_scaled(charge_set(c, 9 * X + 3 * j + i), tmp, set, -1.0);
                        }
                        add_scaled(charge_set(c, 18 + tri(3, i, j)), tmp, set, 1.0);
                    }
                }
            }
        }
    }

    // AB_c: one shift on each centre
    md_eri::Shell& wa = scr.wa;
    md_eri::Shell& wb = scr.wb;
    for (int va = 0; va < 2; ++va) {
        if (va == kLowered && a.l == 0) continue;
        make_shifted_1e_shell(a, 1, shifted_l(a.l, va), wa);
        for (int vb = 0; vb < 2; ++vb) {
            if (vb == kLowered && b.l == 0) continue;
            make_shifted_1e_shell(b, 1, shifted_l(b.l, vb), wb);
            const int nwb = num_cart(wb.l);
            const std::size_t block = static_cast<std::size_t>(num_cart(wa.l)) * nwb;
            scr.shifted.resize(ncharges * block);
            md_1e::compute_nuclear_attraction_many(
                wa, wb, charges, ncharges, pot, scr.shifted.data(), block);

            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* src = scr.shifted.data() + c * block;
                for (int i = 0; i < 3; ++i) {
                    const ShiftMap& map_a = T.first[a.l][i][va];
                    if (!map_a.present) continue;
                    for (int j = 0; j < 3; ++j) {
                        const ShiftMap& map_b = T.first[b.l][j][vb];
                        if (!map_b.present) continue;
                        std::fill(tmp, tmp + set, 0.0);
                        fold(src, nwb, &map_a, &map_b, na, nb, tmp);
                        add_scaled(shell_set(i, 3 + j), tmp, set, 1.0);
                        add_scaled(charge_set(c, 3 * i + j), tmp, set, -1.0);
                        add_scaled(charge_set(c, 9 + 3 * j + i), tmp, set, -1.0);
                        add_scaled(charge_set(c, 18 + tri(3, std::min(i, j), std::max(i, j))),
                                   tmp, set, i == j ? 2.0 : 1.0);
                    }
                }
            }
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
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto nmom = static_cast<std::size_t>(md_1e::num_multipoles(order));
    require_shiftable(std::max(a.l, b.l), 1);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    std::fill(out, out + 6 * nmom * set, 0.0);

    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        md_eri::Shell& w = scr.wa;

        for (int v = 0; v < 2; ++v) {
            if (v == kLowered && sx.l == 0) continue;
            make_shifted_1e_shell(sx, 1, shifted_l(sx.l, v), w);
            const int nw = num_cart(w.l);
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
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto nmom = static_cast<std::size_t>(md_1e::num_multipoles(order));
    require_shiftable(std::max(a.l, b.l), 2);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    std::fill(out, out + 21 * nmom * set, 0.0);

    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri(6, p, q)) * nmom * set;
    };

    // both shifts on the same centre
    for (int X = 0; X < 2; ++X) {
        const md_eri::Shell& sx = X == 0 ? a : b;
        const int l = sx.l;
        md_eri::Shell& w = scr.wa;

        for (int delta = 2; delta >= -2; delta -= 2) {
            if (l + delta < 0) continue;
            make_shifted_1e_shell(sx, 2, l + delta, w);
            const int nw = num_cart(w.l);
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
        make_shifted_1e_shell(a, 1, shifted_l(a.l, va), wa);
        for (int vb = 0; vb < 2; ++vb) {
            if (vb == kLowered && b.l == 0) continue;
            make_shifted_1e_shell(b, 1, shifted_l(b.l, vb), wb);
            const int nwb = num_cart(wb.l);
            const std::size_t block = static_cast<std::size_t>(num_cart(wa.l)) * nwb;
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
// fixed charges: one shift on each shell.  The four components are
//     p.Vp = t_xx + t_yy + t_zz,   (p x Vp)_k = eps_kij t_ij.
void compute_opvop(
    const md_eri::Shell& a, const md_eri::Shell& b,
    const PointCharge* charges, std::size_t ncharges, const Attenuation& pot, double* out)
{
    const int na = num_cart(a.l);
    const int nb = num_cart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    require_shiftable(std::max(a.l, b.l), 1);

    const ShiftTables& T = shift_tables();
    PairScratch& scr = pair_scratch();
    scr.tmp.resize(set);
    double* tmp = scr.tmp.data();
    std::fill(out, out + 4 * set, 0.0);

    md_eri::Shell& wa = scr.wa;
    md_eri::Shell& wb = scr.wb;
    for (int va = 0; va < 2; ++va) {
        if (va == kLowered && a.l == 0) continue;
        make_shifted_1e_shell(a, 1, shifted_l(a.l, va), wa);
        for (int vb = 0; vb < 2; ++vb) {
            if (vb == kLowered && b.l == 0) continue;
            make_shifted_1e_shell(b, 1, shifted_l(b.l, vb), wb);
            const int nwb = num_cart(wb.l);
            scr.shifted.resize(static_cast<std::size_t>(num_cart(wa.l)) * nwb);
            md_1e::compute_nuclear_attraction_sum(wa, wb, charges, ncharges, pot,
                                                  scr.shifted.data());
            for (int i = 0; i < 3; ++i) {
                const ShiftMap& map_a = T.first[a.l][i][va];
                if (!map_a.present) continue;
                for (int j = 0; j < 3; ++j) {
                    const ShiftMap& map_b = T.first[b.l][j][vb];
                    if (!map_b.present) continue;
                    if (i == j) {
                        fold(scr.shifted.data(), nwb, &map_a, &map_b, na, nb, out);
                        continue;
                    }
                    // (i, j, k) cyclic: + t_ij in component k; anticyclic: -
                    const int k = 3 - i - j;
                    const double sign = (j - i + 3) % 3 == 1 ? 1.0 : -1.0;
                    std::fill(tmp, tmp + set, 0.0);
                    fold(scr.shifted.data(), nwb, &map_a, &map_b, na, nb, tmp);
                    add_scaled(out + static_cast<std::size_t>(1 + k) * set, tmp, set, sign);
                }
            }
        }
    }
}

}  // namespace

std::size_t cartesian_pair_component_count(OneBodyOperator oper, const OneBodyParams& params)
{
    switch (oper) {
    case OneBodyOperator::multipole:
        return static_cast<std::size_t>(md_1e::num_multipoles(params.multipole_order));
    case OneBodyOperator::opVop:
        return 4;
    default:
        return 1;
    }
}

std::size_t cartesian_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    const OneBodyParams& params)
{
    const std::size_t nc = oper == OneBodyOperator::nuclear ? params.ncharges : 0;
    const std::size_t n = cartesian_pair_component_count(oper, params);
    switch (deriv_order) {
    case 0: return n;
    case 1: return n * (6 + 3 * nc);
    case 2: return n * (21 + 24 * nc);
    default: break;
    }
    throw std::invalid_argument("one-electron derivative order must be 0, 1 or 2");
}

void compute_cartesian_pair(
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
    if (oper == OneBodyOperator::nuclear) {
        const PointCharge* charges = params.charges;
        const std::size_t ncharges = params.ncharges;
        switch (deriv_order) {
        case 0:
            md_1e::compute_nuclear_attraction_sum(a, b, charges, ncharges, params.potential,
                                                  out);
            break;
        case 1:
            require_shiftable(std::max(a.l, b.l), 1);
            md_1e::compute_nuclear_deriv1_1pass(a, b, charges, ncharges, params.potential, out);
            break;
        default:
            require_shiftable(std::max(a.l, b.l), 2);
            md_1e::compute_nuclear_deriv2_1pass(a, b, charges, ncharges, params.potential, out);
            break;
        }
        return;
    }
    if (oper == OneBodyOperator::multipole) {
        const std::size_t set =
            static_cast<std::size_t>(num_cart(a.l)) * static_cast<std::size_t>(num_cart(b.l));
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
        if (deriv_order != 0) {
            throw std::invalid_argument("derivatives of the opVop integrals are not available");
        }
        compute_opvop(a, b, params.charges, params.ncharges, params.potential, out);
        return;
    }
    switch (deriv_order) {
    case 0:
        evaluate(oper, a, b, out);
        break;
    case 1:
        compute_pair_deriv1(oper, a, b, out);
        break;
    default:
        compute_pair_deriv2(oper, a, b, out);
        break;
    }
}

}  // namespace gtoint::engine
