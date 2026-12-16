// SPDX-License-Identifier: Apache-2.0
//
// Shared molecule/basis loaders, operator translators, stratified shell-tuple
// samplers, and __float128 Cartesian-to-solid-harmonic reference helpers for
// `accuracy_q128.cpp` and `accuracy_cause.cpp`.

#pragma once

#include <libaoint.hpp>
#include <libaoint/solidharmonics.h>

#include "reference_1e.hpp"
#include "reference_eri.hpp"
#include "reference_kernels.hpp"

#include <quadmath.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace accuracy_bench {

using real = ref::real;
using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Molecules (Angstrom) & basis loading
// ---------------------------------------------------------------------------

inline std::string molecule_xyz(const std::string& name)
{
    if (name == "water") {  // C2v
        return "3\nwater\n"
               "O  0.000000  0.000000  0.117000\n"
               "H  0.000000  0.757000 -0.469000\n"
               "H  0.000000 -0.757000 -0.469000\n";
    }
    if (name == "benzene") {  // D6h, planar
        return "12\nbenzene\n"
               "C  0.000  1.396  0.000\nC  1.209  0.698  0.000\nC  1.209 -0.698  0.000\n"
               "C  0.000 -1.396  0.000\nC -1.209 -0.698  0.000\nC -1.209  0.698  0.000\n"
               "H  0.000  2.479  0.000\nH  2.147  1.240  0.000\nH  2.147 -1.240  0.000\n"
               "H  0.000 -2.479  0.000\nH -2.147 -1.240  0.000\nH -2.147  1.240  0.000\n";
    }
    if (name == "ethanol") {  // gauche, C1, in a general orientation
        return "9\ngauche-ethanol\n"
               "C  -0.054831  -0.578022  -0.708302\n"
               "C   0.391041   0.472385   0.283659\n"
               "O  -0.703403   1.006677   1.023491\n"
               "H  -1.101681   0.288974   1.525208\n"
               "H  -0.789816  -0.161257  -1.403240\n"
               "H   0.799450  -0.951899  -1.280365\n"
               "H  -0.519688  -1.421795  -0.189851\n"
               "H   1.107277   0.038964   0.992575\n"
               "H   0.871650   1.305973  -0.243176\n";
    }
    if (name == "ticl4") {  // Td, Ti-Cl 2.170
        return "5\nTiCl4\n"
               "Ti  0.000000  0.000000  0.000000\n"
               "Cl  1.252850  1.252850  1.252850\n"
               "Cl  1.252850 -1.252850 -1.252850\n"
               "Cl -1.252850  1.252850 -1.252850\n"
               "Cl -1.252850 -1.252850  1.252850\n";
    }
    throw std::invalid_argument("unknown molecule: " + name);
}

struct BasisData {
    std::string mol;
    std::string basis;
    std::vector<libaoint::Atom> atoms;
    libaoint::BasisSet bs;
    std::vector<int> atom_of;            // shell -> atom
    std::vector<std::vector<int>> near;  // atom -> atoms within 4.5 bohr (itself included)
    int max_l = 0;
    std::size_t max_nprim = 0;
};

inline int shell_l(const libaoint::Shell& s) { return s.contr[0].l; }

inline BasisData load_basis(const std::string& mol, const std::string& basis)
{
    BasisData b;
    b.mol = mol;
    b.basis = basis;
    std::istringstream is(molecule_xyz(mol));
    b.atoms = libaoint::read_dotxyz(is);
    b.bs = libaoint::BasisSet(basis, b.atoms, true);
    b.max_l = static_cast<int>(b.bs.max_l());
    b.max_nprim = b.bs.max_nprim();
    const auto s2a = b.bs.shell2atom(b.atoms);
    for (long a : s2a) b.atom_of.push_back(static_cast<int>(a));
    const std::size_t na = b.atoms.size();
    b.near.resize(na);
    for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < na; ++j) {
            const double dx = b.atoms[i].x - b.atoms[j].x;
            const double dy = b.atoms[i].y - b.atoms[j].y;
            const double dz = b.atoms[i].z - b.atoms[j].z;
            if (dx * dx + dy * dy + dz * dz <= 4.5 * 4.5) b.near[i].push_back(static_cast<int>(j));
        }
    }
    return b;
}

inline BasisData random_shells(int lmax, int per_l, std::uint64_t seed)
{
    BasisData b;
    b.mol = "random";
    b.basis = "random-shells";
    b.atoms.push_back(libaoint::Atom{1, 0.0, 0.0, 0.0});
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uexp(-1.2, 1.3);
    std::uniform_real_distribution<double> ucoef(0.2, 1.0);
    std::uniform_real_distribution<double> upos(-1.5, 1.5);
    std::uniform_int_distribution<int> unprim(1, 3);
    std::vector<libaoint::Shell> shells;
    for (int l = 0; l <= lmax; ++l) {
        for (int k = 0; k < per_l; ++k) {
            const bool pure = l >= 1 && (rng() & 1u);
            const int np = unprim(rng);
            libaoint::svector<double> alpha, coeff;
            for (int p = 0; p < np; ++p) {
                alpha.push_back(std::pow(10.0, uexp(rng)));
                coeff.push_back(ucoef(rng));
            }
            const std::array<double, 3> O{upos(rng), upos(rng), upos(rng)};
            shells.push_back(
                libaoint::Shell{alpha, {libaoint::Shell::Contraction{l, pure, coeff}}, O});
            b.atom_of.push_back(0);
        }
    }
    b.bs = libaoint::BasisSet(shells);
    b.near = {{0}};
    b.max_l = lmax;
    b.max_nprim = 3;
    return b;
}

// ---------------------------------------------------------------------------
// Operators & reference kernels
// ---------------------------------------------------------------------------

struct OpSpec {
    std::string name;
    libaoint::Operator oper = libaoint::Operator::coulomb;
    double number = 0;
    std::array<double, 3> triple{{0, 0, 0}};
    libaoint::ContractedGaussianGeminal gem;
};

inline libaoint::Engine make_engine(const OpSpec& op, std::size_t nprim, int max_l, int deriv,
                                    double prec, libaoint::BraKet bk,
                                    libaoint::ScreeningMethod method)
{
    using O = libaoint::Operator;
    switch (op.oper) {
    case O::erf_coulomb:
    case O::erfc_coulomb:
    case O::stg:
    case O::stg_x_coulomb:
        return libaoint::Engine(op.oper, nprim, max_l, deriv, prec, op.number, bk, method);
    case O::erfx_coulomb:
        return libaoint::Engine(op.oper, nprim, max_l, deriv, prec, op.triple, bk, method);
    case O::cgtg:
    case O::cgtg_x_coulomb:
    case O::delcgtg2:
        return libaoint::Engine(op.oper, nprim, max_l, deriv, prec, op.gem, bk, method);
    default:
        return libaoint::Engine(op.oper, nprim, max_l, deriv, prec,
                                libaoint::default_params(op.oper), bk, method);
    }
}

inline ref::Kernel reference_kernel(const OpSpec& op)
{
    using O = libaoint::Operator;
    using K = ref::KernelKind;
    ref::Kernel k;
    switch (op.oper) {
    case O::coulomb: break;
    case O::erf_coulomb: k.push_back({K::erf_coulomb, 1, op.number}); break;
    case O::erfc_coulomb:
        k.push_back({K::coulomb, 1, 0});
        k.push_back({K::erf_coulomb, -1, op.number});
        break;
    case O::erfx_coulomb:
        k.push_back({K::coulomb, op.triple[2], 0});
        k.push_back({K::erf_coulomb, real(op.triple[1]) - real(op.triple[2]), op.triple[0]});
        break;
    case O::cgtg:
        for (const auto& g : op.gem) k.push_back({K::gaussian, g.second, g.first});
        break;
    case O::cgtg_x_coulomb:
        for (const auto& g : op.gem) k.push_back({K::gaussian_coulomb, g.second, g.first});
        break;
    case O::delcgtg2:
        for (const auto& gi : op.gem) {
            for (const auto& gj : op.gem) {
                k.push_back({K::r2_gaussian,
                             4 * real(gi.first) * real(gj.first) * real(gi.second) * real(gj.second),
                             real(gi.first) + real(gj.first)});
            }
        }
        break;
    case O::delta: k.push_back({K::delta, 1, 0}); break;
    case O::r12: k.push_back({K::r12, 1, 0}); break;
    case O::stg: k.push_back({K::slater, 1, op.number}); break;
    case O::stg_x_coulomb: k.push_back({K::yukawa, 1, op.number}); break;
    default: throw std::logic_error("reference_kernel: not a two-body operator");
    }
    return k;
}

// ---------------------------------------------------------------------------
// Layout & Cartesian -> solid-harmonic reference helpers
// ---------------------------------------------------------------------------

inline std::vector<std::pair<int, int>> deriv_coords(int deriv, std::size_t t,
                                                     const std::vector<int>& centre_pos)
{
    const std::size_t ncoord = 3 * centre_pos.size();
    auto coord = [&](std::size_t P) {
        return std::make_pair(centre_pos[P / 3], static_cast<int>(P % 3));
    };
    if (deriv == 0) return {};
    if (deriv == 1) return {coord(t)};
    std::size_t P = 0;
    std::size_t rem = t;
    while (rem >= ncoord - P) {
        rem -= ncoord - P;
        ++P;
    }
    return {coord(P), coord(P + rem)};
}

inline std::vector<std::pair<int, double>> cart_terms(const libaoint::Shell& s, int f)
{
    const int l = shell_l(s);
    if (!s.contr[0].pure) return {{f, 1.0}};
    std::vector<std::pair<int, double>> terms;
    const int nc = (l + 1) * (l + 2) / 2;
    const auto& C = libaoint::detail::cart2pure(l);
    for (int c = 0; c < nc; ++c) {
        const double w = C[static_cast<std::size_t>(f * nc + c)];
        if (w != 0.0) terms.push_back({c, w});
    }
    return terms;
}

inline real reference_element(ref::Engine& re, const std::array<const libaoint::Shell*, 4>& sh,
                              const std::array<bool, 4>& unit, std::size_t idx,
                              const std::vector<std::pair<int, int>>& derivs)
{
    std::array<std::size_t, 4> n{};
    for (std::size_t p = 0; p < 4; ++p) n[p] = unit[p] ? 1 : sh[p]->size();
    std::array<int, 4> f{};
    f[3] = static_cast<int>(idx % n[3]);
    f[2] = static_cast<int>(idx / n[3] % n[2]);
    f[1] = static_cast<int>(idx / (n[3] * n[2]) % n[1]);
    f[0] = static_cast<int>(idx / (n[3] * n[2] * n[1]));
    std::array<std::vector<std::pair<int, double>>, 4> terms;
    for (std::size_t p = 0; p < 4; ++p) {
        if (unit[p]) {
            terms[p] = {{0, 1.0}};
        } else {
            terms[p] = cart_terms(*sh[p], f[p]);
        }
    }
    real sum = 0;
    for (const auto& a : terms[0])
        for (const auto& b : terms[1])
            for (const auto& c : terms[2])
                for (const auto& d : terms[3]) {
                    sum += real(a.second) * real(b.second) * real(c.second) * real(d.second) *
                           re.cart({a.first, b.first, c.first, d.first}, derivs);
                }
    return sum;
}

inline std::vector<std::vector<double>> copy_sets(const libaoint::Engine::target_ptr_vec& targets,
                                                  std::size_t n, bool* screened)
{
    std::vector<std::vector<double>> out;
    const bool scr = !targets.empty() && targets[0] == nullptr;
    if (screened != nullptr) *screened = scr;
    for (const double* p : targets) {
        if (scr || p == nullptr) {
            out.emplace_back(n, 0.0);
        } else {
            out.emplace_back(p, p + n);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Deterministic stratified sampling helpers
// ---------------------------------------------------------------------------

inline std::uint64_t mix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::vector<std::size_t> draw_distinct(std::size_t n, std::size_t k, std::mt19937_64& rng)
{
    std::vector<std::size_t> out;
    if (k >= n) {
        for (std::size_t i = 0; i < n; ++i) out.push_back(i);
        return out;
    }
    if (k * 4 >= n) {
        std::vector<std::size_t> all(n);
        for (std::size_t i = 0; i < n; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(k);
        return all;
    }
    std::uniform_int_distribution<std::size_t> u(0, n - 1);
    while (out.size() < k) {
        const std::size_t x = u(rng);
        if (std::find(out.begin(), out.end(), x) == out.end()) out.push_back(x);
    }
    return out;
}

inline std::vector<int> shells_with(const BasisData& B, const std::vector<int>& atoms,
                                    int lmin, int lmax)
{
    std::vector<int> out;
    for (std::size_t s = 0; s < B.bs.size(); ++s) {
        const int l = shell_l(B.bs[s]);
        if (l < lmin || l > lmax) continue;
        if (!atoms.empty() &&
            std::find(atoms.begin(), atoms.end(), B.atom_of[s]) == atoms.end()) {
            continue;
        }
        out.push_back(static_cast<int>(s));
    }
    return out;
}

inline bool draw_tuple(const std::vector<const BasisData*>& pos_basis,
                       const std::vector<int>& pos_lmax, int L, bool top,
                       std::mt19937_64& rng, std::vector<int>& shells)
{
    const std::size_t np = pos_basis.size();
    for (int attempt = 0; attempt < 64; ++attempt) {
        std::vector<int> atoms;
        if (attempt < 32 && (rng() & 1u)) {
            const auto& near = pos_basis[0]->near;
            std::uniform_int_distribution<std::size_t> ua(0, near.size() - 1);
            atoms = near[ua(rng)];
        }
        std::vector<std::size_t> can_top;
        for (std::size_t p = 0; p < np; ++p) {
            if (L <= pos_lmax[p] && !shells_with(*pos_basis[p], atoms, L, L).empty()) {
                can_top.push_back(p);
            }
        }
        if (can_top.empty() || (top && can_top.size() != np)) continue;
        std::uniform_int_distribution<std::size_t> ut(0, can_top.size() - 1);
        const std::size_t ptop = can_top[ut(rng)];
        shells.assign(np, -1);
        bool ok = true;
        for (std::size_t p = 0; p < np; ++p) {
            int l = L;
            if (!top && p != ptop) {
                std::vector<int> ls;
                for (int k = 0; k <= std::min(L, pos_lmax[p]); ++k) {
                    if (!shells_with(*pos_basis[p], atoms, k, k).empty()) ls.push_back(k);
                }
                if (ls.empty()) {
                    ok = false;
                    break;
                }
                std::uniform_int_distribution<std::size_t> ul(0, ls.size() - 1);
                l = ls[ul(rng)];
            }
            const auto pool = shells_with(*pos_basis[p], atoms, l, l);
            std::uniform_int_distribution<std::size_t> us(0, pool.size() - 1);
            shells[p] = pool[us(rng)];
        }
        if (ok) return true;
    }
    return false;
}

inline std::vector<std::vector<int>> draw_tuples(const std::vector<const BasisData*>& pos_basis,
                                                 const std::vector<int>& pos_lmax, int L, bool top,
                                                 int ntasks, std::mt19937_64& rng)
{
    std::vector<std::vector<int>> out;
    int misses = 0;
    while (static_cast<int>(out.size()) < ntasks && misses < 200) {
        std::vector<int> s;
        if (!draw_tuple(pos_basis, pos_lmax, L, top, rng, s)) break;
        if (std::find(out.begin(), out.end(), s) != out.end()) {
            ++misses;
            continue;
        }
        out.push_back(std::move(s));
    }
    return out;
}

inline bool has(const std::vector<std::string>& v, const std::string& s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

}  // namespace accuracy_bench
