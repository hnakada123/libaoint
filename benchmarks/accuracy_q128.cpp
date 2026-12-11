// SPDX-License-Identifier: Apache-2.0
//
// Accuracy of libaoint, measured against an independent quadruple-precision
// (__float128) McMurchie-Davidson reference (tests/reference_eri.hpp,
// tests/reference_1e.hpp, tests/reference_kernels.hpp).  No other integral
// library is involved.
//
// What is measured: the error |libaoint - reference| of single integrals,
// for shell quartets (or pairs) drawn at random from real molecules and basis
// sets, stratified by the largest angular momentum L of the quartet (class
// "mix": one shell has l = L, the others an l drawn uniformly from 0..L;
// class "top": all four shells have l = L).  Of every sampled quartet, a few
// derivative shell sets are drawn at random, and of every such shell set the
// element of largest magnitude and a few random elements are compared.  The
// groups:
//
//   eri4   4-centre Coulomb integrals (ab|cd), derivative orders 0, 1, 2
//   rand   the same for random shells (a stress test: tight and diffuse
//          functions of high angular momentum a bohr apart)
//   df     3-centre (P|cd) and 2-centre (P|Q) Coulomb integrals
//   ops    the other two-body operators (4-centre)
//   one    overlap, kinetic energy, nuclear attraction
//   self   checks of the reference itself (no libaoint involved, except for
//          the normalization of the shells)
//
// Every two-body shell set is computed with three engine settings: precision
// 0 (no screening: the numerical error of the kernels alone), the defaults
// (precision = machine epsilon, ScreeningMethod::Original: what a user gets
// without asking), and the default precision with
// ScreeningMethod::Conservative.
//
//   accuracy_q128 [--groups eri4,rand,df,ops,one,self] [--threads N]
//                 [--scale S] [--out results.jsonl]
//   accuracy_q128 --inspect mol/basis i,j,k,l[,deriv]
//
// --scale multiplies the number of sampled quartets (1 = the published run).
// The sampling is deterministic: the same options give the same samples on
// any number of threads.  Output: one JSON object per line.  --inspect prints
// one Coulomb quartet in detail (shell numbers as in the "worst" entries of
// the output; mol/basis is e.g. benzene/cc-pv6z or random/random-shells).

#include <libaoint.hpp>
#include <libaoint/solidharmonics.h>

#include "reference_1e.hpp"
#include "reference_eri.hpp"
#include "reference_kernels.hpp"

#include <quadmath.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using real = ref::real;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Molecules (Angstrom)
// ---------------------------------------------------------------------------

std::string molecule_xyz(const std::string& name)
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

BasisData load_basis(const std::string& mol, const std::string& basis)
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

int shell_l(const libaoint::Shell& s) { return s.contr[0].l; }

// Random contracted shells, distributed as in tests/test_reference.cpp
// (tests/test_common.hpp, random_shell): 1 to 3 primitives with exponents
// 10^u, u uniform in [-1.2, 1.3], coefficients uniform in [0.2, 1], centres
// uniform in the cube [-1.5, 1.5]^3 bohr; shells with l >= 1 are solid
// harmonics or Cartesian with equal probability.  `per_l` shells for every
// l = 0..lmax.  Much harsher than a real basis set: tight and diffuse
// functions of high angular momentum sit on centres a bohr apart.
BasisData random_shells(int lmax, int per_l, std::uint64_t seed)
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
            shells.push_back(libaoint::Shell{alpha, {libaoint::Shell::Contraction{l, pure, coeff}}, O});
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
// Operators
// ---------------------------------------------------------------------------

struct OpSpec {
    std::string name;  // as printed
    libaoint::Operator oper = libaoint::Operator::coulomb;
    double number = 0;                     // omega or zeta
    std::array<double, 3> triple{{0, 0, 0}};  // (omega, lambda, sigma)
    libaoint::ContractedGaussianGeminal gem;
};

libaoint::Engine make_engine(const OpSpec& op, std::size_t nprim, int max_l, int deriv,
                             double prec, libaoint::BraKet bk, libaoint::ScreeningMethod method)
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

// The kernel g(r12) of the operator for the reference; empty for 1/r12.
ref::Kernel reference_kernel(const OpSpec& op)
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
    case O::erfx_coulomb:  // (lambda erf(w r) + sigma erfc(w r)) / r
        k.push_back({K::coulomb, op.triple[2], 0});
        k.push_back({K::erf_coulomb, real(op.triple[1]) - real(op.triple[2]), op.triple[0]});
        break;
    case O::cgtg:
        for (const auto& g : op.gem) k.push_back({K::gaussian, g.second, g.first});
        break;
    case O::cgtg_x_coulomb:
        for (const auto& g : op.gem) k.push_back({K::gaussian_coulomb, g.second, g.first});
        break;
    case O::delcgtg2:  // |grad sum_i c_i exp(-a_i r^2)|^2 = 4 r^2 sum_ij c_i c_j a_i a_j exp(-(a_i+a_j) r^2)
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
// Layout helpers
// ---------------------------------------------------------------------------

// (centre, axis) coordinates of derivative shell set t; the coordinates are
// (centre, axis) with the centres in the order of `centre_pos`.
std::vector<std::pair<int, int>> deriv_coords(int deriv, std::size_t t,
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

// function f of a shell as a combination of its Cartesian components
std::vector<std::pair<int, double>> cart_terms(const libaoint::Shell& s, int f)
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

// Reference value of element idx of a two-body shell set.
real reference_element(ref::Engine& re, const std::array<const libaoint::Shell*, 4>& sh,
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

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

struct Sample {
    double err = 0;       // precision 0 (no screening)
    double err_def = 0;   // default precision, ScreeningMethod::Original (the default)
    double err_cons = 0;  // default precision, ScreeningMethod::Conservative
    double bmax = 0;      // largest |element| of the shell set
    bool scr_def = false;   // the whole quartet was screened out (results are null)
    bool scr_cons = false;
};

struct Worst {
    double key = -1;
    std::string desc;
};

struct Acc {
    std::uint64_t tasks = 0;
    std::uint64_t sets = 0;
    std::uint64_t screened_def = 0;   // tasks screened out entirely, default settings
    std::uint64_t screened_cons = 0;  // the same with ScreeningMethod::Conservative
    std::vector<Sample> samples;
    Worst worst_abs, worst_rel;
    Worst worst_dropped;  // largest value in a quartet the default settings screened out
    // tuples screened out although one of the compared values is at least
    // 1e-16, 1e-14, 1e-12, 1e-10 (default settings; Conservative)
    std::array<std::uint64_t, 4> dropped_def{}, dropped_cons{};
    Worst worst_cons;     // largest error in a quartet ScreeningMethod::Conservative computed
    double ref_seconds = 0;
    std::uint64_t nperm = 0;  // reference vs reference with bra and ket exchanged
    double perm_max_abs = 0;
    double perm_max_rel = 0;

    void merge(const Acc& o)
    {
        tasks += o.tasks;
        sets += o.sets;
        screened_def += o.screened_def;
        screened_cons += o.screened_cons;
        samples.insert(samples.end(), o.samples.begin(), o.samples.end());
        if (o.worst_abs.key > worst_abs.key) worst_abs = o.worst_abs;
        if (o.worst_rel.key > worst_rel.key) worst_rel = o.worst_rel;
        if (o.worst_dropped.key > worst_dropped.key) worst_dropped = o.worst_dropped;
        for (std::size_t k = 0; k < 4; ++k) {
            dropped_def[k] += o.dropped_def[k];
            dropped_cons[k] += o.dropped_cons[k];
        }
        if (o.worst_cons.key > worst_cons.key) worst_cons = o.worst_cons;
        ref_seconds += o.ref_seconds;
        nperm += o.nperm;
        perm_max_abs = std::max(perm_max_abs, o.perm_max_abs);
        perm_max_rel = std::max(perm_max_rel, o.perm_max_rel);
    }
};

// Blocks whose largest element is below this are left out of the relative
// errors (as in tests/test_reference.cpp).
constexpr double kRelFloor = 1e-6;

struct RecordMeta {
    std::string group;
    std::string mol;
    std::string basis;
    std::string aux;
    std::string oper;
    std::string braket;
    std::string cls;  // "mix": largest l = L; "top": every shell has l = L
    int deriv = 0;
    int L = 0;
};

double percentile(const std::vector<double>& sorted, double q)
{
    if (sorted.empty()) return 0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const auto i = static_cast<std::size_t>(pos);
    const double frac = pos - static_cast<double>(i);
    if (i + 1 >= sorted.size()) return sorted.back();
    return sorted[i] * (1 - frac) + sorted[i + 1] * frac;
}

std::string json_escape(const std::string& s)
{
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c);
    }
    return o;
}

// max and rms of the errors of one engine setting, the largest error among
// the quartets it kept, and the largest value it dropped by screening
struct ScreenedStats {
    double max_abs = 0, rms_abs = 0, p99_abs = 0, max_rel = 0, max_kept = 0, max_dropped = 0;
};

ScreenedStats screened_stats(const std::vector<Sample>& samples, double Sample::*err,
                             bool Sample::*scr)
{
    ScreenedStats st;
    std::vector<double> e;
    long double ss = 0;
    for (const auto& s : samples) {
        const double x = s.*err;
        e.push_back(x);
        ss += static_cast<long double>(x) * x;
        if (s.bmax >= kRelFloor) st.max_rel = std::max(st.max_rel, x / s.bmax);
        if (s.*scr) {
            st.max_dropped = std::max(st.max_dropped, x);
        } else {
            st.max_kept = std::max(st.max_kept, x);
        }
    }
    std::sort(e.begin(), e.end());
    if (!e.empty()) {
        st.max_abs = e.back();
        st.rms_abs = std::sqrt(static_cast<double>(ss / static_cast<long double>(e.size())));
        st.p99_abs = percentile(e, 0.99);
    }
    return st;
}

void print_record(std::FILE* f, const RecordMeta& m, const Acc& a)
{
    std::vector<double> e, rel;
    e.reserve(a.samples.size());
    long double ss = 0;
    double max_bmax = 0;
    // decades: [0] err < 1e-20, [1] 1e-20..1e-19, ..., [13] 1e-8..1e-7, [14] >= 1e-7
    std::array<std::uint64_t, 15> hist{};
    for (const auto& s : a.samples) {
        e.push_back(s.err);
        max_bmax = std::max(max_bmax, s.bmax);
        if (s.bmax >= kRelFloor) rel.push_back(s.err / s.bmax);
        int bin = 0;
        if (s.err >= 1e-20) {
            bin = static_cast<int>(std::floor(std::log10(s.err))) + 21;
            bin = std::clamp(bin, 1, 14);
        }
        ++hist[static_cast<std::size_t>(bin)];
    }
    std::sort(e.begin(), e.end());
    std::sort(rel.begin(), rel.end());
    for (double x : e) ss += static_cast<long double>(x) * x;
    const double n = e.empty() ? 1.0 : static_cast<double>(e.size());
    const ScreenedStats def = screened_stats(a.samples, &Sample::err_def, &Sample::scr_def);
    const ScreenedStats cons = screened_stats(a.samples, &Sample::err_cons, &Sample::scr_cons);
    std::fprintf(f,
                 "{\"type\":\"record\",\"group\":\"%s\",\"mol\":\"%s\",\"basis\":\"%s\","
                 "\"aux\":\"%s\",\"oper\":\"%s\",\"braket\":\"%s\",\"cls\":\"%s\","
                 "\"deriv\":%d,\"L\":%d,"
                 "\"tasks\":%llu,\"sets\":%llu,\"samples\":%zu,\"max_value\":%.3e,"
                 "\"max_abs\":%.3e,\"rms_abs\":%.3e,\"p50_abs\":%.3e,\"p90_abs\":%.3e,"
                 "\"p99_abs\":%.3e,"
                 "\"n_rel\":%zu,\"max_rel\":%.3e,\"p50_rel\":%.3e,\"p99_rel\":%.3e,",
                 m.group.c_str(), m.mol.c_str(), m.basis.c_str(), m.aux.c_str(),
                 json_escape(m.oper).c_str(), m.braket.c_str(), m.cls.c_str(), m.deriv, m.L,
                 static_cast<unsigned long long>(a.tasks),
                 static_cast<unsigned long long>(a.sets), e.size(), max_bmax,
                 e.empty() ? 0.0 : e.back(), std::sqrt(static_cast<double>(ss / n)),
                 percentile(e, 0.5), percentile(e, 0.9), percentile(e, 0.99),
                 rel.size(), rel.empty() ? 0.0 : rel.back(), percentile(rel, 0.5),
                 percentile(rel, 0.99));
    const std::array<std::pair<const char*, const ScreenedStats*>, 2> settings{
        {{"def", &def}, {"cons", &cons}}};
    for (const auto& [name, st] : settings) {
        std::fprintf(f,
                     "\"%s_max_abs\":%.3e,\"%s_rms_abs\":%.3e,\"%s_p99_abs\":%.3e,"
                     "\"%s_max_rel\":%.3e,\"%s_max_kept\":%.3e,\"%s_max_dropped\":%.3e,",
                     name, st->max_abs, name, st->rms_abs, name, st->p99_abs, name, st->max_rel,
                     name, st->max_kept, name, st->max_dropped);
    }
    std::fprintf(f,
                 "\"def_screened_tasks\":%llu,\"cons_screened_tasks\":%llu,"
                 "\"perm_n\":%llu,\"perm_max_abs\":%.3e,\"perm_max_rel\":%.3e,"
                 "\"ref_seconds\":%.1f,\"hist\":[",
                 static_cast<unsigned long long>(a.screened_def),
                 static_cast<unsigned long long>(a.screened_cons),
                 static_cast<unsigned long long>(a.nperm), a.perm_max_abs, a.perm_max_rel,
                 a.ref_seconds);
    for (std::size_t i = 0; i < hist.size(); ++i) {
        std::fprintf(f, "%s%llu", i ? "," : "", static_cast<unsigned long long>(hist[i]));
    }
    std::fprintf(f, "],\"def_dropped_ge\":[%llu,%llu,%llu,%llu],\"cons_dropped_ge\":[%llu,%llu,%llu,%llu",
                 static_cast<unsigned long long>(a.dropped_def[0]),
                 static_cast<unsigned long long>(a.dropped_def[1]),
                 static_cast<unsigned long long>(a.dropped_def[2]),
                 static_cast<unsigned long long>(a.dropped_def[3]),
                 static_cast<unsigned long long>(a.dropped_cons[0]),
                 static_cast<unsigned long long>(a.dropped_cons[1]),
                 static_cast<unsigned long long>(a.dropped_cons[2]),
                 static_cast<unsigned long long>(a.dropped_cons[3]));
    std::fprintf(f, "],\"worst_abs\":\"%s\",\"worst_rel\":\"%s\",\"worst_dropped\":\"%s\","
                    "\"worst_cons\":\"%s\"}\n",
                 json_escape(a.worst_abs.desc).c_str(), json_escape(a.worst_rel.desc).c_str(),
                 json_escape(a.worst_dropped.desc).c_str(), json_escape(a.worst_cons.desc).c_str());
    std::fflush(f);
}

// ---------------------------------------------------------------------------
// Tasks
// ---------------------------------------------------------------------------

struct Task {
    enum Kind { two_body, one_body } kind = two_body;
    int rec = 0;                              // record the samples go to
    std::array<const BasisData*, 4> b{};      // basis of each position; null: unit shell
    std::array<int, 4> sh{{-1, -1, -1, -1}};  // shell index in its basis
    int op = 0;                               // two_body: index of the OpSpec
    libaoint::Operator oper1 = libaoint::Operator::overlap;  // one_body
    int deriv = 0;
    int nsets = 1;   // derivative shell sets compared (drawn at random)
    int nrand = 4;   // random elements per shell set, besides the largest
    bool perm_check = false;
    std::uint64_t seed = 0;
};

struct Budget {
    int ntasks;
    int nsets;
    int nrand;
};

const char kAm[] = "spdfghik";

std::string to_string_q(real x)
{
    char buf[64];
    quadmath_snprintf(buf, sizeof(buf), "%.24Qe", x);
    return buf;
}

// k distinct numbers of 0..n-1 (all of them if k >= n), in random order
std::vector<std::size_t> draw_distinct(std::size_t n, std::size_t k, std::mt19937_64& rng)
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

std::vector<std::vector<double>> copy_sets(const libaoint::Engine::target_ptr_vec& targets,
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

void run_two_body(const Task& t, const std::vector<OpSpec>& ops, Acc& acc)
{
    const OpSpec& op = ops[static_cast<std::size_t>(t.op)];
    std::array<const libaoint::Shell*, 4> sh{};
    std::array<bool, 4> unit{};
    std::vector<int> centre_pos;
    int max_l = 0;
    std::size_t nprim = 1;
    std::size_t n = 1;
    for (std::size_t p = 0; p < 4; ++p) {
        unit[p] = t.b[p] == nullptr;
        if (unit[p]) {
            sh[p] = &libaoint::Shell::unit();
        } else {
            sh[p] = &t.b[p]->bs[static_cast<std::size_t>(t.sh[p])];
            centre_pos.push_back(static_cast<int>(p));
            max_l = std::max(max_l, shell_l(*sh[p]));
            nprim = std::max(nprim, sh[p]->nprim());
            n *= sh[p]->size();
        }
    }
    const libaoint::BraKet bk = (unit[1] && unit[3]) ? libaoint::BraKet::xs_xs
                              : unit[1]            ? libaoint::BraKet::xs_xx
                                                   : libaoint::BraKet::xx_xx;

    // Three engine settings: no screening; the defaults (precision = machine
    // epsilon, ScreeningMethod::Original); the default precision with
    // ScreeningMethod::Conservative.
    const double eps = std::numeric_limits<double>::epsilon();
    using SM = libaoint::ScreeningMethod;
    libaoint::Engine e0 = make_engine(op, nprim, max_l, t.deriv, 0.0, bk, SM::Original);
    libaoint::Engine ed = make_engine(op, nprim, max_l, t.deriv, eps, bk, SM::Original);
    libaoint::Engine ec = make_engine(op, nprim, max_l, t.deriv, eps, bk, SM::Conservative);
    bool screened = false, screened_cons = false;
    const auto out0 = copy_sets(e0.compute(*sh[0], *sh[1], *sh[2], *sh[3]), n, nullptr);
    const auto outd = copy_sets(ed.compute(*sh[0], *sh[1], *sh[2], *sh[3]), n, &screened);
    const auto outc = copy_sets(ec.compute(*sh[0], *sh[1], *sh[2], *sh[3]), n, &screened_cons);
    if (out0.size() != outd.size() || out0.size() != outc.size()) {
        throw std::logic_error("shell set counts differ");
    }

    std::mt19937_64 rng(t.seed);
    const auto sets = draw_distinct(out0.size(), static_cast<std::size_t>(t.nsets), rng);

    const auto t0 = Clock::now();
    std::array<ref::Shell, 4> rs;
    for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
    const ref::Kernel kernel = reference_kernel(op);
    ref::Engine re(rs, unit, t.deriv, kernel.empty() ? ref::CoreFn{} : ref::make_core(kernel));

    ++acc.tasks;
    if (screened) ++acc.screened_def;
    if (screened_cons) ++acc.screened_cons;
    bool perm_done = !t.perm_check;
    double dropped_def = 0, dropped_cons = 0;  // largest value lost to the screening
    for (const std::size_t set : sets) {
        ++acc.sets;
        double bmax = 0;
        std::size_t imax = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(out0[set][i]) > bmax) {
                bmax = std::abs(out0[set][i]);
                imax = i;
            }
        }
        const auto derivs = deriv_coords(t.deriv, set, centre_pos);
        std::vector<std::size_t> idx{imax};
        for (const std::size_t i : draw_distinct(n, static_cast<std::size_t>(t.nrand), rng)) {
            if (i != imax) idx.push_back(i);
        }
        for (const std::size_t i : idx) {
            const real r = reference_element(re, sh, unit, i, derivs);
            Sample s;
            s.err = static_cast<double>(fabsq(real(out0[set][i]) - r));
            s.err_def = static_cast<double>(fabsq(real(outd[set][i]) - r));
            s.err_cons = static_cast<double>(fabsq(real(outc[set][i]) - r));
            s.scr_def = screened;
            s.scr_cons = screened_cons;
            s.bmax = bmax;
            acc.samples.push_back(s);
            if (screened) dropped_def = std::max(dropped_def, s.err_def);
            if (screened_cons) dropped_cons = std::max(dropped_cons, s.err_cons);
            const double rel = bmax >= kRelFloor ? s.err / bmax : -1;
            const bool dropped = screened && s.err_def > acc.worst_dropped.key;
            const bool cons = !screened_cons && s.err_cons > acc.worst_cons.key;
            if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key || dropped || cons) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "%s/%s (%c%c|%c%c) shells %d,%d,%d,%d deriv %d set %zu idx %zu:"
                              " libaoint %.17e reference %s |err| %.3e max|set| %.3e",
                              t.b[0]->mol.c_str(), t.b[0]->basis.c_str(),
                              kAm[shell_l(*sh[0])], unit[1] ? '1' : kAm[shell_l(*sh[1])],
                              kAm[shell_l(*sh[2])], unit[3] ? '1' : kAm[shell_l(*sh[3])],
                              t.sh[0], t.sh[1], t.sh[2], t.sh[3], t.deriv, set, i,
                              out0[set][i], to_string_q(r).c_str(), s.err, bmax);
                if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
                if (dropped) acc.worst_dropped = {s.err_def, buf};
                if (cons) acc.worst_cons = {s.err_cons, buf};
            }
            if (!perm_done) {
                // The same integral with bra and ket exchanged, (cd|ab): another
                // order of operations in the reference.  The difference
                // estimates the round-off of the reference itself.
                perm_done = true;
                const std::array<const libaoint::Shell*, 4> psh{sh[2], sh[3], sh[0], sh[1]};
                const std::array<bool, 4> punit{unit[2], unit[3], unit[0], unit[1]};
                std::array<ref::Shell, 4> prs{rs[2], rs[3], rs[0], rs[1]};
                ref::Engine pre(prs, punit, t.deriv,
                                kernel.empty() ? ref::CoreFn{} : ref::make_core(kernel));
                std::array<std::size_t, 4> dim{};
                for (std::size_t p = 0; p < 4; ++p) dim[p] = unit[p] ? 1 : sh[p]->size();
                const std::size_t f3 = i % dim[3];
                const std::size_t f2 = i / dim[3] % dim[2];
                const std::size_t f1 = i / (dim[3] * dim[2]) % dim[1];
                const std::size_t f0 = i / (dim[3] * dim[2] * dim[1]);
                const std::size_t pidx = ((f2 * dim[3] + f3) * dim[0] + f0) * dim[1] + f1;
                auto pderivs = derivs;
                for (auto& d : pderivs) d.first = (d.first + 2) % 4;
                const real rp = reference_element(pre, psh, punit, pidx, pderivs);
                const double diff = static_cast<double>(fabsq(rp - r));
                ++acc.nperm;
                acc.perm_max_abs = std::max(acc.perm_max_abs, diff);
                if (bmax >= kRelFloor) acc.perm_max_rel = std::max(acc.perm_max_rel, diff / bmax);
            }
        }
    }
    const std::array<double, 4> thresholds{{1e-16, 1e-14, 1e-12, 1e-10}};
    for (std::size_t k = 0; k < 4; ++k) {
        if (dropped_def >= thresholds[k]) ++acc.dropped_def[k];
        if (dropped_cons >= thresholds[k]) ++acc.dropped_cons[k];
    }
    acc.ref_seconds += seconds_since(t0);
}

void run_one_body(const Task& t, Acc& acc)
{
    const BasisData& B = *t.b[0];
    const libaoint::Shell& sa = B.bs[static_cast<std::size_t>(t.sh[0])];
    const libaoint::Shell& sb = B.bs[static_cast<std::size_t>(t.sh[1])];
    const bool nuclear = t.oper1 == libaoint::Operator::nuclear;
    const int max_l = std::max(shell_l(sa), shell_l(sb));
    libaoint::Engine eng(t.oper1, std::max(sa.nprim(), sb.nprim()), max_l, t.deriv);
    const auto charges = libaoint::make_point_charges(B.atoms);
    if (nuclear) eng.set_params(charges);
    const std::size_t nb = sb.size();
    const std::size_t n = sa.size() * nb;
    const auto out = copy_sets(eng.compute(sa, sb), n, nullptr);

    std::vector<int> centre_pos{0, 1};
    std::vector<ref::Charge> rcharges;
    if (nuclear) {
        for (std::size_t c = 0; c < charges.size(); ++c) {
            centre_pos.push_back(2 + static_cast<int>(c));
            rcharges.push_back(ref::Charge{charges[c].first,
                                           {charges[c].second[0], charges[c].second[1],
                                            charges[c].second[2]}});
        }
    }
    const std::size_t expected = libaoint::num_geometrical_derivatives(
        centre_pos.size(), static_cast<std::size_t>(t.deriv));
    if (out.size() != expected) throw std::logic_error("unexpected number of shell sets");

    // Shell sets that mix the positions of two different charges vanish
    // identically: they are not drawn.
    std::vector<std::size_t> candidates;
    for (std::size_t s = 0; s < out.size(); ++s) {
        const auto d = deriv_coords(t.deriv, s, centre_pos);
        if (d.size() == 2 && d[0].first >= 2 && d[1].first >= 2 && d[0].first != d[1].first) {
            continue;
        }
        candidates.push_back(s);
    }
    std::mt19937_64 rng(t.seed);
    const auto pick = draw_distinct(candidates.size(), static_cast<std::size_t>(t.nsets), rng);

    const auto t0 = Clock::now();
    const ref::OneBody rop = t.oper1 == libaoint::Operator::overlap ? ref::OneBody::overlap
                           : t.oper1 == libaoint::Operator::kinetic ? ref::OneBody::kinetic
                                                                    : ref::OneBody::nuclear;
    ref::OneBodyEngine re(rop, ref::from_libaoint(sa), ref::from_libaoint(sb), rcharges, t.deriv);
    ++acc.tasks;
    for (const std::size_t pi : pick) {
        const std::size_t set = candidates[pi];
        ++acc.sets;
        double bmax = 0;
        std::size_t imax = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(out[set][i]) > bmax) {
                bmax = std::abs(out[set][i]);
                imax = i;
            }
        }
        const auto derivs = deriv_coords(t.deriv, set, centre_pos);
        std::vector<std::size_t> idx{imax};
        for (const std::size_t i : draw_distinct(n, static_cast<std::size_t>(t.nrand), rng)) {
            if (i != imax) idx.push_back(i);
        }
        for (const std::size_t i : idx) {
            real r = 0;
            for (const auto& a : cart_terms(sa, static_cast<int>(i / nb))) {
                for (const auto& b : cart_terms(sb, static_cast<int>(i % nb))) {
                    r += real(a.second) * real(b.second) * re.cart(a.first, b.first, derivs);
                }
            }
            Sample s;
            s.err = static_cast<double>(fabsq(real(out[set][i]) - r));
            s.err_def = s.err;
            s.err_cons = s.err;
            s.bmax = bmax;
            acc.samples.push_back(s);
            const double rel = bmax >= kRelFloor ? s.err / bmax : -1;
            if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "%s/%s (%c|%c) shells %d,%d deriv %d set %zu idx %zu:"
                              " libaoint %.17e reference %s |err| %.3e max|set| %.3e",
                              B.mol.c_str(), B.basis.c_str(), kAm[shell_l(sa)], kAm[shell_l(sb)],
                              t.sh[0], t.sh[1], t.deriv, set, i, out[set][i],
                              to_string_q(r).c_str(), s.err, bmax);
                if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
            }
        }
    }
    acc.ref_seconds += seconds_since(t0);
}

// ---------------------------------------------------------------------------
// Sampling of shell quartets
// ---------------------------------------------------------------------------

std::uint64_t mix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Shells of `B` on the atoms `atoms` (all atoms if empty) with lmin <= l <= lmax.
std::vector<int> shells_with(const BasisData& B, const std::vector<int>& atoms, int lmin, int lmax)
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

// One shell tuple whose largest angular momentum is L.  With `top` every
// position gets a shell with l = L.  Otherwise a random position gets a shell
// with l = L and every other position first an angular momentum drawn
// uniformly from 0..min(L, its limit), then a shell with it (drawing shells
// directly would give mostly s and p shells).  Half of the tuples take all
// shells from one atom and its neighbours within 4.5 bohr (the integrals that
// matter most), half from the whole molecule.  pos_basis[p]: the basis of
// position p; pos_lmax[p]: its limit.  Returns false if there is no such tuple.
bool draw_tuple(const std::vector<const BasisData*>& pos_basis, const std::vector<int>& pos_lmax,
                int L, bool top, std::mt19937_64& rng, std::vector<int>& shells)
{
    const std::size_t np = pos_basis.size();
    for (int attempt = 0; attempt < 64; ++attempt) {
        std::vector<int> atoms;  // empty: whole molecule
        if (attempt < 32 && (rng() & 1u)) {
            const auto& near = pos_basis[0]->near;
            std::uniform_int_distribution<std::size_t> ua(0, near.size() - 1);
            atoms = near[ua(rng)];
        }
        std::vector<std::size_t> can_top;  // positions that can hold l = L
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

// `ntasks` distinct tuples (fewer if the basis does not have that many).
std::vector<std::vector<int>> draw_tuples(const std::vector<const BasisData*>& pos_basis,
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

struct Plan {
    std::vector<RecordMeta> records;
    std::vector<Task> tasks;
    std::vector<OpSpec> ops;
};

int add_record(Plan& plan, RecordMeta m)
{
    plan.records.push_back(std::move(m));
    return static_cast<int>(plan.records.size() - 1);
}

int add_op(Plan& plan, OpSpec op)
{
    plan.ops.push_back(std::move(op));
    return static_cast<int>(plan.ops.size() - 1);
}

int scaled(int n, double scale) { return std::max(4, static_cast<int>(std::lround(n * scale))); }

// (ntasks, nsets, nrand) for L = 0, 1, ...; the last entry repeats.
struct Budgets {
    std::vector<Budget> mix;
    std::vector<Budget> top;  // empty: no "top" class
    Budget at(bool is_top, int L) const
    {
        const auto& v = is_top ? top : mix;
        return v[std::min<std::size_t>(static_cast<std::size_t>(L), v.size() - 1)];
    }
};

// Tasks of one record: tuples of shells of the bases `pos_basis` (the unit
// positions of 3- and 2-centre integrals are filled in by `place`).
template <typename Place>
void plan_record(Plan& plan, RecordMeta meta, const std::vector<const BasisData*>& pos_basis,
                 const std::vector<int>& pos_lmax, const Budget& bud, double scale,
                 std::uint64_t seed0, Place&& place)
{
    const bool top = meta.cls == "top";
    const int L = meta.L;
    const int deriv = meta.deriv;
    const int rec = add_record(plan, std::move(meta));
    std::mt19937_64 rng(mix(seed0 ^ mix(static_cast<std::uint64_t>(rec) * 7919u + 13u)));
    const auto tuples = draw_tuples(pos_basis, pos_lmax, L, top, scaled(bud.ntasks, scale), rng);
    int k = 0;
    for (const auto& s : tuples) {
        Task t;
        place(t, s);
        t.rec = rec;
        t.deriv = deriv;
        t.nsets = bud.nsets;
        t.nrand = bud.nrand;
        t.perm_check = (k++ % 8) == 0;
        t.seed = rng();
        plan.tasks.push_back(t);
    }
}

// 4-centre shell quartets of basis B for operator `op`.
void plan_four_centre(Plan& plan, const std::string& group, const BasisData& B, int op, int deriv,
                      const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lmax = std::min(B.max_l, libaoint::max_am(deriv));
    for (int L = 0; L <= lmax; ++L) {
        for (const bool top : {false, true}) {
            if (top && (L == 0 || budgets.top.empty())) continue;
            plan_record(plan,
                        {group, B.mol, B.basis, "", plan.ops[static_cast<std::size_t>(op)].name,
                         "xx_xx", top ? "top" : "mix", deriv, L},
                        {&B, &B, &B, &B}, {lmax, lmax, lmax, lmax}, budgets.at(top, L), scale,
                        seed0, [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&B, &B, &B, &B};
                            t.sh = {s[0], s[1], s[2], s[3]};
                            t.op = op;
                        });
        }
    }
}

// 3-centre (P|cd) (xs_xx) or 2-centre (P|Q) (xs_xs) Coulomb integrals: P, Q
// from the fitting basis A, c and d from the orbital basis B.
void plan_fitting(Plan& plan, const BasisData& B, const BasisData& A, int op, bool two_centre,
                  int deriv, const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lorb = std::min(B.max_l, libaoint::max_am(deriv));
    const int lfit = std::min(A.max_l, libaoint::max_am_fitting(deriv));
    const int lmax = two_centre ? lfit : std::max(lorb, lfit);
    for (int L = 0; L <= lmax; ++L) {
        const RecordMeta meta{"df", B.mol, B.basis, A.basis,
                              plan.ops[static_cast<std::size_t>(op)].name,
                              two_centre ? "xs_xs" : "xs_xx", "mix", deriv, L};
        if (two_centre) {
            plan_record(plan, meta, {&A, &A}, {lfit, lfit}, budgets.at(false, L), scale, seed0,
                        [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&A, nullptr, &A, nullptr};
                            t.sh = {s[0], -1, s[1], -1};
                            t.op = op;
                        });
        } else {
            plan_record(plan, meta, {&A, &B, &B}, {lfit, lorb, lorb}, budgets.at(false, L), scale,
                        seed0, [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&A, nullptr, &B, &B};
                            t.sh = {s[0], -1, s[1], s[2]};
                            t.op = op;
                        });
        }
    }
}

void plan_one_body(Plan& plan, const BasisData& B, libaoint::Operator oper, const char* name,
                   int deriv, const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lmax = std::min(B.max_l, libaoint::max_am(deriv));
    for (int L = 0; L <= lmax; ++L) {
        plan_record(plan, {"one", B.mol, B.basis, "", name, "x_x", "mix", deriv, L}, {&B, &B},
                    {lmax, lmax}, budgets.at(false, L), scale, seed0,
                    [&](Task& t, const std::vector<int>& s) {
                        t.kind = Task::one_body;
                        t.b = {&B, &B, nullptr, nullptr};
                        t.sh = {s[0], s[1], -1, -1};
                        t.oper1 = oper;
                    });
    }
}

// ---------------------------------------------------------------------------
// Checks of the reference itself
// ---------------------------------------------------------------------------

// Boys function by the power series alone (any T) and by erf + upward
// recursion alone: the reference switches between them at T = 30.
void boys_series(int nmax, real T, std::vector<real>& F)
{
    F.assign(static_cast<std::size_t>(nmax + 1), 0);
    const real eT = expq(-T);
    for (int n = 0; n <= nmax; ++n) {
        real term = real(1) / (2 * n + 1);
        real sum = term;
        for (int k = 1; k < 20000; ++k) {
            term *= 2 * T / (2 * n + 2 * k + 1);
            sum += term;
            if (term < sum * real(1e-36)) break;
        }
        F[static_cast<std::size_t>(n)] = eT * sum;
    }
}

void boys_upward(int nmax, real T, std::vector<real>& F)
{
    F.assign(static_cast<std::size_t>(nmax + 1), 0);
    const real pi = acosq(real(-1));
    const real eT = expq(-T);
    F[0] = real(0.5) * sqrtq(pi / T) * erfq(sqrtq(T));
    for (int n = 0; n < nmax; ++n) {
        F[static_cast<std::size_t>(n + 1)] =
            ((2 * n + 1) * F[static_cast<std::size_t>(n)] - eT) / (2 * T);
    }
}

// int_0^xmax f(x) dx by the tanh-sinh rule, h halved until converged.
template <typename Fn>
real tanh_sinh(Fn&& f, real xmax)
{
    const auto& levels = ref::detail::tanh_sinh_levels();
    real sum = 0, prev = 0, val = 0;
    for (std::size_t m = 0; m < levels.size(); ++m) {
        for (const auto& nd : levels[m]) sum += nd.w * f(xmax * nd.s);
        val = xmax * scalbnq(real(1), -(3 + static_cast<int>(m))) * sum;
        if (m > 0 && fabsq(val - prev) <= real(1e-29) * fabsq(val)) return val;
        prev = val;
    }
    return val;
}

real kernel_value(const ref::KernelTerm& k, real r)
{
    using K = ref::KernelKind;
    switch (k.kind) {
    case K::coulomb: return 1 / r;
    case K::erf_coulomb: return erfq(k.param * r) / r;
    case K::gaussian: return expq(-k.param * r * r);
    case K::gaussian_coulomb: return expq(-k.param * r * r) / r;
    case K::r2_gaussian: return r * r * expq(-k.param * r * r);
    case K::r12: return r;
    case K::yukawa: return expq(-k.param * r) / r;
    case K::slater: return expq(-k.param * r);
    default: return 0;
    }
}

void self_checks(std::FILE* f, const std::vector<const BasisData*>& bases)
{
    // 1. The two Boys algorithms of the reference against each other.
    {
        double worst = 0;
        for (const double T : {30.0, 32.5, 36.0, 40.0, 50.0, 70.0}) {
            std::vector<real> a, b;
            boys_series(28, T, a);
            boys_upward(28, T, b);
            for (int n = 0; n <= 28; ++n) {
                const auto ns = static_cast<std::size_t>(n);
                worst = std::max(worst, static_cast<double>(fabsq(a[ns] - b[ns]) / a[ns]));
            }
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"boys_series_vs_upward\","
                        "\"max_rel\":%.3e}\n", worst);
    }
    // 2. Ten-no integrals J_k(T, U) by tanh-sinh: the recurrence
    //    2T J_m = (2m-1) J_(m-1) + 2U J_(m-2) - exp(-T)  (m >= 1) and the
    //    closed form of J_0 with erfc.
    {
        double worst_rec = 0, worst_closed = 0;
        const real pi = acosq(real(-1));
        for (const double T : {0.0, 1e-3, 0.4, 5.0, 30.0, 200.0, 5.0e3, 1.0e5}) {
            for (const double U : {1e-6, 1e-3, 0.3, 5.0, 80.0, 3000.0}) {
                std::vector<real> J;
                ref::tenno_integrals(-1, 28, real(T), real(U), J);  // J[k + 1] = J_k
                const real eT = expq(-real(T));
                for (int m = 1; m <= 28; ++m) {
                    const auto ms = static_cast<std::size_t>(m + 1);
                    const real lhs = 2 * real(T) * J[ms];
                    const real t1 = (2 * m - 1) * J[ms - 1];
                    const real t2 = 2 * real(U) * J[ms - 2];
                    const real scale = fabsq(lhs) + fabsq(t1) + fabsq(t2) + eT;
                    worst_rec = std::max(worst_rec,
                                         static_cast<double>(fabsq(lhs - (t1 + t2 - eT)) / scale));
                }
                if (T > 0 && T <= 200.0 && U <= 80.0) {
                    const real sT = sqrtq(real(T)), sU = sqrtq(real(U));
                    const real closed = sqrtq(pi) / (4 * sT) * expq(real(U)) *
                                        (expq(-2 * sT * sU) * erfcq(sU - sT) -
                                         expq(2 * sT * sU) * erfcq(sU + sT));
                    // the closed form cancels when T is small
                    if (T >= 0.4) {
                        worst_closed = std::max(
                            worst_closed, static_cast<double>(fabsq(J[1] - closed) / J[1]));
                    }
                }
            }
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"tenno_recurrence\",\"max_rel\":%.3e}\n",
                     worst_rec);
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"tenno_J0_closed_form\","
                        "\"max_rel\":%.3e}\n", worst_closed);
    }
    // 3. G_0 of every kernel against the radial integral
    //      I = (pi / (rho R)) int_0^inf r g(r) [e^(-rho (r-R)^2) - e^(-rho (r+R)^2)] dr
    //    and G_(n+1) = -dG_n/dT against a 6th-order central difference.
    {
        using K = ref::KernelKind;
        const real pi = acosq(real(-1));
        const std::vector<std::pair<const char*, ref::KernelTerm>> kernels{
            {"coulomb", {K::coulomb, 1, 0}},
            {"erf_coulomb", {K::erf_coulomb, 1, real(0.4)}},
            {"gaussian", {K::gaussian, 1, real(0.7)}},
            {"gaussian_coulomb", {K::gaussian_coulomb, 1, real(0.7)}},
            {"r2_gaussian", {K::r2_gaussian, 1, real(0.7)}},
            {"r12", {K::r12, 1, 0}},
            {"yukawa", {K::yukawa, 1, real(1.2)}},
            {"slater", {K::slater, 1, real(1.2)}},
        };
        for (const auto& [name, term] : kernels) {
            double worst_g0 = 0, worst_dg = 0;
            for (const double rho : {0.05, 0.9, 17.0}) {
                for (const double R : {0.3, 1.7, 4.5}) {
                    const real T = real(rho) * real(R) * real(R);
                    std::vector<real> G;
                    ref::kernel_core({term}, 12, real(rho), T, G);
                    const real rmax = real(R) + 16 / sqrtq(real(rho));
                    const real quad = pi / (real(rho) * real(R)) *
                        tanh_sinh([&](real r) {
                            const real d1 = r - real(R), d2 = r + real(R);
                            return r * kernel_value(term, r) *
                                   (expq(-real(rho) * d1 * d1) - expq(-real(rho) * d2 * d2));
                        }, rmax);
                    const real g0 = quad * real(rho) / (2 * pi);
                    worst_g0 = std::max(worst_g0, static_cast<double>(fabsq(G[0] - g0) / fabsq(g0)));
                    // derivative with respect to T at fixed rho
                    const real h = real(1e-3) * (1 + T);
                    std::array<std::vector<real>, 7> Gs;
                    for (int j = -3; j <= 3; ++j) {
                        ref::kernel_core({term}, 11, real(rho), T + j * h,
                                         Gs[static_cast<std::size_t>(j + 3)]);
                    }
                    for (std::size_t n = 0; n <= 11; ++n) {
                        const real d = (-Gs[0][n] + 9 * Gs[1][n] - 45 * Gs[2][n] + 45 * Gs[4][n] -
                                        9 * Gs[5][n] + Gs[6][n]) / (60 * h);
                        const real scale = fabsq(G[n + 1]) + fabsq(d);
                        if (scale > 0) {
                            worst_dg = std::max(worst_dg,
                                                static_cast<double>(fabsq(G[n + 1] + d) / scale));
                        }
                    }
                }
            }
            std::fprintf(f, "{\"type\":\"self\",\"check\":\"kernel_%s\",\"g0_vs_radial_quadrature\":"
                            "%.3e,\"gn_vs_finite_difference\":%.3e}\n", name, worst_g0, worst_dg);
        }
    }
    // 4. Normalization and solid harmonics (shared by libaoint and the
    //    reference): the overlap block <shell|shell> in __float128, from
    //    libaoint's contraction coefficients and cart2pure coefficients, must
    //    be the unit matrix (solid harmonics, s and p shells).
    for (const BasisData* B : bases) {
        double worst = 0;
        int worst_l = 0;
        for (const auto& s : B->bs) {
            const int l = shell_l(s);
            if (l >= 2 && !s.contr[0].pure) continue;
            ref::OneBodyEngine re(ref::OneBody::overlap, ref::from_libaoint(s),
                                  ref::from_libaoint(s), {}, 0);
            const int nf = static_cast<int>(s.size());
            for (int i = 0; i < nf; ++i) {
                for (int j = 0; j <= i; ++j) {
                    real v = 0;
                    for (const auto& a : cart_terms(s, i)) {
                        for (const auto& b : cart_terms(s, j)) {
                            v += real(a.second) * real(b.second) * re.cart(a.first, b.first, {});
                        }
                    }
                    const double dev = static_cast<double>(fabsq(v - (i == j ? 1 : 0)));
                    if (dev > worst) {
                        worst = dev;
                        worst_l = l;
                    }
                }
            }
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"normalization\",\"mol\":\"%s\","
                        "\"basis\":\"%s\",\"shells\":%zu,\"max_dev_from_unit_matrix\":%.3e,"
                        "\"at_l\":%d}\n", B->mol.c_str(), B->basis.c_str(), B->bs.size(), worst,
                     worst_l);
    }
    std::fflush(f);
}

bool has(const std::vector<std::string>& v, const std::string& s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

}  // namespace

// benchmarks/accuracy_cause.cpp includes this file for the functions above.
#ifndef ACCURACY_Q128_NO_MAIN

int main(int argc, char** argv)
{
    std::vector<std::string> groups{"eri4", "rand", "df", "ops", "one", "self"};
    unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());
    double scale = 1.0;
    std::string out_path;
    std::string inspect_basis;       // --inspect mol/basis i,j,k,l[,deriv]
    std::vector<int> inspect_args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--groups") {
            groups.clear();
            std::stringstream ss(next());
            for (std::string g; std::getline(ss, g, ',');) groups.push_back(g);
        } else if (a == "--threads") {
            nthreads = static_cast<unsigned>(std::max(1, std::atoi(next().c_str())));
        } else if (a == "--scale") {
            scale = std::atof(next().c_str());
        } else if (a == "--out") {
            out_path = next();
        } else if (a == "--inspect") {
            inspect_basis = next();
            std::stringstream ss(next());
            for (std::string g; std::getline(ss, g, ',');) inspect_args.push_back(std::atoi(g.c_str()));
        } else {
            std::fprintf(stderr,
                         "usage: %s [--groups eri4,rand,df,ops,one,self] [--threads N] [--scale S]"
                         " [--out results.jsonl]\n"
                         "       %s --inspect mol/basis i,j,k,l[,deriv]\n", argv[0], argv[0]);
            return 2;
        }
    }
    std::FILE* out = stdout;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "w");
        if (out == nullptr) {
            std::perror(out_path.c_str());
            return 1;
        }
    }

    libaoint::initialize();
    const std::uint64_t seed0 = 20261211;

    // Basis sets.  A std::map of unique_ptr keeps the addresses stable.
    std::map<std::string, std::unique_ptr<BasisData>> bases;
    auto basis = [&](const std::string& mol, const std::string& name) -> const BasisData& {
        const std::string key = mol + "/" + name;
        auto it = bases.find(key);
        if (it == bases.end()) {
            it = bases.emplace(key, std::make_unique<BasisData>(
                                        mol == "random" ? random_shells(6, 48, mix(seed0 + 1))
                                                        : load_basis(mol, name))).first;
        }
        return *it->second;
    };

    Plan plan;
    const int coulomb = add_op(plan, {"coulomb", libaoint::Operator::coulomb, 0, {{0, 0, 0}}, {}});

    if (!inspect_basis.empty()) {
        // One Coulomb quartet (ij|kl) in detail: its shells, and the largest and
        // 24 random elements of up to 4 derivative shell sets, with the three
        // engine settings.
        const auto slash = inspect_basis.find('/');
        if (slash == std::string::npos || inspect_args.size() < 4) {
            std::fprintf(stderr, "--inspect mol/basis i,j,k,l[,deriv]\n");
            return 2;
        }
        const BasisData& B = basis(inspect_basis.substr(0, slash), inspect_basis.substr(slash + 1));
        Task t;
        t.op = coulomb;
        t.deriv = inspect_args.size() > 4 ? inspect_args[4] : 0;
        t.nsets = 4;
        t.nrand = 24;
        t.perm_check = true;
        t.seed = mix(seed0);
        for (std::size_t p = 0; p < 4; ++p) {
            t.b[p] = &B;
            t.sh[p] = inspect_args[p];
            const libaoint::Shell& s = B.bs.at(static_cast<std::size_t>(t.sh[p]));
            std::fprintf(out, "shell %d: l = %d (%s), centre (%.6f, %.6f, %.6f) bohr\n", t.sh[p],
                         shell_l(s), s.contr[0].pure ? "solid harmonics" : "Cartesian", s.O[0],
                         s.O[1], s.O[2]);
            for (std::size_t k = 0; k < s.nprim(); ++k) {
                std::fprintf(out, "    exponent %.10g  coefficient (normalized) %.10g\n",
                             s.alpha[k], s.contr[0].coeff[k]);
            }
        }
        Acc acc;
        run_two_body(t, plan.ops, acc);
        std::fprintf(out, "default settings: %s;  ScreeningMethod::Conservative: %s\n",
                     acc.screened_def ? "screened out (null results)" : "computed",
                     acc.screened_cons ? "screened out (null results)" : "computed");
        std::fprintf(out, "%-14s %-14s %-14s %-14s\n", "max|shell set|", "err(prec 0)",
                     "err(default)", "err(Conserv.)");
        for (const Sample& x : acc.samples) {
            std::fprintf(out, "%-14.3e %-14.3e %-14.3e %-14.3e\n", x.bmax, x.err, x.err_def,
                         x.err_cons);
        }
        std::fprintf(out, "largest error with precision 0: %s\n", acc.worst_abs.desc.c_str());
        std::fprintf(out, "reference, (ij|kl) against (kl|ij): %.3e\n", acc.perm_max_abs);
        {
            // Largest |value| libaoint returns for this quartet with each setting
            // (0 for a quartet that is screened out).
            const OpSpec& op = plan.ops[static_cast<std::size_t>(t.op)];
            std::array<const libaoint::Shell*, 4> sh{};
            int max_l = 0;
            std::size_t nprim = 1, n = 1;
            for (std::size_t p = 0; p < 4; ++p) {
                sh[p] = &B.bs[static_cast<std::size_t>(t.sh[p])];
                max_l = std::max(max_l, shell_l(*sh[p]));
                nprim = std::max(nprim, sh[p]->nprim());
                n *= sh[p]->size();
            }
            const double eps = std::numeric_limits<double>::epsilon();
            using SM = libaoint::ScreeningMethod;
            const auto largest = [&](double precision, SM method) {
                libaoint::Engine eng = make_engine(op, nprim, max_l, t.deriv, precision,
                                                   libaoint::BraKet::xx_xx, method);
                double m = 0;
                for (const auto& set :
                     copy_sets(eng.compute(*sh[0], *sh[1], *sh[2], *sh[3]), n, nullptr)) {
                    for (const double v : set) m = std::max(m, std::abs(v));
                }
                return m;
            };
            std::fprintf(out,
                         "largest |value| returned: precision 0 %.6e, default %.6e, "
                         "Conservative %.6e\n",
                         largest(0.0, SM::Original), largest(eps, SM::Original),
                         largest(eps, SM::Conservative));
        }
        return 0;
    }

    // Sampling budgets, (ntasks, nsets, nrand) for L = 0, 1, ...: shell tuples
    // per record, derivative shell sets per tuple, random elements per shell
    // set (besides its largest element).  The reference costs most for the
    // "top" tuples of high L, which therefore get fewer samples.
    const Budgets eri_d0{
        {{2000, 1, 16}, {2000, 1, 16}, {2000, 1, 16}, {2000, 1, 12}, {1500, 1, 10},
         {1000, 1, 8}, {800, 1, 6}},
        {{0, 1, 0}, {1000, 1, 16}, {1000, 1, 12}, {800, 1, 8}, {600, 1, 6}, {400, 1, 4},
         {300, 1, 4}}};
    const Budgets eri_d1{
        {{1500, 4, 8}, {1500, 4, 8}, {1500, 4, 6}, {1200, 4, 5}, {800, 4, 4}, {500, 4, 3}},
        {{0, 4, 0}, {800, 4, 8}, {800, 4, 5}, {500, 4, 3}, {300, 4, 2}, {150, 4, 2}}};
    const Budgets eri_d2{
        {{1200, 6, 5}, {1200, 6, 5}, {1200, 6, 4}, {800, 6, 3}, {500, 6, 2}},
        {{0, 6, 0}, {600, 6, 5}, {600, 6, 3}, {300, 6, 2}, {150, 6, 2}}};

    if (has(groups, "eri4")) {
        const std::vector<std::pair<std::string, std::string>> systems{
            {"benzene", "cc-pvdz"}, {"benzene", "cc-pvtz"}, {"benzene", "cc-pv6z"},
            {"ethanol", "cc-pvtz"}, {"ethanol", "cc-pvqz"},
            {"ethanol", "cc-pv5z"}, {"ethanol", "cc-pv6z"},
            {"water", "aug-cc-pvqz"}, {"ticl4", "def2-tzvp"},
        };
        for (const auto& [mol, name] : systems) {
            const BasisData& B = basis(mol, name);
            plan_four_centre(plan, "eri4", B, coulomb, 0, eri_d0, scale, seed0);
            plan_four_centre(plan, "eri4", B, coulomb, 1, eri_d1, scale, seed0);
            plan_four_centre(plan, "eri4", B, coulomb, 2, eri_d2, scale, seed0);
        }
    }
    if (has(groups, "rand")) {
        // Random shells: a stress test, not a typical basis set.
        const BasisData& R = basis("random", "random-shells");
        const Budgets d0{
            {{1500, 1, 16}, {1500, 1, 16}, {1500, 1, 16}, {1500, 1, 12}, {1200, 1, 10},
             {800, 1, 8}, {600, 1, 6}},
            {{0, 1, 0}, {800, 1, 16}, {800, 1, 12}, {600, 1, 8}, {400, 1, 6}, {300, 1, 4},
             {200, 1, 4}}};
        const Budgets d1{
            {{1200, 4, 8}, {1200, 4, 8}, {1200, 4, 6}, {1000, 4, 5}, {600, 4, 4}, {400, 4, 3}},
            {{0, 4, 0}, {600, 4, 8}, {600, 4, 5}, {400, 4, 3}, {200, 4, 2}, {100, 4, 2}}};
        const Budgets d2{
            {{1000, 6, 5}, {1000, 6, 5}, {1000, 6, 4}, {600, 6, 3}, {400, 6, 2}},
            {{0, 6, 0}, {500, 6, 5}, {500, 6, 3}, {200, 6, 2}, {100, 6, 2}}};
        plan_four_centre(plan, "rand", R, coulomb, 0, d0, scale, seed0);
        plan_four_centre(plan, "rand", R, coulomb, 1, d1, scale, seed0);
        plan_four_centre(plan, "rand", R, coulomb, 2, d2, scale, seed0);
    }
    if (has(groups, "df")) {
        const std::vector<std::array<std::string, 3>> systems{
            {"benzene", "cc-pvtz", "cc-pvtz-jkfit"},
            {"ethanol", "cc-pv5z", "cc-pv5z-jkfit"},
            {"ticl4", "def2-tzvp", "def2-tzvp-jk"},
        };
        const Budgets d0{{{1500, 1, 16}, {1500, 1, 16}, {1500, 1, 16}, {1500, 1, 12},
                          {1200, 1, 10}, {1000, 1, 8}, {800, 1, 8}, {500, 1, 8}}, {}};
        const Budgets d1{{{1200, 3, 8}, {1200, 3, 8}, {1200, 3, 6}, {1000, 3, 5}, {800, 3, 4},
                          {600, 3, 4}, {400, 3, 4}}, {}};
        const Budgets d2{{{1000, 5, 5}, {1000, 5, 5}, {1000, 5, 4}, {800, 5, 3}, {500, 5, 3},
                          {400, 5, 3}}, {}};
        for (const auto& sys : systems) {
            const BasisData& B = basis(sys[0], sys[1]);
            const BasisData& A = basis(sys[0], sys[2]);
            for (const bool two_centre : {false, true}) {
                plan_fitting(plan, B, A, coulomb, two_centre, 0, d0, scale, seed0);
                plan_fitting(plan, B, A, coulomb, two_centre, 1, d1, scale, seed0);
                plan_fitting(plan, B, A, coulomb, two_centre, 2, d2, scale, seed0);
            }
        }
    }
    if (has(groups, "ops")) {
        // A three-term Gaussian geminal (exponent, coefficient).
        const libaoint::ContractedGaussianGeminal gem{{0.25, 0.30}, {1.10, 0.35}, {4.50, 0.20}};
        using O = libaoint::Operator;
        std::vector<int> ops;
        ops.push_back(add_op(plan, {"erf_coulomb", O::erf_coulomb, 0.4, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"erfc_coulomb", O::erfc_coulomb, 0.4, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"erfx_coulomb", O::erfx_coulomb, 0, {{0.4, 0.3, 0.8}}, {}}));
        ops.push_back(add_op(plan, {"cgtg", O::cgtg, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"cgtg_x_coulomb", O::cgtg_x_coulomb, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"delcgtg2", O::delcgtg2, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"stg", O::stg, 1.2, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"stg_x_coulomb", O::stg_x_coulomb, 1.2, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"delta", O::delta, 0, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"r12", O::r12, 0, {{0, 0, 0}}, {}}));
        const Budgets d0{{{400, 1, 12}, {400, 1, 12}, {400, 1, 10}, {400, 1, 8}, {300, 1, 6}}, {}};
        const Budgets d1{{{300, 3, 6}, {300, 3, 6}, {300, 3, 4}, {300, 3, 3}, {200, 3, 3}}, {}};
        const Budgets d2{{{200, 4, 4}, {200, 4, 4}, {200, 4, 3}, {200, 4, 2}, {150, 4, 2}}, {}};
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"ethanol", "cc-pvtz"}, {"water", "aug-cc-pvqz"}}) {
            const BasisData& B = basis(mol, name);
            for (const int op : ops) {
                plan_four_centre(plan, "ops", B, op, 0, d0, scale, seed0);
                plan_four_centre(plan, "ops", B, op, 1, d1, scale, seed0);
                plan_four_centre(plan, "ops", B, op, 2, d2, scale, seed0);
            }
        }
    }
    if (has(groups, "one")) {
        using O = libaoint::Operator;
        const Budgets d0{{{2000, 1, 32}, {2000, 1, 32}, {2000, 1, 32}, {2000, 1, 24},
                          {1500, 1, 20}, {1200, 1, 16}, {1000, 1, 16}}, {}};
        const Budgets d1{{{1500, 5, 10}, {1500, 5, 10}, {1500, 5, 8}, {1200, 5, 8}, {1000, 5, 6},
                          {800, 5, 6}}, {}};
        const Budgets d2{{{1200, 8, 8}, {1200, 8, 8}, {1200, 8, 6}, {1000, 8, 6}, {800, 8, 4}},
                         {}};
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"benzene", "cc-pvtz"}, {"ethanol", "cc-pv6z"}, {"water", "aug-cc-pvqz"},
                 {"ticl4", "def2-tzvp"}}) {
            const BasisData& B = basis(mol, name);
            const std::array<std::pair<O, const char*>, 3> opers{
                {{O::overlap, "overlap"}, {O::kinetic, "kinetic"}, {O::nuclear, "nuclear"}}};
            for (const auto& [oper, oname] : opers) {
                plan_one_body(plan, B, oper, oname, 0, d0, scale, seed0);
                plan_one_body(plan, B, oper, oname, 1, d1, scale, seed0);
                plan_one_body(plan, B, oper, oname, 2, d2, scale, seed0);
            }
        }
    }

    for (const auto& [key, B] : bases) {
        std::fprintf(out, "{\"type\":\"basis\",\"mol\":\"%s\",\"basis\":\"%s\",\"atoms\":%zu,"
                          "\"shells\":%zu,\"functions\":%ld,\"max_l\":%d,\"max_nprim\":%zu}\n",
                     B->mol.c_str(), B->basis.c_str(), B->atoms.size(), B->bs.size(),
                     static_cast<long>(B->bs.nbf()), B->max_l, B->max_nprim);
    }
    std::fflush(out);

    if (has(groups, "self")) {
        std::vector<const BasisData*> list;
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"benzene", "cc-pvdz"}, {"benzene", "cc-pvtz"}, {"benzene", "cc-pv6z"},
                 {"ethanol", "cc-pvtz"}, {"ethanol", "cc-pvqz"}, {"ethanol", "cc-pv5z"},
                 {"ethanol", "cc-pv6z"},
                 {"water", "aug-cc-pvqz"}, {"ticl4", "def2-tzvp"},
                 {"benzene", "cc-pvtz-jkfit"}, {"ethanol", "cc-pv5z-jkfit"},
                 {"ticl4", "def2-tzvp-jk"}}) {
            list.push_back(&basis(mol, name));
        }
        self_checks(out, list);
    }

    // Run the tasks.  The costliest ones (high L) go first so that the
    // threads finish together.
    std::vector<std::size_t> order(plan.tasks.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        const auto& rx = plan.records[static_cast<std::size_t>(plan.tasks[x].rec)];
        const auto& ry = plan.records[static_cast<std::size_t>(plan.tasks[y].rec)];
        return rx.L + rx.deriv > ry.L + ry.deriv;
    });
    std::vector<std::vector<Acc>> accs(nthreads, std::vector<Acc>(plan.records.size()));
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> done{0};
    std::mutex err_mutex;
    std::string first_error;
    const auto t_start = Clock::now();
    std::fprintf(stderr, "%zu tasks in %zu records on %u threads\n", plan.tasks.size(),
                 plan.records.size(), nthreads);
    auto worker = [&](unsigned tid) {
        for (;;) {
            const std::size_t k = next.fetch_add(1);
            if (k >= order.size()) return;
            const Task& t = plan.tasks[order[k]];
            try {
                Acc& acc = accs[tid][static_cast<std::size_t>(t.rec)];
                if (t.kind == Task::two_body) {
                    run_two_body(t, plan.ops, acc);
                } else {
                    run_one_body(t, acc);
                }
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lock(err_mutex);
                if (first_error.empty()) {
                    const auto& m = plan.records[static_cast<std::size_t>(t.rec)];
                    first_error = m.group + " " + m.mol + "/" + m.basis + " " + m.oper +
                                  " deriv " + std::to_string(m.deriv) + " L " +
                                  std::to_string(m.L) + ": " + ex.what();
                    std::fprintf(stderr, "ERROR %s\n", first_error.c_str());
                }
            }
            const std::size_t d = done.fetch_add(1) + 1;
            if (d % 500 == 0) {
                std::fprintf(stderr, "  %zu / %zu tasks, %.0f s\n", d, order.size(),
                             seconds_since(t_start));
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned tid = 0; tid < nthreads; ++tid) threads.emplace_back(worker, tid);
    for (auto& th : threads) th.join();

    // Per-record results, then the same merged over the systems (mol "*"),
    // over L (L = -1), and over both.
    std::vector<Acc> total(plan.records.size());
    for (std::size_t r = 0; r < plan.records.size(); ++r) {
        for (unsigned tid = 0; tid < nthreads; ++tid) total[r].merge(accs[tid][r]);
    }
    std::map<std::string, std::pair<RecordMeta, Acc>> merged;
    auto key_of = [](const RecordMeta& m) {
        return m.group + "|" + m.mol + "|" + m.basis + "|" + m.aux + "|" + m.oper + "|" +
               m.braket + "|" + m.cls + "|" + std::to_string(m.deriv) + "|" +
               std::to_string(m.L);
    };
    for (std::size_t r = 0; r < plan.records.size(); ++r) {
        if (total[r].tasks == 0) continue;
        print_record(out, plan.records[r], total[r]);
        for (int variant = 0; variant < 3; ++variant) {
            RecordMeta m = plan.records[r];
            if (variant == 0 || variant == 2) {
                m.mol = "*";
                m.basis = "*";
                m.aux = m.aux.empty() ? "" : "*";
            }
            if (variant == 1 || variant == 2) m.L = -1;
            auto& slot = merged[key_of(m)];
            slot.first = m;
            slot.second.merge(total[r]);
        }
    }
    for (const auto& [key, slot] : merged) print_record(out, slot.first, slot.second);
    std::fprintf(out, "{\"type\":\"run\",\"tasks\":%zu,\"threads\":%u,\"scale\":%g,"
                      "\"wall_seconds\":%.0f,\"error\":\"%s\"}\n",
                 plan.tasks.size(), nthreads, scale, seconds_since(t_start),
                 json_escape(first_error).c_str());
    if (out != stdout) std::fclose(out);
    libaoint::finalize();
    return first_error.empty() ? 0 : 1;
}

#endif  // ACCURACY_Q128_NO_MAIN
