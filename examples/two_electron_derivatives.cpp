// SPDX-License-Identifier: Apache-2.0
//
// End-to-end example: the two-electron energy of a fixed AO density,
//     E2 = 1/2 sum D_mn D_ls (mn|ls) - 1/4 sum D_ml D_ns (mn|ls),
// its nuclear gradient and Hessian (the two-electron parts of an SCF
// gradient / Hessian with the density held fixed), computed with gtoint's
// libint2-style Engine over symmetry-unique shell quartets, and checked
// against central finite differences.
//
//   two_electron_derivatives [basis-name] [file.xyz]
//
// Without arguments: water / 6-31G* (read from the basis library if
// available, otherwise from the copy embedded below).

#include <gtoint.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// 6-31G* for H and O (Basis Set Exchange, CC-BY-4.0; Hehre, Ditchfield,
// Pople, J. Chem. Phys. 56, 2257 (1972); Hariharan, Pople, Theor. Chim.
// Acta 28, 213 (1973)).
const char* kEmbedded631gs = R"(****
H     0
S   3   1.00
     18.7311370              0.03349460
      2.8253937              0.23472695
      0.6401217              0.81375733
S   1   1.00
      0.1612778              1.0000000
****
O     0
S   6   1.00
   5484.6717000              0.0018311
    825.2349500              0.0139501
    188.0469600              0.0684451
     52.9645000              0.2327143
     16.8975700              0.4701930
      5.7996353              0.3585209
SP   3   1.00
     15.5396160             -0.1107775              0.0708743
      3.5999336             -0.1480263              0.3397528
      1.0137618              1.1307670              0.7271586
SP   1   1.00
      0.2700058              1.0000000              1.0000000
D   1   1.00
      0.8000000              1.0000000
****
)";

const char* kWaterXyz = "3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.469\nH 0.000 -0.757 -0.469\n";

struct System {
    std::vector<gtoint::Atom> atoms;
    gtoint::BasisSet basis;
};

gtoint::BasisSet make_basis(const std::string& name, const std::vector<gtoint::Atom>& atoms)
{
    try {
        return gtoint::BasisSet(name, atoms, true);
    } catch (const std::exception&) {
        if (name != "6-31g*") throw;
    }
    // fall back to the embedded copy
    const auto file = std::filesystem::temp_directory_path() / "gtoint_example_6-31gs.g94";
    {
        std::ofstream os(file);
        os << kEmbedded631gs;
    }
    // Pople basis: Cartesian d, as libint2 / Gaussian
    auto lib = gtoint::BasisSet::read_g94_basis_library(file.string(), true);
    std::filesystem::remove(file);
    return gtoint::BasisSet(atoms, lib, name);
}

// unique quartets s1 >= s2, s3 >= s4, (s1 s2) >= (s3 s4) and their degeneracy
template <class F>
void for_each_unique_quartet(std::size_t nshell, F&& f)
{
    for (std::size_t s1 = 0; s1 < nshell; ++s1)
        for (std::size_t s2 = 0; s2 <= s1; ++s2)
            for (std::size_t s3 = 0; s3 <= s1; ++s3)
                for (std::size_t s4 = 0; s4 <= (s3 == s1 ? s2 : s3); ++s4) {
                    const double deg = (s1 == s2 ? 1.0 : 2.0) * (s3 == s4 ? 1.0 : 2.0) *
                                       ((s1 == s3 && s2 == s4) ? 1.0 : 2.0);
                    f(s1, s2, s3, s4, deg);
                }
}

// Summing the 8 index permutations of a unique quartet,
//   E2 = sum_unique deg/8 * W_mnls * (mn|ls),
//   W_mnls = 4 D_mn D_ls - D_ml D_ns - D_ms D_nl.
double weight(const std::vector<double>& D, long nbf, long m, long n, long l, long s)
{
    auto d = [&](long i, long j) { return D[static_cast<std::size_t>(i * nbf + j)]; };
    return 4 * d(m, n) * d(l, s) - d(m, l) * d(n, s) - d(m, s) * d(n, l);
}

double energy(const gtoint::BasisSet& bs, const std::vector<double>& D)
{
    gtoint::Engine eng(gtoint::Operator::coulomb, bs.max_nprim(), static_cast<int>(bs.max_l()), 0);
    const auto& s2bf = bs.shell2bf();
    const long nbf = bs.nbf();
    double e = 0;
    for_each_unique_quartet(bs.size(), [&](std::size_t s1, std::size_t s2, std::size_t s3,
                                           std::size_t s4, double deg) {
        const auto& buf = eng.compute(bs[s1], bs[s2], bs[s3], bs[s4]);
        if (buf[0] == nullptr) return;
        std::size_t idx = 0;
        for (std::size_t a = 0; a < bs[s1].size(); ++a)
            for (std::size_t b = 0; b < bs[s2].size(); ++b)
                for (std::size_t c = 0; c < bs[s3].size(); ++c)
                    for (std::size_t d = 0; d < bs[s4].size(); ++d, ++idx) {
                        e += deg / 8 * buf[0][idx] *
                             weight(D, nbf, static_cast<long>(s2bf[s1] + a), static_cast<long>(s2bf[s2] + b),
                                    static_cast<long>(s2bf[s3] + c), static_cast<long>(s2bf[s4] + d));
                    }
    });
    return e;
}

// gradient (3*natom) and Hessian (3natom x 3natom) of E2 at fixed D
void derivatives(const gtoint::BasisSet& bs, std::size_t natom, const std::vector<double>& D,
                 int order, std::vector<double>& grad, std::vector<double>& hess)
{
    const std::size_t ncoord = 3 * natom;
    grad.assign(ncoord, 0.0);
    hess.assign(ncoord * ncoord, 0.0);
    gtoint::Engine eng(gtoint::Operator::coulomb, bs.max_nprim(), static_cast<int>(bs.max_l()), order);
    const auto& s2bf = bs.shell2bf();
    const auto& s2a = bs.shell2atom();
    const long nbf = bs.nbf();
    for_each_unique_quartet(bs.size(), [&](std::size_t s1, std::size_t s2, std::size_t s3,
                                           std::size_t s4, double deg) {
        const auto& buf = eng.compute(bs[s1], bs[s2], bs[s3], bs[s4]);
        if (buf[0] == nullptr) return;
        const std::array<std::size_t, 4> sh{s1, s2, s3, s4};
        // contract every shell set with the density weights
        std::vector<double> dot(buf.size(), 0.0);
        std::size_t idx = 0;
        for (std::size_t a = 0; a < bs[s1].size(); ++a)
            for (std::size_t b = 0; b < bs[s2].size(); ++b)
                for (std::size_t c = 0; c < bs[s3].size(); ++c)
                    for (std::size_t d = 0; d < bs[s4].size(); ++d, ++idx) {
                        const double w = deg / 8 *
                                         weight(D, nbf, static_cast<long>(s2bf[s1] + a),
                                                static_cast<long>(s2bf[s2] + b),
                                                static_cast<long>(s2bf[s3] + c),
                                                static_cast<long>(s2bf[s4] + d));
                        for (std::size_t t = 0; t < buf.size(); ++t) dot[t] += w * buf[t][idx];
                    }
        auto atom_coord = [&](int P) {  // centre coordinate P -> atom coordinate
            return 3 * static_cast<std::size_t>(s2a[sh[static_cast<std::size_t>(P / 3)]]) +
                   static_cast<std::size_t>(P % 3);
        };
        if (order == 1) {
            for (int P = 0; P < 12; ++P) grad[atom_coord(P)] += dot[static_cast<std::size_t>(P)];
        } else {
            std::size_t t = 0;
            for (int P = 0; P < 12; ++P)
                for (int Q = P; Q < 12; ++Q, ++t) {
                    const std::size_t i = atom_coord(P), j = atom_coord(Q);
                    hess[i * ncoord + j] += dot[t];
                    if (P != Q) hess[j * ncoord + i] += dot[t];
                }
        }
    });
}

void displace(System& sys, const std::string& name, std::size_t coord, double h)
{
    auto& a = sys.atoms[coord / 3];
    double* x = (coord % 3 == 0) ? &a.x : (coord % 3 == 1) ? &a.y : &a.z;
    *x += h;
    sys.basis = make_basis(name, sys.atoms);
}

}  // namespace

int main(int argc, char** argv)
{
    gtoint::initialize();
    const std::string name = argc > 1 ? argv[1] : "6-31g*";
    System sys;
    if (argc > 2) {
        std::ifstream is(argv[2]);
        sys.atoms = gtoint::read_dotxyz(is);
    } else {
        std::istringstream is(kWaterXyz);
        sys.atoms = gtoint::read_dotxyz(is);
    }
    sys.basis = make_basis(name, sys.atoms);
    const auto& bs = sys.basis;
    const long nbf = bs.nbf();
    std::printf("gtoint %s: %zu atoms, basis %s: %zu shells, %ld functions, max l %zu\n",
                GTOINT_VERSION, sys.atoms.size(), name.c_str(), bs.size(), nbf, bs.max_l());

    // a fixed, symmetric "density" D = C C^T (random C, 5 columns)
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-0.3, 0.3);
    std::vector<double> C(static_cast<std::size_t>(nbf * 5));
    for (auto& c : C) c = u(rng);
    std::vector<double> D(static_cast<std::size_t>(nbf * nbf), 0.0);
    for (long i = 0; i < nbf; ++i)
        for (long j = 0; j < nbf; ++j)
            for (long k = 0; k < 5; ++k)
                D[static_cast<std::size_t>(i * nbf + j)] +=
                    2 * C[static_cast<std::size_t>(i * 5 + k)] * C[static_cast<std::size_t>(j * 5 + k)];

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    const double e2 = energy(bs, D);
    auto t1 = clock::now();
    std::vector<double> grad, hess, dummy;
    derivatives(bs, sys.atoms.size(), D, 1, grad, dummy);
    auto t2 = clock::now();
    derivatives(bs, sys.atoms.size(), D, 2, dummy, hess);
    auto t3 = clock::now();
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::printf("E2 = %.12f  (energy %.3f s, gradient %.3f s, Hessian %.3f s)\n", e2,
                secs(t0, t1), secs(t1, t2), secs(t2, t3));

    // finite-difference checks
    const std::size_t ncoord = 3 * sys.atoms.size();
    const double h = 1e-4;
    double gerr = 0, herr = 0;
    std::printf("\n coord   dE2/dR (analytic)     finite difference\n");
    for (std::size_t i = 0; i < ncoord; ++i) {
        System p = sys, m = sys;
        displace(p, name, i, h);
        displace(m, name, i, -h);
        const double fd = (energy(p.basis, D) - energy(m.basis, D)) / (2 * h);
        gerr = std::max(gerr, std::abs(fd - grad[i]));
        std::printf(" %5zu  % .12f  % .12f\n", i, grad[i], fd);
        std::vector<double> gp, gm;
        derivatives(p.basis, sys.atoms.size(), D, 1, gp, dummy);
        derivatives(m.basis, sys.atoms.size(), D, 1, gm, dummy);
        for (std::size_t j = 0; j < ncoord; ++j) {
            herr = std::max(herr, std::abs((gp[j] - gm[j]) / (2 * h) - hess[i * ncoord + j]));
        }
    }
    double hmax = 0;
    for (double v : hess) hmax = std::max(hmax, std::abs(v));
    std::printf("\nmax |gradient - FD| = %.2e\nmax |Hessian - FD(gradient)| = %.2e (max |H| = %.2e)\n",
                gerr, herr, hmax);
    gtoint::finalize();
    const bool ok = gerr < 1e-6 && herr < 1e-5 * std::max(1.0, hmax);
    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
