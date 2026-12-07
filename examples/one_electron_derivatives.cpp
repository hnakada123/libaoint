// SPDX-License-Identifier: Apache-2.0
//
// End-to-end example: the one-electron energy of a fixed AO density,
//     E1 = sum_mn D_mn (T_mn + V_mn) - sum_mn W_mn S_mn,
// (kinetic energy, attraction by the nuclei, and the overlap term with an
// "energy-weighted density" W: the one-electron parts of an SCF gradient /
// Hessian with D and W held fixed), its nuclear gradient and Hessian,
// computed with libaoint's libint2-style Engine for the one-body operators
// overlap, kinetic and nuclear, and checked against central finite
// differences.
//
// The nuclei enter Operator::nuclear as point charges.  Moving an atom moves
// its basis functions and its charge, so the derivative shell sets of the
// two shell centres and of the charge all contribute to the same atom.
//
//   one_electron_derivatives [basis-name] [file.xyz]
//
// Without arguments: water / 6-31G* (read from the basis library if
// available, otherwise from the copy embedded in example_common.hpp).

#include "example_common.hpp"

#include <libaoint.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct System {
    std::vector<libaoint::Atom> atoms;
    libaoint::BasisSet basis;
};

const std::array<libaoint::Operator, 3> kOperators{
    libaoint::Operator::overlap, libaoint::Operator::kinetic, libaoint::Operator::nuclear};

libaoint::Engine make_engine(libaoint::Operator op, const System& sys, int order)
{
    libaoint::Engine eng(op, sys.basis.max_nprim(), static_cast<int>(sys.basis.max_l()), order);
    if (op == libaoint::Operator::nuclear) eng.set_params(libaoint::make_point_charges(sys.atoms));
    return eng;
}

// Contracts every shell set of the pair (s1, s2), s1 >= s2, with the matrix
// that multiplies the operator in E1: D for T and V, -W for S.
std::vector<double> contract(const System& sys, libaoint::Operator op,
                             const libaoint::Engine::target_ptr_vec& buf, std::size_t s1,
                             std::size_t s2, const std::vector<double>& D,
                             const std::vector<double>& W)
{
    const auto& bs = sys.basis;
    const auto& s2bf = bs.shell2bf();
    const auto nbf = static_cast<std::size_t>(bs.nbf());
    const bool overlap = op == libaoint::Operator::overlap;
    const double deg = s1 == s2 ? 1.0 : 2.0;  // (s1, s2) and (s2, s1)
    std::vector<double> dot(buf.size(), 0.0);
    std::size_t idx = 0;
    for (std::size_t a = 0; a < bs[s1].size(); ++a) {
        for (std::size_t b = 0; b < bs[s2].size(); ++b, ++idx) {
            const std::size_t mn = (s2bf[s1] + a) * nbf + s2bf[s2] + b;
            const double w = deg * (overlap ? -W[mn] : D[mn]);
            for (std::size_t t = 0; t < buf.size(); ++t) dot[t] += w * buf[t][idx];
        }
    }
    return dot;
}

double energy(const System& sys, const std::vector<double>& D, const std::vector<double>& W)
{
    double e = 0;
    for (const auto op : kOperators) {
        libaoint::Engine eng = make_engine(op, sys, 0);
        for (std::size_t s1 = 0; s1 < sys.basis.size(); ++s1) {
            for (std::size_t s2 = 0; s2 <= s1; ++s2) {
                const auto& buf = eng.compute(sys.basis[s1], sys.basis[s2]);
                e += contract(sys, op, buf, s1, s2, D, W)[0];
            }
        }
    }
    return e;
}

// gradient (3*natom) and Hessian (3natom x 3natom) of E1 at fixed D and W
void derivatives(const System& sys, const std::vector<double>& D, const std::vector<double>& W,
                 int order, std::vector<double>& grad, std::vector<double>& hess)
{
    const auto& bs = sys.basis;
    const std::size_t natom = sys.atoms.size();
    const std::size_t ncoord = 3 * natom;
    grad.assign(ncoord, 0.0);
    hess.assign(ncoord * ncoord, 0.0);
    const auto& s2a = bs.shell2atom();
    for (const auto op : kOperators) {
        libaoint::Engine eng = make_engine(op, sys, order);
        // derivative centres: the two shells, then (nuclear) every point
        // charge, i.e. every atom
        const std::size_t ncentre = op == libaoint::Operator::nuclear ? 2 + natom : 2;
        for (std::size_t s1 = 0; s1 < bs.size(); ++s1) {
            for (std::size_t s2 = 0; s2 <= s1; ++s2) {
                const auto& buf = eng.compute(bs[s1], bs[s2]);
                const auto dot = contract(sys, op, buf, s1, s2, D, W);
                auto atom_coord = [&](std::size_t P) {  // centre coordinate -> atom coordinate
                    const std::size_t centre = P / 3;
                    const std::size_t atom =
                        centre == 0 ? static_cast<std::size_t>(s2a[s1])
                                    : (centre == 1 ? static_cast<std::size_t>(s2a[s2]) : centre - 2);
                    return 3 * atom + P % 3;
                };
                if (order == 1) {
                    for (std::size_t P = 0; P < 3 * ncentre; ++P) grad[atom_coord(P)] += dot[P];
                } else {
                    std::size_t t = 0;
                    for (std::size_t P = 0; P < 3 * ncentre; ++P) {
                        for (std::size_t Q = P; Q < 3 * ncentre; ++Q, ++t) {
                            const std::size_t i = atom_coord(P), j = atom_coord(Q);
                            hess[i * ncoord + j] += dot[t];
                            if (P != Q) hess[j * ncoord + i] += dot[t];
                        }
                    }
                }
            }
        }
    }
}

void displace(System& sys, const std::string& name, std::size_t coord, double h)
{
    auto& a = sys.atoms[coord / 3];
    double* x = (coord % 3 == 0) ? &a.x : (coord % 3 == 1) ? &a.y : &a.z;
    *x += h;
    sys.basis = example::make_basis(name, sys.atoms);
}

// random symmetric matrix 2 C C^T with `ncol` columns
std::vector<double> random_density(std::mt19937& rng, long nbf, long ncol)
{
    std::uniform_real_distribution<double> u(-0.3, 0.3);
    std::vector<double> C(static_cast<std::size_t>(nbf * ncol));
    for (auto& c : C) c = u(rng);
    std::vector<double> D(static_cast<std::size_t>(nbf * nbf), 0.0);
    for (long i = 0; i < nbf; ++i)
        for (long j = 0; j < nbf; ++j)
            for (long k = 0; k < ncol; ++k)
                D[static_cast<std::size_t>(i * nbf + j)] +=
                    2 * C[static_cast<std::size_t>(i * ncol + k)] *
                    C[static_cast<std::size_t>(j * ncol + k)];
    return D;
}

}  // namespace

int main(int argc, char** argv)
{
    libaoint::initialize();
    const std::string name = argc > 1 ? argv[1] : "6-31g*";
    System sys;
    if (argc > 2) {
        std::ifstream is(argv[2]);
        sys.atoms = libaoint::read_dotxyz(is);
    } else {
        std::istringstream is(example::kWaterXyz);
        sys.atoms = libaoint::read_dotxyz(is);
    }
    sys.basis = example::make_basis(name, sys.atoms);
    const long nbf = sys.basis.nbf();
    const std::size_t natom = sys.atoms.size();
    std::printf("libaoint %s: %zu atoms, basis %s: %zu shells, %ld functions, max l %zu\n",
                LIBAOINT_VERSION, natom, name.c_str(), sys.basis.size(), nbf, sys.basis.max_l());
    std::printf("nuclear derivative shell sets per shell pair: %u (first), %u (second)\n",
                make_engine(libaoint::Operator::nuclear, sys, 1).nshellsets(),
                make_engine(libaoint::Operator::nuclear, sys, 2).nshellsets());

    // fixed, symmetric "density" D and "energy-weighted density" W
    std::mt19937 rng(7);
    const std::vector<double> D = random_density(rng, nbf, 5);
    const std::vector<double> W = random_density(rng, nbf, 5);

    const double e1 = energy(sys, D, W);
    std::vector<double> grad, hess, dummy;
    derivatives(sys, D, W, 1, grad, dummy);
    derivatives(sys, D, W, 2, dummy, hess);
    std::printf("E1 = %.12f\n", e1);

    // finite-difference checks
    const std::size_t ncoord = 3 * natom;
    const double h = 1e-4;
    double gerr = 0, herr = 0;
    std::printf("\n coord   dE1/dR (analytic)     finite difference\n");
    for (std::size_t i = 0; i < ncoord; ++i) {
        System p = sys, m = sys;
        displace(p, name, i, h);
        displace(m, name, i, -h);
        const double fd = (energy(p, D, W) - energy(m, D, W)) / (2 * h);
        gerr = std::max(gerr, std::abs(fd - grad[i]));
        std::printf(" %5zu  % .12f  % .12f\n", i, grad[i], fd);
        std::vector<double> gp, gm;
        derivatives(p, D, W, 1, gp, dummy);
        derivatives(m, D, W, 1, gm, dummy);
        for (std::size_t j = 0; j < ncoord; ++j) {
            herr = std::max(herr, std::abs((gp[j] - gm[j]) / (2 * h) - hess[i * ncoord + j]));
        }
    }
    double gmax = 0, hmax = 0;
    for (double v : grad) gmax = std::max(gmax, std::abs(v));
    for (double v : hess) hmax = std::max(hmax, std::abs(v));
    std::printf("\nmax |gradient - FD| = %.2e (max |g| = %.2e)\n"
                "max |Hessian - FD(gradient)| = %.2e (max |H| = %.2e)\n",
                gerr, gmax, herr, hmax);
    libaoint::finalize();
    const bool ok = gerr < 1e-6 * std::max(1.0, gmax) && herr < 1e-5 * std::max(1.0, hmax);
    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
