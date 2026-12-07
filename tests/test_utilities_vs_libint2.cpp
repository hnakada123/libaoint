// SPDX-License-Identifier: Apache-2.0
//
// The utility headers of libaoint against those of the real libint2 (built
// only when libint2 is found):
//   * the STO-3G occupation vectors and the SOAD guess (density and Fock
//     matrix);
//   * the pivoted Cholesky decomposition and the density-fitting basis
//     generator;
//   * the derivative index maps and Tensor;
//   * DIIS extrapolation, call by call;
//   * the Molden exporter, as text;
//   * the core-integral evaluators of boys.h (Yukawa, Slater, Gaussian
//     geminals, delta, r12, attenuated Coulomb) and the two Gaussian fits of
//     a Slater function.
// Where libaoint differs from libint2 2.13.1 on purpose the comment at the
// check says so.

#include "test_common.hpp"

#include <libaoint/boys.h>
#include <libaoint/chemistry/sto3g_atomic_density.h>
#include <libaoint/deriv_map.h>
#include <libaoint/dfbs_generator.h>
#include <libaoint/diis.h>
#include <libaoint/lcao/molden.h>
#include <libaoint/pivoted_cholesky.h>
#include <libaoint/soad_fock.h>
#include <libaoint/tensor.h>

#include <libint2.hpp>
#include <libint2/boys.h>
#include <libint2/chemistry/sto3g_atomic_density.h>
#include <libint2/deriv_map.h>
#include <libint2/dfbs_generator.h>
#include <libint2/diis.h>
#include <libint2/lcao/molden.h>
#include <libint2/pivoted_cholesky.h>
#include <libint2/soad_fock.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using libaoint_test::Stats;

namespace {

int g_checked = 0;
int g_failed = 0;

void expect(bool cond, const std::string& what)
{
    ++g_checked;
    if (!cond) {
        ++g_failed;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

template <class F>
bool throws_logic_error(F&& f)
{
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// O, H, H and a chlorine: s, p and (with polarization functions) d shells,
// and an atom of the third row
const std::vector<std::array<double, 4>> kMolecule = {
    {8, 0.0, 0.0, 0.2217},
    {1, 0.0, 1.4309, -0.8867},
    {1, 0.0, -1.4309, -0.8867},
    {17, 2.5, -0.3, 1.1},
};

template <typename AtomType>
std::vector<AtomType> make_atoms(std::size_t natom)
{
    std::vector<AtomType> atoms;
    for (std::size_t i = 0; i < natom; ++i) {
        const auto& a = kMolecule[i];
        atoms.push_back(AtomType{static_cast<int>(a[0]), a[1], a[2], a[3]});
    }
    return atoms;
}

// ---------------------------------------------------------------------------
void check_sto3g_occupations()
{
    bool same = true;
    for (std::size_t Z = 1; Z <= 53; ++Z) {
        const std::vector<double> ref = libint2::sto3g_ao_occupation_vector<double>(Z);
        const std::vector<double> mine = libaoint::sto3g_ao_occupation_vector<double>(Z);
        if (ref != mine || libint2::sto3g_num_ao(Z) != libaoint::sto3g_num_ao(Z)) {
            same = false;
            std::printf("  occupations differ for Z = %zu\n", Z);
        }
    }
    expect(same, "sto3g_ao_occupation_vector and sto3g_num_ao, Z = 1..53");
    for (const std::size_t Z : {std::size_t(54), std::size_t(86)}) {
        expect(throws_logic_error([&] { libint2::sto3g_ao_occupation_vector<double>(Z); }) &&
                   throws_logic_error([&] { libaoint::sto3g_ao_occupation_vector<double>(Z); }),
               "std::logic_error beyond Z = 53");
    }
    // a subshell of `size` functions takes up to 2 * size of the electrons left
    bool subshell = true;
    for (const std::size_t size : {std::size_t(1), std::size_t(3), std::size_t(5)}) {
        for (std::size_t ne = 0; ne <= 12; ++ne) {
            std::vector<double> a(size, -1.0), b(size, -1.0);
            double* pa = a.data();
            double* pb = b.data();
            std::size_t na = ne, nb = ne;
            libint2::detail::subshell_occvec(pa, size, na);
            libaoint::detail::subshell_occvec(pb, size, nb);
            subshell = subshell && a == b && na == nb && (pa - a.data()) == (pb - b.data());
        }
    }
    expect(subshell, "detail::subshell_occvec");
}

// ---------------------------------------------------------------------------
void check_pivoted_cholesky()
{
    std::mt19937 rng(42);
    std::normal_distribution<double> gauss;
    int compared = 0, differing = 0;
    const auto compare = [&](const Eigen::MatrixXd& A, double tolerance,
                             const std::vector<std::size_t>& pivot) {
        const std::vector<std::size_t> ref = libint2::pivoted_cholesky(A, tolerance, pivot);
        const std::vector<std::size_t> mine = libaoint::pivoted_cholesky(A, tolerance, pivot);
        ++compared;
        if (ref != mine) {
            ++differing;
            if (differing <= 5) {
                std::printf("  pivoted_cholesky differs (n = %ld, tolerance %g): ref", A.rows(),
                            tolerance);
                for (const auto i : ref) std::printf(" %zu", i);
                std::printf(" mine");
                for (const auto i : mine) std::printf(" %zu", i);
                std::printf("\n");
            }
        }
    };
    for (int trial = 0; trial < 300; ++trial) {
        const int n = 1 + trial % 12;
        const int rank = (trial % 3 == 0) ? std::max(1, n / 2) : n;  // some rank-deficient
        Eigen::MatrixXd V(n + 2, n);
        for (int i = 0; i < n + 2; ++i) {
            for (int j = 0; j < n; ++j) V(i, j) = gauss(rng);
        }
        // (random weights: with a weight of 1 a dependent column and its
        // parent would tie exactly once the other parent is taken, and
        // rounding would decide between them)
        for (int j = rank; j < n; ++j) {
            V.col(j) = (0.3 + 0.5 * std::abs(gauss(rng))) * V.col(j % rank) +
                       (0.2 + 0.5 * std::abs(gauss(rng))) * V.col((j + 1) % rank);
        }
        const Eigen::MatrixXd A = V.transpose() * V;
        std::vector<std::size_t> pivot(static_cast<std::size_t>(n));
        std::iota(pivot.begin(), pivot.end(), std::size_t(0));
        for (const double tolerance : {1e-10, 1e-6, 0.3, 3.0, 1e3}) {
            compare(A, tolerance, pivot);
            std::vector<std::size_t> reversed(pivot.rbegin(), pivot.rend());
            compare(A, tolerance, reversed);
            std::vector<std::size_t> shuffled = pivot;
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
            compare(A, tolerance, shuffled);
        }
    }
    // equal diagonal elements: the order of `pivot` decides
    for (const std::vector<double>& diagonal :
         {std::vector<double>{2, 2, 2}, std::vector<double>{4, 1, 9, 0.01},
          std::vector<double>{1, 0.06, 0.06, 0.06}, std::vector<double>{3, 3, 1, 3, 1}}) {
        const auto n = static_cast<Eigen::Index>(diagonal.size());
        Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n, n);
        for (Eigen::Index i = 0; i < n; ++i) D(i, i) = diagonal[static_cast<std::size_t>(i)];
        std::vector<std::size_t> pivot(diagonal.size());
        std::iota(pivot.begin(), pivot.end(), std::size_t(0));
        do {
            for (const double tolerance : {1e-6, 0.05, 0.1, 0.13, 2.5}) compare(D, tolerance, pivot);
        } while (std::next_permutation(pivot.begin(), pivot.end()));
    }
    std::printf("  pivoted_cholesky: %d matrices / pivot orders / tolerances compared\n", compared);
    expect(differing == 0, "pivoted_cholesky returns libint2's pivots");
}

// ---------------------------------------------------------------------------
void check_deriv_maps()
{
    libint2::Tensor<int> ref(2, 3, 4);
    libaoint::Tensor<int> mine(2, 3, 4);
    expect(ref.data(1, 0, 0) - ref.data() == mine.data(1, 0, 0) - mine.data() &&
               ref.data(0, 1, 0) - ref.data() == mine.data(0, 1, 0) - mine.data() &&
               ref.data(0, 0, 1) - ref.data() == mine.data(0, 0, 1) - mine.data() &&
               ref.data(1, 2, 3) - ref.data() == mine.data(1, 2, 3) - mine.data(),
           "Tensor: the layout of libint2's");

    // libint2 has maps up to its largest derivative order, libaoint up to its own
    const std::size_t orders = std::min(libint2::DerivMapGenerator::braket_xx_xx().size(),
                                        libaoint::DerivMapGenerator::braket_xx_xx().size());
    expect(orders >= 1, "derivative maps exist in both libraries");
    bool same = true;
    for (std::size_t order = 1; order <= orders; ++order) {
        for (const bool four : {true, false}) {
            const int ncoord = four ? 12 : 9;
            const int nderiv = order == 1 ? ncoord : ncoord * (ncoord + 1) / 2;
            auto& r = libint2::DerivMapGenerator::instance(
                static_cast<int>(order), four ? libint2::BraKet::xx_xx : libint2::BraKet::xs_xx);
            auto& m = libaoint::DerivMapGenerator::instance(
                static_cast<int>(order), four ? libaoint::BraKet::xx_xx : libaoint::BraKet::xs_xx);
            for (int sbk = 0; sbk < 2; ++sbk) {
                for (int sb = 0; sb < 2; ++sb) {
                    for (int sk = 0; sk < 2; ++sk) {
                        for (int i = 0; i < nderiv; ++i) {
                            if (r(sbk, sb, sk, i) != m(sbk, sb, sk, i)) same = false;
                        }
                    }
                }
            }
        }
    }
    std::printf("  derivative maps compared up to order %zu\n", orders);
    expect(same, "DerivMapGenerator: the maps of libint2");
}

// ---------------------------------------------------------------------------
// A contracting fixed-point iteration x <- M x + v with error M x + v - x,
// accelerated by both DIIS objects.
struct DiisCase {
    unsigned start, ndiis;
    double damping;
    unsigned ngroup, ngroupdiis;
    bool extrapolate_error;
    int start_at;   // call before which start_extrapolation() is called, or -1
    int reinit_at;  // call before which reinitialize() is called, or -1
};

void check_diis()
{
    using Matrix = Eigen::MatrixXd;
    // (libint2 2.13.1 reads past the end of a container when the mixing
    // fraction is not 0, which aborts with a checked standard library: mixing
    // is tested in test_api only, against the formula libint2 documents)
    const DiisCase cases[] = {
        {1, 5, 0.0, 1, 1, false, -1, -1}, {3, 5, 0.0, 1, 1, false, -1, -1},
        {1, 3, 0.0, 1, 1, false, -1, -1}, {1, 5, 0.1, 1, 1, false, -1, -1},
        {2, 4, 0.0, 3, 2, false, -1, -1}, {4, 5, 0.0, 1, 1, false, 2, -1},
        {1, 5, 0.0, 1, 1, false, -1, 4},  {0, 5, 0.0, 1, 1, false, -1, -1},
        {1, 5, 0.0, 4, 0, false, -1, -1}, {1, 8, 0.02, 2, 1, false, -1, 6},
        {1, 5, 0.0, 1, 1, true, -1, -1},  {2, 3, 0.05, 2, 1, true, -1, -1},
    };
    Stats early, late, error_relation;
    bool converged = true;
    int index = 0;
    for (const DiisCase& p : cases) {
        libint2::DIIS<Matrix> ref(p.start, p.ndiis, p.damping, p.ngroup, p.ngroupdiis);
        libaoint::DIIS<Matrix> mine(p.start, p.ndiis, p.damping, p.ngroup, p.ngroupdiis);
        std::mt19937 rng(11 + static_cast<unsigned>(index));
        std::normal_distribution<double> gauss;
        const int n = 6;
        Matrix M(n, n), v(n, 1);
        for (int i = 0; i < n; ++i) {
            v(i, 0) = gauss(rng);
            for (int j = 0; j < n; ++j) M(i, j) = 0.15 * gauss(rng);
        }
        const Matrix exact = (Matrix::Identity(n, n) - M).fullPivLu().solve(v);
        Matrix xr = Matrix::Zero(n, 1), xm = xr;
        const std::string tag = "DIIS case " + std::to_string(index);
        for (int call = 0; call < 16; ++call) {
            if (call == p.start_at) {
                ref.start_extrapolation();
                mine.start_extrapolation();
            }
            if (call == p.reinit_at) {
                ref.reinitialize();
                mine.reinitialize();
            }
            Matrix yr = M * xr + v, ym = M * xm + v;
            const Matrix raw_r = yr - xr, raw_m = ym - xm;
            Matrix er = raw_r, em = raw_m;
            ref.extrapolate(yr, er, p.extrapolate_error);
            mine.extrapolate(ym, em, p.extrapolate_error);
            // The DIIS equations become singular as the iteration
            // converges (the stored errors differ by orders of magnitude),
            // and the two solvers part within that noise: the iterates are
            // compared tightly while the error is large, loosely while it
            // is above 1e-5, and then only for convergence.
            const bool extrapolated = (ym - (M * xm + v)).norm() > 1e-14;
            if (raw_r.norm() > 1e-5) {
                Stats& st = raw_r.norm() > 1e-2 ? early : late;
                const double tol = raw_r.norm() > 1e-2 ? 1e-10 : 1e-6;
                for (int i = 0; i < n; ++i) {
                    st.check(ym(i, 0), yr(i, 0), tol, tol,
                             tag + " call " + std::to_string(call) + " x[" + std::to_string(i) + "]");
                }
                if (p.extrapolate_error && extrapolated) {
                    // libaoint returns the extrapolated error sum_k c_k e_k;
                    // libint2 2.13.1 the latest error plus that sum
                    for (int i = 0; i < n; ++i) {
                        error_relation.check(er(i, 0), raw_m(i, 0) + em(i, 0), 10 * tol, 10 * tol,
                                             tag + " call " + std::to_string(call) + " error");
                    }
                } else {
                    for (int i = 0; i < n; ++i) {
                        st.check(em(i, 0), er(i, 0), tol, tol, tag + " error unchanged");
                    }
                }
            }
            xr = yr;
            xm = ym;
        }
        const bool no_diis = p.ngroupdiis == 0;  // plain iteration converges more slowly
        const double limit = no_diis ? 1e-3 : 1e-7;
        if ((xm - exact).norm() > limit || (xr - exact).norm() > limit) {
            converged = false;
            std::printf("  %s: |x - exact| ref %.2e mine %.2e\n", tag.c_str(), (xr - exact).norm(),
                        (xm - exact).norm());
        }
        ++index;
    }
    early.report("DIIS iterates vs libint2, error > 1e-2");
    late.report("DIIS iterates vs libint2, error > 1e-5");
    error_relation.report("DIIS extrapolated error (libint2 = raw + libaoint)");
    expect(early.failed == 0 && early.checked > 100 && late.failed == 0 && late.checked > 100,
           "DIIS: the iterates of libint2");
    expect(error_relation.failed == 0 && error_relation.checked > 20,
           "DIIS: extrapolated error, up to libint2's extra term");
    expect(converged, "DIIS: both converge to the fixed point");
}

// ---------------------------------------------------------------------------
void check_soad()
{
    Stats st;
    for (const std::size_t natom : {std::size_t(3), std::size_t(4)}) {
        const auto la = make_atoms<libint2::Atom>(natom);
        const auto ma = make_atoms<libaoint::Atom>(natom);
        const Eigen::MatrixXd Dr = libint2::compute_soad(la);
        const Eigen::MatrixXd Dm = libaoint::compute_soad(ma);
        expect(Dr.rows() == Dm.rows() && Dr.cols() == Dm.cols() && (Dr - Dm).norm() == 0.0,
               "compute_soad");
        for (const char* name : {"sto-3g", "6-31g*", "cc-pvdz"}) {
            const libint2::BasisSet lobs(name, la), lmin("sto-3g", la);
            const libaoint::BasisSet mobs(name, ma), mmin("sto-3g", ma);
            const Eigen::MatrixXd Fr = libint2::compute_soad_fock(lobs, lmin, la);
            const Eigen::MatrixXd Fm = libaoint::compute_soad_fock(mobs, mmin, ma);
            if (Fr.rows() != Fm.rows() || Fr.cols() != Fm.cols()) {
                expect(false, std::string("compute_soad_fock dimensions, ") + name);
                continue;
            }
            for (Eigen::Index i = 0; i < Fr.rows(); ++i) {
                for (Eigen::Index j = 0; j < Fr.cols(); ++j) {
                    st.check(Fm(i, j), Fr(i, j), 1e-10, 1e-10, std::string("soad fock ") + name);
                }
            }
        }
    }
    st.report("compute_soad_fock vs libint2");
    expect(st.failed == 0 && st.checked > 0, "compute_soad_fock");
}

// ---------------------------------------------------------------------------
template <typename A, typename B>
bool same_shells(const std::vector<A>& a, const std::vector<B>& b, const std::string& what)
{
    if (a.size() != b.size()) {
        std::printf("  %s: %zu vs %zu shells\n", what.c_str(), a.size(), b.size());
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        bool same = a[i].nprim() == b[i].nprim() && a[i].contr.size() == b[i].contr.size() &&
                    a[i].contr[0].l == b[i].contr[0].l && a[i].contr[0].pure == b[i].contr[0].pure;
        for (std::size_t k = 0; same && k < 3; ++k) same = a[i].O[k] == b[i].O[k];
        for (std::size_t p = 0; same && p < a[i].nprim(); ++p) {
            same = std::abs(a[i].alpha[p] - b[i].alpha[p]) <= 1e-12 * std::abs(a[i].alpha[p]) &&
                   std::abs(a[i].contr[0].coeff[p] - b[i].contr[0].coeff[p]) <=
                       1e-11 * std::abs(a[i].contr[0].coeff[p]);
        }
        if (!same) {
            std::printf("  %s: shell %zu differs\n", what.c_str(), i);
            return false;
        }
    }
    return true;
}

void check_dfbs_generator()
{
    struct Case {
        const char* basis;
        int Z;
    };
    for (const Case& c : {Case{"6-31g", 8}, Case{"cc-pvdz", 6}, Case{"cc-pvtz", 1},
                          Case{"sto-3g", 17}, Case{"def2-svp", 14}}) {
        const std::string tag = std::string(c.basis) + " Z=" + std::to_string(c.Z);
        const libint2::Atom la{c.Z, 0.1, -0.2, 0.3};
        const libaoint::Atom ma{c.Z, 0.1, -0.2, 0.3};
        const libint2::BasisSet lobs(c.basis, {la});
        const libaoint::BasisSet mobs(c.basis, {ma});

        expect(same_shells(libint2::detail::uncontract(lobs.shells()),
                           libaoint::detail::uncontract(mobs.shells()), tag + " uncontract"),
               "detail::uncontract, " + tag);
        libint2::DFBasisSetGenerator lgen(c.basis, la);
        libaoint::DFBasisSetGenerator mgen(c.basis, ma);
        expect(same_shells(lgen.candidate_shells(), mgen.candidate_shells(), tag + " candidates"),
               "DFBasisSetGenerator::candidate_shells, " + tag);
        expect(same_shells(lgen.reduced_shells(), mgen.reduced_shells(), tag + " reduced"),
               "DFBasisSetGenerator::reduced_shells, " + tag);
        expect(lgen.reduced_basis().nbf() == mgen.reduced_basis().nbf(),
               "DFBasisSetGenerator::reduced_basis, " + tag);
        libint2::DFBasisSetGenerator lgen2(lobs.shells(), 1e-4);
        libaoint::DFBasisSetGenerator mgen2(mobs.shells(), 1e-4);
        expect(same_shells(lgen2.reduced_shells(), mgen2.reduced_shells(), tag + " reduced 1e-4"),
               "DFBasisSetGenerator(shells, 1e-4)::reduced_shells, " + tag);

        // the helper functions
        const auto lsplit = libint2::detail::split_by_L(lgen.candidate_shells());
        const auto msplit = libaoint::detail::split_by_L(mgen.candidate_shells());
        bool split = lsplit.size() == msplit.size();
        for (std::size_t L = 0; split && L < lsplit.size(); ++L) {
            split = same_shells(lsplit[L], msplit[L], tag + " split_by_L");
        }
        expect(split, "detail::split_by_L, " + tag);
        expect(libint2::detail::map_shell_to_basis_function(lobs.shells()) ==
                   libaoint::detail::map_shell_to_basis_function(mobs.shells()),
               "detail::map_shell_to_basis_function, " + tag);
        const Eigen::MatrixXd lC = libint2::detail::compute_coulomb_matrix(lobs.shells());
        const Eigen::MatrixXd mC = libaoint::detail::compute_coulomb_matrix(mobs.shells());
        expect(lC.rows() == mC.rows() && (lC - mC).cwiseAbs().maxCoeff() <= 1e-10 * lC.norm(),
               "detail::compute_coulomb_matrix, " + tag);
        if (!lsplit.empty() && lsplit.size() > 1) {
            expect(same_shells(libint2::detail::pivoted_cholesky_in_L(lsplit[1], 1e-5),
                               libaoint::detail::pivoted_cholesky_in_L(msplit[1], 1e-5),
                               tag + " pivoted_cholesky_in_L"),
                   "detail::pivoted_cholesky_in_L, " + tag);
        }
    }
    const libint2::Shell lp{{1.5}, {{1, false, {1.0}}}, {{0, 0, 0}}};
    const libint2::Shell ld{{0.5}, {{2, true, {1.0}}}, {{0, 0, 0}}};
    const libaoint::Shell mp{{1.5}, {{1, false, {1.0}}}, {{0, 0, 0}}};
    const libaoint::Shell md{{0.5}, {{2, true, {1.0}}}, {{0, 0, 0}}};
    bool alpha = true;
    for (int L = 1; L <= 3; ++L) {
        const double r = libint2::detail::alpha_eff(lp, ld, L);
        const double m = libaoint::detail::alpha_eff(mp, md, L);
        alpha = alpha && std::abs(r - m) <= 1e-13 * r;
    }
    expect(alpha && std::abs(libint2::detail::gamma_function(4.5) -
                             libaoint::detail::gamma_function(4.5)) < 1e-12,
           "detail::alpha_eff, detail::gamma_function");
}

// ---------------------------------------------------------------------------
void check_molden()
{
    const auto la = make_atoms<libint2::Atom>(4);
    const auto ma = make_atoms<libaoint::Atom>(4);
    for (const bool cartesian : {false, true}) {
        const char* name = cartesian ? "6-31g*" : "cc-pvdz";
        libint2::BasisSet lobs(name, la);
        libaoint::BasisSet mobs(name, ma);
        if (cartesian) {
            lobs.set_pure(false);
            mobs.set_pure(false);
        }
        const auto n = static_cast<Eigen::Index>(lobs.nbf());
        std::mt19937 rng(5);
        std::normal_distribution<double> gauss;
        Eigen::MatrixXd C(n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = 0; j < n; ++j) C(i, j) = gauss(rng);
        }
        C(1, 0) = 1e-12;  // below the default threshold: not written
        Eigen::VectorXd occupancies(n), energies(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            occupancies(i) = i < 14 ? 2.0 : 0.0;
            energies(i) = -20.0 + 1.37 * static_cast<double>(i);
        }
        std::vector<std::string> labels(static_cast<std::size_t>(n), "A1");
        labels[1] = "B2";
        std::vector<bool> spins(static_cast<std::size_t>(n), true);
        spins[2] = false;
        const std::string tag = std::string("molden::Export, ") + name;
        {
            const libint2::molden::Export lx(la, lobs, C, occupancies, energies, labels, spins);
            const libaoint::molden::Export mx(ma, mobs, C, occupancies, energies, labels, spins);
            std::ostringstream ls, ms;
            lx.write(ls);
            mx.write(ms);
            expect(ls.str() == ms.str() && ls.str().size() > 1000, tag + ": the whole file");
            std::ostringstream lparts, mparts;
            lx.write_prologue(lparts);
            lx.write_atoms(lparts);
            lx.write_basis(lparts);
            lx.write_lcao(lparts);
            mx.write_prologue(mparts);
            mx.write_atoms(mparts);
            mx.write_basis(mparts);
            mx.write_lcao(mparts);
            expect(lparts.str() == mparts.str() && lparts.str() == ls.str(),
                   tag + ": the sections one by one");
            expect(lx.bohr_to_angstrom() == mx.bohr_to_angstrom(), tag + ": bohr_to_angstrom()");
        }
        {
            // a vector of shells, and the defaults: no energies, labels, spins
            const std::vector<libint2::Shell> lshells(lobs.begin(), lobs.end());
            const std::vector<libaoint::Shell> mshells(mobs.begin(), mobs.end());
            const libint2::molden::Export lx(la, lshells, C, occupancies);
            const libaoint::molden::Export mx(ma, mshells, C, occupancies);
            std::ostringstream ls, ms;
            lx.write(ls);
            mx.write(ms);
            expect(ls.str() == ms.str(), tag + ": default arguments");
            // every coefficient, another conversion factor
            const libint2::molden::Export lx0(la, lobs, C, occupancies, energies, labels, spins,
                                              0.5, 0.0);
            const libaoint::molden::Export mx0(ma, mobs, C, occupancies, energies, labels, spins,
                                             0.5, 0.0);
            std::ostringstream ls0, ms0;
            lx0.write(ls0);
            mx0.write(ms0);
            expect(ls0.str() == ms0.str() && ls0.str().size() > ls.str().size() &&
                       mx0.bohr_to_angstrom() == 0.5,
                   tag + ": coefficient_epsilon = 0");

            const std::array<Eigen::Vector3d, 3> cell{Eigen::Vector3d{10.0, 0.0, 0.0},
                                                      Eigen::Vector3d{1.0, 9.0, 0.0},
                                                      Eigen::Vector3d{0.5, -0.5, 12.0}};
            const libint2::molden::PBCExport lp(la, cell, lshells, C, occupancies, 3, energies,
                                                labels, spins);
            const libaoint::molden::PBCExport mp(ma, cell, mshells, C, occupancies, 3, energies,
                                               labels, spins);
            std::ostringstream lsp, msp;
            lp.write_prologue(lsp);
            lp.write_space_group(lsp);
            lp.write_operators(lsp);
            lp.write_cell_axes(lsp);
            lp.write_atoms(lsp);
            lp.write_basis(lsp);
            lp.write_lcao(lsp);
            mp.write(msp);
            expect(lsp.str() == msp.str(), tag + ": PBCExport");
        }
    }

    // f and g shells, the keywords for solid harmonics, pure p shells
    const std::vector<libint2::Atom> la2{{6, 0.0, 0.0, 0.0}, {1, 0.0, 1.9, 0.3}};
    const std::vector<libaoint::Atom> ma2{{6, 0.0, 0.0, 0.0}, {1, 0.0, 1.9, 0.3}};
    struct Spec {
        int l;
        bool pure;
        int atom;
    };
    const std::vector<std::vector<Spec>> cases = {
        {{0, false, 0}, {1, false, 0}, {2, true, 0}, {3, true, 0}, {4, true, 1}},
        {{2, false, 0}, {3, false, 1}, {4, false, 0}},
        {{2, true, 0}, {3, false, 1}},
        {{2, false, 1}, {3, true, 0}},
        {{2, false, 1}, {3, true, 0}, {4, true, 0}},
        {{2, true, 1}, {3, false, 0}, {4, true, 0}},
        {{4, true, 0}, {0, false, 1}},
        {{3, true, 0}, {4, false, 1}},
        {{0, false, 1}, {1, false, 0}, {0, false, 0}, {2, true, 1}},  // atoms interleaved
        {{1, true, 0}, {1, true, 1}, {2, true, 0}},                   // solid-harmonic p shells
        {{2, true, 0}, {2, false, 1}},                                // error: d mixed
        {{5, true, 0}},                                               // error: h shell
    };
    bool text = true, errors = true;
    int written = 0;
    for (const auto& specs : cases) {
        std::vector<libint2::Shell> lshells;
        std::vector<libaoint::Shell> mshells;
        long nbf = 0;
        for (const Spec& s : specs) {
            const std::array<double, 3> O{{ma2[static_cast<std::size_t>(s.atom)].x,
                                           ma2[static_cast<std::size_t>(s.atom)].y,
                                           ma2[static_cast<std::size_t>(s.atom)].z}};
            lshells.push_back(libint2::Shell{{1.3 + s.l, 0.4}, {{s.l, s.pure, {0.6, 0.5}}}, O});
            mshells.push_back(libaoint::Shell{{1.3 + s.l, 0.4}, {{s.l, s.pure, {0.6, 0.5}}}, O});
            nbf += static_cast<long>(mshells.back().size());
        }
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Eigen::MatrixXd C(nbf, 2);
        for (long i = 0; i < nbf; ++i) {
            for (long j = 0; j < 2; ++j) C(i, j) = uniform(rng);
        }
        Eigen::VectorXd occupancies(2);
        occupancies << 2.0, 0.5;
        std::string ltext, mtext;
        bool lthrew = false, mthrew = false;
        try {
            const libint2::molden::Export lx(la2, lshells, C, occupancies);
            std::ostringstream os;
            lx.write(os);
            ltext = os.str();
        } catch (const std::logic_error&) {
            lthrew = true;
        }
        try {
            const libaoint::molden::Export mx(ma2, mshells, C, occupancies);
            std::ostringstream os;
            mx.write(os);
            mtext = os.str();
        } catch (const std::logic_error&) {
            mthrew = true;
        }
        if (lthrew != mthrew) errors = false;
        if (!lthrew && ltext != mtext) text = false;
        if (!lthrew) ++written;
    }
    expect(text && written == 10, "molden::Export: f and g shells, [5D]/[7F]/[9G], pure p shells");
    expect(errors, "molden::Export: std::logic_error for the same bases as libint2");
}

// ---------------------------------------------------------------------------
void check_core_integrals()
{
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int mmax = 10;
    {
        // Yukawa and Slater.  (For large T and U libint2 falls back on a
        // Gaussian fit and says so on stderr; the scan stays below that.)
        Stats yukawa, slater;
        const libint2::TennoGmEval<double> ref(mmax);
        const libaoint::TennoGmEval<double> mine(mmax);
        for (int trial = 0; trial < 20000; ++trial) {
            const double rho = std::pow(10.0, -2.0 + 5.0 * u(rng));
            const double T = trial % 7 == 0 ? 0.0 : std::pow(10.0, -3.0 + 5.0 * u(rng));
            const double zeta = std::pow(10.0, -1.5 + 2.5 * u(rng));
            const double U = zeta * zeta / (4.0 * rho);
            if (U > 80.0 || U < 1e-6 || T > 80.0) continue;
            double gr[32], gm[32];
            ref.eval_yukawa(gr, 1.0 / rho, T, mmax, zeta);
            mine.eval_yukawa(gm, 1.0 / rho, T, mmax, zeta);
            for (int m = 0; m <= mmax; ++m) yukawa.check(gm[m], gr[m], 1e-12, 1e-10, "yukawa G_m");
            ref.eval_slater(gr, 1.0 / rho, T, mmax, zeta);
            mine.eval_slater(gm, 1.0 / rho, T, mmax, zeta);
            for (int m = 0; m <= mmax; ++m) slater.check(gm[m], gr[m], 1e-10, 1e-8, "slater G_m");
        }
        yukawa.report("TennoGmEval::eval_yukawa vs libint2");
        slater.report("TennoGmEval::eval_slater vs libint2");
        expect(yukawa.failed == 0 && yukawa.checked > 50000, "TennoGmEval::eval_yukawa");
        expect(slater.failed == 0 && slater.checked > 50000, "TennoGmEval::eval_slater");
        expect(ref.max_m() == mine.max_m() && ref.precision() == mine.precision() &&
                   libint2::TennoGmEval<double>::instance(7)->max_m() ==
                       libaoint::TennoGmEval<double>::instance(7)->max_m(),
               "TennoGmEval: max_m(), precision(), instance()");
    }
    {
        // Gaussian geminals times r12^k
        const std::vector<std::pair<double, double>> geminal{{0.7, 0.4}, {2.5, -0.3}, {11.0, 0.9}};
        Stats st;
        libint2::GaussianGmEval<double, -1> rm1(mmax, 1e-15);
        libint2::GaussianGmEval<double, 0> r0(mmax, 1e-15);
        libint2::GaussianGmEval<double, 2> r2(mmax, 1e-15);
        const libaoint::GaussianGmEval<double, -1> mm1(mmax, 1e-15);
        const libaoint::GaussianGmEval<double, 0> m0(mmax, 1e-15);
        const libaoint::GaussianGmEval<double, 2> m2(mmax, 1e-15);
        for (int trial = 0; trial < 6000; ++trial) {
            const double rho = std::pow(10.0, -2.0 + 4.0 * u(rng));
            const double T = trial % 5 == 0 ? 0.0 : std::pow(10.0, -3.0 + 5.0 * u(rng));
            double gr[32], gm[32];
            rm1.eval(gr, rho, T, mmax, geminal);
            mm1.eval(gm, rho, T, mmax, geminal);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-13, 1e-9, "geminal k=-1");
            r0.eval(gr, rho, T, mmax, geminal);
            m0.eval(gm, rho, T, mmax, geminal);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-13, 1e-9, "geminal k=0");
            r2.eval(gr, rho, T, mmax, geminal);
            m2.eval(gm, rho, T, mmax, geminal);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-13, 1e-9, "geminal k=2");
        }
        st.report("GaussianGmEval k = -1, 0, 2 vs libint2");
        expect(st.failed == 0, "GaussianGmEval");
    }
    {
        using namespace libint2::os_core_ints;
        namespace mine = libaoint::os_core_ints;
        const auto r_delta = libint2::GenericGmEval<delta_gm_eval<double>>::instance(mmax, 1e-15);
        const auto r_r12 =
            libint2::GenericGmEval<r12_xx_K_gm_eval<double, 1>>::instance(mmax, 1e-15);
        const auto r_erf =
            libint2::GenericGmEval<erf_coulomb_gm_eval<double>>::instance(mmax, 1e-15);
        const auto r_erfx =
            libint2::GenericGmEval<erfx_coulomb_gm_eval<double>>::instance(mmax, 1e-15);
        const auto m_delta =
            libaoint::GenericGmEval<mine::delta_gm_eval<double>>::instance(mmax, 1e-15);
        const auto m_r12 =
            libaoint::GenericGmEval<mine::r12_xx_K_gm_eval<double, 1>>::instance(mmax, 1e-15);
        const auto m_erf =
            libaoint::GenericGmEval<mine::erf_coulomb_gm_eval<double>>::instance(mmax, 1e-15);
        const auto m_erfx =
            libaoint::GenericGmEval<mine::erfx_coulomb_gm_eval<double>>::instance(mmax, 1e-15);
        Stats st, r12;
        for (int trial = 0; trial < 6000; ++trial) {
            const double rho = std::pow(10.0, -2.0 + 4.0 * u(rng));
            const double T = trial % 5 == 0 ? 0.0 : std::pow(10.0, -3.0 + 5.0 * u(rng));
            const double omega = trial % 11 == 0 ? 0.0 : std::pow(10.0, -1.5 + 3.0 * u(rng));
            const double lambda = 2.0 * u(rng) - 1.0, sigma = 2.0 * u(rng) - 1.0;
            double gr[32], gm[32];
            r_delta->eval(gr, rho, T, mmax);
            m_delta->eval(gm, rho, T, mmax);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-14, 1e-11, "delta");
            r_erf->eval(gr, rho, T, mmax, omega);
            m_erf->eval(gm, rho, T, mmax, omega);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-14, 1e-10, "erf");
            r_erfx->eval(gr, rho, T, mmax, omega, lambda, sigma);
            m_erfx->eval(gm, rho, T, mmax, omega, lambda, sigma);
            for (int m = 0; m <= mmax; ++m) st.check(gm[m], gr[m], 1e-13, 1e-9, "erfx");
            // r12: libint2 2.13.1 returns rho times the core integral (its
            // Operator::r12 integrals carry the same factor)
            r_r12->eval(gr, rho, T, mmax);
            m_r12->eval(gm, rho, T, mmax);
            for (int m = 0; m <= mmax; ++m) r12.check(rho * gm[m], gr[m], 1e-13, 1e-10, "r12");
        }
        st.report("GenericGmEval: delta, erf, erfx vs libint2");
        r12.report("GenericGmEval: r12 (libint2 = rho * libaoint)");
        expect(st.failed == 0, "GenericGmEval with delta, erf and erfx evaluators");
        expect(r12.failed == 0, "GenericGmEval with the r12 evaluator, up to libint2's factor rho");
    }
    {
        // exp(-zeta r) by Gaussians: both fits reach the requested accuracy
        // (with different Gaussians)
        bool accurate = true;
        for (const auto& args : {std::array<double, 4>{{1.2, 1e-5, 5.0, 1e-12}},
                                 std::array<double, 4>{{1.2, 1e-3, 5.0, 1e-8}},
                                 std::array<double, 4>{{0.5, 1e-5, 20.0, 1e-12}},
                                 std::array<double, 4>{{3.0, 1e-2, 2.0, 1e-6}}}) {
            const auto ref = libint2::TennoGmEval<double>::fit_slater(args[0], args[1], args[2],
                                                                     args[3]);
            const auto mine = libaoint::TennoGmEval<double>::fit_slater(args[0], args[1], args[2],
                                                                     args[3]);
            double worst_ref = 0.0, worst_mine = 0.0;
            for (double r = args[1]; r <= args[2]; r *= 1.02) {
                double vr = 0.0, vm = 0.0;
                for (const auto& g : ref) vr += g.second * std::exp(-g.first * r * r);
                for (const auto& g : mine) vm += g.second * std::exp(-g.first * r * r);
                worst_ref = std::max(worst_ref, std::abs(vr - std::exp(-args[0] * r)));
                worst_mine = std::max(worst_mine, std::abs(vm - std::exp(-args[0] * r)));
            }
            std::printf("  fit_slater(zeta %g, lo %g, hi %g, eps %g): libint2 %zu Gaussians, "
                        "error %.1e; libaoint %zu, error %.1e\n",
                        args[0], args[1], args[2], args[3], ref.size(), worst_ref, mine.size(),
                        worst_mine);
            accurate = accurate && worst_ref <= args[3] && worst_mine <= args[3] &&
                       mine.size() <= ref.size() + 10 &&
                       std::is_sorted(mine.begin(), mine.end());
        }
        expect(accurate, "TennoGmEval::fit_slater: the accuracy asked for, as libint2");
    }
    {
        // stg_ng_fit: libint2 declares it only with HAVE_LAPACK, and that
        // declaration does not compile with GCC; the numbers below were
        // printed by libint2 2.13.1 built with -fpermissive and LAPACK.
        struct Fit {
            unsigned n;
            double zeta;
            std::vector<std::pair<double, double>> geminal;
        };
        const std::vector<Fit> reference = {
            {1, 1.0, {{0.638846387228, -0.78658939194}}},
            {2, 1.0, {{0.352282689409, -0.520836048943}, {4.76958596534, -0.402509617102}}},
            {3, 1.0,
             {{0.270026299747, -0.405020376045},
              {1.94219649779, -0.377605574037},
              {24.9382321394, -0.184905274609}}},
            {3, 0.5,
             {{0.114318674629, -1.16341357456},
              {1.15873171395, -0.559584493455},
              {15.4924681556, -0.235344451643}}},
            {6, 1.0,
             {{0.187798137854, -0.259345375891},
              {0.80502890356, -0.324355029764},
              {3.28893386448, -0.207950310344},
              {15.3851944166, -0.118486115177},
              {101.542579533, -0.0604181296735},
              {1574.72257699, -0.0269655266909}}},
            {6, 1.5,
             {{0.321411747666, -0.114393817453},
              {1.19237641106, -0.212341317744},
              {4.6568039774, -0.165612813838},
              {21.7980857952, -0.0991642638107},
              {146.282128886, -0.0508676285967},
              {2396.14620256, -0.0226277531112}}},
        };
        Stats st;
        for (const Fit& f : reference) {
            std::vector<std::pair<double, double>> mine;
            libaoint::stg_ng_fit(f.n, f.zeta, mine);
            if (mine.size() != f.geminal.size()) {
                ++st.failed;
                continue;
            }
            for (std::size_t i = 0; i < mine.size(); ++i) {
                st.check(mine[i].first, f.geminal[i].first, 0.0, 2e-6, "stg_ng_fit exponent");
                st.check(mine[i].second, f.geminal[i].second, 0.0, 2e-6, "stg_ng_fit coefficient");
            }
        }
        st.report("stg_ng_fit vs libint2 (recorded)");
        expect(st.failed == 0, "stg_ng_fit: the fits of libint2");
    }
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    libint2::initialize();
    libaoint::initialize();
    std::printf("utility headers: libaoint vs libint2\n");
    check_sto3g_occupations();
    check_pivoted_cholesky();
    check_deriv_maps();
    check_diis();
    check_soad();
    check_dfbs_generator();
    check_molden();
    check_core_integrals();
    libint2::finalize();
    libaoint::finalize();
    std::printf("%d checks, %d failed\n%s\n", g_checked, g_failed,
                g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
