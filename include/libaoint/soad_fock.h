// SPDX-License-Identifier: Apache-2.0
//
// Superposition-of-atomic-densities (SOAD) guess: the density matrix of the
// non-interacting neutral atoms in a minimal basis, and the two-electron
// part of the Fock matrix it generates in another basis.  Same interface as
// libint2's <libint2/soad_fock.h>; needs Eigen.

#pragma once

#include "libaoint/atom.h"
#include "libaoint/basis.h"
#include "libaoint/chemistry/sto3g_atomic_density.h"
#include "libaoint/engine.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libaoint {

/// The SOAD density matrix in the STO-3G basis of `atoms`: diagonal, each
/// function carrying half its occupation number in the spherically averaged
/// ground state of its atom (sto3g_ao_occupation_vector), so that the trace
/// is half the number of electrons.
inline Eigen::MatrixXd compute_soad(const std::vector<Atom>& atoms)
{
    std::size_t nao = 0;
    for (const auto& atom : atoms) {
        nao += sto3g_num_ao(static_cast<std::size_t>(atom.atomic_number));
    }
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nao),
                                              static_cast<Eigen::Index>(nao));
    Eigen::Index ao = 0;
    for (const auto& atom : atoms) {
        const auto& occupations =
            sto3g_ao_occupation_vector<double>(static_cast<std::size_t>(atom.atomic_number));
        for (const double occupation : occupations) {
            D(ao, ao) = 0.5 * occupation;
            ++ao;
        }
    }
    return D;
}

/// The two-electron part of the Fock matrix of the SOAD density in the
/// basis `obs`:
///     F_ab = sum_c D_cc [2 (ab|cc) - (ac|bc)],
/// a, b in `obs`, c in `minbs`, D = compute_soad(atoms).
/// @param minbs  the STO-3G basis of `atoms`, its functions in the order of
///               compute_soad()
/// @throw std::logic_error if `minbs` does not have as many functions as
///        the SOAD density
inline Eigen::MatrixXd compute_soad_fock(const BasisSet& obs, const BasisSet& minbs,
                                         const std::vector<Atom>& atoms)
{
    const Eigen::MatrixXd D = compute_soad(atoms);
    const long minbs_nbf = minbs.nbf();
    const long minbs_nbf_eff = minbs_nbf < 0 ? 0L : minbs_nbf;
    if (static_cast<std::size_t>(D.rows()) != static_cast<std::size_t>(minbs_nbf_eff)) {
        throw std::logic_error(
            "libaoint::compute_soad_fock: minbs is not the STO-3G basis of the atoms");
    }
    const long obs_nbf = obs.nbf();
    const Eigen::Index nbf = obs_nbf > 0 ? static_cast<Eigen::Index>(obs_nbf) : Eigen::Index(0);
    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(nbf, nbf);
    if (nbf == 0 || D.rows() == 0) return F;

    Engine engine(Operator::coulomb, std::max(obs.max_nprim(), minbs.max_nprim()),
                  static_cast<int>(std::max(obs.max_l(), minbs.max_l())), 0,
                  std::numeric_limits<double>::epsilon());
    const auto& results = engine.results();
    const auto obs_first = obs.shell2bf();
    const auto min_first = minbs.shell2bf();
    for (std::size_t s1 = 0; s1 < obs.size(); ++s1) {
        const auto bf1 = static_cast<Eigen::Index>(obs_first[s1]);
        const auto n1 = static_cast<Eigen::Index>(obs[s1].size());
        for (std::size_t s2 = 0; s2 <= s1; ++s2) {
            const auto bf2 = static_cast<Eigen::Index>(obs_first[s2]);
            const auto n2 = static_cast<Eigen::Index>(obs[s2].size());
            for (std::size_t s3 = 0; s3 < minbs.size(); ++s3) {
                const auto bf3 = static_cast<Eigen::Index>(min_first[s3]);
                const auto n3 = static_cast<Eigen::Index>(minbs[s3].size());
                // Coulomb: (s1 s2|s3 s3), the diagonal of the last pair
                engine.compute(obs[s1], obs[s2], minbs[s3], minbs[s3]);
                if (const double* J = results[0]) {
                    for (Eigen::Index f1 = 0; f1 < n1; ++f1) {
                        for (Eigen::Index f2 = 0; f2 < n2; ++f2) {
                            double sum = 0.0;
                            for (Eigen::Index f3 = 0; f3 < n3; ++f3) {
                                sum += D(bf3 + f3, bf3 + f3) *
                                       J[((f1 * n2 + f2) * n3 + f3) * n3 + f3];
                            }
                            F(bf1 + f1, bf2 + f2) += 2.0 * sum;
                        }
                    }
                }
                // exchange: (s1 s3|s2 s3)
                engine.compute(obs[s1], minbs[s3], obs[s2], minbs[s3]);
                if (const double* K = results[0]) {
                    for (Eigen::Index f1 = 0; f1 < n1; ++f1) {
                        for (Eigen::Index f2 = 0; f2 < n2; ++f2) {
                            double sum = 0.0;
                            for (Eigen::Index f3 = 0; f3 < n3; ++f3) {
                                sum += D(bf3 + f3, bf3 + f3) *
                                       K[((f1 * n3 + f3) * n2 + f2) * n3 + f3];
                            }
                            F(bf1 + f1, bf2 + f2) -= sum;
                        }
                    }
                }
            }
            if (s1 != s2) {
                F.block(bf2, bf1, n2, n1) = F.block(bf1, bf2, n1, n2).transpose();
            }
        }
    }
    return F;
}

}  // namespace libaoint
