// SPDX-License-Identifier: Apache-2.0
//
// Example of the molecule and basis set data held by an SCF program (H2O / STO-3G), and
// the function make_context that converts them into a libaoint BasisContext
#pragma once

#include <libaoint.hpp>

#include <array>
#include <utility>
#include <vector>

struct HostAtom {
    int Z;                        // atomic number (used for the point charges of nuclear attraction)
    std::array<double, 3> xyz;    // nuclear coordinates [bohr]
};

struct HostShell {
    int atom;                     // index of the atom the shell belongs to (0 .. atoms.size() - 1)
    int l;                        // angular momentum (0 = s, 1 = p, 2 = d, ...)
    bool pure;                    // false: Cartesian, true: real spherical harmonics
    std::vector<double> alpha;    // primitive exponents [bohr^-2]
    std::vector<double> coeff;    // contraction coefficients (may be left unnormalized)
};

// Nuclei of H2O (in the yz plane, bohr)
inline std::vector<HostAtom> h2o_atoms()
{
    return {
        {8, {0.0,  0.0,    0.0}},     // 0: O
        {1, {0.0,  1.4305, 1.1072}},  // 1: H1
        {1, {0.0, -1.4305, 1.1072}},  // 2: H2
    };
}

// STO-3G basis set. The SP shell of O is stored as two shells: an s component (l = 0) and a p component (l = 1)
// Exponents and coefficients are the STO-3G data, version 1, from Basis Set Exchange (https://www.basissetexchange.org)
// Original paper: W. J. Hehre, R. F. Stewart, J. A. Pople, J. Chem. Phys. 51, 2657 (1969)
inline std::vector<HostShell> h2o_sto3g_shells()
{
    const std::vector<double> o1s{130.7093214, 23.80886605, 6.443608313};
    const std::vector<double> o2sp{5.033151319, 1.169596125, 0.3803889600};
    const std::vector<double> h1s{3.425250914, 0.6239137298, 0.1688554040};
    const std::vector<double> c1s{0.1543289673, 0.5353281423, 0.4446345422};
    return {
        {0, 0, false, o1s, c1s},                                                  // O 1s
        {0, 0, false, o2sp, {-0.09996722919, 0.3995128261, 0.7001154689}},       // O 2s
        {0, 1, false, o2sp, {0.1559162750, 0.6076837186, 0.3919573931}},         // O 2p
        {1, 0, false, h1s, c1s},                                                  // H1 1s
        {2, 0, false, h1s, c1s},                                                  // H2 1s
    };
}

// Create a BasisContext from the host-side data. Each shell is centered on the atom it belongs to
inline libaoint::BasisContext make_context(const std::vector<HostAtom>& atoms,
                                           const std::vector<HostShell>& host_shells)
{
    std::vector<libaoint::Shell> shells;
    std::vector<int> shell2atom;
    shells.reserve(host_shells.size());
    shell2atom.reserve(host_shells.size());
    for (const HostShell& hs : host_shells) {
        shells.emplace_back(hs.alpha,
                            std::vector<libaoint::Shell::Contraction>{{hs.l, hs.pure, hs.coeff}},
                            atoms[hs.atom].xyz);
        shell2atom.push_back(hs.atom);
    }
    return libaoint::BasisContext(shells, shell2atom);
}

// Point charges for nuclear attraction (atomic numbers and nuclear coordinates). The i-th charge is the i-th atom
inline std::vector<std::pair<double, std::array<double, 3>>> point_charges(
    const std::vector<HostAtom>& atoms)
{
    std::vector<std::pair<double, std::array<double, 3>>> charges;
    for (const HostAtom& a : atoms) {
        charges.push_back({static_cast<double>(a.Z), a.xyz});
    }
    return charges;
}
