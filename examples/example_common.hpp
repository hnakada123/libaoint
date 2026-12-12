// SPDX-License-Identifier: Apache-2.0
//
// Shared by the examples: a small molecule and a basis set to run on when no
// basis library is installed.

#pragma once

#include <libaoint.hpp>

#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace example {

// 6-31G* for H and O, from the Basis Set Exchange
// (https://www.basissetexchange.org); Hehre, Ditchfield, Pople, J. Chem.
// Phys. 56, 2257 (1972); Hariharan, Pople, Theor. Chim. Acta 28, 213 (1973).
inline const char* const kEmbedded631gs = R"(****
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

inline const char* const kWaterXyz = "3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.469\nH 0.000 -0.757 -0.469\n";

// The named basis set from the basis library; "6-31g*" falls back to the
// copy embedded above when no library is found.
inline libaoint::BasisSet make_basis(const std::string& name, const std::vector<libaoint::Atom>& atoms)
{
    try {
        return libaoint::BasisSet(name, atoms, true);
    } catch (const std::exception&) {
        if (name != "6-31g*") throw;
    }
    // fall back to the embedded copy
    const auto file = std::filesystem::temp_directory_path() / "libaoint_example_6-31gs.g94";
    {
        std::ofstream os(file);
        os << kEmbedded631gs;
    }
    // Pople basis: Cartesian d, as libint2 / Gaussian
    auto lib = libaoint::BasisSet::read_g94_basis_library(file.string(), true);
    std::filesystem::remove(file);
    return libaoint::BasisSet(atoms, lib, name);
}

}  // namespace example
