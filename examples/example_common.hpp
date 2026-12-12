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

// 6-31G* for H and O, Basis Set Exchange, data version 1 (https://www.basissetexchange.org).
// H: Ditchfield, Hehre and Pople, J. Chem. Phys. 54, 724 (1971).
// O: Hehre, Ditchfield and Pople, J. Chem. Phys. 56, 2257 (1972).
// O polarization: Hariharan and Pople, Theor. Chim. Acta 28, 213 (1973).
inline const char* const kEmbedded631gs = R"(****
H 0
S 3 1.00
     18.73113696   0.03349460434
     2.825394365    0.2347269535
    0.6401216923    0.8137573261
S 1 1.00
    0.1612777588       1.0000000
****
O 0
S 6 1.00
     5484.671660  0.001831074430
     825.2349460   0.01395017220
     188.0469580   0.06844507810
     52.96450000    0.2327143360
     16.89757040    0.4701928980
     5.799635340    0.3585208530
SP 3 1.00
     15.53961625   -0.1107775495   0.07087426823
     3.599933586   -0.1480262627    0.3397528391
     1.013761750     1.130767015    0.7271585773
SP 1 1.00
    0.2700058226     1.000000000     1.000000000
D 1 1.00
    0.8000000000       1.0000000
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
