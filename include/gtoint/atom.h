// SPDX-License-Identifier: Apache-2.0
//
// Atom and .xyz reader, modelled on libint2/atom.h.

#pragma once

#include <array>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

namespace gtoint {

/// Conversion factor used by read_dotxyz (CODATA 2018 Bohr radius in
/// Angstrom, the libint2 default).
inline constexpr double angstrom_to_bohr = 1.0 / 0.529177210903;

struct Atom {
    int atomic_number = 0;
    double x = 0.0;  ///< Bohr
    double y = 0.0;
    double z = 0.0;

    bool operator==(const Atom& other) const
    {
        return atomic_number == other.atomic_number && x == other.x &&
               y == other.y && z == other.z;
    }
    bool operator!=(const Atom& other) const { return !(*this == other); }
};

/// Element symbol -> atomic number (case insensitive); 0 if unknown.
int element_to_atomic_number(const std::string& symbol);
/// Atomic number -> element symbol ("X" if out of range).
std::string atomic_number_to_element(int Z);

/// Reads an XMol .xyz stream (coordinates in Angstrom) and returns the atoms
/// with coordinates converted to Bohr.
std::vector<Atom> read_dotxyz(std::istream& is,
                              double bohr_to_angstrom = 1.0 / angstrom_to_bohr);

/// Converts atoms to point charges (atomic number, position): the parameters
/// of Operator::nuclear, see Engine::set_params.
inline std::vector<std::pair<double, std::array<double, 3>>> make_point_charges(
    const std::vector<Atom>& atoms)
{
    std::vector<std::pair<double, std::array<double, 3>>> charges;
    charges.reserve(atoms.size());
    for (const auto& atom : atoms) {
        charges.emplace_back(static_cast<double>(atom.atomic_number),
                             std::array<double, 3>{{atom.x, atom.y, atom.z}});
    }
    return charges;
}

}  // namespace gtoint
