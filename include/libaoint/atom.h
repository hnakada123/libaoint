// SPDX-License-Identifier: Apache-2.0
//
// Atom and .xyz reader, modelled on libint2/atom.h.

#pragma once

#include "libaoint/braket.h"

#include <array>
#include <cmath>
#include <iosfwd>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace libaoint {

/// The Bohr radius in Angstrom according to the CODATA adjustments of the
/// fundamental constants.
namespace constants {
struct codata_2022 {
    static constexpr double bohr_to_angstrom = 0.529177210544;
    static constexpr double angstrom_to_bohr = 1 / bohr_to_angstrom;
};
struct codata_2018 {
    static constexpr double bohr_to_angstrom = 0.529177210903;
    static constexpr double angstrom_to_bohr = 1 / bohr_to_angstrom;
};
struct codata_2014 {
    static constexpr double bohr_to_angstrom = 0.52917721067;
    static constexpr double angstrom_to_bohr = 1 / bohr_to_angstrom;
};
struct codata_2010 {
    static constexpr double bohr_to_angstrom = 0.52917721092;
    static constexpr double angstrom_to_bohr = 1 / bohr_to_angstrom;
};
}  // namespace constants

/// Conversion factor used by read_dotxyz by default (CODATA 2018, as in
/// libint2).
inline constexpr double angstrom_to_bohr = constants::codata_2018::angstrom_to_bohr;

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
/// with coordinates converted to Bohr.  Element symbols are
/// case-insensitive.
/// @throw std::logic_error if the stream cannot be parsed
std::vector<Atom> read_dotxyz(
    std::istream& is,
    double bohr_to_angstrom = constants::codata_2018::bohr_to_angstrom);

/// Reads an .xyz stream of a periodic system: after the comment line come
/// the declared number of atoms and three more lines with the labels AA, BB
/// and CC (in any case, anywhere among the atoms) that hold the unit cell
/// vectors A, B and C in Angstrom.
/// @return the atoms and the three unit cell vectors, all in Bohr
/// @throw std::logic_error if the stream cannot be parsed, or if a unit cell
///        vector is missing or given twice
std::tuple<std::vector<Atom>, std::array<std::array<double, 3>, 3>> read_dotxyz_pbc(
    std::istream& is,
    double bohr_to_angstrom = constants::codata_2018::bohr_to_angstrom);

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

/// libaoint extension: Gaussian nuclear exponent zeta = 3 / (2 * R_rms^2)
/// (in bohr^-2) from a nuclear RMS charge radius in Bohr.
inline double gaussian_nuclear_exponent_from_rms_radius(double rms_radius_bohr)
{
    if (!(rms_radius_bohr > 0.0) || !std::isfinite(rms_radius_bohr)) {
        throw std::invalid_argument(
            "libaoint::gaussian_nuclear_exponent_from_rms_radius: RMS radius must be finite and positive");
    }
    const double zeta = 1.5 / (rms_radius_bohr * rms_radius_bohr);
    if (!(zeta > 0.0) || !std::isfinite(zeta)) {
        throw std::invalid_argument(
            "libaoint::gaussian_nuclear_exponent_from_rms_radius: computed exponent is non-finite or underflowed");
    }
    return zeta;
}

/// libaoint extension: converts atoms and per-atom Gaussian exponents (0 for a
/// point charge, > 0 in bohr^-2 for a finite Gaussian nucleus) into parameters
/// accepted by Engine::set_params() for Operator::nuclear / opVop and
/// attenuated nuclear operators.
inline GaussianCharges make_gaussian_charges(const std::vector<Atom>& atoms,
                                             const std::vector<double>& zetas)
{
    if (atoms.size() != zetas.size()) {
        throw std::invalid_argument(
            "libaoint::make_gaussian_charges: atoms.size() != zetas.size()");
    }
    GaussianCharges out;
    out.reserve(atoms.size());
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        out.push_back(GaussianCharge{static_cast<double>(atoms[i].atomic_number),
                                     std::array<double, 3>{{atoms[i].x, atoms[i].y, atoms[i].z}},
                                     zetas[i]});
    }
    return out;
}

}  // namespace libaoint
