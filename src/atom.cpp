// SPDX-License-Identifier: Apache-2.0

#include "liberi/atom.h"

#include <array>
#include <cctype>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace liberi {

namespace {

constexpr std::array<const char*, 119> kElementSymbols = {
    "X",
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg",
    "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs",
    "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
};

std::string lower(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

int element_to_atomic_number(const std::string& symbol)
{
    const std::string key = lower(symbol);
    for (std::size_t Z = 1; Z < kElementSymbols.size(); ++Z) {
        if (lower(kElementSymbols[Z]) == key) return static_cast<int>(Z);
    }
    return 0;
}

std::string atomic_number_to_element(int Z)
{
    if (Z < 0 || Z >= static_cast<int>(kElementSymbols.size())) return "X";
    return kElementSymbols[static_cast<std::size_t>(Z)];
}

std::vector<Atom> read_dotxyz(std::istream& is, double bohr_to_angstrom)
{
    std::string line;
    if (!std::getline(is, line)) {
        throw std::runtime_error("liberi::read_dotxyz: empty input");
    }
    std::size_t natom = 0;
    {
        std::istringstream iss(line);
        if (!(iss >> natom)) {
            throw std::runtime_error("liberi::read_dotxyz: first line must hold the atom count");
        }
    }
    std::getline(is, line);  // comment line
    const double to_bohr = 1.0 / bohr_to_angstrom;
    std::vector<Atom> atoms;
    atoms.reserve(natom);
    for (std::size_t i = 0; i < natom; ++i) {
        if (!std::getline(is, line)) {
            throw std::runtime_error("liberi::read_dotxyz: fewer atoms than declared");
        }
        std::istringstream iss(line);
        std::string symbol;
        double x = 0, y = 0, z = 0;
        if (!(iss >> symbol >> x >> y >> z)) {
            throw std::runtime_error("liberi::read_dotxyz: malformed atom line: " + line);
        }
        Atom a;
        a.atomic_number = element_to_atomic_number(symbol);
        if (a.atomic_number == 0) {
            throw std::runtime_error("liberi::read_dotxyz: unknown element " + symbol);
        }
        a.x = x * to_bohr;
        a.y = y * to_bohr;
        a.z = z * to_bohr;
        atoms.push_back(a);
    }
    return atoms;
}

}  // namespace liberi
