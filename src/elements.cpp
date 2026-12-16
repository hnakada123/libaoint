// SPDX-License-Identifier: Apache-2.0
//
// Periodic-table element metadata (`chemistry::get_element_info`) and symbol /
// atomic-number lookup helpers.

#include "libaoint/chemistry/elements.h"
#include "libaoint/atom.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace libaoint {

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

// English names in the order of the atomic numbers, with the spellings
// "aluminum" and "cesium" that libint2 uses.
constexpr std::array<const char*, 119> kElementNames = {
    "",
    "hydrogen",     "helium",       "lithium",     "beryllium",   "boron",
    "carbon",       "nitrogen",     "oxygen",      "fluorine",    "neon",
    "sodium",       "magnesium",    "aluminum",    "silicon",     "phosphorus",
    "sulfur",       "chlorine",     "argon",       "potassium",   "calcium",
    "scandium",     "titanium",     "vanadium",    "chromium",    "manganese",
    "iron",         "cobalt",       "nickel",      "copper",      "zinc",
    "gallium",      "germanium",    "arsenic",     "selenium",    "bromine",
    "krypton",      "rubidium",     "strontium",   "yttrium",     "zirconium",
    "niobium",      "molybdenum",   "technetium",  "ruthenium",   "rhodium",
    "palladium",    "silver",       "cadmium",     "indium",      "tin",
    "antimony",     "tellurium",    "iodine",      "xenon",       "cesium",
    "barium",       "lanthanum",    "cerium",      "praseodymium", "neodymium",
    "promethium",   "samarium",     "europium",    "gadolinium",  "terbium",
    "dysprosium",   "holmium",      "erbium",      "thulium",     "ytterbium",
    "lutetium",     "hafnium",      "tantalum",    "tungsten",    "rhenium",
    "osmium",       "iridium",      "platinum",    "gold",        "mercury",
    "thallium",     "lead",         "bismuth",     "polonium",    "astatine",
    "radon",        "francium",     "radium",      "actinium",    "thorium",
    "protactinium", "uranium",      "neptunium",   "plutonium",   "americium",
    "curium",       "berkelium",    "californium", "einsteinium", "fermium",
    "mendelevium",  "nobelium",     "lawrencium",  "rutherfordium", "dubnium",
    "seaborgium",   "bohrium",      "hassium",     "meitnerium",  "darmstadtium",
    "roentgenium",  "copernicium",  "nihonium",    "flerovium",   "moscovium",
    "livermorium",  "tennessine",   "oganesson",
};

std::string lower_ascii(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

namespace chemistry {

const std::vector<element>& get_element_info()
{
    static const std::vector<element> elements = [] {
        std::vector<element> v;
        v.reserve(kElementSymbols.size() - 1);
        for (std::size_t Z = 1; Z < kElementSymbols.size(); ++Z) {
            v.push_back(element{static_cast<unsigned short>(Z), kElementNames[Z],
                                kElementSymbols[Z]});
        }
        return v;
    }();
    return elements;
}

}  // namespace chemistry

int element_to_atomic_number(const std::string& symbol)
{
    const std::string key = lower_ascii(symbol);
    for (std::size_t Z = 1; Z < kElementSymbols.size(); ++Z) {
        if (lower_ascii(kElementSymbols[Z]) == key) return static_cast<int>(Z);
    }
    return 0;
}

std::string atomic_number_to_element(int Z)
{
    if (Z < 0 || Z >= static_cast<int>(kElementSymbols.size())) return "X";
    return kElementSymbols[static_cast<std::size_t>(Z)];
}

}  // namespace libaoint
