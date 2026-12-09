// SPDX-License-Identifier: Apache-2.0

#include "libaoint/atom.h"

#include "libaoint/chemistry/elements.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <istream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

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
// "aluminum" and "cesium" that libint2 uses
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

std::string lower(std::string s)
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

namespace {

using UnitCell = std::array<std::array<double, 3>, 3>;

// The .xyz reader.  With `cell`, the lines after the comment hold, besides
// the atoms, the three unit cell vectors: lines with the labels AA, BB and
// CC (in any case) in place of an element symbol.
std::vector<Atom> parse_dotxyz(std::istream& is, double bohr_to_angstrom, UnitCell* cell)
{
    const std::string who = cell != nullptr ? "libaoint::read_dotxyz_pbc" : "libaoint::read_dotxyz";
    if (!(bohr_to_angstrom > 0.0) || !std::isfinite(bohr_to_angstrom)) {
        throw std::invalid_argument(who + ": bohr_to_angstrom must be positive");
    }
    constexpr std::size_t kMaxXyzLineBytes = 1024u * 1024u;  // 1 MiB cap per line
    auto read_bounded_line = [&](std::string& out) -> bool {
        out.clear();
        char ch = '\0';
        while (is.get(ch)) {
            if (ch == '\n') return true;
            if (out.size() >= kMaxXyzLineBytes) {
                throw std::logic_error(who + ": line exceeds 1 MiB limit");
            }
            out.push_back(ch);
        }
        return !out.empty();
    };

    std::string line;
    if (!read_bounded_line(line)) {
        throw std::logic_error(who + ": empty input");
    }
    // numbers are read in the "C" format whatever the locale of the program
    std::size_t natom = 0;
    {
        std::istringstream iss(line);
        iss.imbue(std::locale::classic());
        long long natom_signed = -1;
        if (!(iss >> natom_signed) || natom_signed < 0) {
            throw std::logic_error(who + ": first line must hold a non-negative atom count");
        }
        const auto natom_u = static_cast<unsigned long long>(natom_signed);
        if (natom_u > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max() - 3)) {
            throw std::logic_error(who + ": atom count exceeds size limit");
        }
        natom = static_cast<std::size_t>(natom_u);
    }
    read_bounded_line(line);  // comment line
    const double to_bohr = 1.0 / bohr_to_angstrom;
    if (!std::isfinite(to_bohr)) {
        throw std::invalid_argument(who + ": bohr_to_angstrom is too small");
    }
    std::vector<Atom> atoms;
    constexpr std::size_t kInitialReserveCap = 1024;
    atoms.reserve(std::min(natom, kInitialReserveCap));
    std::array<bool, 3> have_vector{{false, false, false}};
    if (cell != nullptr) *cell = UnitCell{};
    const std::size_t nlines = natom + (cell != nullptr ? 3 : 0);
    for (std::size_t i = 0; i < nlines; ++i) {
        if (!read_bounded_line(line)) {
            throw std::logic_error(who + ": " + std::to_string(nlines) +
                                   " lines of coordinates expected, " + std::to_string(i) +
                                   " found");
        }
        std::istringstream iss(line);
        iss.imbue(std::locale::classic());
        std::string symbol;
        double x = 0, y = 0, z = 0;
        if (!(iss >> symbol >> x >> y >> z)) {
            throw std::logic_error(who + ": malformed line at entry " + std::to_string(i + 1));
        }
        const double xb = x * to_bohr;
        const double yb = y * to_bohr;
        const double zb = z * to_bohr;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            !std::isfinite(xb) || !std::isfinite(yb) || !std::isfinite(zb)) {
            throw std::logic_error(who + ": non-finite coordinate at entry " +
                                   std::to_string(i + 1));
        }
        if (cell != nullptr) {
            const std::string label = lower(symbol);
            const int axis = label == "aa" ? 0 : label == "bb" ? 1 : label == "cc" ? 2 : -1;
            if (axis >= 0) {
                const auto k = static_cast<std::size_t>(axis);
                if (have_vector[k]) {
                    throw std::logic_error(who + ": unit cell vector " + std::string(2, "ABC"[k]) +
                                           " is given more than once at entry " +
                                           std::to_string(i + 1));
                }
                have_vector[k] = true;
                (*cell)[k] = {xb, yb, zb};
                continue;
            }
        }
        Atom a;
        a.atomic_number = element_to_atomic_number(symbol);
        if (a.atomic_number == 0) {
            throw std::logic_error(who + ": unknown element at entry " + std::to_string(i + 1));
        }
        if (atoms.size() == natom) {
            throw std::logic_error(who + ": more atoms than declared");
        }
        a.x = xb;
        a.y = yb;
        a.z = zb;
        atoms.push_back(a);
    }
    if (cell != nullptr) {
        for (std::size_t k = 0; k < 3; ++k) {
            if (!have_vector[k]) {
                throw std::logic_error(who + ": unit cell vector " + std::string(2, "ABC"[k]) +
                                       " is missing");
            }
        }
    }
    return atoms;
}

}  // namespace

std::vector<Atom> read_dotxyz(std::istream& is, double bohr_to_angstrom)
{
    return parse_dotxyz(is, bohr_to_angstrom, nullptr);
}

std::tuple<std::vector<Atom>, std::array<std::array<double, 3>, 3>> read_dotxyz_pbc(
    std::istream& is, double bohr_to_angstrom)
{
    UnitCell cell{};
    auto atoms = parse_dotxyz(is, bohr_to_angstrom, &cell);
    return std::make_tuple(std::move(atoms), cell);
}

}  // namespace libaoint
