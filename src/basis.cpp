// SPDX-License-Identifier: Apache-2.0

#include "liberi/basis.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifndef LIBERI_DATADIR
#define LIBERI_DATADIR ""
#endif

namespace liberi {

namespace {

std::string trim(const std::string& s)
{
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string lower(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

double parse_fortran_double(std::string token)
{
    for (auto& c : token) {
        if (c == 'D' || c == 'd') c = 'E';
    }
    std::size_t pos = 0;
    const double v = std::stod(token, &pos);
    if (pos != token.size()) {
        throw std::runtime_error("liberi: cannot parse number '" + token + "'");
    }
    return v;
}

// Gaussian's convention (see gaussian.com/basissets): the 3-21G, 4-31G and
// 6-31G families (with or without polarization stars, but not 6-311G or the
// 6-31G(d) spellings) use Cartesian d shells.
bool gaussian_cartesian_d_convention(const std::string& name)
{
    if (name.rfind("3-21", 0) == 0 || name.rfind("4-31g", 0) == 0) return true;
    if (name.rfind("6-31", 0) == 0 && name.size() > 4 && name[4] != '1') {
        const auto g = name.find('g');
        if (g == std::string::npos) return false;
        if (g + 1 == name.size()) return true;
        return name[g + 1] == '*' || name[g + 1] == 's';
    }
    return false;
}

std::vector<std::string> name_components(const std::string& canonical)
{
    if (canonical.rfind("aug-cc-pv", 0) == 0 &&
        canonical.find("cabs") == std::string::npos) {
        const std::string base = canonical.substr(4);
        return {base, "augmentation-" + base};
    }
    return {canonical};
}

std::string find_basis_file(const std::string& component)
{
    namespace fs = std::filesystem;
    const fs::path root(BasisSet::data_path());
    std::vector<std::string> names{component};
    std::string alt = component;
    std::replace(alt.begin(), alt.end(), '*', 's');
    if (alt != component) names.push_back(alt);
    for (const auto& n : names) {
        for (const auto& dir : {root / "basis", root}) {
            const fs::path p = dir / (n + ".g94");
            std::error_code ec;
            if (fs::is_regular_file(p, ec)) return p.string();
        }
    }
    throw std::runtime_error("liberi::BasisSet: basis set file " + component +
                             ".g94 not found under " + root.string() +
                             " (set LIBERI_DATA_PATH or LIBINT_DATA_PATH)");
}

}  // namespace

std::string BasisSet::canonicalize_name(const std::string& name)
{
    return lower(name);
}

std::string BasisSet::data_path()
{
    for (const char* var : {"LIBERI_DATA_PATH", "LIBINT_DATA_PATH"}) {
        const char* v = std::getenv(var);
        if (v != nullptr && v[0] != '\0') return v;
    }
    return LIBERI_DATADIR;
}

std::vector<std::vector<Shell>> BasisSet::read_g94_basis_library(
    const std::string& file_dot_g94,
    bool force_cartesian_d,
    bool throw_if_missing)
{
    std::ifstream is(file_dot_g94);
    if (!is) {
        if (throw_if_missing) {
            throw std::runtime_error("liberi::BasisSet: cannot open " + file_dot_g94);
        }
        return {};
    }
    std::vector<std::vector<Shell>> by_element(119);

    auto next_line = [&is](std::string& line) -> bool {
        while (std::getline(is, line)) {
            line = trim(line);
            if (line.empty() || line[0] == '!') continue;
            return true;
        }
        return false;
    };

    std::string line;
    int Z = -1;  // current element, -1 = expecting an element line
    while (next_line(line)) {
        if (line == "****") {
            Z = -1;
            continue;
        }
        std::istringstream iss(line);
        if (Z < 0) {
            std::string symbol;
            iss >> symbol;
            Z = element_to_atomic_number(symbol);
            if (Z == 0) {
                throw std::runtime_error("liberi::BasisSet: unknown element '" + symbol +
                                         "' in " + file_dot_g94);
            }
            continue;
        }
        std::string label;
        std::size_t nprim = 0;
        std::string scale_token = "1.0";
        iss >> label >> nprim;
        iss >> scale_token;
        const double scale = parse_fortran_double(scale_token);
        const double exp_scale = scale * scale;
        label = lower(label);
        if (nprim == 0) {
            throw std::runtime_error("liberi::BasisSet: malformed shell line '" + line +
                                     "' in " + file_dot_g94);
        }
        const bool sp = (label == "sp" || label == "l");
        std::vector<double> exps(nprim), c1(nprim), c2(nprim);
        for (std::size_t p = 0; p < nprim; ++p) {
            if (!next_line(line)) {
                throw std::runtime_error("liberi::BasisSet: unexpected end of " + file_dot_g94);
            }
            std::istringstream ps(line);
            std::string te, tc1, tc2;
            ps >> te >> tc1;
            exps[p] = parse_fortran_double(te) * exp_scale;
            c1[p] = parse_fortran_double(tc1);
            if (sp) {
                ps >> tc2;
                c2[p] = parse_fortran_double(tc2);
            }
        }
        auto& shells = by_element[static_cast<std::size_t>(Z)];
        auto add_shell = [&](int l, const std::vector<double>& coeff) {
            const bool pure = force_cartesian_d ? (l > 2) : (l > 1);
            shells.emplace_back(svector<double>(exps.begin(), exps.end()),
                                svector<Shell::Contraction>{Shell::Contraction{
                                    l, pure, svector<double>(coeff.begin(), coeff.end())}},
                                std::array<double, 3>{{0.0, 0.0, 0.0}});
        };
        if (sp) {
            add_shell(0, c1);
            add_shell(1, c2);
        } else {
            if (label.size() != 1) {
                throw std::runtime_error("liberi::BasisSet: unsupported shell label '" +
                                         label + "' in " + file_dot_g94);
            }
            add_shell(Shell::am_symbol_to_l(label[0]), c1);
        }
    }
    return by_element;
}

BasisSet::BasisSet(std::string name, const std::vector<Atom>& atoms,
                   bool throw_if_no_match)
    : name_(std::move(name))
{
    const std::string canonical = canonicalize_name(name_);
    const bool force_cartesian_d = gaussian_cartesian_d_convention(canonical);
    std::vector<std::vector<std::vector<Shell>>> components;
    for (const auto& comp : name_components(canonical)) {
        components.push_back(
            read_g94_basis_library(find_basis_file(comp), force_cartesian_d, true));
    }
    for (const auto& atom : atoms) {
        const auto Z = static_cast<std::size_t>(atom.atomic_number);
        bool found = false;
        for (const auto& comp : components) {
            if (Z >= comp.size() || comp[Z].empty()) continue;
            found = true;
            for (auto shell : comp[Z]) {
                shell.move({{atom.x, atom.y, atom.z}});
                push_back(std::move(shell));
            }
        }
        if (!found && throw_if_no_match) {
            throw std::runtime_error("liberi::BasisSet: basis " + name_ +
                                     " has no functions for element " +
                                     atomic_number_to_element(atom.atomic_number));
        }
    }
    init();
    init_atoms(atoms);
}

BasisSet::BasisSet(const std::vector<Atom>& atoms,
                   const std::vector<std::vector<Shell>>& element_bases,
                   std::string name,
                   bool throw_if_no_match)
    : name_(std::move(name))
{
    for (const auto& atom : atoms) {
        const auto Z = static_cast<std::size_t>(atom.atomic_number);
        if (Z >= element_bases.size() || element_bases[Z].empty()) {
            if (throw_if_no_match) {
                throw std::runtime_error("liberi::BasisSet: no shells for element " +
                                         atomic_number_to_element(atom.atomic_number));
            }
            continue;
        }
        for (auto shell : element_bases[Z]) {
            shell.move({{atom.x, atom.y, atom.z}});
            push_back(std::move(shell));
        }
    }
    init();
    init_atoms(atoms);
}

BasisSet::BasisSet(std::vector<Shell> shells) : base_type(std::move(shells))
{
    init();
}

void BasisSet::set_pure(bool solid)
{
    for (auto& shell : *this) {
        for (auto& c : shell.contr) c.pure = solid;
    }
    init();
}

void BasisSet::init()
{
    nbf_ = static_cast<long>(nbf(*this));
    shell2bf_ = compute_shell2bf(*this);
}

void BasisSet::init_atoms(const std::vector<Atom>& atoms)
{
    shell2atom_ = shell2atom(*this, atoms);
    atom2shell_ = atom2shell(atoms, *this);
}

std::vector<long> BasisSet::shell2atom(const std::vector<Atom>& atoms) const
{
    return shell2atom(*this, atoms);
}

std::vector<long> BasisSet::shell2atom(const std::vector<Shell>& shells,
                                       const std::vector<Atom>& atoms)
{
    std::vector<long> result;
    result.reserve(shells.size());
    for (const auto& s : shells) {
        long idx = -1;
        for (std::size_t a = 0; a < atoms.size(); ++a) {
            if (s.O[0] == atoms[a].x && s.O[1] == atoms[a].y && s.O[2] == atoms[a].z) {
                idx = static_cast<long>(a);
                break;
            }
        }
        result.push_back(idx);
    }
    return result;
}

std::vector<std::vector<long>> BasisSet::atom2shell(const std::vector<Atom>& atoms,
                                                    const std::vector<Shell>& shells)
{
    std::vector<std::vector<long>> result(atoms.size());
    const auto s2a = shell2atom(shells, atoms);
    for (std::size_t s = 0; s < s2a.size(); ++s) {
        if (s2a[s] >= 0) result[static_cast<std::size_t>(s2a[s])].push_back(static_cast<long>(s));
    }
    return result;
}

std::size_t BasisSet::nbf(const std::vector<Shell>& shells)
{
    std::size_t n = 0;
    for (const auto& s : shells) n += s.size();
    return n;
}

std::size_t BasisSet::max_nprim(const std::vector<Shell>& shells)
{
    std::size_t n = 0;
    for (const auto& s : shells) n = std::max(n, s.nprim());
    return n;
}

int BasisSet::max_l(const std::vector<Shell>& shells)
{
    int l = 0;
    for (const auto& s : shells) {
        for (const auto& c : s.contr) l = std::max(l, c.l);
    }
    return l;
}

std::vector<std::size_t> BasisSet::compute_shell2bf(const std::vector<Shell>& shells)
{
    std::vector<std::size_t> result;
    result.reserve(shells.size());
    std::size_t n = 0;
    for (const auto& s : shells) {
        result.push_back(n);
        n += s.size();
    }
    return result;
}

}  // namespace liberi
