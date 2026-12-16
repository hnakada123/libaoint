// SPDX-License-Identifier: Apache-2.0

#include "libaoint/basis.h"

#include "initialize_internal.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

#ifndef LIBAOINT_DATADIR
#define LIBAOINT_DATADIR ""
#endif

namespace libaoint {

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

// Reads a number written with a Fortran (D) or C (E) exponent.  The format
// never depends on the locale of the program.
double parse_fortran_double(std::string token, const std::string& display_name,
                            std::size_t line_no)
{
    for (auto& c : token) {
        if (c == 'D' || c == 'd') c = 'E';
    }
    const char* first = token.data();
    const char* last = token.data() + token.size();
    if (first != last && *first == '+') ++first;
    double v = 0;
    const auto result = std::from_chars(first, last, v);
    if (first == last || result.ec != std::errc() || result.ptr != last || !std::isfinite(v)) {
        throw std::logic_error("libaoint::BasisSet: invalid floating-point value at line " +
                               std::to_string(line_no) + " in " + display_name);
    }
    return v;
}

bool is_safe_basis_char(unsigned char ch) noexcept
{
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.' ||
           ch == '*' || ch == '+' || ch == '(' || ch == ')' || ch == ',';
}

void validate_basis_name_raw(const std::string& name)
{
    if (name.empty()) {
        throw std::invalid_argument("libaoint::BasisSet: basis set name must not be empty");
    }
    if (name.front() == '/' || name.front() == '.') {
        throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
    }
    if (name.find("..") != std::string::npos) {
        throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
    }
    for (const char ch : name) {
        const auto uch = static_cast<unsigned char>(ch);
        if (uch < 0x20 || uch == 0x7f || ch == '\\' || ch == ':') {
            throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
        }
        if (ch != '/' && !is_safe_basis_char(uch)) {
            throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
        }
    }
}

void validate_basis_component(const std::string& component)
{
    if (component.empty() || component.front() == '.' ||
        component.find("..") != std::string::npos) {
        throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
    }
    for (const char ch : component) {
        if (!is_safe_basis_char(static_cast<unsigned char>(ch))) {
            throw std::invalid_argument("libaoint::BasisSet: invalid basis set name");
        }
    }
}

// Whether the d shells of the basis set `canonical` are read as Cartesian (six
// functions) rather than pure (five).  Cartesian d shells are the usual
// convention for the Pople split-valence sets 3-21G, 4-31G and 6-31G, but not
// for 6-311G.  A basis set read by name has to come out the same as with
// libint2, so the rule is made to agree with libint2's:
//   3-21...                        Cartesian
//   4-31g...                       Cartesian
//   6-31[+][+]g, ...g*, ...g**     Cartesian (a star may be spelled 's')
//   6-311..., 6-31g(d,p), others   pure
bool pople_cartesian_d(std::string_view canonical)
{
    const auto begins_with = [canonical](std::string_view prefix) {
        return canonical.substr(0, prefix.size()) == prefix;
    };
    if (begins_with("3-21") || begins_with("4-31g")) return true;
    if (!begins_with("6-31") || begins_with("6-311") || canonical.size() == 4) return false;
    const auto g = canonical.find('g');
    if (g == std::string_view::npos) return false;
    const std::string_view polarization = canonical.substr(g + 1);
    return polarization.empty() || polarization.front() == '*' || polarization.front() == 's';
}

// The files that make up the basis set `canonical`.  A basis library in
// libint2's layout stores the diffuse functions of aug-cc-pVXZ apart, in
// augmentation-cc-pvxz.g94, to be read together with cc-pvxz.g94; the
// aug-...-cabs sets are stored whole.
std::vector<std::string> basis_file_stems(const std::string& canonical)
{
    constexpr std::string_view aug = "aug-";
    const bool stored_in_two_files = canonical.compare(0, 9, "aug-cc-pv") == 0 &&
                                     canonical.find("cabs") == std::string::npos;
    if (!stored_in_two_files) return {canonical};
    const std::string without_aug = canonical.substr(aug.size());
    return {without_aug, "augmentation-" + without_aug};
}

// Path of the file of one name component: the existing one of <name>.g94
// and its spelling with 's' for '*', else <name>.g94.
std::string basis_file(const std::filesystem::path& dir, const std::string& component)
{
    namespace fs = std::filesystem;
    validate_basis_component(component);
    fs::path norm_dir = dir.lexically_normal();
    if (!norm_dir.empty() && norm_dir.filename().empty() && norm_dir.has_parent_path() &&
        norm_dir.parent_path() != norm_dir) {
        norm_dir = norm_dir.parent_path();
    }
    const fs::path expected_parent = (norm_dir == ".") ? fs::path() : norm_dir;
    auto resolve_checked = [&](const std::string& stem) -> fs::path {
        const std::string fname = stem + ".g94";
        const fs::path candidate = (norm_dir / fname).lexically_normal();
        if (candidate.filename() != fname || candidate.parent_path() != expected_parent) {
            throw std::invalid_argument("libaoint::BasisSet: invalid basis set path");
        }
        return candidate;
    };
    std::string alt = component;
    std::replace(alt.begin(), alt.end(), '*', 's');
    const fs::path primary = resolve_checked(component);
    std::error_code ec;
    if (alt != component && !fs::is_regular_file(primary, ec)) {
        const fs::path secondary = resolve_checked(alt);
        if (fs::is_regular_file(secondary, ec)) {
            return secondary.string();
        }
    }
    return primary.string();
}

// Angular momentum of a one-letter shell label in Gaussian's convention:
// s p d f g h i j k l m n o q r t ... (with j, unlike Shell::am_symbol)
int gaussian_label_to_l(char label)
{
    if (label == 'j') return 7;
    const int l = Shell::am_symbol_to_l(label);
    return l >= 7 ? l + 1 : l;
}

}  // namespace

std::string BasisSet::file_stem(const std::string& name)
{
    std::string result = lower(name);
    std::replace(result.begin(), result.end(), '/', 'I');
    return result;
}

std::string BasisSet::data_path()
{
    namespace fs = std::filesystem;
    std::string root = LIBAOINT_DATADIR;
    for (const char* var : {"LIBAOINT_DATA_PATH", "LIBINT_DATA_PATH"}) {
#if defined(_MSC_VER)
        char* buf = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&buf, &len, var) == 0 && buf != nullptr) {
            std::unique_ptr<char, decltype(&std::free)> guard(buf, &std::free);
            if (buf[0] != '\0') {
                root = buf;
                break;
            }
        }
#elif defined(__GLIBC__) && defined(_GNU_SOURCE)
        const char* v = ::secure_getenv(var);
        if (v != nullptr && v[0] != '\0') {
            root = v;
            break;
        }
#else
        const char* v = std::getenv(var);
        if (v != nullptr && v[0] != '\0') {
            root = v;
            break;
        }
#endif
    }
    std::error_code ec;
    if (!root.empty()) {
        if (fs::is_directory(fs::path(root) / "basis", ec)) {
            return (fs::path(root) / "basis").string();
        }
        if (fs::is_directory(fs::path(root), ec)) return root;
    }
    throw std::system_error(
        std::make_error_code(std::errc::no_such_file_or_directory),
        "libaoint::BasisSet::data_path(): configured basis data path is not a directory "
        "(set LIBAOINT_DATA_PATH or LIBINT_DATA_PATH to the directory that holds the .g94 files)");
}

std::vector<std::vector<Shell>> BasisSet::read_g94_basis_stream(
    std::istream& is,
    bool force_cartesian_d,
    std::string display_name)
{
    std::vector<std::vector<Shell>> by_element(119);
    std::size_t line_no = 0;
    constexpr std::size_t kMaxBasisLineBytes = 1024u * 1024u;  // 1 MiB cap per line
    auto read_bounded_line = [&](std::string& out) -> bool {
        out.clear();
        char ch = '\0';
        while (is.get(ch)) {
            if (ch == '\n') return true;
            if (out.size() >= kMaxBasisLineBytes) {
                throw std::logic_error("libaoint::BasisSet: line exceeds 1 MiB limit at line " +
                                       std::to_string(line_no + 1) + " in " + display_name);
            }
            out.push_back(ch);
        }
        if (is.bad()) {
            throw std::ios_base::failure("libaoint::BasisSet: I/O error while reading " +
                                         display_name);
        }
        return !out.empty();
    };

    constexpr std::size_t kMaxBasisLines = 10000000u;
    constexpr std::size_t kMaxShellsPerElement = 16384u;
    auto next_line = [&](std::string& line) -> bool {
        while (read_bounded_line(line)) {
            ++line_no;
            if (line_no > kMaxBasisLines) {
                throw std::logic_error("libaoint::BasisSet: line count exceeds limit in " +
                                       display_name);
            }
            line = trim(line);
            if (line.empty() || line[0] == '!') continue;
            return true;
        }
        return false;
    };
    auto malformed = [&](const std::string& what) {
        return std::logic_error("libaoint::BasisSet: " + what + " at line " +
                                std::to_string(line_no) + " in " + display_name);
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
            if (Z == 0) throw malformed("unknown element");
            continue;
        }
        std::string label;
        long long nprim_signed = 0;
        std::string scale_token = "1.0";
        if (!(iss >> label >> nprim_signed) || label.empty() || nprim_signed <= 0) {
            throw malformed("malformed shell header");
        }
        const auto nprim_u = static_cast<unsigned long long>(nprim_signed);
        if (nprim_u > static_cast<unsigned long long>(max_shell_nprim)) {
            throw malformed("primitive count exceeds max_shell_nprim limit");
        }
        const auto nprim = static_cast<std::size_t>(nprim_u);
        iss >> scale_token;
        const double scale = parse_fortran_double(scale_token, display_name, line_no);
        const double exp_scale = scale * scale;
        if (!(exp_scale > 0.0) || !std::isfinite(exp_scale)) {
            throw malformed("invalid exponent scale factor");
        }
        label = lower(label);

        // primitives: exponent and one coefficient, or two for an SP shell
        constexpr std::size_t kInitialPrimReserveCap = 64;
        const std::size_t init_cap = std::min(nprim, kInitialPrimReserveCap);
        std::vector<double> exps, c1, c2;
        exps.reserve(init_cap);
        c1.reserve(init_cap);
        c2.reserve(init_cap);
        std::size_t ncolumns = 0;
        for (std::size_t p = 0; p < nprim; ++p) {
            if (!next_line(line)) throw malformed("unexpected end of file");
            std::istringstream ps(line);
            std::vector<std::string> tokens;
            for (std::string t; ps >> t;) tokens.push_back(t);
            if (tokens.size() < 2) throw malformed("malformed primitive line");
            if (p == 0) ncolumns = tokens.size();
            const double exp_val =
                parse_fortran_double(tokens[0], display_name, line_no) * exp_scale;
            if (!(exp_val > 0.0) || !std::isfinite(exp_val)) {
                throw malformed("non-positive or non-finite primitive exponent");
            }
            exps.push_back(exp_val);
            c1.push_back(parse_fortran_double(tokens[1], display_name, line_no));
            c2.push_back(tokens.size() >= 3 ? parse_fortran_double(tokens[2], display_name, line_no)
                                            : 0.0);
            ncolumns = std::min(ncolumns, tokens.size());
        }
        // "L" is l = 9 in a Gaussian94 file; older files use it for SP
        // shells, which shows in the number of columns
        const bool sp = label == "sp" || (label == "l" && ncolumns >= 3);
        if (sp && ncolumns < 3) throw malformed("SP shell without p coefficients");

        auto& shells = by_element[static_cast<std::size_t>(Z)];
        auto add_shell = [&](int l, const std::vector<double>& coeff) {
            if (shells.size() >= kMaxShellsPerElement) {
                throw malformed("shell count per element exceeds limit");
            }
            const bool pure = l >= (force_cartesian_d ? 3 : 2);
            shells.emplace_back(svector<double>(exps.begin(), exps.end()),
                                svector<Shell::Contraction>{Shell::Contraction{
                                    l, pure, svector<double>(coeff.begin(), coeff.end())}},
                                std::array<double, 3>{{0.0, 0.0, 0.0}});
        };
        if (sp) {
            add_shell(0, c1);
            add_shell(1, c2);
        } else {
            if (label.size() != 1) throw malformed("unsupported shell label");
            int l = 0;
            try {
                l = gaussian_label_to_l(label[0]);
            } catch (const std::invalid_argument&) {
                throw malformed("unsupported shell label");
            }
            add_shell(l, c1);
        }
    }
    return by_element;
}

std::vector<std::vector<Shell>> BasisSet::read_g94_basis_library(
    std::string file_dot_g94,
    bool force_cartesian_d,
    bool throw_if_missing,
    std::string /* locale_name */)
{
    if (file_dot_g94.find('\0') != std::string::npos) {
        throw std::invalid_argument("libaoint::BasisSet: basis file path contains NUL byte");
    }
    const std::string display_name = std::filesystem::path(file_dot_g94).filename().string();
    std::error_code st_ec;
    const auto st = std::filesystem::status(file_dot_g94, st_ec);
    if (!st_ec && std::filesystem::exists(st) && !std::filesystem::is_regular_file(st)) {
        if (throw_if_missing) {
            throw std::ios_base::failure(
                "libaoint::BasisSet: path is not a regular basis file: " + display_name);
        }
        return std::vector<std::vector<Shell>>(119);
    }
    std::ifstream is(file_dot_g94);
    if (!is) {
        if (throw_if_missing) {
            throw std::ios_base::failure("libaoint::BasisSet: cannot open " + display_name);
        }
        return std::vector<std::vector<Shell>>(119);
    }
    if (verbose()) {
        detail::write_verbose_line("libaoint: reading basis set from " + file_dot_g94);
    }
    return read_g94_basis_stream(is, force_cartesian_d, display_name);
}

BasisSet::BasisSet(std::string name, const std::vector<Atom>& atoms,
                   bool throw_if_no_match)
    : name_(std::move(name))
{
    validate_basis_name_raw(name_);
    const std::string canonical = file_stem(name_);
    const bool force_cartesian_d = pople_cartesian_d(canonical);
    const std::filesystem::path dir = data_path();

    // a file of the full name takes precedence over libint2's split into
    // components
    std::vector<std::string> names{canonical};
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(basis_file(dir, canonical), ec)) {
            names = basis_file_stems(canonical);
        }
    }
    std::vector<std::vector<std::vector<Shell>>> components;
    for (const auto& component : names) {
        components.push_back(read_g94_basis_library(basis_file(dir, component),
                                                    force_cartesian_d, throw_if_no_match));
    }
    atom2shell_.assign(atoms.size(), {});
    for (std::size_t a = 0; a < atoms.size(); ++a) {
        const auto& atom = atoms[a];
        const bool valid_Z = atom.atomic_number >= 0;
        const auto Z = valid_Z ? static_cast<std::size_t>(atom.atomic_number) : std::size_t(0);
        bool found = false;
        if (valid_Z) {
            for (const auto& comp : components) {
                if (Z >= comp.size() || comp[Z].empty()) continue;
                found = true;
                for (auto shell : comp[Z]) {
                    shell.move({{atom.x, atom.y, atom.z}});
                    const long sh_idx = static_cast<long>(size());
                    push_back(std::move(shell));
                    shell2atom_.push_back(static_cast<long>(a));
                    atom2shell_[a].push_back(sh_idx);
                }
            }
        }
        if (!found && throw_if_no_match) {
            throw std::logic_error("libaoint::BasisSet: basis " + name_ +
                                   " has no functions for element " +
                                   atomic_number_to_element(atom.atomic_number) + " (Z=" +
                                   std::to_string(atom.atomic_number) + ")");
        }
    }
    reindex();
}

BasisSet::BasisSet(const std::vector<Atom>& atoms,
                   const std::vector<std::vector<Shell>>& element_bases,
                   std::string name,
                   bool throw_if_no_match)
    : name_(std::move(name))
{
    atom2shell_.assign(atoms.size(), {});
    for (std::size_t a = 0; a < atoms.size(); ++a) {
        const auto& atom = atoms[a];
        const bool valid_Z = atom.atomic_number >= 0;
        const auto Z = valid_Z ? static_cast<std::size_t>(atom.atomic_number) : std::size_t(0);
        if (!valid_Z || Z >= element_bases.size() || element_bases[Z].empty()) {
            if (throw_if_no_match) {
                throw std::logic_error("libaoint::BasisSet: no shells for element " +
                                       atomic_number_to_element(atom.atomic_number) + " (Z=" +
                                       std::to_string(atom.atomic_number) + ")");
            }
            continue;
        }
        for (auto shell : element_bases[Z]) {
            shell.move({{atom.x, atom.y, atom.z}});
            const long sh_idx = static_cast<long>(size());
            push_back(std::move(shell));
            shell2atom_.push_back(static_cast<long>(a));
            atom2shell_[a].push_back(sh_idx);
        }
    }
    reindex();
}

BasisSet::BasisSet(const base_type& shells) : base_type(shells)
{
    reindex();
}

BasisSet::BasisSet(base_type&& shells) : base_type(std::move(shells))
{
    reindex();
}

void BasisSet::set_pure(bool solid)
{
    for (auto& shell : *this) {
        for (auto& c : shell.contr) c.pure = solid;
    }
    reindex();
}

void BasisSet::reindex()
{
    const std::size_t total = nbf(*this);
    if (total > static_cast<std::size_t>(std::numeric_limits<long>::max())) {
        throw std::overflow_error(
            "libaoint::BasisSet::reindex: basis function count exceeds long limit");
    }
    nbf_ = static_cast<long>(total);
    shell2bf_ = compute_shell2bf(*this);
}

std::vector<long> BasisSet::shell2atom(const std::vector<Atom>& atoms) const
{
    return shell2atom(*this, atoms);
}

std::vector<std::vector<long>> BasisSet::atom2shell(const std::vector<Atom>& atoms) const
{
    return atom2shell(atoms, *this);
}

std::vector<long> BasisSet::shell2atom(const std::vector<Shell>& shells,
                                       const std::vector<Atom>& atoms,
                                       bool throw_if_no_match)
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
        if (idx < 0 && throw_if_no_match) {
            throw std::logic_error("libaoint::BasisSet::shell2atom: shell " +
                                   std::to_string(result.size()) + " is not centred on an atom");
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

std::size_t BasisSet::nbf(const std::vector<Shell>& shells) { return libaoint::nbf(shells); }

std::size_t BasisSet::max_nprim(const std::vector<Shell>& shells)
{
    return libaoint::max_nprim(shells);
}

int BasisSet::max_l(const std::vector<Shell>& shells) { return libaoint::max_l(shells); }

std::vector<std::size_t> BasisSet::compute_shell2bf(const std::vector<Shell>& shells)
{
    std::vector<std::size_t> first_function(shells.size());
    std::size_t count = 0;
    for (std::size_t i = 0; i < shells.size(); ++i) {
        first_function[i] = count;
        const std::size_t sz = shells[i].size();
        if (count > std::numeric_limits<std::size_t>::max() - sz) {
            throw std::overflow_error(
                "libaoint::BasisSet::compute_shell2bf: basis function offset overflow");
        }
        count += sz;
    }
    return first_function;
}

}  // namespace libaoint
