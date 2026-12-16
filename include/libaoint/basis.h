// SPDX-License-Identifier: Apache-2.0
//
// Basis set container, modelled on libint2::BasisSet.

#pragma once

#include "libaoint/atom.h"
#include "libaoint/shell.h"

#include <algorithm>
#include <cstddef>
#include <iosfwd>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint {

/// Number of basis functions in a range of shells.
template <typename ShellRange>
std::size_t nbf(ShellRange&& shells)
{
    std::size_t n = 0;
    for (const auto& shell : shells) {
        const std::size_t sz = shell.size();
        if (n > std::numeric_limits<std::size_t>::max() - sz) {
            throw std::overflow_error("libaoint::nbf: basis function count overflow");
        }
        n += sz;
    }
    return n;
}

/// Largest number of primitives of the shells in a range (0 if empty).
template <typename ShellRange>
std::size_t max_nprim(ShellRange&& shells)
{
    std::size_t n = 0;
    for (const auto& shell : shells) n = std::max(n, shell.nprim());
    return n;
}

/// Largest angular momentum of the shells in a range (0 if empty).
template <typename ShellRange>
int max_l(ShellRange&& shells)
{
    int l = 0;
    for (const auto& shell : shells) {
        for (const auto& c : shell.contr) l = std::max(l, c.l);
    }
    return l;
}

/// A basis set: a std::vector<Shell> plus shell -> function / atom maps.
///
/// Named basis sets are read from Gaussian94-format files <name>.g94 in
/// data_path().  As in libint2, generally contracted / "SP" shells are split
/// into one shell per contraction, and d shells of Pople-style basis sets
/// (3-21G, 4-31G, 6-31G*, ...) are Cartesian while all other shells with
/// l >= 2 are solid harmonics.  "aug-cc-pVXZ" is read from aug-cc-pvxz.g94
/// if that file exists and otherwise assembled, as libint2 does, from
/// cc-pvxz.g94 and augmentation-cc-pvxz.g94.
///
/// The maps (nbf(), shell2bf(), shell2atom(), atom2shell()) are computed by
/// the constructors and set_pure(); they do not follow later changes made
/// through the std::vector interface.
class BasisSet : public std::vector<Shell> {
public:
    using base_type = std::vector<Shell>;

    BasisSet() = default;
    BasisSet(const BasisSet&) = default;
    BasisSet(BasisSet&&) = default;
    BasisSet& operator=(const BasisSet&) = default;
    BasisSet& operator=(BasisSet&&) = default;
    ~BasisSet() = default;

    /// Builds the basis for `atoms` from the library file(s) of `name`
    /// (case-insensitive).
    ///
    /// If the file does not exist the basis is empty; an atom whose element
    /// the file does not cover gets no shells.  With `throw_if_no_match`
    /// these are errors instead.
    /// @throw std::system_error if data_path() is not a directory
    /// @throw std::ios_base::failure if throw_if_no_match and the file does
    ///        not exist
    /// @throw std::logic_error if throw_if_no_match and an element is not
    ///        covered, or if the file cannot be parsed
    BasisSet(std::string name, const std::vector<Atom>& atoms,
             bool throw_if_no_match = false);

    /// Builds the basis from per-element shell lists
    /// (element_bases[Z] = shells of element Z, centred at the origin;
    /// size must be at least max_Z + 1 since indexing is 0-based).
    /// @throw std::logic_error if throw_if_no_match and an element of
    ///        `atoms` has no shells
    BasisSet(const std::vector<Atom>& atoms,
             const std::vector<std::vector<Shell>>& element_bases,
             std::string name = "",
             bool throw_if_no_match = false);

    /// Makes a basis from an explicit list of shells.
    BasisSet(const base_type& shells);
    BasisSet(base_type&& shells);

    /// The shells.
    const base_type& shells() const { return *this; }

    /// Sets the solid-harmonic flag of every shell.
    void set_pure(bool solid);

    /// Number of basis functions; -1 for a default-constructed BasisSet.
    long nbf() const { return nbf_; }
    /// Largest number of primitives of a shell.
    std::size_t max_nprim() const { return max_nprim(*this); }
    /// Largest angular momentum; -1 for a default-constructed BasisSet.
    long max_l() const { return nbf_ < 0 ? -1 : static_cast<long>(max_l(*this)); }
    const std::string& name() const { return name_; }

    /// Index of the first basis function of each shell.
    const std::vector<std::size_t>& shell2bf() const { return shell2bf_; }
    /// libaoint extensions: the maps for the atoms the basis was built with
    /// (empty if it was built from shells).
    const std::vector<long>& shell2atom() const { return shell2atom_; }
    const std::vector<std::vector<long>>& atom2shell() const { return atom2shell_; }

    /// Index of the atom each shell is centred on, for an arbitrary atom
    /// list (matching by position); -1 for shells not on any atom.
    std::vector<long> shell2atom(const std::vector<Atom>& atoms) const;
    /// Indices of the shells centred on each atom.
    std::vector<std::vector<long>> atom2shell(const std::vector<Atom>& atoms) const;

    /// @throw std::logic_error if throw_if_no_match and a shell is not on
    ///        any atom
    static std::vector<long> shell2atom(const std::vector<Shell>& shells,
                                        const std::vector<Atom>& atoms,
                                        bool throw_if_no_match = false);
    static std::vector<std::vector<long>> atom2shell(const std::vector<Atom>& atoms,
                                                     const std::vector<Shell>& shells);

    static std::size_t nbf(const std::vector<Shell>& shells);
    static std::size_t max_nprim(const std::vector<Shell>& shells);
    static int max_l(const std::vector<Shell>& shells);
    static std::vector<std::size_t> compute_shell2bf(const std::vector<Shell>& shells);

    /// The directory the *.g94 files are read from: the "basis"
    /// sub-directory of the data directory if there is one, else the data
    /// directory itself.  The data directory is $LIBAOINT_DATA_PATH, else
    /// $LIBINT_DATA_PATH, else the one configured at build time.
    /// @throw std::system_error if there is no such directory
    static std::string data_path();

    /// The name of the file of a basis set, without the ".g94": the name
    /// of the basis set in lower case, with every '/' replaced by 'I'.
    static std::string file_stem(const std::string& name);

    /// Reads a Gaussian94 basis set library file; result[Z] holds the
    /// shells of element Z (0 <= Z <= 118), centred at the origin.
    ///
    /// Shell labels follow Gaussian's convention, which has a J:
    /// S, P, D, F, G, H, I, J (l = 7), K (l = 8), L (l = 9), ...; SP shells
    /// are split into an s and a p shell.  libaoint extension: a shell
    /// labelled L whose primitives have two coefficient columns is an SP
    /// shell, as in older files.
    ///
    /// @param force_cartesian_d  d shells are Cartesian
    /// @param throw_if_missing   if the file cannot be opened: throw
    ///                           std::ios_base::failure rather than return
    ///                           empty lists
    /// @param locale_name        accepted for compatibility with libint2;
    ///                           numbers are always read in the "C" format
    /// @throw std::logic_error if the file cannot be parsed
    static std::vector<std::vector<Shell>> read_g94_basis_library(
        std::string file_dot_g94,
        bool force_cartesian_d = false,
        bool throw_if_missing = true,
        std::string locale_name = "POSIX");

    /// Parses Gaussian94 basis definitions directly from an input stream
    /// without touching the filesystem (`result[Z]` holds element `Z`'s shells
    /// centred at the origin, `0 <= Z <= 118`).
    static std::vector<std::vector<Shell>> read_g94_basis_stream(
        std::istream& is,
        bool force_cartesian_d = false,
        std::string source_name = "<stream>");

private:
    void reindex();

    std::string name_;
    long nbf_ = -1;
    std::vector<std::size_t> shell2bf_;
    std::vector<long> shell2atom_;
    std::vector<std::vector<long>> atom2shell_;
};

}  // namespace libaoint
