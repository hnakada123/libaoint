// SPDX-License-Identifier: Apache-2.0
//
// Basis set container, modelled on libint2::BasisSet.

#pragma once

#include "liberi/atom.h"
#include "liberi/shell.h"

#include <cstddef>
#include <string>
#include <vector>

namespace liberi {

/// A basis set: a std::vector<Shell> plus shell -> function / atom maps.
///
/// Named basis sets are read from Gaussian94-format files <name>.g94 in
/// data_path() (the same files libint2 ships).  As in libint2, generally
/// contracted / "SP" shells are split into one shell per contraction,
/// "aug-cc-pVXZ" is assembled from cc-pVXZ + augmentation-cc-pVXZ, and d
/// shells of Pople-style basis sets (3-21G, 4-31G, 6-31G*, ...) are
/// Cartesian while all other shells with l >= 2 are solid harmonics.
class BasisSet : public std::vector<Shell> {
public:
    using base_type = std::vector<Shell>;

    BasisSet() = default;
    BasisSet(const BasisSet&) = default;
    BasisSet(BasisSet&&) = default;
    BasisSet& operator=(const BasisSet&) = default;
    BasisSet& operator=(BasisSet&&) = default;
    ~BasisSet() = default;

    /// Builds the basis for `atoms` from the library file of `name`.
    /// Throws if an element is missing and `throw_if_no_match` is true,
    /// otherwise silently skips that atom.
    BasisSet(std::string name, const std::vector<Atom>& atoms,
             bool throw_if_no_match = false);

    /// Builds the basis from per-element shell lists
    /// (element_bases[Z] = shells of element Z, centred at the origin).
    BasisSet(const std::vector<Atom>& atoms,
             const std::vector<std::vector<Shell>>& element_bases,
             std::string name = "",
             bool throw_if_no_match = false);

    /// Makes a basis from an explicit list of shells.
    explicit BasisSet(std::vector<Shell> shells);

    /// Sets the solid-harmonic flag of every shell.
    void set_pure(bool solid);

    long nbf() const { return nbf_; }
    std::size_t max_nprim() const { return max_nprim(*this); }
    std::size_t max_l() const { return static_cast<std::size_t>(max_l(*this)); }
    const std::string& name() const { return name_; }

    /// Index of the first basis function of each shell.
    const std::vector<std::size_t>& shell2bf() const { return shell2bf_; }
    /// Index of the atom each shell is centred on (-1 if built without atoms).
    const std::vector<long>& shell2atom() const { return shell2atom_; }
    /// Shells centred on each atom.
    const std::vector<std::vector<long>>& atom2shell() const { return atom2shell_; }

    /// Atom index of each shell for an arbitrary atom list (matching by
    /// position); -1 for shells not on any atom.
    std::vector<long> shell2atom(const std::vector<Atom>& atoms) const;
    static std::vector<long> shell2atom(const std::vector<Shell>& shells,
                                        const std::vector<Atom>& atoms);
    static std::vector<std::vector<long>> atom2shell(const std::vector<Atom>& atoms,
                                                     const std::vector<Shell>& shells);

    static std::size_t nbf(const std::vector<Shell>& shells);
    static std::size_t max_nprim(const std::vector<Shell>& shells);
    static int max_l(const std::vector<Shell>& shells);
    static std::vector<std::size_t> compute_shell2bf(const std::vector<Shell>& shells);

    /// Directory holding the *.g94 files: $LIBERI_DATA_PATH, else
    /// $LIBINT_DATA_PATH, else the directory configured at build time.
    /// The "basis" sub-directory is used when it exists.
    static std::string data_path();

    /// Lower-cases a basis set name (libint2's canonical form).
    static std::string canonicalize_name(const std::string& name);

    /// Reads a Gaussian94 basis set library file; result[Z] holds the
    /// shells of element Z.
    static std::vector<std::vector<Shell>> read_g94_basis_library(
        const std::string& file_dot_g94,
        bool force_cartesian_d = false,
        bool throw_if_missing = true);

private:
    void init();
    void init_atoms(const std::vector<Atom>& atoms);

    std::string name_;
    long nbf_ = -1;
    std::vector<std::size_t> shell2bf_;
    std::vector<long> shell2atom_;
    std::vector<std::vector<long>> atom2shell_;
};

}  // namespace liberi
