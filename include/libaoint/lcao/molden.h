// SPDX-License-Identifier: Apache-2.0
//
// Export of molecular orbitals in the Molden format
// (https://www.theochem.ru.nl/molden/molden_format.html).  Same interface as
// libint2's <libint2/lcao/molden.h>; needs Eigen.

#pragma once

#include "libaoint/atom.h"
#include "libaoint/basis.h"
#include "libaoint/chemistry/elements.h"
#include "libaoint/initialize.h"
#include "libaoint/shell.h"

#include <Eigen/Core>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <ios>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint {
namespace molden {

/// Writes atoms, basis set and orbitals as a Molden file.
///
/// Molden's conventions restrict the basis: the d shells must be all
/// Cartesian or all solid harmonics, and so the f and the g shells; there
/// are no shells beyond g; shells have one contraction.  Within a shell
/// Molden orders the functions differently from libaoint: the exporter
/// reorders the rows of the coefficient matrix accordingly.  Molden knows p
/// shells only as x, y, z; a solid-harmonic p shell (the same three
/// functions in another order) is written that way.
///
/// The rows of the coefficient matrix are taken to be in the ordering of
/// solid harmonics in force when the exporter is constructed
/// (solid_harmonics_ordering(); libint2 2.13.1 assumes the standard ordering
/// whatever was set at run time).
///
/// Every shell must sit on one of the atoms.  (libint2 2.13.1 accepts a
/// shell elsewhere and writes a file without it, with misplaced
/// coefficients; here that is an error.)
class Export {
public:
    /// @param atoms         the atoms (coordinates in bohr); every shell of
    ///                      `basis` must sit on one of them
    /// @param basis         a BasisSet or a std::vector<Shell>
    /// @param coefficients  orbital coefficients: one column per orbital, one
    ///                      row per basis function, in the order of `basis`
    /// @param occupancies   one occupation number per orbital
    /// @param energies      one energy per orbital; empty: all zero
    /// @param symmetry_labels  one label per orbital; empty: every orbital is
    ///                      labelled "A" (no symmetry), as libint2 writes it
    /// @param spincases     one flag per orbital, true for alpha; empty: all alpha
    /// @param bohr_to_angstrom  conversion factor, for the cell of PBCExport
    /// @param coefficient_epsilon  coefficients smaller than this in
    ///                      magnitude are not written (0: write all)
    /// @throw std::logic_error if the basis does not meet the restrictions,
    ///        or the coefficient matrix does not have one row per function
    template <typename ShellSequence, typename Coeffs, typename Occs,
              typename Energies = Eigen::VectorXd>
    Export(const std::vector<Atom>& atoms, const ShellSequence& basis, const Coeffs& coefficients,
           const Occs& occupancies, const Energies& energies = Energies(),
           const std::vector<std::string>& symmetry_labels = std::vector<std::string>(),
           const std::vector<bool>& spincases = std::vector<bool>(),
           const double bohr_to_angstrom = constants::codata_2018::bohr_to_angstrom,
           double coefficient_epsilon = 5e-11)
        : atoms_(atoms),
          basis_(extract_shells(basis)),
          coefs_(coefficients),
          occupancies_(occupancies),
          energies_(energies),
          labels_(symmetry_labels),
          spins_(spincases),
          bohr_to_angstrom_(bohr_to_angstrom),
          coefficient_epsilon_(coefficient_epsilon)
    {
        validate_basis();
        validate_orbitals();
        initialize_bf_map();
    }

    Export(const Export&) = default;
    Export(Export&&) = default;
    Export& operator=(const Export&) = default;
    Export& operator=(Export&&) = default;
    virtual ~Export() = default;

    /// "[Molden Format]"
    void write_prologue(std::ostream& os) const { os << "[Molden Format]" << std::endl; }

    /// The "[Atoms]" section, in atomic units.
    void write_atoms(std::ostream& os) const
    {
        const OstreamFormatGuard guard(os);
        os << "[Atoms] AU" << std::endl;
        os.fill(' ');
        os << std::fixed << std::setprecision(8);
        const auto& elements = chemistry::get_element_info();
        std::size_t index = 0;
        for (const auto& atom : atoms_) {
            const auto Z = atom.atomic_number;
            const std::string symbol = (Z >= 1 && static_cast<std::size_t>(Z) <= elements.size())
                                           ? elements[static_cast<std::size_t>(Z - 1)].symbol
                                           : std::string("X");
            os << std::setw(4) << symbol << std::setw(6) << ++index << std::setw(6) << Z
               << std::setw(14) << atom.x << std::setw(14) << atom.y << std::setw(14) << atom.z
               << std::endl;
        }
    }

    /// The "[GTO]" section and the keywords that announce solid harmonics.
    void write_basis(std::ostream& os) const
    {
        const OstreamFormatGuard guard(os);
        os.fill(' ');
        os << "[GTO]" << std::endl;
        bool found[3] = {false, false, false};  // d, f, g shells present
        for (std::size_t iatom = 0; iatom < atoms_.size(); ++iatom) {
            os << std::setw(4) << (iatom + 1) << std::setw(4) << 0 << std::endl;
            for (const long ish : atom2shell_[iatom]) {
                const Shell& shell = basis_[static_cast<std::size_t>(ish)];
                const int l = shell.contr[0].l;
                if (l >= 2) found[l - 2] = true;
                const std::size_t nprim = shell.nprim();
                os << std::setw(4) << Shell::am_symbol(static_cast<std::size_t>(l)) << std::setw(6)
                   << nprim << std::setw(6) << "1.00" << std::endl;
                for (std::size_t p = 0; p < nprim; ++p) {
                    os << std::scientific << std::uppercase << std::setprecision(10)
                       << std::setw(20) << shell.alpha[p] << std::setw(20)
                       << shell.coeff_normalized(0, p) << std::endl;
                }
            }
            os << std::endl;
        }
        // Molden's defaults are Cartesian d, f and g functions
        const bool d_pure = found[0] && !dfg_is_cart_[0];
        const bool f_pure = found[1] && !dfg_is_cart_[1];
        const bool f_cart = found[1] && dfg_is_cart_[1];
        const bool g_pure = found[2] && !dfg_is_cart_[2];
        if (d_pure) {
            os << (f_cart ? "[5D10F]" : (f_pure ? "[5D7F]" : "[5D]")) << std::endl;
        } else if (f_pure) {
            os << "[7F]" << std::endl;
        }
        if (g_pure) os << "[9G]" << std::endl;
    }

    /// The "[MO]" section.
    void write_lcao(std::ostream& os) const
    {
        const OstreamFormatGuard guard(os);
        os.fill(' ');
        os << "[MO]" << std::endl;
        for (Eigen::Index imo = 0; imo < coefs_.cols(); ++imo) {
            const auto mo = static_cast<std::size_t>(imo);
            os << std::fixed << std::setprecision(10) << std::setw(8) << "Sym= "
               << (labels_.empty() ? std::string("A") : labels_.at(mo)) << std::endl
               << std::setw(8) << "Ene= " << std::setw(16)
               << (energies_.rows() == 0 ? 0.0 : energies_(imo)) << std::endl
               << std::setw(8) << "Spin= "
               << (spins_.empty() ? "Alpha" : (spins_.at(mo) ? "Alpha" : "Beta")) << std::endl
               << std::setw(8) << "Occup= " << occupancies_(imo) << std::endl;
            os << std::scientific << std::uppercase << std::setprecision(10);
            for (Eigen::Index iao = 0; iao < coefs_.rows(); ++iao) {
                const double c = coefs_(ao_map_[static_cast<std::size_t>(iao)], imo);
                if (std::abs(c) >= coefficient_epsilon_) {
                    os << std::setw(6) << (iao + 1) << " " << c << std::endl;
                }
            }
        }
    }

    /// The whole file.
    virtual void write(std::ostream& os) const
    {
        write_prologue(os);
        write_atoms(os);
        write_basis(os);
        write_lcao(os);
    }

    /// The whole file, to a new file `filename`.
    /// @throw std::ios_base::failure if opening or writing fails
    void write(const std::string& filename) const
    {
        std::ofstream os(filename);
        if (!os) {
            throw std::ios_base::failure("molden::Export: cannot open " + filename);
        }
        write(os);
        os.flush();
        if (!os) {
            throw std::ios_base::failure("molden::Export: failed to write " + filename);
        }
    }

    double bohr_to_angstrom() const { return bohr_to_angstrom_; }

protected:
    class OstreamFormatGuard {
    public:
        explicit OstreamFormatGuard(std::ostream& os)
            : os_(os), flags_(os.flags()), precision_(os.precision()), fill_(os.fill())
        {
        }
        ~OstreamFormatGuard()
        {
            os_.flags(flags_);
            os_.precision(precision_);
            os_.fill(fill_);
        }
        OstreamFormatGuard(const OstreamFormatGuard&) = delete;
        OstreamFormatGuard& operator=(const OstreamFormatGuard&) = delete;

    private:
        std::ostream& os_;
        std::ios_base::fmtflags flags_;
        std::streamsize precision_;
        char fill_;
    };

private:
    std::vector<Atom> atoms_;
    std::vector<Shell> basis_;
    Eigen::MatrixXd coefs_;
    Eigen::VectorXd occupancies_;
    Eigen::VectorXd energies_;
    std::vector<std::string> labels_;
    std::vector<bool> spins_;
    double bohr_to_angstrom_;
    double coefficient_epsilon_;
    bool dfg_is_cart_[3] = {true, true, true};  // whether the d, f, g shells are Cartesian
    std::vector<std::vector<long>> atom2shell_; // the shells of each atom
    std::vector<long> ao_map_;                  // Molden's function number -> row of coefs_

    static std::vector<Shell> extract_shells(const std::vector<Shell>& shells) { return shells; }
    static std::vector<Shell> extract_shells(const BasisSet& bs) { return bs.shells(); }
    template <typename ShellSequence>
    static std::vector<Shell> extract_shells(const ShellSequence& shells)
    {
        return std::vector<Shell>(shells.begin(), shells.end());
    }

    void validate_basis()
    {
        bool found[3] = {false, false, false};
        for (bool& cart : dfg_is_cart_) cart = true;
        for (const auto& shell : basis_) {
            if (shell.contr.size() != 1) {
                throw std::logic_error(
                    "molden::Export cannot handle shells with more than one contraction");
            }
            const auto& contr = shell.contr[0];
            if (contr.coeff.size() != shell.alpha.size()) {
                throw std::logic_error(
                    "molden::Export: shell coefficients and exponents have different sizes");
            }
            if (contr.l < 0 || contr.l > 4) {
                throw std::logic_error("molden::Export cannot handle shells with l < 0 or l > 4");
            }
            if (contr.l >= 2) {
                const int k = contr.l - 2;
                if (!found[k]) {
                    found[k] = true;
                    dfg_is_cart_[k] = !contr.pure;
                } else if (dfg_is_cart_[k] == contr.pure) {
                    throw std::logic_error(
                        "molden::Export: the shells of one angular momentum (d, f or g) "
                        "must be all Cartesian or all solid harmonics");
                }
            }
        }
    }

    void validate_orbitals() const
    {
        const Eigen::Index nmo = coefs_.cols();
        if (occupancies_.size() < nmo) {
            throw std::invalid_argument(
                "molden::Export: occupancies vector is shorter than the number of orbitals");
        }
        if (energies_.size() != 0 && energies_.size() < nmo) {
            throw std::invalid_argument(
                "molden::Export: energies vector is shorter than the number of orbitals");
        }
        if (!labels_.empty() && labels_.size() < static_cast<std::size_t>(nmo)) {
            throw std::invalid_argument(
                "molden::Export: symmetry_labels vector is shorter than the number of orbitals");
        }
        if (!spins_.empty() && spins_.size() < static_cast<std::size_t>(nmo)) {
            throw std::invalid_argument(
                "molden::Export: spincases vector is shorter than the number of orbitals");
        }
        for (const auto& label : labels_) {
            for (const char ch : label) {
                const auto uch = static_cast<unsigned char>(ch);
                if (uch < 0x20 || uch == 0x7f) {
                    throw std::invalid_argument(
                        "molden::Export: symmetry label contains control or newline characters");
                }
            }
        }
    }

    // Molden's order of the Cartesian functions of a shell, as exponents (x, y, z)
    static std::vector<std::array<int, 3>> molden_cartesian_order(int l)
    {
        switch (l) {
        case 0: return {{0, 0, 0}};
        case 1: return {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        case 2: return {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1}};
        case 3:
            return {{3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {1, 2, 0}, {2, 1, 0},
                    {2, 0, 1}, {1, 0, 2}, {0, 1, 2}, {0, 2, 1}, {1, 1, 1}};
        default:
            return {{4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {3, 1, 0}, {3, 0, 1},
                    {1, 3, 0}, {0, 3, 1}, {1, 0, 3}, {0, 1, 3}, {2, 2, 0},
                    {2, 0, 2}, {0, 2, 2}, {2, 1, 1}, {1, 2, 1}, {1, 1, 2}};
        }
    }

    void initialize_bf_map()
    {
        atom2shell_ = BasisSet::atom2shell(atoms_, basis_);
        std::vector<std::size_t> first;  // first function of each shell
        std::size_t nao = 0;
        for (const auto& shell : basis_) {
            first.push_back(nao);
            nao += shell.size();
        }
        if (static_cast<std::size_t>(coefs_.rows()) != nao) {
            throw std::logic_error(
                "molden::Export: the coefficient matrix does not have one row per basis function");
        }
        ao_map_.clear();
        ao_map_.reserve(nao);
        // position of the solid harmonic m within its shell, in the ordering
        // that is in force
        const bool standard = solid_harmonics_ordering() == SHGShellOrdering_Standard;
        const auto index_of = [standard](int l, int m) {
            return standard ? m + l : (m > 0 ? 2 * m - 1 : -2 * m);
        };
        for (std::size_t iatom = 0; iatom < atoms_.size(); ++iatom) {
            for (const long ish : atom2shell_[iatom]) {
                const Shell& shell = basis_[static_cast<std::size_t>(ish)];
                const long offset = static_cast<long>(first[static_cast<std::size_t>(ish)]);
                const int l = shell.contr[0].l;
                if (shell.contr[0].pure && l == 1) {
                    // the same functions as a Cartesian p shell: Molden wants
                    // x, y, z, that is m = +1, -1, 0
                    for (const int m : {1, -1, 0}) ao_map_.push_back(offset + index_of(l, m));
                } else if (shell.contr[0].pure) {
                    // Molden: m = 0, +1, -1, +2, -2, ...
                    for (int k = 0; k < 2 * l + 1; ++k) {
                        const int m = k == 0 ? 0 : (k % 2 == 1 ? (k + 1) / 2 : -(k / 2));
                        ao_map_.push_back(offset + index_of(l, m));
                    }
                } else {
                    // here: x^i y^j z^k with i descending, then j descending
                    for (const auto& ijk : molden_cartesian_order(l)) {
                        const int rest = l - ijk[0];
                        ao_map_.push_back(offset + rest * (rest + 1) / 2 + ijk[2]);
                    }
                }
            }
        }
        if (ao_map_.size() != nao) {
            throw std::logic_error("molden::Export: there are shells that sit on none of the atoms");
        }
    }
};

/// Molden file with the extensions for crystal orbitals that Jmol reads:
/// space group, symmetry operators and unit cell.
class PBCExport : public Export {
public:
    /// The arguments of Export, and
    /// @param cell_axes    the primitive vectors of the unit cell, in bohr
    /// @param space_group  index of the space group
    template <typename Coeffs, typename Occs, typename Energies = Eigen::VectorXd>
    PBCExport(const std::vector<Atom>& atoms, const std::array<Eigen::Vector3d, 3>& cell_axes,
              const std::vector<Shell>& basis, const Coeffs& coefficients, const Occs& occupancies,
              int space_group, const Energies& energies = Energies(),
              const std::vector<std::string>& symmetry_labels = std::vector<std::string>(),
              const std::vector<bool>& spincases = std::vector<bool>(),
              const double bohr_to_angstrom = constants::codata_2018::bohr_to_angstrom)
        : Export(atoms, basis, coefficients, occupancies, energies, symmetry_labels, spincases,
                 bohr_to_angstrom),
          cell_axes_(cell_axes),
          space_group_(space_group)
    {
    }

    /// The "[SpaceGroup]" section.
    void write_space_group(std::ostream& os) const
    {
        os << "[SpaceGroup] (Number)" << std::endl << space_group_ << std::endl;
    }

    /// The "[Operators]" section: the identity.
    void write_operators(std::ostream& os) const
    {
        os << "[Operators]" << std::endl << "x, y, z" << std::endl;
    }

    /// The "[Cell]" section: the lengths a, b, c in angstrom and the angles
    /// alpha (between b and c), beta (a and c), gamma (a and b) in degrees.
    void write_cell_axes(std::ostream& os) const
    {
        const OstreamFormatGuard guard(os);
        os.fill(' ');
        os << "[Cell]" << std::endl;
        const double a = cell_axes_[0].norm();
        const double b = cell_axes_[1].norm();
        const double c = cell_axes_[2].norm();
        if (!(a > 0.0) || !(b > 0.0) || !(c > 0.0)) {
            throw std::logic_error("molden::PBCExport: unit cell axes must have positive length");
        }
        const double degrees = 180.0 / std::acos(-1.0);
        const double alpha =
            std::acos(std::clamp(cell_axes_[1].dot(cell_axes_[2]) / (b * c), -1.0, 1.0)) * degrees;
        const double beta =
            std::acos(std::clamp(cell_axes_[0].dot(cell_axes_[2]) / (a * c), -1.0, 1.0)) * degrees;
        const double gamma =
            std::acos(std::clamp(cell_axes_[0].dot(cell_axes_[1]) / (a * b), -1.0, 1.0)) * degrees;
        os.unsetf(std::ios_base::floatfield);
        os << std::setprecision(6) << std::setw(12) << a * bohr_to_angstrom() << std::setw(12)
           << b * bohr_to_angstrom() << std::setw(12) << c * bohr_to_angstrom() << std::setw(12)
           << alpha << std::setw(12) << beta << std::setw(12) << gamma << std::endl;
    }

    using Export::write;

    /// The whole file.
    void write(std::ostream& os) const override
    {
        write_prologue(os);
        write_space_group(os);
        write_operators(os);
        write_cell_axes(os);
        write_atoms(os);
        write_basis(os);
        write_lcao(os);
    }

private:
    std::array<Eigen::Vector3d, 3> cell_axes_;
    int space_group_;
};

}  // namespace molden
}  // namespace libaoint
