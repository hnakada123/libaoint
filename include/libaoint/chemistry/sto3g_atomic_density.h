// SPDX-License-Identifier: Apache-2.0
//
// Occupation numbers of the neutral atoms in a minimal (STO-3G) basis: the
// spherically averaged ground-state configurations behind the
// superposition-of-atomic-densities guess (soad_fock.h).  Same interface as
// libint2's <libint2/chemistry/sto3g_atomic_density.h>.

#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace libaoint {

namespace detail {

/// Spreads up to `ne` electrons evenly over the `size` orbitals of a
/// subshell: writes the occupation numbers to occvec[0..size), advances
/// `occvec` past them and takes the electrons used off `ne`.
template <typename Real>
void subshell_occvec(Real*& occvec, std::size_t size, std::size_t& ne)
{
    const std::size_t used = std::min(ne, 2 * size);
    const Real per_orbital = size == 0 ? Real(0) : static_cast<Real>(used) / static_cast<Real>(size);
    for (std::size_t f = 0; f != size; ++f) occvec[f] = per_orbital;
    ne -= used;
    occvec += size;
}

}  // namespace detail

/// Number of functions of the STO-3G basis of the element with atomic
/// number Z (1..53: H to I).
/// @throw std::logic_error for any other Z
inline std::size_t sto3g_num_ao(std::size_t Z)
{
    if (Z == 0 || Z > 53) {
        throw std::logic_error("STO-3G basis is not defined for elements with Z > 53");
    }
    if (Z <= 2) return 1;    // 1s
    if (Z <= 10) return 5;   // + 2s 2p
    if (Z <= 18) return 9;   // + 3s 3p
    if (Z <= 20) return 13;  // + 4s 4p
    if (Z <= 36) return 18;  // + 3d
    if (Z <= 38) return 22;  // + 5s 5p
    return 27;               // + 4d
}

/// Occupation numbers of the functions of the STO-3G basis in the ground
/// state of the neutral atom, the electrons of a subshell spread evenly over
/// its orbitals.  The functions are ordered as in the basis set: the s and
/// sp shells 1s, 2s 2p, 3s 3p, 4s 4p, 5s 5p, then the d shells 3d, 4d.  The
/// configurations are ns2 (n-1)d^k, except 4s1 for Cr and Cu and 5s1 for Nb,
/// Mo, Ru, Rh and Ag (Pd is given as 5s2 4d8, as libint2 has it).
/// @return a reference to a vector that the next call in the same thread
///         overwrites
/// @throw std::logic_error for Z outside 1..53
template <typename Real = double>
const std::vector<Real>& sto3g_ao_occupation_vector(std::size_t Z)
{
    static thread_local std::vector<Real> occupations;
    occupations.assign(sto3g_num_ao(Z), Real(0));
    std::size_t ne = Z;
    // the electrons of each subshell, taken in the order of filling
    const auto take = [&ne](std::size_t capacity) {
        const std::size_t n = std::min(ne, capacity);
        ne -= n;
        return n;
    };
    const auto single_s = [Z](std::initializer_list<std::size_t> elements) {
        return std::find(elements.begin(), elements.end(), Z) != elements.end();
    };
    std::size_t n1s = take(2), n2s = take(2), n2p = take(6), n3s = take(2), n3p = take(6);
    std::size_t n4s = take(single_s({24, 29}) ? 1 : 2);
    std::size_t n3d = Z > 20 ? take(10) : 0;
    std::size_t n4p = take(6);
    std::size_t n5s = take(single_s({41, 42, 44, 45, 47}) ? 1 : 2);
    std::size_t n4d = Z > 38 ? take(10) : 0;
    std::size_t n5p = take(6);
    // ... written in the order of the basis functions
    Real* out = occupations.data();
    detail::subshell_occvec(out, 1, n1s);
    if (Z > 2) {
        detail::subshell_occvec(out, 1, n2s);
        detail::subshell_occvec(out, 3, n2p);
    }
    if (Z > 10) {
        detail::subshell_occvec(out, 1, n3s);
        detail::subshell_occvec(out, 3, n3p);
    }
    if (Z > 18) {
        detail::subshell_occvec(out, 1, n4s);
        detail::subshell_occvec(out, 3, n4p);
    }
    if (Z > 36) {
        detail::subshell_occvec(out, 1, n5s);
        detail::subshell_occvec(out, 3, n5p);
    }
    if (Z > 20) detail::subshell_occvec(out, 5, n3d);
    if (Z > 38) detail::subshell_occvec(out, 5, n4d);
    return occupations;
}

}  // namespace libaoint
