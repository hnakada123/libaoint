// SPDX-License-Identifier: Apache-2.0

#include "libaoint/context.h"

#include "context_internal.hpp"
#include "engine/derivative_shift.hpp"
#include "engine_params.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace libaoint {

namespace detail {

namespace {

constexpr std::uint64_t kFirstContextUid = 0x00080000ULL;           // > 9 * ShellUidRegistry::kMaxShells + 8
constexpr std::uint64_t kMaxContextUid = 0x03FFFFFFFFFFFFFFULL;     // prevents 64-bit wrap after two (3*uid+2) shifts and << 2

std::atomic<std::uint64_t> g_next_context_uid{kFirstContextUid};

void validate_and_convert_shell(
    const Shell& s,
    std::size_t index,
    std::uint64_t uid,
    engine::md_eri::Shell& out)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell " + std::to_string(index) +
            " has " + std::to_string(s.contr.size()) +
            " contractions (split general contractions into one shell per contraction)");
    }
    const auto& c = s.contr[0];
    if (c.l < 0) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell " + std::to_string(index) +
            " has negative angular momentum");
    }
    if (s.alpha.empty()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell " + std::to_string(index) +
            " has zero primitives");
    }
    if (c.coeff.size() != s.alpha.size()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell " + std::to_string(index) +
            " coefficient count does not match exponent count");
    }
    if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell " + std::to_string(index) +
            " has non-finite center coordinates");
    }
    out.l = c.l;
    out.center = s.O;
    out.uid = uid;
    out.uid_shift_depth = 0;
    out.shifted_up = nullptr;
    out.shifted_dn = nullptr;
    out.primitives.resize(s.alpha.size());
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        if (!(s.alpha[p] > 0.0) || !std::isfinite(s.alpha[p])) {
            throw std::invalid_argument(
                "libaoint::BasisContext: shell " + std::to_string(index) +
                " primitive exponents must be positive and finite");
        }
        if (!std::isfinite(c.coeff[p])) {
            throw std::invalid_argument(
                "libaoint::BasisContext: shell " + std::to_string(index) +
                " primitive coefficients must be finite");
        }
        out.primitives[p].exponent = s.alpha[p];
        out.primitives[p].coefficient = c.coeff[p];
    }
    out.single_prim_inv_exp =
        (out.primitives.size() == 1) ? (1.0 / out.primitives[0].exponent) : 0.0;
}

std::shared_ptr<const BasisContextImpl> build_context_impl(
    const std::vector<Shell>& shells,
    const int* atom_map,
    std::size_t atom_map_len)
{
    if (shells.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("libaoint::BasisContext: shell count exceeds int limit");
    }
    if (atom_map != nullptr && atom_map_len != shells.size()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell2atom length does not match shell count");
    }

    auto impl = std::make_shared<BasisContextImpl>();
    const std::size_t nsh = shells.size();
    if (nsh == 0) return impl;

    const std::uint64_t base_uid = allocate_context_uid_block(nsh);

    impl->shells = shells;
    impl->engine_shells.resize(nsh);
    impl->shells_up1.resize(nsh);
    impl->shells_dn1.resize(nsh);
    impl->shells_up2.resize(nsh);
    impl->shells_mid2.resize(nsh);
    impl->shells_dn2.resize(nsh);
    impl->shell_sizes.resize(nsh);
    impl->shell2bf.resize(nsh);
    impl->shell2atom.resize(nsh, -1);

    std::size_t offset = 0;
    int max_atom = -1;
    for (std::size_t i = 0; i < nsh; ++i) {
        const std::uint64_t uid =
            (base_uid != 0) ? (base_uid + static_cast<std::uint64_t>(i)) : 0ULL;
        auto& esh = impl->engine_shells[i];
        validate_and_convert_shell(impl->shells[i], i, uid, esh);

        const int l = impl->shells[i].contr[0].l;
        if (l + 1 <= engine::md_eri::kMaxShellL) {
            engine::make_derivative_shifted_shell(
                esh, 1, l + 1, impl->shells_up1[i], /*update_uid=*/true);
            esh.shifted_up = &impl->shells_up1[i];

            engine::make_derivative_shifted_shell(
                impl->shells_up1[i], 1, l, impl->shells_mid2[i], /*update_uid=*/true);
            impl->shells_up1[i].shifted_dn = &impl->shells_mid2[i];

            if (l + 2 <= engine::md_eri::kMaxShellL) {
                engine::make_derivative_shifted_shell(
                    impl->shells_up1[i], 1, l + 2, impl->shells_up2[i], /*update_uid=*/true);
                impl->shells_up1[i].shifted_up = &impl->shells_up2[i];
            }
        }
        if (l >= 1) {
            engine::make_derivative_shifted_shell(
                esh, 1, l - 1, impl->shells_dn1[i], /*update_uid=*/true);
            esh.shifted_dn = &impl->shells_dn1[i];
            if (l + 1 <= engine::md_eri::kMaxShellL) {
                impl->shells_dn1[i].shifted_up = &impl->shells_mid2[i];
            }
            if (l >= 2) {
                engine::make_derivative_shifted_shell(
                    impl->shells_dn1[i], 1, l - 2, impl->shells_dn2[i], /*update_uid=*/true);
                impl->shells_dn1[i].shifted_dn = &impl->shells_dn2[i];
            }
        }
        const std::size_t sz = impl->shells[i].size();
        const std::size_t nprim = impl->shells[i].nprim();

        if (offset > std::numeric_limits<std::size_t>::max() - sz) {
            throw std::overflow_error("libaoint::BasisContext: basis function count overflow");
        }
        impl->shell_sizes[i] = sz;
        impl->shell2bf[i] = offset;
        offset += sz;

        impl->max_l = std::max(impl->max_l, l);
        impl->max_nprim = std::max(impl->max_nprim, nprim);
        impl->max_shell_size = std::max(impl->max_shell_size, sz);

        if (atom_map != nullptr && atom_map[i] >= 0) {
            if (atom_map[i] == std::numeric_limits<int>::max()) {
                throw std::overflow_error("libaoint::BasisContext: atom index overflow");
            }
            impl->shell2atom[i] = atom_map[i];
            max_atom = std::max(max_atom, atom_map[i]);
        }
    }
    impl->nbf = offset;
    impl->natoms = (max_atom >= 0) ? (max_atom + 1) : 0;
    return impl;
}

void check_shell_index(const BasisContextImpl& impl, int sh)
{
    if (sh < 0 || static_cast<std::size_t>(sh) >= impl.shells.size()) {
        throw std::out_of_range("libaoint::BasisContext: shell index out of range");
    }
}

}  // namespace

std::uint64_t allocate_context_uid_block(std::size_t count) noexcept
{
    const auto n = static_cast<std::uint64_t>(count);
    if (n == 0 || n > (kMaxContextUid - kFirstContextUid)) return 0;
    std::uint64_t cur = g_next_context_uid.load(std::memory_order_relaxed);
    while (true) {
        if (cur > kMaxContextUid || n > kMaxContextUid - cur + 1ULL) {
            return 0;
        }
        if (g_next_context_uid.compare_exchange_weak(
                cur, cur + n, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return cur;
        }
    }
}

}  // namespace detail

BasisContext::BasisContext()
    : impl_(std::make_shared<detail::BasisContextImpl>())
{
}

BasisContext::BasisContext(std::shared_ptr<const detail::BasisContextImpl> impl) noexcept
    : impl_(std::move(impl))
{
}

BasisContext::BasisContext(const BasisSet& basis)
{
    const auto& s2a = basis.shell2atom();
    if (!s2a.empty() && s2a.size() == basis.size()) {
        std::vector<int> atoms(s2a.size(), -1);
        for (std::size_t i = 0; i < s2a.size(); ++i) {
            if (s2a[i] >= 0) {
                if (s2a[i] >= static_cast<long>(std::numeric_limits<int>::max())) {
                    throw std::overflow_error("libaoint::BasisContext: atom index overflow");
                }
                atoms[i] = static_cast<int>(s2a[i]);
            }
        }
        impl_ = detail::build_context_impl(basis.shells(), atoms.data(), atoms.size());
    } else {
        impl_ = detail::build_context_impl(basis.shells(), nullptr, 0);
    }
}

BasisContext::BasisContext(const BasisSet& basis, const std::vector<Atom>& atoms)
    : BasisContext(basis.shells(), basis.shell2atom(atoms))
{
}

BasisContext::BasisContext(const std::vector<Shell>& shells,
                           const int* shell2atom,
                           std::size_t shell2atom_len)
    : impl_(detail::build_context_impl(shells, shell2atom, shell2atom_len))
{
}

BasisContext::BasisContext(const std::vector<Shell>& shells,
                           const std::vector<int>& shell2atom)
    : impl_(detail::build_context_impl(
          shells,
          shell2atom.empty() && shells.empty() ? nullptr : shell2atom.data(),
          shell2atom.size()))
{
}

BasisContext::BasisContext(const std::vector<Shell>& shells,
                           const std::vector<long>& shell2atom)
{
    if (shell2atom.size() != shells.size()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell2atom length does not match shell count");
    }
    std::vector<int> mapped(shell2atom.size(), -1);
    for (std::size_t i = 0; i < shell2atom.size(); ++i) {
        if (shell2atom[i] >= 0) {
            if (shell2atom[i] >= static_cast<long>(std::numeric_limits<int>::max())) {
                throw std::overflow_error("libaoint::BasisContext: atom index overflow");
            }
            mapped[i] = static_cast<int>(shell2atom[i]);
        }
    }
    impl_ = detail::build_context_impl(
        shells, mapped.empty() ? nullptr : mapped.data(), mapped.size());
}

BasisContext BasisContext::from_flat(
    std::size_t nshells,
    const int* angular_momenta,
    const int* pure_flags,
    const std::size_t* nprims,
    const double* exponents,
    const double* coeffs,
    const double* origins_xyz,
    int embed_norm,
    const int* shell2atom)
{
    if (nshells == 0) return BasisContext();
    if (!angular_momenta || !pure_flags || !nprims || !exponents || !coeffs || !origins_xyz) {
        throw std::invalid_argument("libaoint::BasisContext::from_flat: null input array");
    }
    std::vector<Shell> shells;
    shells.reserve(nshells);
    std::size_t prim_off = 0;
    for (std::size_t i = 0; i < nshells; ++i) {
        const std::size_t np = nprims[i];
        if (np == 0) {
            throw std::invalid_argument(
                "libaoint::BasisContext::from_flat: shell has zero primitives");
        }
        if (prim_off > std::numeric_limits<std::size_t>::max() - np) {
            throw std::overflow_error("libaoint::BasisContext::from_flat: primitive offset overflow");
        }
        svector<double> alpha(exponents + prim_off, exponents + prim_off + np);
        Shell::Contraction c;
        c.l = angular_momenta[i];
        c.pure = (pure_flags[i] != 0);
        c.coeff.assign(coeffs + prim_off, coeffs + prim_off + np);
        std::array<double, 3> origin{{
            origins_xyz[3 * i + 0],
            origins_xyz[3 * i + 1],
            origins_xyz[3 * i + 2],
        }};
        shells.emplace_back(std::move(alpha), svector<Shell::Contraction>{std::move(c)},
                            origin, embed_norm != 0);
        prim_off += np;
    }
    return BasisContext(shells, shell2atom, shell2atom ? nshells : 0);
}

bool BasisContext::empty() const noexcept { return impl_->shells.empty(); }

int BasisContext::nshells() const noexcept
{
    return static_cast<int>(impl_->shells.size());
}

std::size_t BasisContext::nbf() const noexcept { return impl_->nbf; }
int BasisContext::max_l() const noexcept { return impl_->max_l; }
std::size_t BasisContext::max_nprim() const noexcept { return impl_->max_nprim; }
std::size_t BasisContext::max_shell_size() const noexcept { return impl_->max_shell_size; }
int BasisContext::natoms() const noexcept { return impl_->natoms; }

int BasisContext::shell_l(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->engine_shells[static_cast<std::size_t>(sh)].l;
}

bool BasisContext::shell_pure(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->shells[static_cast<std::size_t>(sh)].contr[0].pure;
}

std::size_t BasisContext::shell_size(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->shell_sizes[static_cast<std::size_t>(sh)];
}

std::size_t BasisContext::shell_nprim(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->engine_shells[static_cast<std::size_t>(sh)].primitives.size();
}

std::size_t BasisContext::shell_bf_offset(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->shell2bf[static_cast<std::size_t>(sh)];
}

std::size_t BasisContext::shell_range_nbf(int sh_begin, int sh_end) const
{
    const int nsh = nshells();
    if (sh_begin < 0 || sh_end < sh_begin || sh_end > nsh) {
        throw std::out_of_range("libaoint::BasisContext::shell_range_nbf: invalid shell range");
    }
    if (sh_begin == sh_end) return 0;
    const std::size_t bf_begin = impl_->shell2bf[static_cast<std::size_t>(sh_begin)];
    const std::size_t bf_end =
        (sh_end == nsh) ? impl_->nbf : impl_->shell2bf[static_cast<std::size_t>(sh_end)];
    return bf_end - bf_begin;
}

int BasisContext::shell_atom(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->shell2atom[static_cast<std::size_t>(sh)];
}

std::array<double, 3> BasisContext::shell_origin(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->engine_shells[static_cast<std::size_t>(sh)].center;
}

const Shell& BasisContext::shell(int sh) const
{
    detail::check_shell_index(*impl_, sh);
    return impl_->shells[static_cast<std::size_t>(sh)];
}

const std::vector<Shell>& BasisContext::shells() const noexcept { return impl_->shells; }
const std::vector<std::size_t>& BasisContext::shell2bf() const noexcept { return impl_->shell2bf; }
const std::vector<int>& BasisContext::shell2atom() const noexcept { return impl_->shell2atom; }

}  // namespace libaoint
