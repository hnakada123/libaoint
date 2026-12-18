// SPDX-License-Identifier: Apache-2.0

#include "libaoint/context.h"
#include "libaoint/atom.h"
#include "libaoint/basis.h"

#include "context_internal.hpp"
#include "engine_bridge.hpp"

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

std::atomic<std::uint64_t> g_next_context_id{1ULL};

std::uint64_t allocate_context_id_block(std::size_t count) noexcept
{
    const auto n = static_cast<std::uint64_t>(count);
    if (n == 0 || n > engine::ShellId::kMaxIndex) return 0;
    std::uint64_t cur = g_next_context_id.load(std::memory_order_relaxed);
    while (true) {
        if (cur > engine::ShellId::kMaxIndex ||
            n > engine::ShellId::kMaxIndex - cur + 1ULL) {
            return 0;
        }
        if (g_next_context_id.compare_exchange_weak(
                cur, cur + n, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return cur;
        }
    }
}

const std::shared_ptr<const BasisContextImpl>& empty_context_impl() noexcept
{
    static const auto kEmpty = std::make_shared<const BasisContextImpl>();
    return kEmpty;
}

std::shared_ptr<const BasisContextImpl> build_context_impl(
    Span<const Shell> shells,
    const int* atom_map,
    std::size_t atom_map_len)
{
    if (shells.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("libaoint::BasisContext: shell count exceeds int limit");
    }
    if ((atom_map != nullptr && atom_map_len != shells.size()) ||
        (atom_map == nullptr && atom_map_len != 0)) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell2atom length does not match shell count");
    }

    if (shells.empty()) return empty_context_impl();
    auto impl = std::make_shared<BasisContextImpl>();
    const std::size_t nsh = shells.size();

    const std::uint64_t base_id = allocate_context_id_block(nsh);

    impl->shells.assign(shells.begin(), shells.end());
    impl->engine_shells.resize(nsh);
    impl->shell_sizes.resize(nsh);
    impl->shell2bf.resize(nsh);
    impl->shell2atom.resize(nsh, -1);

    std::size_t offset = 0;
    int max_atom = -1;
    std::uint64_t atom_hash = 0xcbf29ce484222325ULL;
    bool any_neg_atom = false;
    for (std::size_t i = 0; i < nsh; ++i) {
        const engine::ShellId sh_id =
            (base_id != 0ULL)
                ? engine::ShellId::context_id(base_id + static_cast<std::uint64_t>(i))
                : engine::ShellId{};
        auto& esh = impl->engine_shells[i];
        const std::string caller = "libaoint::BasisContext: shell " + std::to_string(i);
        validate_and_convert_shell(
            impl->shells[i], sh_id,
            /*require_positive_exponents=*/true,
            /*require_nonempty=*/true,
            caller.c_str(),
            esh);
        {
            auto& sh = impl->shells[i];
            const auto& cfs = sh.contr[0].coeff;
            sh.max_ln_coeff.resize(cfs.size());
            for (std::size_t p = 0; p < cfs.size(); ++p) {
                const double m = std::abs(cfs[p]);
                sh.max_ln_coeff[p] =
                    m > 0.0 ? std::log(m) : -std::numeric_limits<double>::infinity();
            }
        }
        const int l = esh.l;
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
            constexpr int kMaxAtomIndex = std::numeric_limits<int>::max() / 3 - 1;
            if (atom_map[i] > kMaxAtomIndex) {
                throw std::overflow_error("libaoint::BasisContext: atom index overflow");
            }
            impl->shell2atom[i] = atom_map[i];
            max_atom = std::max(max_atom, atom_map[i]);
        } else {
            any_neg_atom = true;
        }
        atom_hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(impl->shell2atom[i]));
        atom_hash *= 0x100000001b3ULL;
    }
    impl->nbf = offset;
    impl->natoms = (max_atom >= 0) ? (max_atom + 1) : 0;
    impl->shell2atom_hash = atom_hash;
    impl->has_negative_atom = any_neg_atom;
    return impl;
}

void check_shell_index(const BasisContextImpl& impl, int sh)
{
    if (sh < 0 || static_cast<std::size_t>(sh) >= impl.shells.size()) {
        throw std::out_of_range("libaoint::BasisContext: shell index out of range");
    }
}

}  // namespace

void BasisContextImpl::ensure_shifted_shells(int max_deriv_order) const
{
    if (max_deriv_order < 1 || engine_shells.empty()) return;
    std::call_once(d1_once, [this]() {
        const std::size_t nsh = engine_shells.size();
        shells_up1.resize(nsh);
        shells_dn1.resize(nsh);
        for (std::size_t i = 0; i < nsh; ++i) {
            attach_shifted_shells_d1(engine_shells[i], shells_up1[i], shells_dn1[i]);
        }
    });
    if (max_deriv_order >= 2) {
        std::call_once(d2_once, [this]() {
            const std::size_t nsh = engine_shells.size();
            shells_up2.resize(nsh);
            shells_mid2.resize(nsh);
            shells_dn2.resize(nsh);
            for (std::size_t i = 0; i < nsh; ++i) {
                attach_shifted_shells_d2(
                    engine_shells[i],
                    shells_up1[i], shells_dn1[i],
                    shells_up2[i], shells_mid2[i], shells_dn2[i]);
            }
        });
    }
}

}  // namespace detail

BasisContext::BasisContext()
    : impl_(detail::empty_context_impl())
{
}

BasisContext::BasisContext(BasisContext&& other) noexcept
    : impl_(std::exchange(other.impl_, detail::empty_context_impl()))
{
}

BasisContext& BasisContext::operator=(BasisContext&& other) noexcept
{
    if (this != &other) {
        impl_ = std::exchange(other.impl_, detail::empty_context_impl());
    }
    return *this;
}

BasisContext::BasisContext(const BasisSet& basis)
{
    const auto& s2a = basis.shell2atom();
    if (!s2a.empty() && s2a.size() == basis.size()) {
        std::vector<int> atoms(s2a.size(), -1);
        for (std::size_t i = 0; i < s2a.size(); ++i) {
            if (s2a[i] >= 0) {
                constexpr long kMaxAtomIndex =
                    static_cast<long>(std::numeric_limits<int>::max() / 3 - 1);
                if (s2a[i] > kMaxAtomIndex) {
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
{
    if (shell2atom.size() != shells.size()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell2atom length does not match shell count");
    }
    impl_ = detail::build_context_impl(
        shells, shells.empty() ? nullptr : shell2atom.data(), shells.size());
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
            constexpr long kMaxAtomIndex =
                static_cast<long>(std::numeric_limits<int>::max() / 3 - 1);
            if (shell2atom[i] > kMaxAtomIndex) {
                throw std::overflow_error("libaoint::BasisContext: atom index overflow");
            }
            mapped[i] = static_cast<int>(shell2atom[i]);
        }
    }
    impl_ = detail::build_context_impl(
        shells, mapped.empty() ? nullptr : mapped.data(), mapped.size());
}

BasisContext::BasisContext(Span<const Shell> shells, Span<const int> shell2atom)
{
    if (!shell2atom.empty() && shell2atom.size() != shells.size()) {
        throw std::invalid_argument(
            "libaoint::BasisContext: shell2atom length does not match shell count");
    }
    impl_ = detail::build_context_impl(
        shells,
        shell2atom.empty() ? nullptr : shell2atom.data(),
        shell2atom.empty() ? 0u : shell2atom.size());
}

BasisContext BasisContext::from_shells(Span<const Shell> shells, Span<const int> shell2atom)
{
    return BasisContext(shells, shell2atom);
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
    return from_flat(
        nshells,
        angular_momenta,
        pure_flags,
        nprims,
        exponents,
        coeffs,
        origins_xyz,
        embed_norm != 0,
        Shell::do_enforce_unit_normalization(),
        shell2atom);
}

BasisContext BasisContext::from_flat(
    std::size_t nshells,
    const int* angular_momenta,
    const int* pure_flags,
    const std::size_t* nprims,
    const double* exponents,
    const double* coeffs,
    const double* origins_xyz,
    bool embed_norm,
    bool enforce_unit_norm,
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
        if (np == 0 || np > max_shell_nprim) {
            throw std::invalid_argument(
                "libaoint::BasisContext::from_flat: shell primitive count out of valid range");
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
                            origin, embed_norm, enforce_unit_norm);
        prim_off += np;
    }
    return BasisContext(shells, shell2atom, shell2atom ? nshells : 0);
}

bool BasisContext::same_shells(const BasisContext& other) const noexcept
{
    if (impl_ == other.impl_) return true;
    if (impl_->shells.size() != other.impl_->shells.size() ||
        impl_->nbf != other.impl_->nbf ||
        impl_->max_l != other.impl_->max_l) {
        return false;
    }
    return impl_->shells == other.impl_->shells;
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
