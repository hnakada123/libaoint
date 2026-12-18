// SPDX-License-Identifier: Apache-2.0
//
// C99 ABI: immutable `BasisContext`, per-thread `Workspace`, `SchwarzBounds`,
// `Deriv1Screener` / `Deriv2Screener`, and stateless index-based `Evaluator`.

#include "c_api_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(std::is_trivially_copyable_v<libaoint::ShellPairBoundEntry> &&
              std::is_trivially_copyable_v<libaoint_shell_pair_bound_t> &&
              sizeof(libaoint::ShellPairBoundEntry) == sizeof(libaoint_shell_pair_bound_t) &&
              alignof(libaoint::ShellPairBoundEntry) == alignof(libaoint_shell_pair_bound_t) &&
              offsetof(libaoint::ShellPairBoundEntry, i) == offsetof(libaoint_shell_pair_bound_t, i) &&
              offsetof(libaoint::ShellPairBoundEntry, j) == offsetof(libaoint_shell_pair_bound_t, j) &&
              offsetof(libaoint::ShellPairBoundEntry, norm) == offsetof(libaoint_shell_pair_bound_t, norm));

static_assert(std::is_trivially_copyable_v<libaoint::QuartetAtomPlan> &&
              std::is_trivially_copyable_v<libaoint_quartet_atom_plan_t> &&
              sizeof(libaoint::QuartetAtomPlan) == sizeof(libaoint_quartet_atom_plan_t) &&
              alignof(libaoint::QuartetAtomPlan) == alignof(libaoint_quartet_atom_plan_t) &&
              offsetof(libaoint::QuartetAtomPlan, group_count) == offsetof(libaoint_quartet_atom_plan_t, group_count) &&
              offsetof(libaoint::QuartetAtomPlan, skipped_group) == offsetof(libaoint_quartet_atom_plan_t, skipped_group) &&
              offsetof(libaoint::QuartetAtomPlan, atom_of_group) == offsetof(libaoint_quartet_atom_plan_t, atom_of_group) &&
              offsetof(libaoint::QuartetAtomPlan, center_mask_of_group) == offsetof(libaoint_quartet_atom_plan_t, center_mask_of_group) &&
              offsetof(libaoint::QuartetAtomPlan, axis_mask_of_group) == offsetof(libaoint_quartet_atom_plan_t, axis_mask_of_group) &&
              offsetof(libaoint::QuartetAtomPlan, active_axes) == offsetof(libaoint_quartet_atom_plan_t, active_axes));

static_assert(std::is_trivially_copyable_v<libaoint::Deriv1QuartetCandidate> &&
              std::is_trivially_copyable_v<libaoint_deriv1_candidate_t> &&
              sizeof(libaoint::Deriv1QuartetCandidate) == sizeof(libaoint_deriv1_candidate_t) &&
              alignof(libaoint::Deriv1QuartetCandidate) == alignof(libaoint_deriv1_candidate_t) &&
              offsetof(libaoint::Deriv1QuartetCandidate, i) == offsetof(libaoint_deriv1_candidate_t, i) &&
              offsetof(libaoint::Deriv1QuartetCandidate, j) == offsetof(libaoint_deriv1_candidate_t, j) &&
              offsetof(libaoint::Deriv1QuartetCandidate, k) == offsetof(libaoint_deriv1_candidate_t, k) &&
              offsetof(libaoint::Deriv1QuartetCandidate, l) == offsetof(libaoint_deriv1_candidate_t, l) &&
              offsetof(libaoint::Deriv1QuartetCandidate, axis_mask) == offsetof(libaoint_deriv1_candidate_t, axis_mask));

static_assert(std::is_trivially_copyable_v<libaoint::Deriv2QuartetCandidate> &&
              std::is_trivially_copyable_v<libaoint_deriv2_candidate_t> &&
              sizeof(libaoint::Deriv2QuartetCandidate) == sizeof(libaoint_deriv2_candidate_t) &&
              alignof(libaoint::Deriv2QuartetCandidate) == alignof(libaoint_deriv2_candidate_t) &&
              offsetof(libaoint::Deriv2QuartetCandidate, i) == offsetof(libaoint_deriv2_candidate_t, i) &&
              offsetof(libaoint::Deriv2QuartetCandidate, j) == offsetof(libaoint_deriv2_candidate_t, j) &&
              offsetof(libaoint::Deriv2QuartetCandidate, k) == offsetof(libaoint_deriv2_candidate_t, k) &&
              offsetof(libaoint::Deriv2QuartetCandidate, l) == offsetof(libaoint_deriv2_candidate_t, l) &&
              offsetof(libaoint::Deriv2QuartetCandidate, bound) == offsetof(libaoint_deriv2_candidate_t, bound));

using namespace libaoint::c_api_detail;

namespace {

template <class Method, class... Args>
int c_schwarz_query(
    const libaoint_schwarz_t* bounds,
    double* out_val,
    const char* fn,
    Method method,
    Args... args) noexcept
{
    return guard([&] {
        if (!bounds || !out_val) {
            throw std::invalid_argument(std::string(fn) + ": null argument");
        }
        *out_val = (bounds->impl.*method)(args...);
    });
}

template <class ScreenerHandle, class ScratchHandle, class CppCand, class CCand>
int c_screener_next_batch(
    const ScreenerHandle* screener,
    size_t* inout_bra_pair_cursor,
    ScratchHandle* scratch,
    CCand* out_candidates,
    size_t max_out,
    size_t* out_written,
    const char* fn) noexcept
{
    return guard([&] {
        if (!screener || !inout_bra_pair_cursor || !scratch || !out_written) {
            throw std::invalid_argument(std::string(fn) + ": null argument");
        }
        if (max_out == 0) {
            *out_written = 0;
            return;
        }
        if (!out_candidates) {
            throw std::invalid_argument(std::string(fn) + ": out_candidates is null");
        }
        constexpr size_t kChunk = 256;
        std::array<CppCand, kChunk> chunk{};
        size_t written = 0;
        while (written < max_out) {
            const size_t want = std::min(kChunk, max_out - written);
            const size_t n = screener->impl.next_batch(
                inout_bra_pair_cursor, scratch->impl, chunk.data(), want);
            if (n == 0) break;
            std::memcpy(out_candidates + written, chunk.data(), n * sizeof(CCand));
            written += n;
            if (n < want) break;
        }
        *out_written = written;
    });
}

}  // namespace

extern "C" {

/* -------------------------------------------------------------------------
 * BasisContext & Workspace
 * ------------------------------------------------------------------------- */

libaoint_basis_t* libaoint_basis_create_flat(
    size_t nshells,
    const int* angular_momenta,
    const int* pure_flags,
    const size_t* nprims,
    const double* exponents,
    const double* coeffs,
    const double* origins_xyz,
    int embed_norm,
    const int* shell2atom)
{
    libaoint_basis_t* result = nullptr;
    const int status = guard([&] {
        auto ctx = libaoint::BasisContext::from_flat(
            nshells, angular_momenta, pure_flags, nprims,
            exponents, coeffs, origins_xyz, embed_norm, shell2atom);
        result = new libaoint_basis{std::move(ctx)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_basis_t* libaoint_basis_create_from_shells(
    size_t nshells,
    const libaoint_shell_t* const* shells,
    const int* shell2atom)
{
    libaoint_basis_t* result = nullptr;
    const int status = guard([&] {
        if (nshells > 0 && shells == nullptr) {
            throw std::invalid_argument("libaoint_basis_create_from_shells: null shells array");
        }
        std::vector<libaoint::Shell> vec;
        vec.reserve(nshells);
        for (size_t i = 0; i < nshells; ++i) {
            if (!shells[i]) {
                throw std::invalid_argument("libaoint_basis_create_from_shells: null shell element");
            }
            vec.push_back(shells[i]->impl);
        }
        libaoint::BasisContext ctx(
            vec, shell2atom, shell2atom ? nshells : 0);
        result = new libaoint_basis{std::move(ctx)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_basis_destroy(libaoint_basis_t* basis)
{
    delete basis;
}

int libaoint_basis_nshells(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_nshells: null basis");
        return 0;
    }
    clear_last_error();
    return basis->impl.nshells();
}

size_t libaoint_basis_nbf(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_nbf: null basis");
        return 0;
    }
    clear_last_error();
    return basis->impl.nbf();
}

int libaoint_basis_natoms(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_natoms: null basis");
        return 0;
    }
    clear_last_error();
    return basis->impl.natoms();
}

int libaoint_basis_max_l(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_max_l: null basis");
        return -1;
    }
    clear_last_error();
    return basis->impl.max_l();
}

size_t libaoint_basis_max_nprim(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_max_nprim: null basis");
        return 0;
    }
    clear_last_error();
    return basis->impl.max_nprim();
}

size_t libaoint_basis_max_shell_size(const libaoint_basis_t* basis)
{
    if (!basis) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_basis_max_shell_size: null basis");
        return 0;
    }
    clear_last_error();
    return basis->impl.max_shell_size();
}

size_t libaoint_basis_shell_size(const libaoint_basis_t* basis, int sh)
{
    size_t out = 0;
    guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_basis_shell_size: null basis");
        out = basis->impl.shell_size(sh);
    });
    return out;
}

size_t libaoint_basis_shell_bf_offset(const libaoint_basis_t* basis, int sh)
{
    size_t out = 0;
    guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_basis_shell_bf_offset: null basis");
        out = basis->impl.shell_bf_offset(sh);
    });
    return out;
}

int libaoint_basis_shell_range_nbf(
    const libaoint_basis_t* basis, int sh_begin, int sh_end, size_t* out_nbf)
{
    return guard([&] {
        if (!basis || !out_nbf) {
            throw std::invalid_argument("libaoint_basis_shell_range_nbf: null argument");
        }
        *out_nbf = basis->impl.shell_range_nbf(sh_begin, sh_end);
    });
}

int libaoint_basis_shell_atom(const libaoint_basis_t* basis, int sh)
{
    int out = -1;
    guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_basis_shell_atom: null basis");
        out = basis->impl.shell_atom(sh);
    });
    return out;
}

int libaoint_basis_get_nshells(const libaoint_basis_t* basis, int* out_nshells)
{
    return c_get_value(basis, out_nshells, "libaoint_basis_get_nshells",
                       [](const libaoint::BasisContext& b) { return b.nshells(); });
}

int libaoint_basis_get_nbf(const libaoint_basis_t* basis, size_t* out_nbf)
{
    return c_get_value(basis, out_nbf, "libaoint_basis_get_nbf",
                       [](const libaoint::BasisContext& b) { return b.nbf(); });
}

int libaoint_basis_get_natoms(const libaoint_basis_t* basis, int* out_natoms)
{
    return c_get_value(basis, out_natoms, "libaoint_basis_get_natoms",
                       [](const libaoint::BasisContext& b) { return b.natoms(); });
}

int libaoint_basis_get_max_l(const libaoint_basis_t* basis, int* out_max_l)
{
    return c_get_value(basis, out_max_l, "libaoint_basis_get_max_l",
                       [](const libaoint::BasisContext& b) { return b.max_l(); });
}

int libaoint_basis_get_max_nprim(const libaoint_basis_t* basis, size_t* out_max_nprim)
{
    return c_get_value(basis, out_max_nprim, "libaoint_basis_get_max_nprim",
                       [](const libaoint::BasisContext& b) { return b.max_nprim(); });
}

int libaoint_basis_get_max_shell_size(const libaoint_basis_t* basis, size_t* out_max_shell_size)
{
    return c_get_value(basis, out_max_shell_size, "libaoint_basis_get_max_shell_size",
                       [](const libaoint::BasisContext& b) { return b.max_shell_size(); });
}

int libaoint_basis_get_shell_l(const libaoint_basis_t* basis, int sh, int* out_l)
{
    return c_get_value(basis, out_l, "libaoint_basis_get_shell_l",
                       [sh](const libaoint::BasisContext& b) { return b.shell_l(sh); });
}

int libaoint_basis_get_shell_pure(const libaoint_basis_t* basis, int sh, int* out_pure)
{
    return c_get_value(basis, out_pure, "libaoint_basis_get_shell_pure",
                       [sh](const libaoint::BasisContext& b) { return b.shell_pure(sh) ? 1 : 0; });
}

int libaoint_basis_get_shell_size(const libaoint_basis_t* basis, int sh, size_t* out_size)
{
    return c_get_value(basis, out_size, "libaoint_basis_get_shell_size",
                       [sh](const libaoint::BasisContext& b) { return b.shell_size(sh); });
}

int libaoint_basis_get_shell_nprim(const libaoint_basis_t* basis, int sh, size_t* out_nprim)
{
    return c_get_value(basis, out_nprim, "libaoint_basis_get_shell_nprim",
                       [sh](const libaoint::BasisContext& b) { return b.shell_nprim(sh); });
}

int libaoint_basis_get_shell_bf_offset(const libaoint_basis_t* basis, int sh, size_t* out_bf_offset)
{
    return c_get_value(basis, out_bf_offset, "libaoint_basis_get_shell_bf_offset",
                       [sh](const libaoint::BasisContext& b) { return b.shell_bf_offset(sh); });
}

int libaoint_basis_get_shell_atom(const libaoint_basis_t* basis, int sh, int* out_atom)
{
    return c_get_value(basis, out_atom, "libaoint_basis_get_shell_atom",
                       [sh](const libaoint::BasisContext& b) { return b.shell_atom(sh); });
}

int libaoint_basis_get_shell_origin(const libaoint_basis_t* basis, int sh, double out_origin[3])
{
    return guard([&] {
        if (!basis || !out_origin) {
            throw std::invalid_argument("libaoint_basis_get_shell_origin: null argument");
        }
        const auto o = basis->impl.shell_origin(sh);
        out_origin[0] = o[0];
        out_origin[1] = o[1];
        out_origin[2] = o[2];
    });
}

libaoint_workspace_t* libaoint_workspace_create(size_t reserve_doubles)
{
    libaoint_workspace_t* result = nullptr;
    const int status = guard([&] { result = new libaoint_workspace(reserve_doubles); });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_workspace_destroy(libaoint_workspace_t* ws)
{
    delete ws;
}

/* -------------------------------------------------------------------------
 * SchwarzBounds & Quartet Screeners
 * ------------------------------------------------------------------------- */

int libaoint_schwarz_supports_operator(int oper)
{
    bool ok = false;
    guard([&] {
        ok = libaoint::SchwarzBounds::supports_operator(static_cast<libaoint::Operator>(oper));
    });
    return ok ? 1 : 0;
}

int libaoint_schwarz_supports_operator_desc(
    int oper,
    const libaoint_params_desc_t* params,
    int* out_supported)
{
    return guard([&] {
        if (!out_supported) {
            throw std::invalid_argument(
                "libaoint_schwarz_supports_operator_desc: null out_supported");
        }
        const auto op = static_cast<libaoint::Operator>(oper);
        const bool ok = dispatch_params_desc(
            params, "libaoint_schwarz_supports_operator_desc",
            [&](const auto& p) {
                using P = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<P, libaoint::default_parameters>) {
                    return libaoint::SchwarzBounds::supports_operator(op);
                } else {
                    return libaoint::SchwarzBounds::supports_operator(op, libaoint::any(p));
                }
            });
        *out_supported = ok ? 1 : 0;
    });
}

libaoint_schwarz_t* libaoint_schwarz_create_desc(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    const libaoint_params_desc_t* params,
    int cart_norm,
    int shg_ordering)
{
    libaoint_schwarz_t* result = nullptr;
    const int status = guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_schwarz_create_desc: null basis");
        const libaoint::BasisContext empty_aux;
        const libaoint::BasisContext& aux = aux_basis ? aux_basis->impl : empty_aux;
        const auto op = static_cast<libaoint::Operator>(oper);
        const auto cn = parse_cart_norm(cart_norm);
        const auto sho = parse_optional_shg_ordering(shg_ordering);
        dispatch_params_desc(params, "libaoint_schwarz_create_desc", [&](const auto& p) {
            libaoint::SchwarzBounds b(basis->impl, aux, op, max_deriv_order, p, cn, sho);
            result = new libaoint_schwarz{std::move(b)};
        });
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_schwarz_t* libaoint_schwarz_create(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    int cart_norm)
{
    return libaoint_schwarz_create_desc(
        basis, aux_basis, oper, max_deriv_order, nullptr, cart_norm, 0);
}

libaoint_schwarz_t* libaoint_schwarz_create_omega(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    double omega,
    int cart_norm)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_SCALAR;
    d.scalar = omega;
    return libaoint_schwarz_create_desc(
        basis, aux_basis, oper, max_deriv_order, &d, cart_norm, 0);
}

libaoint_schwarz_t* libaoint_schwarz_create_erfx(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int max_deriv_order,
    double omega,
    double lambda,
    double sigma,
    int cart_norm)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_ERFX;
    d.scalar = omega;
    d.lambda = lambda;
    d.sigma = sigma;
    return libaoint_schwarz_create_desc(
        basis, aux_basis, LIBAOINT_OP_ERFX_COULOMB, max_deriv_order, &d, cart_norm, 0);
}

void libaoint_schwarz_destroy(libaoint_schwarz_t* bounds)
{
    delete bounds;
}

size_t libaoint_schwarz_memory_bytes(const libaoint_schwarz_t* bounds)
{
    if (!bounds) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_schwarz_memory_bytes: null bounds");
        return 0;
    }
    clear_last_error();
    return bounds->impl.memory_bytes();
}

int libaoint_schwarz_get_memory_bytes(
    const libaoint_schwarz_t* bounds, size_t* out_bytes)
{
    return c_get_value(bounds, out_bytes, "libaoint_schwarz_get_memory_bytes",
                       [](const libaoint::SchwarzBounds& b) { return b.memory_bytes(); });
}

int libaoint_schwarz_eri_bound(
    const libaoint_schwarz_t* bounds, int i, int j, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_eri_bound",
        &libaoint::SchwarzBounds::eri_bound, i, j);
}

int libaoint_schwarz_quartet_bound_d0(
    const libaoint_schwarz_t* bounds, int i, int j, int k, int l, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_quartet_bound_d0",
        &libaoint::SchwarzBounds::quartet_bound_d0, i, j, k, l);
}

int libaoint_schwarz_triplet_bound_d0(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_triplet_bound_d0",
        &libaoint::SchwarzBounds::triplet_bound_d0, p_aux, i, j);
}

int libaoint_schwarz_aux_pair_bound_d0(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_aux_pair_bound_d0",
        &libaoint::SchwarzBounds::aux_pair_bound_d0, p_aux, q_aux);
}

int libaoint_schwarz_aux_deriv1_bound(
    const libaoint_schwarz_t* bounds, int p_aux, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_aux_deriv1_bound",
        &libaoint::SchwarzBounds::aux_deriv1_bound, p_aux, axis);
}

int libaoint_schwarz_aux_deriv2_bound(
    const libaoint_schwarz_t* bounds, int p_aux, int ax1, int ax2, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_aux_deriv2_bound",
        &libaoint::SchwarzBounds::aux_deriv2_bound, p_aux, ax1, ax2);
}

int libaoint_schwarz_triplet_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int i, int j, int slot, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_triplet_deriv1_slot_bound",
        &libaoint::SchwarzBounds::triplet_deriv1_slot_bound, p_aux, i, j, slot, axis);
}

int libaoint_schwarz_max_triplet_bound_d1(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_triplet_bound_d1",
        &libaoint::SchwarzBounds::max_triplet_bound_d1, p_aux, i, j);
}

int libaoint_schwarz_triplet_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int i, int j, int c1, int c2, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_triplet_deriv2_block_bound",
        &libaoint::SchwarzBounds::triplet_deriv2_block_bound, p_aux, i, j, c1, c2);
}

int libaoint_schwarz_max_triplet_bound_d2(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_triplet_bound_d2",
        &libaoint::SchwarzBounds::max_triplet_bound_d2, p_aux, i, j);
}

int libaoint_schwarz_aux_pair_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int q_aux, int slot, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_aux_pair_deriv1_slot_bound",
        &libaoint::SchwarzBounds::aux_pair_deriv1_slot_bound, p_aux, q_aux, slot, axis);
}

int libaoint_schwarz_max_aux_pair_bound_d1(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_aux_pair_bound_d1",
        &libaoint::SchwarzBounds::max_aux_pair_bound_d1, p_aux, q_aux);
}

int libaoint_schwarz_aux_pair_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int q_aux, int c1, int c2, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_aux_pair_deriv2_block_bound",
        &libaoint::SchwarzBounds::aux_pair_deriv2_block_bound, p_aux, q_aux, c1, c2);
}

int libaoint_schwarz_max_aux_pair_bound_d2(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_aux_pair_bound_d2",
        &libaoint::SchwarzBounds::max_aux_pair_bound_d2, p_aux, q_aux);
}

int libaoint_schwarz_deriv1_first_bound(
    const libaoint_schwarz_t* bounds, int a, int b, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_deriv1_first_bound",
        &libaoint::SchwarzBounds::deriv1_first_bound, a, b, axis);
}

int libaoint_schwarz_deriv1_second_bound(
    const libaoint_schwarz_t* bounds, int a, int b, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_deriv1_second_bound",
        &libaoint::SchwarzBounds::deriv1_second_bound, a, b, axis);
}

int libaoint_schwarz_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, int slot, int axis, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_deriv1_slot_bound",
        &libaoint::SchwarzBounds::deriv1_slot_bound, i, j, k, l, slot, axis);
}

int libaoint_schwarz_max_quartet_bound_d1(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_quartet_bound_d1",
        &libaoint::SchwarzBounds::max_quartet_bound_d1, i, j, k, l);
}

int libaoint_schwarz_deriv2_pair_bound(
    const libaoint_schwarz_t* bounds,
    int a, int b, int p_local, int q_local, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_deriv2_pair_bound",
        &libaoint::SchwarzBounds::deriv2_pair_bound, a, b, p_local, q_local);
}

int libaoint_schwarz_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, int p, int q, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_deriv2_block_bound",
        &libaoint::SchwarzBounds::deriv2_block_bound, i, j, k, l, p, q);
}

int libaoint_schwarz_max_quartet_bound_d2(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, double* out_val)
{
    return c_schwarz_query(
        bounds, out_val, "libaoint_schwarz_max_quartet_bound_d2",
        &libaoint::SchwarzBounds::max_quartet_bound_d2, i, j, k, l);
}

int libaoint_schwarz_significant_pairs_d0(
    const libaoint_schwarz_t* bounds,
    double threshold,
    libaoint_shell_pair_bound_t* out_pairs,
    size_t max_pairs,
    size_t* out_total_count)
{
    return guard([&] {
        if (!bounds || !out_total_count) {
            throw std::invalid_argument("libaoint_schwarz_significant_pairs_d0: null argument");
        }
        const auto pairs = bounds->impl.significant_pairs_d0(threshold);
        *out_total_count = pairs.size();
        if (out_pairs && max_pairs > 0) {
            const size_t ncopy = std::min(max_pairs, pairs.size());
            if (ncopy > 0) {
                std::memcpy(out_pairs, pairs.data(),
                            ncopy * sizeof(libaoint_shell_pair_bound_t));
            }
        }
    });
}

libaoint_deriv1_screener_scratch_t* libaoint_deriv1_screener_scratch_create(void)
{
    libaoint_deriv1_screener_scratch_t* result = nullptr;
    const int status = guard([&] { result = new libaoint_deriv1_screener_scratch{}; });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_deriv1_screener_scratch_destroy(libaoint_deriv1_screener_scratch_t* scratch)
{
    delete scratch;
}

libaoint_deriv1_screener_t* libaoint_deriv1_screener_create(
    const libaoint_schwarz_t* bounds,
    double threshold,
    double max_density_factor)
{
    libaoint_deriv1_screener_t* result = nullptr;
    const int status = guard([&] {
        if (!bounds) {
            throw std::invalid_argument("libaoint_deriv1_screener_create: null bounds");
        }
        libaoint::Deriv1Screener scr(
            bounds->impl,
            threshold,
            max_density_factor);
        result = new libaoint_deriv1_screener{std::move(scr)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_deriv1_screener_destroy(libaoint_deriv1_screener_t* screener)
{
    delete screener;
}

size_t libaoint_deriv1_screener_num_bra_pairs(const libaoint_deriv1_screener_t* screener)
{
    if (!screener) {
        record_last_error(
            LIBAOINT_ERR_INVALID_ARG, "libaoint_deriv1_screener_num_bra_pairs: null screener");
        return 0;
    }
    clear_last_error();
    return screener->impl.num_bra_pairs();
}

int libaoint_deriv1_screener_get_num_bra_pairs(
    const libaoint_deriv1_screener_t* screener, size_t* out_npairs)
{
    return c_get_value(screener, out_npairs, "libaoint_deriv1_screener_get_num_bra_pairs",
                       [](const libaoint::Deriv1Screener& s) { return s.num_bra_pairs(); });
}

int libaoint_deriv1_screener_next_batch(
    const libaoint_deriv1_screener_t* screener,
    size_t* inout_bra_pair_cursor,
    libaoint_deriv1_screener_scratch_t* scratch,
    libaoint_deriv1_candidate_t* out_candidates,
    size_t max_out,
    size_t* out_written)
{
    return c_screener_next_batch<
        libaoint_deriv1_screener_t,
        libaoint_deriv1_screener_scratch_t,
        libaoint::Deriv1QuartetCandidate,
        libaoint_deriv1_candidate_t>(
        screener, inout_bra_pair_cursor, scratch, out_candidates, max_out, out_written,
        "libaoint_deriv1_screener_next_batch");
}

libaoint_deriv2_screener_scratch_t* libaoint_deriv2_screener_scratch_create(void)
{
    libaoint_deriv2_screener_scratch_t* result = nullptr;
    const int status = guard([&] { result = new libaoint_deriv2_screener_scratch{}; });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_deriv2_screener_scratch_destroy(libaoint_deriv2_screener_scratch_t* scratch)
{
    delete scratch;
}

libaoint_deriv2_screener_t* libaoint_deriv2_screener_create(
    const libaoint_schwarz_t* bounds,
    double threshold,
    double max_density_factor,
    int skip_same_atom_quartets)
{
    libaoint_deriv2_screener_t* result = nullptr;
    const int status = guard([&] {
        if (!bounds) {
            throw std::invalid_argument("libaoint_deriv2_screener_create: null bounds");
        }
        libaoint::Deriv2Screener scr(
            bounds->impl,
            threshold,
            max_density_factor,
            skip_same_atom_quartets != 0);
        result = new libaoint_deriv2_screener{std::move(scr)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_deriv2_screener_destroy(libaoint_deriv2_screener_t* screener)
{
    delete screener;
}

size_t libaoint_deriv2_screener_num_bra_pairs(const libaoint_deriv2_screener_t* screener)
{
    if (!screener) {
        record_last_error(
            LIBAOINT_ERR_INVALID_ARG, "libaoint_deriv2_screener_num_bra_pairs: null screener");
        return 0;
    }
    clear_last_error();
    return screener->impl.num_bra_pairs();
}

int libaoint_deriv2_screener_get_num_bra_pairs(
    const libaoint_deriv2_screener_t* screener, size_t* out_npairs)
{
    return c_get_value(screener, out_npairs, "libaoint_deriv2_screener_get_num_bra_pairs",
                       [](const libaoint::Deriv2Screener& s) { return s.num_bra_pairs(); });
}

int libaoint_deriv2_screener_next_batch(
    const libaoint_deriv2_screener_t* screener,
    size_t* inout_bra_pair_cursor,
    libaoint_deriv2_screener_scratch_t* scratch,
    libaoint_deriv2_candidate_t* out_candidates,
    size_t max_out,
    size_t* out_written)
{
    return c_screener_next_batch<
        libaoint_deriv2_screener_t,
        libaoint_deriv2_screener_scratch_t,
        libaoint::Deriv2QuartetCandidate,
        libaoint_deriv2_candidate_t>(
        screener, inout_bra_pair_cursor, scratch, out_candidates, max_out, out_written,
        "libaoint_deriv2_screener_next_batch");
}

/* -------------------------------------------------------------------------
 * Evaluator
 * ------------------------------------------------------------------------- */

libaoint_evaluator_t* libaoint_evaluator_create(
    const libaoint_basis_t* bra_basis,
    const libaoint_basis_t* ket_basis,
    int oper,
    int braket,
    int deriv_order,
    double precision)
{
    libaoint_evaluator_t* result = nullptr;
    const int status = guard([&] {
        if (!bra_basis) {
            throw std::invalid_argument("libaoint_evaluator_create: null bra_basis");
        }
        const libaoint::BasisContext& ket = ket_basis ? ket_basis->impl : bra_basis->impl;
        libaoint::Evaluator ev(
            bra_basis->impl,
            ket,
            static_cast<libaoint::Operator>(oper),
            deriv_order,
            precision,
            libaoint::default_parameters{},
            static_cast<libaoint::BraKet>(braket));
        result = new libaoint_evaluator{std::move(ev)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_evaluator_destroy(libaoint_evaluator_t* ev)
{
    delete ev;
}

int libaoint_evaluator_set_precision(libaoint_evaluator_t* ev, double prec)
{
    return c_set_precision(ev, prec, "libaoint_evaluator_set_precision");
}

int libaoint_evaluator_set_screening_method(libaoint_evaluator_t* ev, int method)
{
    return guard([&] {
        if (!ev) {
            throw std::invalid_argument("libaoint_evaluator_set_screening_method: null evaluator");
        }
        switch (method) {
        case LIBAOINT_SCREEN_INVALID:
            ev->impl.set(libaoint::ScreeningMethod::Invalid);
            break;
        case LIBAOINT_SCREEN_ORIGINAL:
            ev->impl.set(libaoint::ScreeningMethod::Original);
            break;
        case LIBAOINT_SCREEN_CONSERVATIVE:
            ev->impl.set(libaoint::ScreeningMethod::Conservative);
            break;
        default:
            throw std::invalid_argument(
                "libaoint_evaluator_set_screening_method: invalid screening method");
        }
    });
}

int libaoint_evaluator_prescale_by(libaoint_evaluator_t* ev, double scale)
{
    return c_prescale_by(ev, scale, "libaoint_evaluator_prescale_by");
}

int libaoint_evaluator_set_cartesian_norm(libaoint_evaluator_t* ev, int norm)
{
    return c_set_cartesian_norm(ev, norm, "libaoint_evaluator_set_cartesian_norm");
}

int libaoint_evaluator_set_solid_harmonics_ordering(libaoint_evaluator_t* ev, int ordering)
{
    return c_set_shg_ordering(ev, ordering, "libaoint_evaluator_set_solid_harmonics_ordering");
}

int libaoint_evaluator_set_schwarz_bounds(
    libaoint_evaluator_t* ev, const libaoint_schwarz_t* bounds)
{
    return guard([&] {
        if (!ev) {
            throw std::invalid_argument("libaoint_evaluator_set_schwarz_bounds: null evaluator");
        }
        if (bounds == nullptr) {
            ev->impl.set_schwarz_bounds(nullptr);
        } else {
            ev->impl.set_schwarz_bounds(&bounds->impl);
        }
    });
}

int libaoint_evaluator_set_omega(libaoint_evaluator_t* ev, double omega)
{
    return c_set_omega(ev, omega, "libaoint_evaluator_set_omega");
}

int libaoint_evaluator_set_erfx(
    libaoint_evaluator_t* ev, double omega, double lambda, double sigma)
{
    return c_set_erfx(ev, omega, lambda, sigma, "libaoint_evaluator_set_erfx");
}

int libaoint_evaluator_set_origin(libaoint_evaluator_t* ev, const double origin[3])
{
    return c_set_origin(ev, origin, "libaoint_evaluator_set_origin");
}

int libaoint_evaluator_set_point_charges(
    libaoint_evaluator_t* ev, size_t ncharges, const double* charges, const double* coords_xyz)
{
    return c_set_point_charges(
        ev, ncharges, charges, coords_xyz, "libaoint_evaluator_set_point_charges");
}

int libaoint_evaluator_set_gaussian_charges(
    libaoint_evaluator_t* ev,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_gaussian_charges(
        ev, ncharges, charges, coords_xyz, zetas, "libaoint_evaluator_set_gaussian_charges");
}

int libaoint_evaluator_set_attenuated_charges(
    libaoint_evaluator_t* ev,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_attenuated_charges(
        ev, omega, ncharges, charges, coords_xyz, zetas,
        "libaoint_evaluator_set_attenuated_charges");
}

int libaoint_evaluator_set_erfx_charges(
    libaoint_evaluator_t* ev,
    double omega,
    double lambda,
    double sigma,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_erfx_charges(
        ev, omega, lambda, sigma, ncharges, charges, coords_xyz, zetas,
        "libaoint_evaluator_set_erfx_charges");
}

int libaoint_evaluator_set_geminal(
    libaoint_evaluator_t* ev,
    size_t nterms,
    const double* exponents,
    const double* coeffs)
{
    return c_set_geminal(ev, nterms, exponents, coeffs, "libaoint_evaluator_set_geminal");
}

int libaoint_evaluator_set_params_desc(
    libaoint_evaluator_t* ev,
    const libaoint_params_desc_t* desc)
{
    return c_set_params_desc(ev, desc, "libaoint_evaluator_set_params_desc");
}

int libaoint_evaluator_nshellsets(const libaoint_evaluator_t* ev, size_t* out_nsets)
{
    return c_get_value(ev, out_nsets, "libaoint_evaluator_nshellsets",
                       [](const libaoint::Evaluator& e) { return e.nshellsets(); });
}

int libaoint_evaluator_ncompact_shellsets(const libaoint_evaluator_t* ev, size_t* out_nsets)
{
    return c_get_value(ev, out_nsets, "libaoint_evaluator_ncompact_shellsets",
                       [](const libaoint::Evaluator& e) { return e.ncompact_shellsets(); });
}

int libaoint_evaluator_max_buffer_size(const libaoint_evaluator_t* ev, size_t* out_size)
{
    return c_get_value(ev, out_size, "libaoint_evaluator_max_buffer_size",
                       [](const libaoint::Evaluator& e) { return e.max_buffer_size(); });
}

int libaoint_evaluator_get_num_bra_pairs(const libaoint_evaluator_t* ev, size_t* out_npairs)
{
    return c_get_value(ev, out_npairs, "libaoint_evaluator_get_num_bra_pairs",
                       [](const libaoint::Evaluator& e) { return e.num_bra_pairs(); });
}

int libaoint_evaluator_compute1(
    const libaoint_evaluator_t* ev,
    int i, int j,
    double* out,
    libaoint_workspace_t* ws)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute1: null argument");
        }
        ev->impl.compute1(i, j, out, ws->impl);
    });
}

int libaoint_evaluator_compute1_compact(
    const libaoint_evaluator_t* ev,
    int i, int j,
    double* out,
    libaoint_workspace_t* ws)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute1_compact: null argument");
        }
        ev->impl.compute1_compact(i, j, out, ws->impl);
    });
}

int libaoint_evaluator_compute2(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute2: null argument");
        }
        const bool nz = ev->impl.compute2(i, j, k, l, out, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_evaluator_compute3c(
    const libaoint_evaluator_t* ev,
    int s1, int s2, int s3,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute3c: null argument");
        }
        const bool nz = ev->impl.compute3c(s1, s2, s3, out, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_evaluator_compute2c(
    const libaoint_evaluator_t* ev,
    int p, int q,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute2c: null argument");
        }
        const bool nz = ev->impl.compute2c(p, q, out, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_evaluator_compute_matrix(
    const libaoint_evaluator_t* ev,
    double* out,
    libaoint_workspace_t* ws)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute_matrix: null argument");
        }
        ev->impl.compute_matrix(out, ws->impl);
    });
}

int libaoint_evaluator_compute_matrix_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute_matrix_block: null argument");
        }
        ev->impl.compute_matrix_block(
            bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, ws->impl, cutoff);
    });
}

int libaoint_evaluator_compute3c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute3c_block: null argument");
        }
        ev->impl.compute3c_block(
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, out, ws->impl, cutoff);
    });
}

int libaoint_evaluator_plan_deriv1_atoms(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    uint8_t initial_axis_mask,
    const libaoint_schwarz_t* bounds,
    double threshold,
    double density_factor,
    libaoint_quartet_atom_plan_t* out_plan)
{
    return guard([&] {
        if (!ev || !out_plan) {
            throw std::invalid_argument("libaoint_evaluator_plan_deriv1_atoms: null argument");
        }
        const auto p = ev->impl.plan_deriv1_atoms(
            i, j, k, l,
            initial_axis_mask,
            bounds ? &bounds->impl : nullptr,
            threshold,
            density_factor);
        *out_plan = std::bit_cast<libaoint_quartet_atom_plan_t>(p);
    });
}

int libaoint_evaluator_compute_deriv1_atoms(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    const libaoint_quartet_atom_plan_t* plan,
    double* const* group_out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !plan || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute_deriv1_atoms: null argument");
        }
        const auto cpp_plan = std::bit_cast<libaoint::QuartetAtomPlan>(*plan);
        const bool nz = ev->impl.compute_deriv1_atoms(
            i, j, k, l, cpp_plan, group_out, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_evaluator_compute_deriv1_masked(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    double* const slot_out[12],
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !slot_out || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute_deriv1_masked: null argument");
        }
        std::array<double*, 12> ptrs{};
        for (size_t idx = 0; idx < 12; ++idx) ptrs[idx] = slot_out[idx];
        const bool nz = ev->impl.compute_deriv1_masked(
            i, j, k, l, eval_center_mask, ptrs, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_evaluator_compute_deriv2_masked(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    double* const slot_out[144],
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero)
{
    return guard([&] {
        if (!ev || !slot_out || !ws) {
            throw std::invalid_argument("libaoint_evaluator_compute_deriv2_masked: null argument");
        }
        std::array<double*, 144> ptrs{};
        for (size_t idx = 0; idx < 144; ++idx) ptrs[idx] = slot_out[idx];
        const bool nz = ev->impl.compute_deriv2_masked(
            i, j, k, l, eval_center_mask, ptrs, ws->impl, cutoff);
        if (out_nonzero) *out_nonzero = nz ? 1 : 0;
    });
}

int libaoint_contract_fock(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J,
    double* K,
    libaoint_workspace_t* ws,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_fock: null argument");
        }
        libaoint::contract_fock(ev->impl, D, J, K, ws->impl, cutoff);
    });
}

int libaoint_contract_2body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_2body_deriv1: null argument");
        }
        libaoint::contract_2body_deriv1(
            ev->impl, D, grad_out, ws->impl, j_scale, k_scale, cutoff);
    });
}

int libaoint_contract_2body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_2body_deriv2: null argument");
        }
        libaoint::contract_2body_deriv2(
            ev->impl, D, hess_out, ws->impl, j_scale, k_scale, cutoff);
    });
}

int libaoint_contract_fock_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    libaoint_workspace_t* ws,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_fock_range: null argument");
        }
        libaoint::contract_fock_range(
            ev->impl, bra_pair_begin, bra_pair_end, D, J, K, ws->impl, cutoff);
    });
}

int libaoint_contract_2body_deriv1_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* grad_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_2body_deriv1_range: null argument");
        }
        libaoint::contract_2body_deriv1_range(
            ev->impl, bra_pair_begin, bra_pair_end, D, grad_out, ws->impl, j_scale, k_scale,
            cutoff);
    });
}

int libaoint_contract_2body_deriv2_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* hess_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff)
{
    return guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument("libaoint_contract_2body_deriv2_range: null argument");
        }
        libaoint::contract_2body_deriv2_range(
            ev->impl, bra_pair_begin, bra_pair_end, D, hess_out, ws->impl, j_scale, k_scale,
            cutoff);
    });
}

}  // extern "C"
