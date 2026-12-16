// SPDX-License-Identifier: Apache-2.0

#include "libaoint/c_api.h"
#include "libaoint.hpp"

#include "engine_params.hpp"
#include "engine/md_eri.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(LIBAOINT_OP_OVERLAP == static_cast<int>(libaoint::Operator::overlap));
static_assert(LIBAOINT_OP_OPVOP == static_cast<int>(libaoint::Operator::opVop));
static_assert(LIBAOINT_OP_DELTA == static_cast<int>(libaoint::Operator::delta));
static_assert(LIBAOINT_OP_COULOMB == static_cast<int>(libaoint::Operator::coulomb));
static_assert(LIBAOINT_OP_ERF_COULOMB == static_cast<int>(libaoint::Operator::erf_coulomb));
static_assert(LIBAOINT_OP_ERFC_COULOMB == static_cast<int>(libaoint::Operator::erfc_coulomb));
static_assert(LIBAOINT_OP_STG_X_COULOMB == static_cast<int>(libaoint::Operator::stg_x_coulomb));
static_assert(LIBAOINT_BRAKET_AUTO == static_cast<int>(libaoint::BraKet::invalid));
static_assert(LIBAOINT_BRAKET_X_X == static_cast<int>(libaoint::BraKet::x_x));
static_assert(LIBAOINT_BRAKET_XX_XX == static_cast<int>(libaoint::BraKet::xx_xx));
static_assert(LIBAOINT_BRAKET_XS_XX == static_cast<int>(libaoint::BraKet::xs_xx));
static_assert(LIBAOINT_BRAKET_XX_XS == static_cast<int>(libaoint::BraKet::xx_xs));
static_assert(LIBAOINT_BRAKET_XS_XS == static_cast<int>(libaoint::BraKet::xs_xs));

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

struct libaoint_shell {
    libaoint::Shell impl;
};

struct libaoint_engine {
    libaoint::Engine impl;
};

struct libaoint_grid_engine {
    libaoint::GridPotentialEngine impl;
    libaoint_grid_engine(int max_l, int deriv_order) : impl(max_l, deriv_order) {}
};

struct libaoint_overlap3c_engine {
    libaoint::ThreeCenterOverlapEngine impl;
    libaoint_overlap3c_engine(int max_l, int deriv_order) : impl(max_l, deriv_order) {}
};

struct libaoint_basis {
    libaoint::BasisContext impl;
};

struct libaoint_workspace {
    libaoint::Workspace impl;
    explicit libaoint_workspace(size_t reserve_doubles) : impl(reserve_doubles) {}
};

struct libaoint_schwarz {
    libaoint::SchwarzBounds impl;
};

struct libaoint_deriv1_screener_scratch {
    libaoint::Deriv1ScreenerScratch impl;
};

struct libaoint_deriv1_screener {
    libaoint::Deriv1Screener impl;
};

struct libaoint_deriv2_screener_scratch {
    libaoint::Deriv2ScreenerScratch impl;
};

struct libaoint_deriv2_screener {
    libaoint::Deriv2Screener impl;
};

struct libaoint_evaluator {
    libaoint::Evaluator impl;
};

namespace {

thread_local std::string g_last_error;

void clear_error() noexcept
{
    g_last_error.clear();
}

int set_error(int code, const char* msg) noexcept
{
    try {
        g_last_error = msg ? msg : "unknown error";
    } catch (...) {
    }
    return code;
}

template <class Fn>
int guard(Fn&& fn) noexcept
{
    try {
        clear_error();
        fn();
        return LIBAOINT_OK;
    } catch (const libaoint::Engine::lmax_exceeded& e) {
        return set_error(LIBAOINT_ERR_LMAX, e.what());
    } catch (const libaoint::engine::am_limit_exceeded& e) {
        return set_error(LIBAOINT_ERR_LMAX, e.what());
    } catch (const libaoint::Engine::bad_params& e) {
        return set_error(LIBAOINT_ERR_BAD_PARAMS, e.what());
    } catch (const std::invalid_argument& e) {
        return set_error(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return set_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::length_error& e) {
        return set_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::logic_error& e) {
        return set_error(LIBAOINT_ERR_LOGIC, e.what());
    } catch (const std::bad_alloc& e) {
        return set_error(LIBAOINT_ERR_OOM, e.what());
    } catch (const std::exception& e) {
        return set_error(LIBAOINT_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_error(LIBAOINT_ERR_RUNTIME, "unknown C++ exception");
    }
}

libaoint::CartesianShellNormalization parse_cart_norm(int norm)
{
    if (norm == LIBAOINT_CART_NORM_STANDARD) return libaoint::CartesianShellNormalization::standard;
    if (norm == LIBAOINT_CART_NORM_UNIFORM) return libaoint::CartesianShellNormalization::uniform;
    throw std::invalid_argument("libaoint C API: invalid Cartesian normalization code");
}

libaoint::Engine::point_charges_type build_point_charges(
    size_t ncharges, const double* charges, const double* coords_xyz)
{
    if (ncharges > 0 && (charges == nullptr || coords_xyz == nullptr)) {
        throw std::invalid_argument(
            "libaoint C API: charges and coords_xyz must not be null when ncharges > 0");
    }
    libaoint::Engine::point_charges_type out;
    out.reserve(ncharges);
    for (size_t i = 0; i < ncharges; ++i) {
        out.emplace_back(charges[i],
                         std::array<double, 3>{{coords_xyz[3 * i + 0], coords_xyz[3 * i + 1],
                                                coords_xyz[3 * i + 2]}});
    }
    return out;
}

libaoint::GaussianCharges build_gaussian_charges(
    size_t ncharges, const double* charges, const double* coords_xyz, const double* zetas)
{
    if (ncharges > 0 && (charges == nullptr || coords_xyz == nullptr || zetas == nullptr)) {
        throw std::invalid_argument(
            "libaoint C API: charges, coords_xyz, and zetas must not be null when ncharges > 0");
    }
    libaoint::GaussianCharges out;
    out.reserve(ncharges);
    for (size_t i = 0; i < ncharges; ++i) {
        out.push_back(libaoint::GaussianCharge{
            charges[i],
            std::array<double, 3>{{coords_xyz[3 * i + 0], coords_xyz[3 * i + 1],
                                   coords_xyz[3 * i + 2]}},
            zetas[i]});
    }
    return out;
}

template <class Handle>
int c_set_precision(Handle* h, double prec, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        h->impl.set_precision(prec);
    });
}

template <class Handle>
int c_prescale_by(Handle* h, double scale, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        if (!std::isfinite(scale)) {
            throw std::invalid_argument(std::string(fn) + ": prescale must be finite");
        }
        h->impl.prescale_by(scale);
    });
}

template <class Handle, class Params>
void apply_checked_c_params(Handle* h, const Params& params, const char* fn)
{
    libaoint::detail::OperatorParamSlot slot;
    slot.store(params);
    const auto status = libaoint::detail::validate_operator_params(
        h->impl.oper(), slot, h->impl.prescaled_by(), /*check_values=*/true, fn);
    if (!status && status.kind != libaoint::detail::ParamErrorKind::missing_charges) {
        status.rethrow();
    }
    h->impl.set_params(std::move(slot));
}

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

template <class Handle>
int c_set_cartesian_norm(Handle* h, int norm, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        h->impl.set(parse_cart_norm(norm));
    });
}

template <class Handle>
int c_set_omega(Handle* h, double omega, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        apply_checked_c_params(h, omega, fn);
    });
}

template <class Handle>
int c_set_erfx(Handle* h, double omega, double lambda, double sigma, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        apply_checked_c_params(h, std::array<double, 3>{{omega, lambda, sigma}}, fn);
    });
}

template <class Handle>
int c_set_origin(Handle* h, const double origin[3], const char* fn)
{
    return guard([&] {
        if (!h || !origin) throw std::invalid_argument(std::string(fn) + ": null argument");
        apply_checked_c_params(h, std::array<double, 3>{{origin[0], origin[1], origin[2]}}, fn);
    });
}

template <class Handle>
int c_set_point_charges(
    Handle* h, size_t ncharges, const double* charges, const double* coords_xyz, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        apply_checked_c_params(h, build_point_charges(ncharges, charges, coords_xyz), fn);
    });
}

template <class Handle>
int c_set_gaussian_charges(
    Handle* h,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas,
    const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        apply_checked_c_params(
            h, build_gaussian_charges(ncharges, charges, coords_xyz, zetas), fn);
    });
}

template <class Handle>
int c_set_attenuated_charges(
    Handle* h,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas,
    const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        if (zetas == nullptr) {
            apply_checked_c_params(
                h, std::make_tuple(omega, build_point_charges(ncharges, charges, coords_xyz)), fn);
        } else {
            apply_checked_c_params(
                h,
                std::make_tuple(omega,
                                build_gaussian_charges(ncharges, charges, coords_xyz, zetas)),
                fn);
        }
    });
}

template <class Handle>
int c_set_erfx_charges(
    Handle* h,
    double omega,
    double lambda,
    double sigma,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas,
    const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        const std::array<double, 3> triple{{omega, lambda, sigma}};
        if (zetas == nullptr) {
            apply_checked_c_params(
                h, std::make_tuple(triple, build_point_charges(ncharges, charges, coords_xyz)), fn);
        } else {
            apply_checked_c_params(
                h,
                std::make_tuple(triple,
                                build_gaussian_charges(ncharges, charges, coords_xyz, zetas)),
                fn);
        }
    });
}

template <class Handle>
int c_set_geminal(
    Handle* h, size_t nterms, const double* exponents, const double* coeffs, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        if (nterms > 0 && (!exponents || !coeffs)) {
            throw std::invalid_argument(std::string(fn) + ": null geminal array");
        }
        libaoint::ContractedGaussianGeminal g;
        g.reserve(nterms);
        for (size_t i = 0; i < nterms; ++i) g.emplace_back(exponents[i], coeffs[i]);
        apply_checked_c_params(h, g, fn);
    });
}

}  // namespace

extern "C" {

void libaoint_initialize(void)
{
    guard([] { libaoint::initialize(); });
}

void libaoint_finalize(void)
{
    guard([] { libaoint::finalize(); });
}

const char* libaoint_version(void)
{
    return LIBAOINT_VERSION;
}

int libaoint_max_am(int deriv_order)
{
    return libaoint::max_am(deriv_order);
}

int libaoint_max_am_fitting(int deriv_order)
{
    return libaoint::max_am_fitting(deriv_order);
}

int libaoint_set_solid_harmonics_ordering(int ordering)
{
    return guard([&] {
        if (ordering == LIBAOINT_SHG_STANDARD) {
            libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Standard);
        } else if (ordering == LIBAOINT_SHG_GAUSSIAN) {
            libaoint::set_solid_harmonics_ordering(libaoint::SHGShellOrdering_Gaussian);
        } else {
            throw std::invalid_argument("libaoint C API: invalid solid-harmonics ordering code");
        }
    });
}

const char* libaoint_last_error(void)
{
    return g_last_error.c_str();
}

libaoint_shell_t* libaoint_shell_create(
    int l,
    int pure,
    size_t nprim,
    const double* alpha,
    const double* coeff,
    const double origin[3],
    int embed_norm)
{
    libaoint_shell_t* result = nullptr;
    const int status = guard([&] {
        if (nprim == 0 || alpha == nullptr || coeff == nullptr || origin == nullptr) {
            throw std::invalid_argument("libaoint_shell_create: null pointer or zero primitives");
        }
        if (l < 0 || l > libaoint::max_shell_am) {
            throw std::invalid_argument("libaoint_shell_create: angular momentum out of valid range");
        }
        libaoint::svector<double> a(alpha, alpha + nprim);
        libaoint::Shell::Contraction c;
        c.l = l;
        c.pure = (pure != 0);
        c.coeff.assign(coeff, coeff + nprim);
        libaoint::Shell sh(std::move(a), {std::move(c)},
                           std::array<double, 3>{{origin[0], origin[1], origin[2]}},
                           embed_norm != 0);
        result = new libaoint_shell{std::move(sh)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_shell_destroy(libaoint_shell_t* shell)
{
    delete shell;
}

int libaoint_shell_l(const libaoint_shell_t* shell)
{
    if (!shell || shell->impl.contr.empty()) return -1;
    return shell->impl.contr[0].l;
}

int libaoint_shell_pure(const libaoint_shell_t* shell)
{
    if (!shell || shell->impl.contr.empty()) return 0;
    return shell->impl.contr[0].pure ? 1 : 0;
}

size_t libaoint_shell_size(const libaoint_shell_t* shell)
{
    return shell ? shell->impl.size() : 0;
}

size_t libaoint_shell_nprim(const libaoint_shell_t* shell)
{
    return shell ? shell->impl.nprim() : 0;
}

libaoint_engine_t* libaoint_engine_create(
    int oper,
    int braket,
    size_t max_nprim,
    int max_l,
    int deriv_order,
    double precision)
{
    libaoint_engine_t* result = nullptr;
    const int status = guard([&] {
        const auto op = static_cast<libaoint::Operator>(oper);
        const auto bk = static_cast<libaoint::BraKet>(braket);
        libaoint::Engine eng(op, max_nprim, max_l, deriv_order, precision,
                             libaoint::Engine::default_parameters{}, bk);
        result = new libaoint_engine{std::move(eng)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_engine_destroy(libaoint_engine_t* eng)
{
    delete eng;
}

int libaoint_engine_set_precision(libaoint_engine_t* eng, double prec)
{
    return c_set_precision(eng, prec, "libaoint_engine_set_precision");
}

int libaoint_engine_prescale_by(libaoint_engine_t* eng, double scale)
{
    return c_prescale_by(eng, scale, "libaoint_engine_prescale_by");
}

int libaoint_engine_set_cartesian_norm(libaoint_engine_t* eng, int norm)
{
    return c_set_cartesian_norm(eng, norm, "libaoint_engine_set_cartesian_norm");
}

int libaoint_engine_set_omega(libaoint_engine_t* eng, double omega)
{
    return c_set_omega(eng, omega, "libaoint_engine_set_omega");
}

int libaoint_engine_set_erfx(libaoint_engine_t* eng, double omega, double lambda, double sigma)
{
    return c_set_erfx(eng, omega, lambda, sigma, "libaoint_engine_set_erfx");
}

int libaoint_engine_set_origin(libaoint_engine_t* eng, const double origin[3])
{
    return c_set_origin(eng, origin, "libaoint_engine_set_origin");
}

int libaoint_engine_set_point_charges(
    libaoint_engine_t* eng, size_t ncharges, const double* charges, const double* coords_xyz)
{
    return c_set_point_charges(
        eng, ncharges, charges, coords_xyz, "libaoint_engine_set_point_charges");
}

int libaoint_engine_set_gaussian_charges(
    libaoint_engine_t* eng,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_gaussian_charges(
        eng, ncharges, charges, coords_xyz, zetas, "libaoint_engine_set_gaussian_charges");
}

int libaoint_engine_set_attenuated_charges(
    libaoint_engine_t* eng,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_attenuated_charges(
        eng, omega, ncharges, charges, coords_xyz, zetas,
        "libaoint_engine_set_attenuated_charges");
}

int libaoint_engine_set_erfx_charges(
    libaoint_engine_t* eng,
    double omega,
    double lambda,
    double sigma,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return c_set_erfx_charges(
        eng, omega, lambda, sigma, ncharges, charges, coords_xyz, zetas,
        "libaoint_engine_set_erfx_charges");
}

int libaoint_engine_set_geminal(
    libaoint_engine_t* eng, size_t nterms, const double* exponents, const double* coeffs)
{
    return c_set_geminal(eng, nterms, exponents, coeffs, "libaoint_engine_set_geminal");
}

int libaoint_engine_nshellsets(const libaoint_engine_t* eng, size_t* out_nsets)
{
    return guard([&] {
        if (!eng || !out_nsets) {
            throw std::invalid_argument("libaoint_engine_nshellsets: null argument");
        }
        *out_nsets = eng->impl.nshellsets();
    });
}

int libaoint_engine_compute1(
    libaoint_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const double* const** out_ptrs,
    size_t* out_nsets)
{
    return guard([&] {
        if (!eng || !s1 || !s2 || !out_ptrs) {
            throw std::invalid_argument("libaoint_engine_compute1: null argument");
        }
        const auto& res = eng->impl.compute1(s1->impl, s2->impl);
        *out_ptrs = res.data();
        if (out_nsets) *out_nsets = res.size();
    });
}

int libaoint_engine_compute2(
    libaoint_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const libaoint_shell_t* s3,
    const libaoint_shell_t* s4,
    const double* const** out_ptrs,
    size_t* out_nsets)
{
    return guard([&] {
        if (!eng || !out_ptrs) {
            throw std::invalid_argument("libaoint_engine_compute2: null argument");
        }
        const libaoint::BraKet bk = eng->impl.braket();
        const libaoint::Engine::target_ptr_vec* res = nullptr;
        if (bk == libaoint::BraKet::xx_xx) {
            if (!s1 || !s2 || !s3 || !s4) {
                throw std::invalid_argument("libaoint_engine_compute2: xx_xx needs 4 shells");
            }
            res = &eng->impl.compute(s1->impl, s2->impl, s3->impl, s4->impl);
        } else if (bk == libaoint::BraKet::xs_xx) {
            if (!s1 || !s3 || !s4) {
                throw std::invalid_argument(
                    "libaoint_engine_compute2: xs_xx needs s1, s3, s4");
            }
            res = &eng->impl.compute(s1->impl, s3->impl, s4->impl);
        } else if (bk == libaoint::BraKet::xx_xs) {
            if (!s1 || !s2 || !s3) {
                throw std::invalid_argument(
                    "libaoint_engine_compute2: xx_xs needs s1, s2, s3");
            }
            res = &eng->impl.compute(s1->impl, s2->impl, s3->impl);
        } else if (bk == libaoint::BraKet::xs_xs) {
            if (!s1 || !s3) {
                throw std::invalid_argument("libaoint_engine_compute2: xs_xs needs s1, s3");
            }
            res = &eng->impl.compute(s1->impl, s3->impl);
        } else {
            throw std::logic_error(
                "libaoint_engine_compute2: engine does not hold a two-body braket");
        }
        *out_ptrs = res->data();
        if (out_nsets) *out_nsets = res->size();
    });
}

libaoint_grid_engine_t* libaoint_grid_engine_create(int max_l, int deriv_order)
{
    libaoint_grid_engine_t* result = nullptr;
    const int status = guard([&] { result = new libaoint_grid_engine(max_l, deriv_order); });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_grid_engine_destroy(libaoint_grid_engine_t* eng)
{
    delete eng;
}

int libaoint_grid_engine_set_attenuation(
    libaoint_grid_engine_t* eng,
    double full_scale,
    double erf_scale,
    double omega)
{
    return guard([&] {
        if (!eng) {
            throw std::invalid_argument("libaoint_grid_engine_set_attenuation: null engine");
        }
        eng->impl.set_attenuation(full_scale, erf_scale, omega);
    });
}

int libaoint_grid_engine_prescale_by(libaoint_grid_engine_t* eng, double scale)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_grid_engine_prescale_by: null engine");
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("libaoint_grid_engine_prescale_by: prescale must be finite");
        }
        eng->impl.prescale_by(scale);
    });
}

int libaoint_grid_engine_set_cartesian_norm(libaoint_grid_engine_t* eng, int norm)
{
    return guard([&] {
        if (!eng) {
            throw std::invalid_argument("libaoint_grid_engine_set_cartesian_norm: null engine");
        }
        eng->impl.set(parse_cart_norm(norm));
    });
}

int libaoint_grid_engine_nderiv_sets(const libaoint_grid_engine_t* eng, size_t* out_nsets)
{
    return guard([&] {
        if (!eng || !out_nsets) {
            throw std::invalid_argument("libaoint_grid_engine_nderiv_sets: null argument");
        }
        *out_nsets = eng->impl.nderiv_sets();
    });
}

int libaoint_grid_engine_compute(
    const libaoint_grid_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    size_t ngrids,
    const double* grids_xyz,
    double* out)
{
    return guard([&] {
        if (!eng || !s1 || !s2) {
            throw std::invalid_argument("libaoint_grid_engine_compute: null argument");
        }
        if (ngrids > 0 && grids_xyz == nullptr) {
            throw std::invalid_argument(
                "libaoint_grid_engine_compute: grids_xyz must not be null when ngrids > 0");
        }
        (void)libaoint::detail::checked_mul(3, ngrids, "libaoint_grid_engine_compute");
        // std::array<double, 3> is layout-compatible with double[3]
        static_assert(sizeof(std::array<double, 3>) == 3 * sizeof(double),
                      "std::array<double, 3> must be tightly packed");
        const auto* grid_pts = reinterpret_cast<const std::array<double, 3>*>(grids_xyz);
        eng->impl.compute(s1->impl, s2->impl, grid_pts, ngrids, out);
    });
}

libaoint_overlap3c_engine_t* libaoint_overlap3c_engine_create(int max_l, int deriv_order)
{
    libaoint_overlap3c_engine_t* result = nullptr;
    const int status = guard([&] { result = new libaoint_overlap3c_engine(max_l, deriv_order); });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_overlap3c_engine_destroy(libaoint_overlap3c_engine_t* eng)
{
    delete eng;
}

int libaoint_overlap3c_engine_prescale_by(libaoint_overlap3c_engine_t* eng, double scale)
{
    return guard([&] {
        if (!eng) {
            throw std::invalid_argument("libaoint_overlap3c_engine_prescale_by: null engine");
        }
        if (!std::isfinite(scale)) {
            throw std::invalid_argument(
                "libaoint_overlap3c_engine_prescale_by: prescale must be finite");
        }
        eng->impl.prescale_by(scale);
    });
}

int libaoint_overlap3c_engine_set_cartesian_norm(libaoint_overlap3c_engine_t* eng, int norm)
{
    return guard([&] {
        if (!eng) {
            throw std::invalid_argument(
                "libaoint_overlap3c_engine_set_cartesian_norm: null engine");
        }
        eng->impl.set(parse_cart_norm(norm));
    });
}

int libaoint_overlap3c_engine_nderiv_sets(
    const libaoint_overlap3c_engine_t* eng, size_t* out_nsets)
{
    return guard([&] {
        if (!eng || !out_nsets) {
            throw std::invalid_argument("libaoint_overlap3c_engine_nderiv_sets: null argument");
        }
        *out_nsets = eng->impl.nderiv_sets();
    });
}

int libaoint_overlap3c_engine_compute(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const libaoint_shell_t* s3,
    double* out)
{
    return guard([&] {
        if (!eng || !s1 || !s2 || !s3) {
            throw std::invalid_argument("libaoint_overlap3c_engine_compute: null argument");
        }
        eng->impl.compute(s1->impl, s2->impl, s3->impl, out);
    });
}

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
    return basis ? basis->impl.nshells() : 0;
}

size_t libaoint_basis_nbf(const libaoint_basis_t* basis)
{
    return basis ? basis->impl.nbf() : 0;
}

int libaoint_basis_natoms(const libaoint_basis_t* basis)
{
    return basis ? basis->impl.natoms() : 0;
}

int libaoint_basis_max_l(const libaoint_basis_t* basis)
{
    return basis ? basis->impl.max_l() : -1;
}

size_t libaoint_basis_max_nprim(const libaoint_basis_t* basis)
{
    return basis ? basis->impl.max_nprim() : 0;
}

size_t libaoint_basis_max_shell_size(const libaoint_basis_t* basis)
{
    return basis ? basis->impl.max_shell_size() : 0;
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
 * SchwarzBounds & Deriv1Screener
 * ------------------------------------------------------------------------- */

int libaoint_schwarz_supports_operator(int oper)
{
    bool ok = false;
    guard([&] {
        ok = libaoint::SchwarzBounds::supports_operator(static_cast<libaoint::Operator>(oper));
    });
    return ok ? 1 : 0;
}

libaoint_schwarz_t* libaoint_schwarz_create(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    int cart_norm)
{
    libaoint_schwarz_t* result = nullptr;
    const int status = guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_schwarz_create: null basis");
        const libaoint::BasisContext empty_aux;
        const libaoint::BasisContext& aux = aux_basis ? aux_basis->impl : empty_aux;
        libaoint::SchwarzBounds b(
            basis->impl, aux,
            static_cast<libaoint::Operator>(oper),
            max_deriv_order,
            libaoint::Engine::default_parameters{},
            parse_cart_norm(cart_norm));
        result = new libaoint_schwarz{std::move(b)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_schwarz_t* libaoint_schwarz_create_omega(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    double omega,
    int cart_norm)
{
    libaoint_schwarz_t* result = nullptr;
    const int status = guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_schwarz_create_omega: null basis");
        const libaoint::BasisContext empty_aux;
        const libaoint::BasisContext& aux = aux_basis ? aux_basis->impl : empty_aux;
        libaoint::SchwarzBounds b(
            basis->impl, aux,
            static_cast<libaoint::Operator>(oper),
            max_deriv_order,
            omega,
            parse_cart_norm(cart_norm));
        result = new libaoint_schwarz{std::move(b)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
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
    libaoint_schwarz_t* result = nullptr;
    const int status = guard([&] {
        if (!basis) throw std::invalid_argument("libaoint_schwarz_create_erfx: null basis");
        const libaoint::BasisContext empty_aux;
        const libaoint::BasisContext& aux = aux_basis ? aux_basis->impl : empty_aux;
        const std::array<double, 3> tr{{omega, lambda, sigma}};
        libaoint::SchwarzBounds b(
            basis->impl, aux,
            libaoint::Operator::erfx_coulomb,
            max_deriv_order,
            tr,
            parse_cart_norm(cart_norm));
        result = new libaoint_schwarz{std::move(b)};
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_schwarz_destroy(libaoint_schwarz_t* bounds)
{
    delete bounds;
}

size_t libaoint_schwarz_memory_bytes(const libaoint_schwarz_t* bounds)
{
    return bounds ? bounds->impl.memory_bytes() : 0;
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
    return screener ? screener->impl.num_bra_pairs() : 0;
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
    return screener ? screener->impl.num_bra_pairs() : 0;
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
            libaoint::Engine::default_parameters{},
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

int libaoint_evaluator_nshellsets(const libaoint_evaluator_t* ev, size_t* out_nsets)
{
    return guard([&] {
        if (!ev || !out_nsets) {
            throw std::invalid_argument("libaoint_evaluator_nshellsets: null argument");
        }
        *out_nsets = ev->impl.nshellsets();
    });
}

int libaoint_evaluator_ncompact_shellsets(const libaoint_evaluator_t* ev, size_t* out_nsets)
{
    return guard([&] {
        if (!ev || !out_nsets) {
            throw std::invalid_argument("libaoint_evaluator_ncompact_shellsets: null argument");
        }
        *out_nsets = ev->impl.ncompact_shellsets();
    });
}

int libaoint_evaluator_max_buffer_size(const libaoint_evaluator_t* ev, size_t* out_size)
{
    return guard([&] {
        if (!ev || !out_size) {
            throw std::invalid_argument("libaoint_evaluator_max_buffer_size: null argument");
        }
        *out_size = ev->impl.max_buffer_size();
    });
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

}  // extern "C"
