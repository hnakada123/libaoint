// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared opaque handle definitions, exception-to-status guard, and unified
// descriptor-driven configuration helpers for the C99-compatible C ABI
// (`c_api.cpp` and `c_api_evaluator.cpp`).  Depends strictly on public
// `libaoint` headers.

#include "libaoint/c_api.h"
#include "libaoint.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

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

namespace libaoint::c_api_detail {

void clear_last_error() noexcept;
int record_last_error(int code, const char* msg) noexcept;
const char* last_error_cstr() noexcept;

template <class Fn>
int guard(Fn&& fn) noexcept
{
    try {
        clear_last_error();
        fn();
        return LIBAOINT_OK;
    } catch (const libaoint::lmax_exceeded& e) {
        return record_last_error(LIBAOINT_ERR_LMAX, e.what());
    } catch (const libaoint::bad_params& e) {
        return record_last_error(LIBAOINT_ERR_BAD_PARAMS, e.what());
    } catch (const std::invalid_argument& e) {
        return record_last_error(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return record_last_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::length_error& e) {
        return record_last_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::logic_error& e) {
        return record_last_error(LIBAOINT_ERR_LOGIC, e.what());
    } catch (const std::bad_alloc& e) {
        return record_last_error(LIBAOINT_ERR_OOM, e.what());
    } catch (const std::exception& e) {
        return record_last_error(LIBAOINT_ERR_RUNTIME, e.what());
    } catch (...) {
        return record_last_error(LIBAOINT_ERR_RUNTIME, "unknown C++ exception");
    }
}

template <class Handle, class Out, class Getter>
int c_get_value(const Handle* h, Out* out, const char* fn, Getter&& getter) noexcept
{
    return guard([&] {
        if (!h || !out) throw std::invalid_argument(std::string(fn) + ": null argument");
        *out = static_cast<Out>(getter(h->impl));
    });
}

inline libaoint::CartesianShellNormalization parse_cart_norm(int norm)
{
    if (norm == LIBAOINT_CART_NORM_STANDARD) return libaoint::CartesianShellNormalization::standard;
    if (norm == LIBAOINT_CART_NORM_UNIFORM) return libaoint::CartesianShellNormalization::uniform;
    throw std::invalid_argument("libaoint C API: invalid Cartesian normalization code");
}

inline libaoint::SHGShellOrdering parse_shg_ordering(int ordering)
{
    if (ordering == LIBAOINT_SHG_STANDARD) return libaoint::SHGShellOrdering_Standard;
    if (ordering == LIBAOINT_SHG_GAUSSIAN) return libaoint::SHGShellOrdering_Gaussian;
    if (ordering == LIBAOINT_SHG_MOLDEN) return libaoint::SHGShellOrdering_MOLDEN;
    throw std::invalid_argument("libaoint C API: invalid solid-harmonics ordering code");
}

inline libaoint::SHGShellOrdering parse_optional_shg_ordering(int ordering)
{
    if (ordering == 0) return libaoint::solid_harmonics_ordering();
    return parse_shg_ordering(ordering);
}

inline libaoint::PointCharges build_point_charges(
    size_t ncharges, const double* charges, const double* coords_xyz)
{
    if (ncharges > 0 && (charges == nullptr || coords_xyz == nullptr)) {
        throw std::invalid_argument(
            "libaoint C API: charges and coords_xyz must not be null when ncharges > 0");
    }
    libaoint::PointCharges out;
    out.reserve(ncharges);
    for (size_t i = 0; i < ncharges; ++i) {
        out.emplace_back(charges[i],
                         std::array<double, 3>{{coords_xyz[3 * i + 0], coords_xyz[3 * i + 1],
                                                coords_xyz[3 * i + 2]}});
    }
    return out;
}

inline libaoint::GaussianCharges build_gaussian_charges(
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

inline libaoint::ContractedGaussianGeminal build_geminal(
    size_t nterms, const double* exponents, const double* coeffs, const char* fn)
{
    if (nterms > 0 && (!exponents || !coeffs)) {
        throw std::invalid_argument(std::string(fn) + ": null geminal array");
    }
    libaoint::ContractedGaussianGeminal g;
    g.reserve(nterms);
    for (size_t i = 0; i < nterms; ++i) g.emplace_back(exponents[i], coeffs[i]);
    return g;
}

template <class Visitor>
decltype(auto) dispatch_params_desc(
    const libaoint_params_desc_t* desc,
    const char* fn,
    Visitor&& vis)
{
    if (!desc || desc->kind == LIBAOINT_PARAM_NONE) {
        return vis(libaoint::default_parameters{});
    }
    switch (desc->kind) {
    case LIBAOINT_PARAM_SCALAR:
        return vis(desc->scalar);
    case LIBAOINT_PARAM_ERFX:
        return vis(std::array<double, 3>{{desc->scalar, desc->lambda, desc->sigma}});
    case LIBAOINT_PARAM_ORIGIN:
        return vis(std::array<double, 3>{{desc->origin[0], desc->origin[1], desc->origin[2]}});
    case LIBAOINT_PARAM_CHARGES:
        if (desc->zetas == nullptr) {
            return vis(build_point_charges(desc->ncharges, desc->charges, desc->coords_xyz));
        }
        return vis(build_gaussian_charges(
            desc->ncharges, desc->charges, desc->coords_xyz, desc->zetas));
    case LIBAOINT_PARAM_SCALAR_CHARGES:
        if (desc->zetas == nullptr) {
            return vis(std::make_tuple(
                desc->scalar,
                build_point_charges(desc->ncharges, desc->charges, desc->coords_xyz)));
        }
        return vis(std::make_tuple(
            desc->scalar,
            build_gaussian_charges(
                desc->ncharges, desc->charges, desc->coords_xyz, desc->zetas)));
    case LIBAOINT_PARAM_ERFX_CHARGES: {
        const std::array<double, 3> tr{{desc->scalar, desc->lambda, desc->sigma}};
        if (desc->zetas == nullptr) {
            return vis(std::make_tuple(
                tr, build_point_charges(desc->ncharges, desc->charges, desc->coords_xyz)));
        }
        return vis(std::make_tuple(
            tr,
            build_gaussian_charges(
                desc->ncharges, desc->charges, desc->coords_xyz, desc->zetas)));
    }
    case LIBAOINT_PARAM_GEMINAL:
        return vis(build_geminal(
            desc->ngeminal_terms, desc->geminal_exponents, desc->geminal_coeffs, fn));
    default:
        throw std::invalid_argument(std::string(fn) + ": invalid parameter descriptor kind");
    }
}

template <class Handle>
int c_set_params_desc(Handle* h, const libaoint_params_desc_t* desc, const char* fn)
{
    return guard([&] {
        if (!h || !desc) throw std::invalid_argument(std::string(fn) + ": null argument");
        dispatch_params_desc(desc, fn, [&](const auto& p) { h->impl.set_params_checked(p); });
    });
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

template <class Handle>
int c_set_cartesian_norm(Handle* h, int norm, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        h->impl.set(parse_cart_norm(norm));
    });
}

template <class Handle>
int c_set_shg_ordering(Handle* h, int ordering, const char* fn)
{
    return guard([&] {
        if (!h) throw std::invalid_argument(std::string(fn) + ": null handle");
        h->impl.set(parse_shg_ordering(ordering));
    });
}

template <class Handle>
int c_set_omega(Handle* h, double omega, const char* fn)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_SCALAR;
    d.scalar = omega;
    return c_set_params_desc(h, &d, fn);
}

template <class Handle>
int c_set_erfx(Handle* h, double omega, double lambda, double sigma, const char* fn)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_ERFX;
    d.scalar = omega;
    d.lambda = lambda;
    d.sigma = sigma;
    return c_set_params_desc(h, &d, fn);
}

template <class Handle>
int c_set_origin(Handle* h, const double origin[3], const char* fn)
{
    if (!origin) {
        return record_last_error(
            LIBAOINT_ERR_INVALID_ARG, (std::string(fn) + ": null argument").c_str());
    }
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_ORIGIN;
    d.origin[0] = origin[0];
    d.origin[1] = origin[1];
    d.origin[2] = origin[2];
    return c_set_params_desc(h, &d, fn);
}

template <class Handle>
int c_set_point_charges(
    Handle* h, size_t ncharges, const double* charges, const double* coords_xyz, const char* fn)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_CHARGES;
    d.ncharges = ncharges;
    d.charges = charges;
    d.coords_xyz = coords_xyz;
    return c_set_params_desc(h, &d, fn);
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
    if (ncharges > 0 && zetas == nullptr) {
        return record_last_error(
            LIBAOINT_ERR_INVALID_ARG,
            (std::string(fn) + ": zetas must not be null when ncharges > 0").c_str());
    }
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_CHARGES;
    d.ncharges = ncharges;
    d.charges = charges;
    d.coords_xyz = coords_xyz;
    d.zetas = zetas;
    return c_set_params_desc(h, &d, fn);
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
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_SCALAR_CHARGES;
    d.scalar = omega;
    d.ncharges = ncharges;
    d.charges = charges;
    d.coords_xyz = coords_xyz;
    d.zetas = zetas;
    return c_set_params_desc(h, &d, fn);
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
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_ERFX_CHARGES;
    d.scalar = omega;
    d.lambda = lambda;
    d.sigma = sigma;
    d.ncharges = ncharges;
    d.charges = charges;
    d.coords_xyz = coords_xyz;
    d.zetas = zetas;
    return c_set_params_desc(h, &d, fn);
}

template <class Handle>
int c_set_geminal(
    Handle* h, size_t nterms, const double* exponents, const double* coeffs, const char* fn)
{
    libaoint_params_desc_t d{};
    d.kind = LIBAOINT_PARAM_GEMINAL;
    d.ngeminal_terms = nterms;
    d.geminal_exponents = exponents;
    d.geminal_coeffs = coeffs;
    return c_set_params_desc(h, &d, fn);
}

}  // namespace libaoint::c_api_detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
