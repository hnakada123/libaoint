// SPDX-License-Identifier: Apache-2.0

#include "libaoint/c_api.h"
#include "libaoint.hpp"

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

#include <array>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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
    } catch (const libaoint::Engine::bad_params& e) {
        return set_error(LIBAOINT_ERR_BAD_PARAMS, e.what());
    } catch (const std::invalid_argument& e) {
        return set_error(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return set_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::length_error& e) {
        return set_error(LIBAOINT_ERR_LMAX, e.what());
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
        if (l < 0) {
            throw std::invalid_argument("libaoint_shell_create: angular momentum must be >= 0");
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
                             libaoint::Engine::empty_pod{}, bk);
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
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_precision: null engine");
        eng->impl.set_precision(prec);
    });
}

int libaoint_engine_prescale_by(libaoint_engine_t* eng, double scale)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_prescale_by: null engine");
        eng->impl.prescale_by(scale);
    });
}

int libaoint_engine_set_cartesian_norm(libaoint_engine_t* eng, int norm)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_cartesian_norm: null engine");
        eng->impl.set(parse_cart_norm(norm));
    });
}

int libaoint_engine_set_omega(libaoint_engine_t* eng, double omega)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_omega: null engine");
        eng->impl.set_params(omega);
    });
}

int libaoint_engine_set_erfx(libaoint_engine_t* eng, double omega, double lambda, double sigma)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_erfx: null engine");
        eng->impl.set_params(std::array<double, 3>{{omega, lambda, sigma}});
    });
}

int libaoint_engine_set_origin(libaoint_engine_t* eng, const double origin[3])
{
    return guard([&] {
        if (!eng || !origin) {
            throw std::invalid_argument("libaoint_engine_set_origin: null argument");
        }
        eng->impl.set_params(std::array<double, 3>{{origin[0], origin[1], origin[2]}});
    });
}

int libaoint_engine_set_point_charges(
    libaoint_engine_t* eng,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_point_charges: null engine");
        eng->impl.set_params(build_point_charges(ncharges, charges, coords_xyz));
    });
}

int libaoint_engine_set_gaussian_charges(
    libaoint_engine_t* eng,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_gaussian_charges: null engine");
        eng->impl.set_params(build_gaussian_charges(ncharges, charges, coords_xyz, zetas));
    });
}

int libaoint_engine_set_attenuated_charges(
    libaoint_engine_t* eng,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas)
{
    return guard([&] {
        if (!eng) {
            throw std::invalid_argument("libaoint_engine_set_attenuated_charges: null engine");
        }
        if (zetas == nullptr) {
            eng->impl.set_params(
                std::make_tuple(omega, build_point_charges(ncharges, charges, coords_xyz)));
        } else {
            eng->impl.set_params(
                std::make_tuple(omega, build_gaussian_charges(ncharges, charges, coords_xyz, zetas)));
        }
    });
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
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_erfx_charges: null engine");
        const std::array<double, 3> triple{{omega, lambda, sigma}};
        if (zetas == nullptr) {
            eng->impl.set_params(
                std::make_tuple(triple, build_point_charges(ncharges, charges, coords_xyz)));
        } else {
            eng->impl.set_params(
                std::make_tuple(triple, build_gaussian_charges(ncharges, charges, coords_xyz, zetas)));
        }
    });
}

int libaoint_engine_set_geminal(
    libaoint_engine_t* eng,
    size_t nterms,
    const double* exponents,
    const double* coeffs)
{
    return guard([&] {
        if (!eng) throw std::invalid_argument("libaoint_engine_set_geminal: null engine");
        if (nterms > 0 && (!exponents || !coeffs)) {
            throw std::invalid_argument("libaoint_engine_set_geminal: null geminal array");
        }
        libaoint::ContractedGaussianGeminal g;
        g.reserve(nterms);
        for (size_t i = 0; i < nterms; ++i) g.emplace_back(exponents[i], coeffs[i]);
        eng->impl.set_params(std::move(g));
    });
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

}  // extern "C"
