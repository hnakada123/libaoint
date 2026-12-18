// SPDX-License-Identifier: Apache-2.0
//
// C99 ABI: lifecycle, diagnostic error reporting, Gaussian shells, and
// shell-driven engines (`libaoint_engine_t`, `libaoint_grid_engine_t`,
// `libaoint_overlap3c_engine_t`).
// Index-driven `BasisContext`, `Workspace`, `SchwarzBounds`, quartet screeners,
// and `Evaluator` C bindings live in `src/c_api_evaluator.cpp`.

#include "c_api_internal.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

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
static_assert(LIBAOINT_CART_NORM_STANDARD ==
              static_cast<int>(libaoint::CartesianShellNormalization::standard));
static_assert(LIBAOINT_CART_NORM_UNIFORM ==
              static_cast<int>(libaoint::CartesianShellNormalization::uniform));
static_assert(LIBAOINT_SHG_STANDARD == static_cast<int>(libaoint::SHGShellOrdering_Standard));
static_assert(LIBAOINT_SHG_GAUSSIAN == static_cast<int>(libaoint::SHGShellOrdering_Gaussian));
static_assert(LIBAOINT_SHG_MOLDEN == static_cast<int>(libaoint::SHGShellOrdering_MOLDEN));
static_assert(LIBAOINT_SCREEN_INVALID == static_cast<int>(libaoint::ScreeningMethod::Invalid));
static_assert(LIBAOINT_SCREEN_ORIGINAL == static_cast<int>(libaoint::ScreeningMethod::Original));
static_assert(LIBAOINT_SCREEN_CONSERVATIVE ==
              static_cast<int>(libaoint::ScreeningMethod::Conservative));

namespace libaoint::c_api_detail {

namespace {
thread_local std::string g_last_error;
}  // namespace

void clear_last_error() noexcept
{
    g_last_error.clear();
}

int record_last_error(int code, const char* msg) noexcept
{
    try {
        g_last_error = msg ? msg : "unknown error";
    } catch (...) {
    }
    return code;
}

const char* last_error_cstr() noexcept
{
    return g_last_error.c_str();
}

}  // namespace libaoint::c_api_detail

using namespace libaoint::c_api_detail;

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
        libaoint::set_solid_harmonics_ordering(parse_shg_ordering(ordering));
    });
}

const char* libaoint_last_error(void)
{
    return last_error_cstr();
}

void libaoint_params_desc_init(libaoint_params_desc_t* desc)
{
    if (desc) {
        std::memset(desc, 0, sizeof(*desc));
        desc->kind = LIBAOINT_PARAM_NONE;
    }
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
        if (nprim == 0 || nprim > libaoint::max_shell_nprim ||
            alpha == nullptr || coeff == nullptr || origin == nullptr) {
            throw std::invalid_argument(
                "libaoint_shell_create: null pointer or invalid primitive count");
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
    if (!shell || shell->impl.contr.empty()) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_shell_l: null or empty shell");
        return -1;
    }
    clear_last_error();
    return shell->impl.contr[0].l;
}

int libaoint_shell_pure(const libaoint_shell_t* shell)
{
    if (!shell || shell->impl.contr.empty()) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_shell_pure: null or empty shell");
        return 0;
    }
    clear_last_error();
    return shell->impl.contr[0].pure ? 1 : 0;
}

size_t libaoint_shell_size(const libaoint_shell_t* shell)
{
    if (!shell) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_shell_size: null shell");
        return 0;
    }
    clear_last_error();
    return shell->impl.size();
}

size_t libaoint_shell_nprim(const libaoint_shell_t* shell)
{
    if (!shell) {
        record_last_error(LIBAOINT_ERR_INVALID_ARG, "libaoint_shell_nprim: null shell");
        return 0;
    }
    clear_last_error();
    return shell->impl.nprim();
}

int libaoint_shell_get_l(const libaoint_shell_t* shell, int* out_l)
{
    return guard([&] {
        if (!shell || !out_l || shell->impl.contr.empty()) {
            throw std::invalid_argument("libaoint_shell_get_l: null or empty shell");
        }
        *out_l = shell->impl.contr[0].l;
    });
}

int libaoint_shell_get_pure(const libaoint_shell_t* shell, int* out_pure)
{
    return guard([&] {
        if (!shell || !out_pure || shell->impl.contr.empty()) {
            throw std::invalid_argument("libaoint_shell_get_pure: null or empty shell");
        }
        *out_pure = shell->impl.contr[0].pure ? 1 : 0;
    });
}

int libaoint_shell_get_size(const libaoint_shell_t* shell, size_t* out_size)
{
    return c_get_value(shell, out_size, "libaoint_shell_get_size",
                       [](const libaoint::Shell& s) { return s.size(); });
}

int libaoint_shell_get_nprim(const libaoint_shell_t* shell, size_t* out_nprim)
{
    return c_get_value(shell, out_nprim, "libaoint_shell_get_nprim",
                       [](const libaoint::Shell& s) { return s.nprim(); });
}

int libaoint_shell_get_origin(const libaoint_shell_t* shell, double out_origin[3])
{
    return guard([&] {
        if (!shell || !out_origin) {
            throw std::invalid_argument("libaoint_shell_get_origin: null argument");
        }
        out_origin[0] = shell->impl.O[0];
        out_origin[1] = shell->impl.O[1];
        out_origin[2] = shell->impl.O[2];
    });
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
                             libaoint::default_parameters{}, bk);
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

int libaoint_engine_set_solid_harmonics_ordering(libaoint_engine_t* eng, int ordering)
{
    return c_set_shg_ordering(eng, ordering, "libaoint_engine_set_solid_harmonics_ordering");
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

int libaoint_engine_set_params_desc(
    libaoint_engine_t* eng,
    const libaoint_params_desc_t* desc)
{
    return c_set_params_desc(eng, desc, "libaoint_engine_set_params_desc");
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
    return c_prescale_by(eng, scale, "libaoint_grid_engine_prescale_by");
}

int libaoint_grid_engine_set_cartesian_norm(libaoint_grid_engine_t* eng, int norm)
{
    return c_set_cartesian_norm(eng, norm, "libaoint_grid_engine_set_cartesian_norm");
}

int libaoint_grid_engine_set_solid_harmonics_ordering(libaoint_grid_engine_t* eng, int ordering)
{
    return c_set_shg_ordering(eng, ordering, "libaoint_grid_engine_set_solid_harmonics_ordering");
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
        if (ngrids > std::numeric_limits<size_t>::max() / 3u) {
            throw std::overflow_error("libaoint_grid_engine_compute: size overflow");
        }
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
    return c_prescale_by(eng, scale, "libaoint_overlap3c_engine_prescale_by");
}

int libaoint_overlap3c_engine_set_cartesian_norm(libaoint_overlap3c_engine_t* eng, int norm)
{
    return c_set_cartesian_norm(eng, norm, "libaoint_overlap3c_engine_set_cartesian_norm");
}

int libaoint_overlap3c_engine_set_solid_harmonics_ordering(
    libaoint_overlap3c_engine_t* eng, int ordering)
{
    return c_set_shg_ordering(
        eng, ordering, "libaoint_overlap3c_engine_set_solid_harmonics_ordering");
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
