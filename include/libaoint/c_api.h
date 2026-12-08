/* SPDX-License-Identifier: Apache-2.0
 *
 * Thin C99-compatible C ABI for libaoint.
 *
 * Exposes:
 *   - lifecycle and global ordering configuration,
 *   - Gaussian shells (Cartesian / solid-harmonic),
 *   - general 1-electron and 2-electron Engine (including DF 2c/3c,
 *     range-separated Coulomb, geminals, Slater/Yukawa, multipoles,
 *     opVop d0-d2, and point / per-atom Gaussian nuclear charges),
 *   - arbitrary-grid electrostatic potential engine (int1e_grids equivalent),
 *   - 3-center 1-electron overlap engine (int3c1e equivalent).
 *
 * Error handling:
 *   All functions catch C++ exceptions internally and never unwind across C.
 *   Functions returning `int` yield a `libaoint_status_t` code (0 = OK);
 *   constructor functions return NULL on error.  The thread-local error text
 *   is retrievable via `libaoint_last_error()`.
 */

#ifndef LIBAOINT_C_API_H
#define LIBAOINT_C_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
typedef enum libaoint_status {
    LIBAOINT_OK = 0,
    LIBAOINT_ERR_INVALID_ARG = 1,
    LIBAOINT_ERR_LMAX = 2,
    LIBAOINT_ERR_BAD_PARAMS = 3,
    LIBAOINT_ERR_LOGIC = 4,
    LIBAOINT_ERR_OVERFLOW = 5,
    LIBAOINT_ERR_OOM = 6,
    LIBAOINT_ERR_RUNTIME = 7
} libaoint_status_t;

/* Operators (values match libaoint::Operator / libint2::Operator) */
typedef enum libaoint_operator {
    LIBAOINT_OP_OVERLAP = 0,
    LIBAOINT_OP_KINETIC = 1,
    LIBAOINT_OP_NUCLEAR = 2,
    LIBAOINT_OP_ERF_NUCLEAR = 3,
    LIBAOINT_OP_ERFC_NUCLEAR = 4,
    LIBAOINT_OP_ERFX_NUCLEAR = 5,
    LIBAOINT_OP_EMULTIPOLE1 = 6,
    LIBAOINT_OP_EMULTIPOLE2 = 7,
    LIBAOINT_OP_EMULTIPOLE3 = 8,
    LIBAOINT_OP_SPHEMULTIPOLE = 9,
    LIBAOINT_OP_OPVOP = 10,
    LIBAOINT_OP_DELTA = 11,
    LIBAOINT_OP_COULOMB = 12,
    LIBAOINT_OP_CGTG = 13,
    LIBAOINT_OP_CGTG_X_COULOMB = 14,
    LIBAOINT_OP_DELCGTG2 = 15,
    LIBAOINT_OP_R12 = 16,
    LIBAOINT_OP_ERF_COULOMB = 17,
    LIBAOINT_OP_ERFC_COULOMB = 18,
    LIBAOINT_OP_ERFX_COULOMB = 19,
    LIBAOINT_OP_STG = 20,
    LIBAOINT_OP_STG_X_COULOMB = 21
} libaoint_operator_t;

/* Bra-ket layouts (values match libaoint::BraKet) */
typedef enum libaoint_braket {
    LIBAOINT_BRAKET_AUTO = -1,
    LIBAOINT_BRAKET_X_X = 0,
    LIBAOINT_BRAKET_XX_XX = 1,
    LIBAOINT_BRAKET_XS_XX = 2,
    LIBAOINT_BRAKET_XX_XS = 3,
    LIBAOINT_BRAKET_XS_XS = 4
} libaoint_braket_t;

/* Cartesian normalization conventions */
typedef enum libaoint_cart_norm {
    LIBAOINT_CART_NORM_STANDARD = 0,
    LIBAOINT_CART_NORM_UNIFORM = 1
} libaoint_cart_norm_t;

/* Solid-harmonic ordering conventions */
typedef enum libaoint_shg_ordering {
    LIBAOINT_SHG_STANDARD = 0,
    LIBAOINT_SHG_GAUSSIAN = 1
} libaoint_shg_ordering_t;

/* Opaque handle types (one handle per thread for concurrent compute calls) */
typedef struct libaoint_shell libaoint_shell_t;
typedef struct libaoint_engine libaoint_engine_t;
typedef struct libaoint_grid_engine libaoint_grid_engine_t;
typedef struct libaoint_overlap3c_engine libaoint_overlap3c_engine_t;

/* -------------------------------------------------------------------------
 * Lifecycle, metadata, and error reporting
 * ------------------------------------------------------------------------- */

void libaoint_initialize(void);
void libaoint_finalize(void);

const char* libaoint_version(void);
int libaoint_max_am(int deriv_order);
int libaoint_max_am_fitting(int deriv_order);

/* Set global solid-harmonic ordering before creating engines. */
int libaoint_set_solid_harmonics_ordering(int ordering);

/* Thread-local diagnostic string for the most recent failed call ("" if OK). */
const char* libaoint_last_error(void);

/* -------------------------------------------------------------------------
 * Gaussian shell handles
 * ------------------------------------------------------------------------- */

/* Create a contracted shell with `nprim` primitives.
 *   l          : angular momentum (>= 0)
 *   pure       : 0 = Cartesian, non-zero = solid harmonics
 *   alpha      : primitive exponents [nprim]
 *   coeff      : contraction coefficients [nprim]
 *   origin     : shell center (x, y, z) in Bohr
 *   embed_norm : non-zero (standard) absorbs primitive normalization and
 *                normalizes x^l to 1; 0 uses `coeff` verbatim.
 */
libaoint_shell_t* libaoint_shell_create(
    int l,
    int pure,
    size_t nprim,
    const double* alpha,
    const double* coeff,
    const double origin[3],
    int embed_norm);

void libaoint_shell_destroy(libaoint_shell_t* shell);

int libaoint_shell_l(const libaoint_shell_t* shell);
int libaoint_shell_pure(const libaoint_shell_t* shell);
size_t libaoint_shell_size(const libaoint_shell_t* shell);
size_t libaoint_shell_nprim(const libaoint_shell_t* shell);

/* -------------------------------------------------------------------------
 * General 1-body and 2-body integral Engine
 * ------------------------------------------------------------------------- */

/* Create an integral engine.  Pass `braket = LIBAOINT_BRAKET_AUTO` (-1) for
 * the operator's default braket (x_x for 1-body, xx_xx for 2-body), and
 * `precision <= 0` for no two-body screening.
 */
libaoint_engine_t* libaoint_engine_create(
    int oper,
    int braket,
    size_t max_nprim,
    int max_l,
    int deriv_order,
    double precision);

void libaoint_engine_destroy(libaoint_engine_t* eng);

int libaoint_engine_set_precision(libaoint_engine_t* eng, double prec);
int libaoint_engine_prescale_by(libaoint_engine_t* eng, double scale);
int libaoint_engine_set_cartesian_norm(libaoint_engine_t* eng, int norm);

/* Parameter setters matching the operator type */
int libaoint_engine_set_omega(libaoint_engine_t* eng, double omega);
int libaoint_engine_set_erfx(libaoint_engine_t* eng, double omega, double lambda, double sigma);
int libaoint_engine_set_origin(libaoint_engine_t* eng, const double origin[3]);

/* Point charges for nuclear / opVop: `coords_xyz` has 3 * ncharges doubles. */
int libaoint_engine_set_point_charges(
    libaoint_engine_t* eng,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz);

/* Per-atom Gaussian nuclear charges for nuclear / opVop:
 * `zetas` has `ncharges` doubles (0 = point charge, > 0 in bohr^-2 = Gaussian).
 */
int libaoint_engine_set_gaussian_charges(
    libaoint_engine_t* eng,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);

/* Attenuated nuclear charges for erf_nuclear / erfc_nuclear.
 * `zetas` may be NULL for point charges.
 */
int libaoint_engine_set_attenuated_charges(
    libaoint_engine_t* eng,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);

/* Attenuated nuclear charges for erfx_nuclear.  `zetas` may be NULL. */
int libaoint_engine_set_erfx_charges(
    libaoint_engine_t* eng,
    double omega,
    double lambda,
    double sigma,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);

/* Contracted Gaussian geminal for cgtg / cgtg_x_coulomb / delcgtg2. */
int libaoint_engine_set_geminal(
    libaoint_engine_t* eng,
    size_t nterms,
    const double* exponents,
    const double* coeffs);

int libaoint_engine_nshellsets(const libaoint_engine_t* eng, size_t* out_nsets);

/* Compute 1-body integrals.  On success, `*out_ptrs` points to an array of
 * `*out_nsets` pointers (valid until the next compute/set call on `eng`).
 */
int libaoint_engine_compute1(
    libaoint_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const double* const** out_ptrs,
    size_t* out_nsets);

/* Compute 2-body integrals (4-center, 3-center, or 2-center).
 * Pass NULL for unit-shell slots:
 *   xx_xx : (s1, s2, s3, s4)
 *   xs_xx : (s1, NULL, s3, s4)
 *   xx_xs : (s1, s2, s3, NULL)
 *   xs_xs : (s1, NULL, s3, NULL)
 * If a quartet is screened out, `(*out_ptrs)[0]` is NULL.
 */
int libaoint_engine_compute2(
    libaoint_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const libaoint_shell_t* s3,
    const libaoint_shell_t* s4,
    const double* const** out_ptrs,
    size_t* out_nsets);

/* -------------------------------------------------------------------------
 * Arbitrary-grid electrostatic potential engine (int1e_grids equivalent)
 * ------------------------------------------------------------------------- */

libaoint_grid_engine_t* libaoint_grid_engine_create(int max_l, int deriv_order);
void libaoint_grid_engine_destroy(libaoint_grid_engine_t* eng);

int libaoint_grid_engine_set_attenuation(
    libaoint_grid_engine_t* eng,
    double full_scale,
    double erf_scale,
    double omega);
int libaoint_grid_engine_prescale_by(libaoint_grid_engine_t* eng, double scale);
int libaoint_grid_engine_set_cartesian_norm(libaoint_grid_engine_t* eng, int norm);
int libaoint_grid_engine_nderiv_sets(const libaoint_grid_engine_t* eng, size_t* out_nsets);

/* Evaluates <s1| v(|r - R_g|) |s2> into caller-allocated `out` of size
 * `nderiv_sets * ngrids * size(s1) * size(s2)` in row-major order
 * `out[(d * ngrids + g) * (n1 * n2) + i * n2 + j]`.
 * `grids_xyz` holds `3 * ngrids` doubles (x0, y0, z0, x1, ...).
 */
int libaoint_grid_engine_compute(
    const libaoint_grid_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    size_t ngrids,
    const double* grids_xyz,
    double* out);

/* -------------------------------------------------------------------------
 * 3-center 1-electron overlap engine (int3c1e equivalent)
 * ------------------------------------------------------------------------- */

libaoint_overlap3c_engine_t* libaoint_overlap3c_engine_create(int max_l, int deriv_order);
void libaoint_overlap3c_engine_destroy(libaoint_overlap3c_engine_t* eng);

int libaoint_overlap3c_engine_prescale_by(libaoint_overlap3c_engine_t* eng, double scale);
int libaoint_overlap3c_engine_set_cartesian_norm(libaoint_overlap3c_engine_t* eng, int norm);
int libaoint_overlap3c_engine_nderiv_sets(
    const libaoint_overlap3c_engine_t* eng, size_t* out_nsets);

/* Evaluates <s1 s2 s3> and optional derivatives into caller-allocated `out`
 * of size `nderiv_sets * size(s1) * size(s2) * size(s3)` in row-major order
 * `out[d * (n1 * n2 * n3) + (i * n2 + j) * n3 + k]`.
 */
int libaoint_overlap3c_engine_compute(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    const libaoint_shell_t* s3,
    double* out);

#ifdef __cplusplus
}
#endif

#endif /* LIBAOINT_C_API_H */
