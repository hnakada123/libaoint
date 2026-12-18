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
#include <stdint.h>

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

/* Solid-harmonic ordering conventions (values match libaoint::SHGShellOrdering) */
typedef enum libaoint_shg_ordering {
    LIBAOINT_SHG_STANDARD = 1,
    LIBAOINT_SHG_GAUSSIAN = 2,
    LIBAOINT_SHG_MOLDEN = 3
} libaoint_shg_ordering_t;

/* Primitive-pair / fallback quartet screening methods */
typedef enum libaoint_screening_method {
    LIBAOINT_SCREEN_INVALID = 0x0000,
    LIBAOINT_SCREEN_ORIGINAL = 0x0001,
    LIBAOINT_SCREEN_CONSERVATIVE = 0x0010
} libaoint_screening_method_t;

/* Unified operator-parameter kinds for `libaoint_params_desc_t` */
typedef enum libaoint_param_kind {
    LIBAOINT_PARAM_NONE = 0,
    LIBAOINT_PARAM_SCALAR = 1,
    LIBAOINT_PARAM_ERFX = 2,
    LIBAOINT_PARAM_ORIGIN = 3,
    LIBAOINT_PARAM_CHARGES = 4,
    LIBAOINT_PARAM_SCALAR_CHARGES = 5,
    LIBAOINT_PARAM_ERFX_CHARGES = 6,
    LIBAOINT_PARAM_GEMINAL = 7
} libaoint_param_kind_t;

/* Unified pure-C99 operator-parameter descriptor accepted by Engine,
 * Evaluator, and SchwarzBounds:
 *   - LIBAOINT_PARAM_NONE           : default operator parameters
 *   - LIBAOINT_PARAM_SCALAR         : `scalar` (omega or Slater/Yukawa zeta)
 *   - LIBAOINT_PARAM_ERFX           : (`scalar` = omega, `lambda`, `sigma`)
 *   - LIBAOINT_PARAM_ORIGIN         : `origin[0..2]` (multipole origin)
 *   - LIBAOINT_PARAM_CHARGES        : `ncharges`, `charges`, `coords_xyz`, optional `zetas`
 *   - LIBAOINT_PARAM_SCALAR_CHARGES : `scalar` + charges (`zetas` optional)
 *   - LIBAOINT_PARAM_ERFX_CHARGES   : (`scalar`, `lambda`, `sigma`) + charges (`zetas` optional)
 *   - LIBAOINT_PARAM_GEMINAL        : `ngeminal_terms`, `geminal_exponents`, `geminal_coeffs`
 */
typedef struct libaoint_params_desc {
    int kind;
    double scalar;
    double lambda;
    double sigma;
    double origin[3];
    size_t ncharges;
    const double* charges;
    const double* coords_xyz;
    const double* zetas;
    size_t ngeminal_terms;
    const double* geminal_exponents;
    const double* geminal_coeffs;
} libaoint_params_desc_t;

/* Zero-initialize `desc` with `kind = LIBAOINT_PARAM_NONE`. */
void libaoint_params_desc_init(libaoint_params_desc_t* desc);

/* Descending Schwarz-sorted shell-pair entry (i >= j) */
typedef struct libaoint_shell_pair_bound {
    int i;
    int j;
    double norm;
} libaoint_shell_pair_bound_t;

/* Atomic-group translational-invariance & BOUND screening plan for 1st derivs */
typedef struct libaoint_quartet_atom_plan {
    int group_count;
    int skipped_group;
    int atom_of_group[4];
    uint8_t center_mask_of_group[4];
    uint8_t axis_mask_of_group[4];
    uint8_t active_axes;
} libaoint_quartet_atom_plan_t;

/* Symmetry-unique quartet candidate surviving 1st-derivative Schwarz screening */
typedef struct libaoint_deriv1_candidate {
    int i;
    int j;
    int k;
    int l;
    uint8_t axis_mask;
} libaoint_deriv1_candidate_t;

/* Symmetry-unique quartet candidate surviving 2nd-derivative Schwarz screening */
typedef struct libaoint_deriv2_candidate {
    int i;
    int j;
    int k;
    int l;
    double bound;
} libaoint_deriv2_candidate_t;

/* Opaque handle types */
typedef struct libaoint_shell libaoint_shell_t;
typedef struct libaoint_engine libaoint_engine_t;
typedef struct libaoint_grid_engine libaoint_grid_engine_t;
typedef struct libaoint_overlap3c_engine libaoint_overlap3c_engine_t;
typedef struct libaoint_basis libaoint_basis_t;
typedef struct libaoint_workspace libaoint_workspace_t;
typedef struct libaoint_evaluator libaoint_evaluator_t;
typedef struct libaoint_schwarz libaoint_schwarz_t;
typedef struct libaoint_deriv1_screener libaoint_deriv1_screener_t;
typedef struct libaoint_deriv1_screener_scratch libaoint_deriv1_screener_scratch_t;
typedef struct libaoint_deriv2_screener libaoint_deriv2_screener_t;
typedef struct libaoint_deriv2_screener_scratch libaoint_deriv2_screener_scratch_t;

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

/* Status-returning shell metadata queries (collision-free error reporting) */
int libaoint_shell_get_l(const libaoint_shell_t* shell, int* out_l);
int libaoint_shell_get_pure(const libaoint_shell_t* shell, int* out_pure);
int libaoint_shell_get_size(const libaoint_shell_t* shell, size_t* out_size);
int libaoint_shell_get_nprim(const libaoint_shell_t* shell, size_t* out_nprim);
int libaoint_shell_get_origin(const libaoint_shell_t* shell, double out_origin[3]);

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
int libaoint_engine_set_solid_harmonics_ordering(libaoint_engine_t* eng, int ordering);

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

/* Unified descriptor-based parameter setter for any operator. */
int libaoint_engine_set_params_desc(
    libaoint_engine_t* eng,
    const libaoint_params_desc_t* desc);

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
int libaoint_grid_engine_set_solid_harmonics_ordering(libaoint_grid_engine_t* eng, int ordering);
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
int libaoint_overlap3c_engine_set_solid_harmonics_ordering(
    libaoint_overlap3c_engine_t* eng, int ordering);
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

/* -------------------------------------------------------------------------
 * Immutable BasisContext, per-thread Workspace, and stateless Evaluator
 * ------------------------------------------------------------------------- */

/* Build an immutable pre-validated basis context from flat C/Fortran arrays.
 *   angular_momenta[nshells] : l >= 0
 *   pure_flags[nshells]      : 0 = Cartesian, non-zero = solid harmonics
 *   nprims[nshells]          : primitives per shell (> 0)
 *   exponents                : packed exponents (sum of nprims)
 *   coeffs                   : packed contraction coefficients (sum of nprims)
 *   origins_xyz              : packed shell centres (3 * nshells, Bohr)
 *   embed_norm               : non-zero absorbs primitive norm
 *   shell2atom               : optional atom index per shell (NULL -> -1)
 */
libaoint_basis_t* libaoint_basis_create_flat(
    size_t nshells,
    const int* angular_momenta,
    const int* pure_flags,
    const size_t* nprims,
    const double* exponents,
    const double* coeffs,
    const double* origins_xyz,
    int embed_norm,
    const int* shell2atom);

/* Build an immutable basis context from an array of existing shell handles.
 * `shell2atom` may be NULL.
 */
libaoint_basis_t* libaoint_basis_create_from_shells(
    size_t nshells,
    const libaoint_shell_t* const* shells,
    const int* shell2atom);

void libaoint_basis_destroy(libaoint_basis_t* basis);

int libaoint_basis_nshells(const libaoint_basis_t* basis);
size_t libaoint_basis_nbf(const libaoint_basis_t* basis);
int libaoint_basis_natoms(const libaoint_basis_t* basis);
int libaoint_basis_max_l(const libaoint_basis_t* basis);
size_t libaoint_basis_max_nprim(const libaoint_basis_t* basis);
size_t libaoint_basis_max_shell_size(const libaoint_basis_t* basis);
size_t libaoint_basis_shell_size(const libaoint_basis_t* basis, int sh);
size_t libaoint_basis_shell_bf_offset(const libaoint_basis_t* basis, int sh);
int libaoint_basis_shell_range_nbf(
    const libaoint_basis_t* basis, int sh_begin, int sh_end, size_t* out_nbf);
int libaoint_basis_shell_atom(const libaoint_basis_t* basis, int sh);

/* Status-returning BasisContext metadata queries (collision-free error reporting) */
int libaoint_basis_get_nshells(const libaoint_basis_t* basis, int* out_nshells);
int libaoint_basis_get_nbf(const libaoint_basis_t* basis, size_t* out_nbf);
int libaoint_basis_get_natoms(const libaoint_basis_t* basis, int* out_natoms);
int libaoint_basis_get_max_l(const libaoint_basis_t* basis, int* out_max_l);
int libaoint_basis_get_max_nprim(const libaoint_basis_t* basis, size_t* out_max_nprim);
int libaoint_basis_get_max_shell_size(const libaoint_basis_t* basis, size_t* out_max_shell_size);
int libaoint_basis_get_shell_l(const libaoint_basis_t* basis, int sh, int* out_l);
int libaoint_basis_get_shell_pure(const libaoint_basis_t* basis, int sh, int* out_pure);
int libaoint_basis_get_shell_size(const libaoint_basis_t* basis, int sh, size_t* out_size);
int libaoint_basis_get_shell_nprim(const libaoint_basis_t* basis, int sh, size_t* out_nprim);
int libaoint_basis_get_shell_bf_offset(const libaoint_basis_t* basis, int sh, size_t* out_bf_offset);
int libaoint_basis_get_shell_atom(const libaoint_basis_t* basis, int sh, int* out_atom);
int libaoint_basis_get_shell_origin(const libaoint_basis_t* basis, int sh, double out_origin[3]);

/* Per-thread scratch workspace for concurrent `libaoint_evaluator_*` calls */
libaoint_workspace_t* libaoint_workspace_create(size_t reserve_doubles);
void libaoint_workspace_destroy(libaoint_workspace_t* ws);

/* -------------------------------------------------------------------------
 * Cauchy-Schwarz bounds and O(N_shell^2) 1st-derivative quartet screener
 * ------------------------------------------------------------------------- */

/* Non-zero if `oper` (with default parameters) is supported by SchwarzBounds */
int libaoint_schwarz_supports_operator(int oper);

/* Status-returning operator+parameter Schwarz support query (`params` may be NULL) */
int libaoint_schwarz_supports_operator_desc(
    int oper,
    const libaoint_params_desc_t* params,
    int* out_supported);

/* Build SchwarzBounds (`aux_basis` may be NULL; `max_deriv_order` in {0, 1, 2}) */
libaoint_schwarz_t* libaoint_schwarz_create(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    int cart_norm);

libaoint_schwarz_t* libaoint_schwarz_create_omega(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    double omega,
    int cart_norm);

libaoint_schwarz_t* libaoint_schwarz_create_erfx(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int max_deriv_order,
    double omega,
    double lambda,
    double sigma,
    int cart_norm);

/* Unified descriptor-based SchwarzBounds constructor supporting all definite
 * two-body kernels (including `cgtg` / `cgtg_x_coulomb`) and explicit
 * solid-harmonic ordering (`shg_ordering == 0` uses the global ordering;
 * `params == NULL` uses operator defaults).
 */
libaoint_schwarz_t* libaoint_schwarz_create_desc(
    const libaoint_basis_t* basis,
    const libaoint_basis_t* aux_basis,
    int oper,
    int max_deriv_order,
    const libaoint_params_desc_t* params,
    int cart_norm,
    int shg_ordering);

void libaoint_schwarz_destroy(libaoint_schwarz_t* bounds);
size_t libaoint_schwarz_memory_bytes(const libaoint_schwarz_t* bounds);
int libaoint_schwarz_get_memory_bytes(
    const libaoint_schwarz_t* bounds, size_t* out_bytes);

int libaoint_schwarz_eri_bound(
    const libaoint_schwarz_t* bounds, int i, int j, double* out_val);
int libaoint_schwarz_quartet_bound_d0(
    const libaoint_schwarz_t* bounds, int i, int j, int k, int l, double* out_val);
int libaoint_schwarz_triplet_bound_d0(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val);
int libaoint_schwarz_aux_pair_bound_d0(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val);
int libaoint_schwarz_aux_deriv1_bound(
    const libaoint_schwarz_t* bounds, int p_aux, int axis, double* out_val);
int libaoint_schwarz_aux_deriv2_bound(
    const libaoint_schwarz_t* bounds, int p_aux, int ax1, int ax2, double* out_val);
int libaoint_schwarz_triplet_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int i, int j, int slot, int axis, double* out_val);
int libaoint_schwarz_max_triplet_bound_d1(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val);
int libaoint_schwarz_triplet_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int i, int j, int c1, int c2, double* out_val);
int libaoint_schwarz_max_triplet_bound_d2(
    const libaoint_schwarz_t* bounds, int p_aux, int i, int j, double* out_val);
int libaoint_schwarz_aux_pair_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int q_aux, int slot, int axis, double* out_val);
int libaoint_schwarz_max_aux_pair_bound_d1(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val);
int libaoint_schwarz_aux_pair_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int p_aux, int q_aux, int c1, int c2, double* out_val);
int libaoint_schwarz_max_aux_pair_bound_d2(
    const libaoint_schwarz_t* bounds, int p_aux, int q_aux, double* out_val);
int libaoint_schwarz_deriv1_first_bound(
    const libaoint_schwarz_t* bounds, int a, int b, int axis, double* out_val);
int libaoint_schwarz_deriv1_second_bound(
    const libaoint_schwarz_t* bounds, int a, int b, int axis, double* out_val);
int libaoint_schwarz_deriv1_slot_bound(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, int slot, int axis, double* out_val);
int libaoint_schwarz_max_quartet_bound_d1(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, double* out_val);
int libaoint_schwarz_deriv2_pair_bound(
    const libaoint_schwarz_t* bounds,
    int a, int b, int p_local, int q_local, double* out_val);
int libaoint_schwarz_deriv2_block_bound(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, int p, int q, double* out_val);
int libaoint_schwarz_max_quartet_bound_d2(
    const libaoint_schwarz_t* bounds,
    int i, int j, int k, int l, double* out_val);

/* Queries descending Schwarz-sorted unique pairs `i >= j` above `threshold`.
 * Pass `out_pairs = NULL` or `max_pairs = 0` to query `*out_total_count` only.
 */
int libaoint_schwarz_significant_pairs_d0(
    const libaoint_schwarz_t* bounds,
    double threshold,
    libaoint_shell_pair_bound_t* out_pairs,
    size_t max_pairs,
    size_t* out_total_count);

libaoint_deriv1_screener_scratch_t* libaoint_deriv1_screener_scratch_create(void);
void libaoint_deriv1_screener_scratch_destroy(libaoint_deriv1_screener_scratch_t* scratch);

libaoint_deriv1_screener_t* libaoint_deriv1_screener_create(
    const libaoint_schwarz_t* bounds,
    double threshold,
    double max_density_factor);

void libaoint_deriv1_screener_destroy(libaoint_deriv1_screener_t* screener);
size_t libaoint_deriv1_screener_num_bra_pairs(const libaoint_deriv1_screener_t* screener);
int libaoint_deriv1_screener_get_num_bra_pairs(
    const libaoint_deriv1_screener_t* screener, size_t* out_npairs);

/* Chunked O(N_shell^2)-memory iteration over surviving 1st-derivative quartets.
 * Initialize `*inout_bra_pair_cursor = 0` before the first call; `*out_written == 0`
 * signals completion.
 */
int libaoint_deriv1_screener_next_batch(
    const libaoint_deriv1_screener_t* screener,
    size_t* inout_bra_pair_cursor,
    libaoint_deriv1_screener_scratch_t* scratch,
    libaoint_deriv1_candidate_t* out_candidates,
    size_t max_out,
    size_t* out_written);

libaoint_deriv2_screener_scratch_t* libaoint_deriv2_screener_scratch_create(void);
void libaoint_deriv2_screener_scratch_destroy(libaoint_deriv2_screener_scratch_t* scratch);

libaoint_deriv2_screener_t* libaoint_deriv2_screener_create(
    const libaoint_schwarz_t* bounds,
    double threshold,
    double max_density_factor,
    int skip_same_atom_quartets);

void libaoint_deriv2_screener_destroy(libaoint_deriv2_screener_t* screener);
size_t libaoint_deriv2_screener_num_bra_pairs(const libaoint_deriv2_screener_t* screener);
int libaoint_deriv2_screener_get_num_bra_pairs(
    const libaoint_deriv2_screener_t* screener, size_t* out_npairs);

/* Chunked O(N_shell^2)-memory iteration over surviving 2nd-derivative quartets. */
int libaoint_deriv2_screener_next_batch(
    const libaoint_deriv2_screener_t* screener,
    size_t* inout_bra_pair_cursor,
    libaoint_deriv2_screener_scratch_t* scratch,
    libaoint_deriv2_candidate_t* out_candidates,
    size_t max_out,
    size_t* out_written);

/* -------------------------------------------------------------------------
 * Index-based thread-safe Evaluator
 * ------------------------------------------------------------------------- */

/* Create an index-based Evaluator (`ket_basis` may be NULL to use `bra_basis`).
 * Once configured, a `const libaoint_evaluator_t*` may be shared concurrently
 * across any number of threads as long as each thread uses its own Workspace.
 */
libaoint_evaluator_t* libaoint_evaluator_create(
    const libaoint_basis_t* bra_basis,
    const libaoint_basis_t* ket_basis,
    int oper,
    int braket,
    int deriv_order,
    double precision);

void libaoint_evaluator_destroy(libaoint_evaluator_t* ev);

int libaoint_evaluator_set_precision(libaoint_evaluator_t* ev, double prec);
int libaoint_evaluator_set_screening_method(libaoint_evaluator_t* ev, int method);
int libaoint_evaluator_prescale_by(libaoint_evaluator_t* ev, double scale);
int libaoint_evaluator_set_cartesian_norm(libaoint_evaluator_t* ev, int norm);
int libaoint_evaluator_set_solid_harmonics_ordering(libaoint_evaluator_t* ev, int ordering);
int libaoint_evaluator_set_schwarz_bounds(
    libaoint_evaluator_t* ev, const libaoint_schwarz_t* bounds);

int libaoint_evaluator_set_omega(libaoint_evaluator_t* ev, double omega);
int libaoint_evaluator_set_erfx(
    libaoint_evaluator_t* ev, double omega, double lambda, double sigma);
int libaoint_evaluator_set_origin(libaoint_evaluator_t* ev, const double origin[3]);
int libaoint_evaluator_set_point_charges(
    libaoint_evaluator_t* ev,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz);
int libaoint_evaluator_set_gaussian_charges(
    libaoint_evaluator_t* ev,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);
int libaoint_evaluator_set_attenuated_charges(
    libaoint_evaluator_t* ev,
    double omega,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);
int libaoint_evaluator_set_erfx_charges(
    libaoint_evaluator_t* ev,
    double omega,
    double lambda,
    double sigma,
    size_t ncharges,
    const double* charges,
    const double* coords_xyz,
    const double* zetas);
int libaoint_evaluator_set_geminal(
    libaoint_evaluator_t* ev,
    size_t nterms,
    const double* exponents,
    const double* coeffs);

/* Unified descriptor-based parameter setter for any operator. */
int libaoint_evaluator_set_params_desc(
    libaoint_evaluator_t* ev,
    const libaoint_params_desc_t* desc);

int libaoint_evaluator_nshellsets(const libaoint_evaluator_t* ev, size_t* out_nsets);
int libaoint_evaluator_ncompact_shellsets(const libaoint_evaluator_t* ev, size_t* out_nsets);
int libaoint_evaluator_max_buffer_size(const libaoint_evaluator_t* ev, size_t* out_size);
int libaoint_evaluator_get_num_bra_pairs(const libaoint_evaluator_t* ev, size_t* out_npairs);

int libaoint_evaluator_compute1(
    const libaoint_evaluator_t* ev,
    int i, int j,
    double* out,
    libaoint_workspace_t* ws);

int libaoint_evaluator_compute1_compact(
    const libaoint_evaluator_t* ev,
    int i, int j,
    double* out,
    libaoint_workspace_t* ws);

int libaoint_evaluator_compute2(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

int libaoint_evaluator_compute3c(
    const libaoint_evaluator_t* ev,
    int s1, int s2, int s3,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

int libaoint_evaluator_compute2c(
    const libaoint_evaluator_t* ev,
    int p, int q,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

int libaoint_evaluator_compute_matrix(
    const libaoint_evaluator_t* ev,
    double* out,
    libaoint_workspace_t* ws);

int libaoint_evaluator_compute_matrix_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff);

int libaoint_evaluator_compute3c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_workspace_t* ws,
    double cutoff);

int libaoint_evaluator_plan_deriv1_atoms(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    uint8_t initial_axis_mask,
    const libaoint_schwarz_t* bounds,
    double threshold,
    double density_factor,
    libaoint_quartet_atom_plan_t* out_plan);

int libaoint_evaluator_compute_deriv1_atoms(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    const libaoint_quartet_atom_plan_t* plan,
    double* const* group_out,
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

int libaoint_evaluator_compute_deriv1_masked(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    double* const slot_out[12],
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

int libaoint_evaluator_compute_deriv2_masked(
    const libaoint_evaluator_t* ev,
    int i, int j, int k, int l,
    unsigned eval_center_mask,
    double* const slot_out[144],
    libaoint_workspace_t* ws,
    double cutoff,
    int* out_nonzero);

/* -------------------------------------------------------------------------
 * Direct density-matrix contraction drivers (4-center two-body xx_xx)
 * ------------------------------------------------------------------------- */

int libaoint_contract_fock(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J,
    double* K,
    libaoint_workspace_t* ws,
    double cutoff);

int libaoint_contract_2body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff);

int libaoint_contract_2body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff);

int libaoint_contract_fock_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    libaoint_workspace_t* ws,
    double cutoff);

int libaoint_contract_2body_deriv1_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* grad_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff);

int libaoint_contract_2body_deriv2_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* hess_out,
    libaoint_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff);

#ifdef __cplusplus
}
#endif

#endif /* LIBAOINT_C_API_H */
