/* SPDX-License-Identifier: Apache-2.0
 *
 * Pure ISO C99-compatible C ABI for the optional CUDA GPU backend
 * (libaoint::gpu / libaoint_gpu).
 *
 * Exposes:
 *   - runtime CUDA availability, device count, and thread-local diagnostics,
 *   - GPU execution workspace lifecycle, caller-owned CUDA stream binding
 *     (passed as `void*` so `<cuda_runtime.h>` is never required), and
 *     CPU fallback policy control,
 *   - arbitrary-grid 1-electron electrostatic potential (per-pair d0..d2 and
 *     whole-basis direct contractions: ESP / field / EFG, grid-weighted
 *     orbital potential matrix, and coupled nuclear / grid d1 & d2),
 *   - 3-center 1-electron overlap block evaluation and whole-basis direct
 *     contractions (`to_aux`, `from_aux`, `deriv1`, `deriv2`, d0..d2),
 *   - whole-matrix and shell-slice block Evaluator drivers (all 11 1-electron
 *     operators on x_x, plus 2-center xs_xs and 3-center xs_xx / xx_xs DF,
 *     including multi-density batch 3c RI-J and 3c MO half-transformation),
 *   - reusable density-matrix ShellBlockNorms (single & multi-density batch)
 *     and 4-center 2-electron direct contraction drivers (single & multi-density
 *     batch J/K Fock d0, closed-shell / general & open-shell UHF nuclear
 *     gradient d1 and nuclear Hessian d2, plus range-partitioned multi-GPU /
 *     multi-stream entry points).
 *
 * Error handling:
 *   All functions catch C++ exceptions internally and never unwind across C.
 *   Functions returning `int` (except `libaoint_gpu_is_available` and
 *   `libaoint_gpu_device_count`) yield a `libaoint_status_t` code (`0` = OK)
 *   or `LIBAOINT_GPU_ERR_UNSUPPORTED` (`8`) when `LIBAOINT_GPU_FALLBACK_ERROR`
 *   is active and an operation has no native GPU kernel.  Constructor functions
 *   return NULL on error.  Thread-local error diagnostics for `libaoint_gpu`
 *   calls are retrievable via `libaoint_gpu_last_error()`.
 */

#ifndef LIBAOINT_GPU_C_API_H
#define LIBAOINT_GPU_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "libaoint/c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Extended GPU status code (0..7 are defined by libaoint_status_t in c_api.h) */
typedef enum libaoint_gpu_status {
    LIBAOINT_GPU_ERR_UNSUPPORTED = 8
} libaoint_gpu_status_t;

/* Behaviour when a GPU entry point receives an operator or configuration
 * without a native GPU kernel (values match libaoint::gpu::FallbackPolicy).
 */
typedef enum libaoint_gpu_fallback_policy {
    LIBAOINT_GPU_FALLBACK_ERROR = 0,
    LIBAOINT_GPU_FALLBACK_CPU = 1
} libaoint_gpu_fallback_policy_t;

/* Opaque GPU handle types */
typedef struct libaoint_gpu_workspace libaoint_gpu_workspace_t;
typedef struct libaoint_shell_block_norms libaoint_shell_block_norms_t;

/* -------------------------------------------------------------------------
 * Runtime capability queries and thread-local error reporting
 * ------------------------------------------------------------------------- */

/* Thread-local diagnostic string for the most recent failed `libaoint_gpu_*`
 * call ("" if the most recent guarded GPU call succeeded).
 */
const char* libaoint_gpu_last_error(void);

/* Returns 1 if at least one usable CUDA GPU device is available, 0 otherwise. */
int libaoint_gpu_is_available(void);

/* Returns the number of visible CUDA GPU devices (0 if none). */
int libaoint_gpu_device_count(void);

/* -------------------------------------------------------------------------
 * GPU execution workspace lifecycle, stream binding, and fallback policy
 * ------------------------------------------------------------------------- */

/* Create a per-thread / per-stream GPU workspace on `device_id` (>= 0) with
 * `fallback_policy` in {LIBAOINT_GPU_FALLBACK_ERROR, LIBAOINT_GPU_FALLBACK_CPU}.
 * Not thread-safe for concurrent calls sharing the same workspace handle;
 * create one workspace per host worker thread or CUDA stream.
 * Returns NULL on error (see `libaoint_gpu_last_error()`).
 */
libaoint_gpu_workspace_t* libaoint_gpu_workspace_create(
    int device_id,
    int fallback_policy);

/* Create a GPU workspace bound to a caller-owned `cudaStream_t` passed as
 * `void* cuda_stream` (NULL binds the default stream on `device_id`).
 * The caller retains ownership of `cuda_stream`, which must belong to
 * `device_id` and outlive the returned workspace.
 * Returns NULL on error (see `libaoint_gpu_last_error()`).
 */
libaoint_gpu_workspace_t* libaoint_gpu_workspace_create_with_stream(
    int device_id,
    void* cuda_stream,
    int fallback_policy);

void libaoint_gpu_workspace_destroy(libaoint_gpu_workspace_t* ws);

int libaoint_gpu_workspace_device_id(
    const libaoint_gpu_workspace_t* ws,
    int* out_device_id);

int libaoint_gpu_workspace_cuda_stream(
    const libaoint_gpu_workspace_t* ws,
    void** out_cuda_stream);

int libaoint_gpu_workspace_set_fallback_policy(
    libaoint_gpu_workspace_t* ws,
    int fallback_policy);

int libaoint_gpu_workspace_fallback_policy(
    const libaoint_gpu_workspace_t* ws,
    int* out_fallback_policy);

/* Set or query the per-basis device memory budget (in bytes) for persistent
 * AO-Hermite `\tilde{E}` tables (default 256 MiB; `0` disables persistent
 * caching and forces bounded chunked / on-chip evaluation).
 */
int libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(
    libaoint_gpu_workspace_t* ws,
    size_t max_bytes);

int libaoint_gpu_workspace_e_tilde_cache_limit_bytes(
    const libaoint_gpu_workspace_t* ws,
    size_t* out_max_bytes);

/* Block the calling host thread until all work queued on `ws`'s CUDA stream
 * has completed.
 */
int libaoint_gpu_workspace_synchronize(libaoint_gpu_workspace_t* ws);

/* Synchronize `ws`'s stream and free all dynamically allocated device scratch
 * buffers and cached basis data held by `ws`.
 */
int libaoint_gpu_workspace_release(libaoint_gpu_workspace_t* ws);

/* -------------------------------------------------------------------------
 * Arbitrary-grid 1-electron electrostatic potential (int1e_grids, d0..d2)
 * ------------------------------------------------------------------------- */

/* Evaluate <s1| v(|r - R_g|) |s2> (and optional 1st or 2nd derivatives
 * configured on `eng`) on the GPU for `ngrids` points (`grids_xyz` holds
 * `3 * ngrids` doubles) into caller-allocated host `out` of size
 * `nderiv_sets * ngrids * size(s1) * size(s2)` in row-major order
 * `out[(d * ngrids + g) * (n1 * n2) + ia * n2 + ib]`.
 */
int libaoint_gpu_grid_engine_compute(
    const libaoint_grid_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Index-based overload evaluating shells `(i, j)` of `basis`. */
int libaoint_gpu_grid_engine_compute_basis(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    int i,
    int j,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Dual-basis index-based overload evaluating shell `i` of `bra_basis` and
 * shell `j` of `ket_basis` (`ket_basis` may be NULL to alias `bra_basis`).
 */
int libaoint_gpu_grid_engine_compute_dual_basis(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* bra_basis,
    int i,
    const libaoint_basis_t* ket_basis,
    int j,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Contract all shell pairs of `basis` with `nbf x nbf` row-major orbital
 * density matrix `D` (symmetric or general) onto `ngrids` points (`grids_xyz`
 * holds `3 * ngrids` doubles), writing zero-initialized host `out`:
 *   - `deriv_order == 0`: `ngrids` doubles (`out[g] = V_esp(R_g)`)
 *   - `deriv_order == 1`: `3 * ngrids` doubles (`out[3*g + ax] = dV(R_g)/dR_{g,ax}`)
 *   - `deriv_order == 2`: `6 * ngrids` doubles (`out[6*g + uv]` in upper-triangle
 *     `(xx, xy, xz, yy, yz, zz)` order).
 */
int libaoint_gpu_contract_grid_potential_to_grids(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Assemble the symmetric `nbf x nbf` row-major orbital potential matrix `V_out`
 * (zero-initialized by this call) from `ngrids` weighted grid points / point
 * charges (`deriv_order == 0`, `grids_xyz` holds `3 * ngrids` doubles,
 * `weights` holds `ngrids` doubles):
 *   `V_out[mu * nbf + nu] = sum_{g=0..ngrids-1} weights[g] * <mu| v(|r - R_g|) |nu>`.
 */
int libaoint_gpu_contract_grid_potential_from_grids(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* V_out,
    libaoint_gpu_workspace_t* ws);

/* Contract 1st geometrical derivatives (`deriv_order == 1`) of
 *   `E_grid = sum_{g, mu, nu} weights[g] * D[mu, nu] * <mu| v(|r - R_g|) |nu>`
 * into optional host QM nuclear gradient `grad_atoms_out` (`3 * natoms`
 * doubles, may be NULL) and/or grid-point gradient `grad_grids_out`
 * (`3 * ngrids` doubles, may be NULL). Non-NULL outputs are zero-initialized.
 */
int libaoint_gpu_contract_grid_potential_deriv1(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* grad_atoms_out,
    double* grad_grids_out,
    libaoint_gpu_workspace_t* ws);

/* Contract 2nd geometrical derivatives (`deriv_order == 2`) of `E_grid` into
 * optional symmetric row-major QM nuclear Hessian `hess_atoms_out`
 * (`(3 * natoms) x (3 * natoms)` doubles, may be NULL), optional per-grid
 * diagonal `3x3` upper-triangle Hessian `hess_grids_diag_out` (`6 * ngrids`
 * doubles in `(xx, xy, xz, yy, yz, zz)` order, may be NULL), and optional
 * row-major mixed nuclear-grid Hessian `hess_atom_grid_out`
 * (`(3 * natoms) x (3 * ngrids)` doubles, may be NULL). Non-NULL outputs are
 * zero-initialized.
 */
int libaoint_gpu_contract_grid_potential_deriv2(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    double* hess_atom_grid_out,
    libaoint_gpu_workspace_t* ws);

/* -------------------------------------------------------------------------
 * 3-center 1-electron overlap block evaluation & contractions (int3c1e, d0..d2)
 * ------------------------------------------------------------------------- */

/* Evaluate <s1 s2 s3> (and optional 1st or 2nd derivatives configured on `eng`)
 * over shell slices `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)`
 * of a single `basis` into row-major host buffer `out` of shape
 * `[nderiv_sets, n1, n2, n3]`.
 */
int libaoint_gpu_overlap3c_compute_block(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* basis,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Three-basis overload where the three shell slices index into
 * `(basis1, basis2, basis3)` respectively.
 */
int libaoint_gpu_overlap3c_compute_block_multi(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* basis1, int s1_begin, int s1_end,
    const libaoint_basis_t* basis2, int s2_begin, int s2_end,
    const libaoint_basis_t* basis3, int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Project an `nbf x nbf` row-major orbital density matrix `D` (symmetric or
 * general, `nbf = nbf(obs_basis)`) onto `aux_basis` (`naux = nbf(aux_basis)`)
 * using 3-center 1-electron overlap integrals (`deriv_order == 0`), writing
 * zero-initialized host `s_aux_out` (`naux` doubles):
 *   `s_aux_out[P] = sum_{mu, nu} <P mu nu> * D[mu * nbf + nu]`.
 * Pass `obs_basis == NULL` to alias `aux_basis` (single-basis mode).
 * `dnorms` (computed on `obs_basis`) may be NULL; `cutoff <= 0.0` disables
 * user cutoff pruning.
 */
int libaoint_gpu_contract_overlap3c_to_aux(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* D,
    double* s_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Assemble the symmetric `nbf x nbf` row-major orbital matrix `V_out`
 * (`nbf = nbf(obs_basis)`, zero-initialized by this call) from a length-`naux`
 * auxiliary coefficient vector `c_aux` (`naux = nbf(aux_basis)`) using
 * 3-center 1-electron overlap integrals (`deriv_order == 0`):
 *   `V_out[mu * nbf + nu] = sum_P c_aux[P] * <P mu nu>`.
 * Pass `obs_basis == NULL` to alias `aux_basis`.
 */
int libaoint_gpu_contract_overlap3c_from_aux(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    double* V_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Contract 1st nuclear derivatives of 3-center 1-electron overlap integrals
 * (`deriv_order == 1`) with auxiliary vector `c_aux` (`naux` doubles) and
 * `nbf x nbf` row-major orbital density matrix `D` into zero-initialized host
 * `grad_out` (`3 * natoms` doubles, `natoms = max(natoms(aux_basis), natoms(obs_basis))`;
 * `grad_out` may be NULL when `natoms == 0`).
 * Pass `obs_basis == NULL` to alias `aux_basis`.  `dnorms` may be NULL.
 */
int libaoint_gpu_contract_overlap3c_deriv1(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Contract 2nd nuclear derivatives of 3-center 1-electron overlap integrals
 * (`deriv_order == 2`) with auxiliary vector `c_aux` (`naux` doubles) and
 * `nbf x nbf` row-major orbital density matrix `D` into zero-initialized
 * symmetric row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` doubles;
 * `hess_out` may be NULL when `natoms == 0`).
 * Pass `obs_basis == NULL` to alias `aux_basis`.  `dnorms` may be NULL.
 */
int libaoint_gpu_contract_overlap3c_deriv2(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* -------------------------------------------------------------------------
 * Whole-matrix and shell-slice block Evaluator drivers (1e x_x & 2c/3c DF)
 * ------------------------------------------------------------------------- */

/* Query the number of symmetry-unique triangular bra shell pairs `N*(N+1)/2`
 * (`N = nshells(bra_basis)`), defining `[0, *out_num_pairs)` for
 * `libaoint_gpu_contract_*_range`.
 */
int libaoint_gpu_evaluator_num_bra_pairs(
    const libaoint_evaluator_t* ev,
    size_t* out_num_pairs);

/* Evaluate the full `[nshellsets, bra_nbf, ket_nbf]` row-major matrix of `ev`
 * (`deriv_order == 0`, `braket` in {LIBAOINT_BRAKET_X_X, LIBAOINT_BRAKET_XS_XS})
 * into host buffer `out`.
 */
int libaoint_gpu_evaluator_compute_matrix(
    const libaoint_evaluator_t* ev,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Evaluate the shell-slice sub-block
 * `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
 * (`deriv_order == 0`, `braket` in {LIBAOINT_BRAKET_X_X, LIBAOINT_BRAKET_XS_XS})
 * into row-major host buffer `out` (`[nshellsets, nbf_sub_bra, nbf_sub_ket]`),
 * zero-filling any 2-center DF pairs rejected by `cutoff` (pass `cutoff < 0`
 * to use `ev`'s configured precision).
 */
int libaoint_gpu_evaluator_compute_matrix_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Evaluate the 1-electron shell-slice block
 * `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
 * (`braket == LIBAOINT_BRAKET_X_X`, all 11 one-body operators, `deriv_order`
 * in {0, 1, 2}, single or dual basis) into row-major host buffer `out` of
 * shape `[nshellsets, nbf_sub_bra, nbf_sub_ket]` (full libint2 layout,
 * zero-filling identically-vanishing 2nd-derivative cross-charge blocks).
 */
int libaoint_gpu_evaluator_compute1e_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Compact 1-electron shell-slice block variant writing row-major host buffer
 * `out` of shape `[ncompact_shellsets, nbf_sub_bra, nbf_sub_ket]` (omitting
 * identically-vanishing 2nd-derivative cross-charge blocks for `nuclear`-family
 * and `opVop`, matching `libaoint_evaluator_compute1_compact`).
 */
int libaoint_gpu_evaluator_compute1e_compact_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws);

/* Evaluate the 2-center DF shell-slice block
 * `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
 * (`braket == LIBAOINT_BRAKET_XS_XS`, `deriv_order` in {0, 1, 2}) into
 * row-major host buffer `out` (`[nshellsets, nbf_sub_bra, nbf_sub_ket]`),
 * zero-filling any shell pairs rejected by `cutoff` (pass `cutoff < 0` to use
 * `ev`'s configured precision).
 */
int libaoint_gpu_evaluator_compute2c_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Evaluate the 3-center DF shell-slice block
 * `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)` of `ev`
 * (`braket` in {LIBAOINT_BRAKET_XS_XX, LIBAOINT_BRAKET_XX_XS}, `deriv_order`
 * in {0, 1, 2}) into row-major host buffer `out` (`[nshellsets, n1, n2, n3]`),
 * zero-filling any triplets rejected by `cutoff` (pass `cutoff < 0` to use
 * `ev`'s configured precision).
 */
int libaoint_gpu_evaluator_compute3c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Evaluate the 4-center two-electron shell-slice block
 * `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end) x [s4_begin, s4_end)`
 * of `ev` (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order` in {0, 1, 2}) into
 * row-major host buffer `out` (`[nshellsets, n1, n2, n3, n4]`), zero-filling
 * any quartets rejected by `cutoff` (pass `cutoff < 0` to use `ev`'s
 * configured precision).
 */
int libaoint_gpu_evaluator_compute4c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    int s4_begin, int s4_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * Reusable density-matrix ShellBlockNorms and 4-center 2-body contractions
 * ------------------------------------------------------------------------- */

/* Precompute shell-pair block norms of an `nbf x nbf` row-major host density
 * matrix `D` on `basis` for density-weighted Schwarz screening.  Optional:
 * pass NULL for `dnorms` in `libaoint_gpu_contract_*` to compute automatically,
 * or precompute once and share across multi-GPU / multi-stream `*_range` calls.
 */
libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create(
    const libaoint_basis_t* basis,
    const double* D);

/* Precompute elementwise-maximum envelope shell-pair block norms across
 * `ndens` packed `nbf x nbf` row-major host density matrices `D_batch`
 * (`[ndens, nbf, nbf]`) on `basis`, for reuse across
 * `libaoint_gpu_contract_fock_batch` and `libaoint_gpu_contract_fock_batch_range`.
 * Destroy the returned handle with `libaoint_gpu_shell_block_norms_destroy`.
 * Returns NULL on error (see `libaoint_gpu_last_error()`).
 */
libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create_batch(
    const libaoint_basis_t* basis,
    size_t ndens,
    const double* D_batch);

void libaoint_gpu_shell_block_norms_destroy(
    libaoint_shell_block_norms_t* norms);

/* Contract 4-center 2-body integrals (`braket == LIBAOINT_BRAKET_XX_XX`,
 * `deriv_order == 0`, matching bra and ket basis) on the GPU with `nbf x nbf`
 * row-major host density matrix `D` into host Coulomb matrix `J` and/or
 * Exchange matrix `K` (either `J` or `K` may be NULL if not requested; both
 * non-NULL outputs are zero-initialized by this call).  Pass `cutoff < 0` to
 * use `ev`'s precision and `dnorms == NULL` to compute density norms internally.
 */
int libaoint_gpu_contract_fock(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J,
    double* K,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Range-partitioned GPU Fock build over canonical bra shell-pair indices
 * `[bra_pair_begin, bra_pair_end)` (`0 <= bra_pair_begin <= bra_pair_end <= num_bra_pairs`).
 */
int libaoint_gpu_contract_fock_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Multi-density batch 4-center 2-body Fock build (`braket == LIBAOINT_BRAKET_XX_XX`,
 * `deriv_order == 0`, matching bra and ket basis) on the GPU across `ndens`
 * packed `nbf x nbf` row-major host density matrices `D_batch` (`[ndens, nbf, nbf]`)
 * into optional host `J_batch` (`[ndens, nbf, nbf]`, may be NULL) and/or
 * `K_batch` (`[ndens, nbf, nbf]`, may be NULL) in a single 4-center Rys pass.
 * Non-NULL outputs are zero-initialized by this call.  Pass `cutoff < 0` to use
 * `ev`'s precision and `dnorms_envelope == NULL` to build envelope norms
 * internally (or pass a handle from `libaoint_gpu_shell_block_norms_create_batch`).
 */
int libaoint_gpu_contract_fock_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Range-partitioned multi-density batch GPU Fock build over canonical bra
 * shell-pair indices `[bra_pair_begin, bra_pair_end)`.
 */
int libaoint_gpu_contract_fock_batch_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Contract 1st nuclear derivatives of 4-center 2-body integrals
 * (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 1`) on the GPU with
 * `nbf x nbf` row-major host density matrix `D` into host `grad_out`
 * (`3 * natoms` elements, zero-initialized by this call).
 */
int libaoint_gpu_contract_2body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Range-partitioned GPU 1st-derivative contraction over canonical bra
 * shell-pair indices `[bra_pair_begin, bra_pair_end)`.
 */
int libaoint_gpu_contract_2body_deriv1_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Contract 2nd nuclear derivatives of 4-center 2-body integrals
 * (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 2`) on the GPU with
 * `nbf x nbf` row-major host density matrix `D` into symmetric row-major host
 * `hess_out` (`(3 * natoms) x (3 * natoms)` elements, zero-initialized by this call).
 */
int libaoint_gpu_contract_2body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Range-partitioned GPU 2nd-derivative contraction over canonical bra
 * shell-pair indices `[bra_pair_begin, bra_pair_end)`.
 */
int libaoint_gpu_contract_2body_deriv2_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Single-pass open-shell UHF / UKS 1st nuclear derivative contraction of
 * 4-center 2-body integrals (`braket == LIBAOINT_BRAKET_XX_XX`,
 * `deriv_order == 1`) on the GPU with spin-resolved `nbf x nbf` row-major host
 * density matrices `D_alpha` and `D_beta` (`D_tot = D_alpha + D_beta`) into
 * host `grad_out` (`3 * natoms` elements, zero-initialized by this call) for:
 *   `E_2e^UHF = 0.5 * j_scale * Tr[D_tot J(D_tot)]`
 *   `         - 0.5 * k_scale * (Tr[D_alpha K(D_alpha)] + Tr[D_beta K(D_beta)])`.
 * Standard pure UHF uses `j_scale = 1.0, k_scale = 1.0`.  `dnorms_alpha` and
 * `dnorms_beta` may each be NULL to compute automatically.
 */
int libaoint_gpu_contract_2body_deriv1_uhf(
    const libaoint_evaluator_t* ev,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta);

/* Range-partitioned open-shell UHF / UKS 1st-derivative contraction over
 * canonical bra shell-pair indices `[bra_pair_begin, bra_pair_end)`.
 */
int libaoint_gpu_contract_2body_deriv1_uhf_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta);

/* Single-pass open-shell UHF / UKS 2nd nuclear derivative contraction of
 * 4-center 2-body integrals (`braket == LIBAOINT_BRAKET_XX_XX`,
 * `deriv_order == 2`) on the GPU with spin-resolved `nbf x nbf` row-major host
 * density matrices `D_alpha` and `D_beta` into symmetric row-major host
 * `hess_out` (`(3 * natoms) x (3 * natoms)` elements, zero-initialized by this
 * call) for `E_2e^UHF`.
 */
int libaoint_gpu_contract_2body_deriv2_uhf(
    const libaoint_evaluator_t* ev,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta);

/* Range-partitioned open-shell UHF / UKS 2nd-derivative contraction over
 * canonical bra shell-pair indices `[bra_pair_begin, bra_pair_end)`.
 */
int libaoint_gpu_contract_2body_deriv2_uhf_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta);

/* -------------------------------------------------------------------------
 * 1-electron (x_x) and 2-center DF (xs_xs) nuclear derivative contractions
 * ------------------------------------------------------------------------- */

/* Contract 1st nuclear derivatives of a 1-electron operator
 * (`braket == LIBAOINT_BRAKET_X_X`, `deriv_order == 1`, matching bra and ket
 * basis) on the GPU with `[ncomp, nbf, nbf]` row-major host matrix `D` into
 * host `grad_out` (`3 * natoms` elements, zero-initialized by this call).
 * For charge-dependent operators (`nuclear`-family and `opVop`):
 *   - Pass `charge_atoms == NULL` and `ncharge_atoms == 0` when `ncharges == 0`
 *     or `ncharges == natoms` (maps charge `c` to atom `c`).
 *   - Otherwise pass `charge_atoms[0..ncharge_atoms-1]` (`ncharge_atoms == ncharges`),
 *     with `0 <= charge_atoms[c] < natoms` for QM nuclei and `< 0` for external
 *     (e.g. QM/MM) charges omitted from `grad_out`.
 */
int libaoint_gpu_contract_1body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Contract 2nd nuclear derivatives of a 1-electron operator
 * (`braket == LIBAOINT_BRAKET_X_X`, `deriv_order == 2`, matching bra and ket
 * basis) on the GPU with `[ncomp, nbf, nbf]` row-major host matrix `D` into
 * symmetric row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
 * zero-initialized by this call).
 */
int libaoint_gpu_contract_1body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Contract 1st nuclear derivatives of 2-center DF integrals
 * (`braket == LIBAOINT_BRAKET_XS_XS`, `deriv_order == 1`, matching bra and ket
 * basis) on the GPU with `naux x naux` row-major host matrix `D_aux` into host
 * `grad_out` (`3 * natoms` elements, zero-initialized by this call).
 */
int libaoint_gpu_contract_2c_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D_aux,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Contract 2nd nuclear derivatives of 2-center DF integrals
 * (`braket == LIBAOINT_BRAKET_XS_XS`, `deriv_order == 2`, matching bra and ket
 * basis) on the GPU with `naux x naux` row-major host matrix `D_aux` into
 * symmetric row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
 * zero-initialized by this call).
 */
int libaoint_gpu_contract_2c_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D_aux,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* -------------------------------------------------------------------------
 * 3-center DF (xs_xx / xx_xs) direct RI-J & nuclear derivative contractions
 * ------------------------------------------------------------------------- */

/* Project an `nbf x nbf` row-major orbital density matrix `D` onto the
 * auxiliary fitting basis using 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`), writing host
 * `v_aux_out` (`naux` elements, zero-initialized by this call):
 *   `v_aux_out[P] = sum_{mu, nu} (P | mu nu) * D[mu, nu]`.
 * Optional `dnorms` (may be NULL) must match the orbital basis.
 */
int libaoint_gpu_contract_3c_to_aux(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* v_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Assemble the symmetric `nbf x nbf` row-major orbital Coulomb matrix `J_out`
 * (zero-initialized by this call) from a length-`naux` auxiliary fitting
 * vector `c_aux` using 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`):
 *   `J_out[mu * nbf + nu] = sum_{P} c_aux[P] * (P | mu nu)`.
 */
int libaoint_gpu_contract_3c_from_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* J_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Contract 1st nuclear derivatives of 3-center DF integrals (`deriv_order == 1`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`) on the GPU
 * directly with auxiliary vector `c_aux` (`naux` elements) and `nbf x nbf`
 * row-major orbital density matrix `D` into host `grad_out` (`3 * natoms`
 * elements, `natoms = max(obs_natoms, aux_natoms)`, zero-initialized by this
 * call). Optional `dnorms` (may be NULL) must match the orbital basis.
 */
int libaoint_gpu_contract_3c_deriv1(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Contract 2nd nuclear derivatives of 3-center DF integrals (`deriv_order == 2`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`) on the GPU
 * directly with auxiliary vector `c_aux` (`naux` elements) and `nbf x nbf`
 * row-major orbital density matrix `D` into symmetric row-major host `hess_out`
 * (`(3 * natoms) x (3 * natoms)` elements, `natoms = max(obs_natoms, aux_natoms)`,
 * zero-initialized by this call). Optional `dnorms` (may be NULL) must match
 * the orbital basis.
 */
int libaoint_gpu_contract_3c_deriv2(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Project `ndens` packed `nbf x nbf` row-major orbital density matrices
 * `D_batch` (`[ndens, nbf, nbf]`, each symmetric or general) onto the
 * auxiliary fitting basis using 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`), writing
 * zero-initialized host `v_aux_batch_out` (`[ndens, naux]`):
 *   `v_aux_batch_out[d * naux + P] = sum_{mu, nu} (P | mu nu) * D_batch[d * nbf^2 + mu * nbf + nu]`.
 * Optional `dnorms_envelope` (may be NULL, e.g. from
 * `libaoint_gpu_shell_block_norms_create_batch`) must bound all `ndens`
 * density matrices on the orbital basis.
 */
int libaoint_gpu_contract_3c_to_aux_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* v_aux_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Assemble `nvecs` packed symmetric `nbf x nbf` row-major orbital Coulomb
 * matrices `J_batch_out` (`[nvecs, nbf, nbf]`, zero-initialized by this call)
 * simultaneously from `nvecs` packed length-`naux` auxiliary fitting vectors
 * `c_aux_batch` (`[nvecs, naux]`) using 3-center DF integrals
 * (`deriv_order == 0`, `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`):
 *   `J_batch_out[v * nbf^2 + mu * nbf + nu] = sum_{P} c_aux_batch[v * naux + P] * (P | mu nu)`.
 */
int libaoint_gpu_contract_3c_from_aux_batch(
    const libaoint_evaluator_t* ev,
    size_t nvecs,
    const double* c_aux_batch,
    double* J_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Half-transform 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`) directly on
 * the GPU with an `nbf x nmo` row-major orbital coefficient matrix `C_mo`
 * (`C_mo[nu * nmo + m]`) into zero-initialized row-major host `B_out` of
 * shape `[naux, nbf, nmo]`:
 *   `B_out[(P * nbf + mu) * nmo + m] = sum_{nu = 0..nbf-1} (P | mu nu) * C_mo[nu * nmo + m]`.
 */
int libaoint_gpu_contract_3c_half_transform(
    const libaoint_evaluator_t* ev,
    const double* C_mo,
    size_t nmo,
    double* B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Auxiliary-shell-slice partitioned `libaoint_gpu_contract_3c_half_transform`
 * over `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= nshells(aux_basis)`),
 * writing zero-initialized row-major host `B_out` of shape `[naux_sub, nbf, nmo]`
 * (`naux_sub = shell_range_nbf(aux_basis, aux_sh_begin, aux_sh_end)`).
 */
int libaoint_gpu_contract_3c_half_transform_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo,
    size_t nmo,
    double* B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Transform both orbital indices of 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`) directly on the
 * GPU in a single fused pass with `nbf x nmo_bra` row-major `C_bra_mo` and
 * `nbf x nmo_ket` row-major `C_ket_mo` (may alias `C_bra_mo` when
 * `nmo_bra == nmo_ket`) into zero-initialized row-major host `B_mo_out` of
 * shape `[naux, nmo_bra, nmo_ket]`:
 *   `B_mo_out[(P * nmo_bra + p) * nmo_ket + q] = sum_{mu, nu} (P | mu nu) * C_bra_mo[mu * nmo_bra + p] * C_ket_mo[nu * nmo_ket + q]`.
 */
int libaoint_gpu_contract_3c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Auxiliary-shell-slice partitioned `libaoint_gpu_contract_3c_mo_transform`
 * over `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= nshells(aux_basis)`),
 * writing zero-initialized row-major host `B_mo_out` of shape
 * `[naux_sub, nmo_bra, nmo_ket]`.
 */
int libaoint_gpu_contract_3c_mo_transform_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Assemble the `nbf x nbf` row-major RI-K orbital exchange matrix `K_out`
 * (zero-initialized by this call) directly on the GPU in bounded VRAM without
 * materializing `[naux, nbf, nmo]` on the host, given 3-center DF integrals
 * (`deriv_order == 0`, `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`),
 * `naux x naux` row-major `metric_inv_aux`, and `nbf x nmo` row-major `C_mo`:
 *   `K_out[mu * nbf + nu] = sum_{P, Q, m} B_{P,mu,m} * metric_inv_aux[P * naux + Q] * B_{Q,nu,m}`.
 */
int libaoint_gpu_contract_3c_ri_exchange(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Multi-set (e.g. open-shell UHF `(alpha, beta)` with arbitrary `nmo_per_set[s]`,
 * including `0`) fused GPU RI-K exchange matrix assembly writing zero-initialized
 * row-major host `K_batch_out` of shape `[nsets, nbf, nbf]`.
 */
int libaoint_gpu_contract_3c_ri_exchange_batch(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    size_t nsets,
    const double* const* C_mo_sets,
    const size_t* nmo_per_set,
    double* K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * 1st nuclear derivative skeleton AO matrices (CPHF / CPKS & Hessian)
 * ------------------------------------------------------------------------- */

/* Evaluate all 1st nuclear derivative AO matrices of a 1-electron operator
 * (`braket == LIBAOINT_BRAKET_X_X`, `deriv_order == 1`, matching bra and ket
 * basis, `natoms = n_atoms(bra_basis)`, `nbf = n_bf(bra_basis)`,
 * `ncomp` in `{1, 4, 10, 20, 25}`) on the GPU into zero-initialized
 * row-major host `deriv_matrices_out` of shape `[3 * natoms, ncomp, nbf, nbf]`:
 *   `deriv_matrices_out[((x * ncomp + m) * nbf + mu) * nbf + nu] = d <mu | o_{1,m} | nu> / d R_x`,
 * including both orbital-center (Pulay) and nuclear-charge (Hellmann-Feynman)
 * contributions.
 * For charge-dependent operators (`nuclear`-family and `opVop`):
 *   - Pass `charge_atoms == NULL` and `ncharge_atoms == 0` when `ncharges == 0`
 *     or `ncharges == natoms` (maps charge `c` to atom `c`).
 *   - Otherwise pass `charge_atoms[0..ncharge_atoms-1]` (`ncharge_atoms == ncharges`),
 *     with `0 <= charge_atoms[c] < natoms` for QM nuclei and `< 0` for external
 *     (e.g. QM/MM) charges whose nuclear-charge derivative is omitted.
 */
int libaoint_gpu_compute_1body_deriv1_matrices(
    const libaoint_evaluator_t* ev,
    double* deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_compute_1body_deriv1_matrices`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `deriv_matrices_out` of shape
 * `[coord_end - coord_begin, ncomp, nbf, nbf]`.
 */
int libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    double* deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Evaluate 4-center 2-electron 1st nuclear derivative skeleton Coulomb and/or
 * Exchange AO matrices (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 1`,
 * matching bra and ket basis) on the GPU with an `nbf x nbf` row-major host
 * density matrix `D` (symmetric or general) into zero-initialized row-major
 * host `J_deriv_out` and/or `K_deriv_out`, each of shape `[3 * natoms, nbf, nbf]`:
 *   `J_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D[kap * nbf + lam]`,
 *   `K_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{kap, lam} (d(mu kap | nu lam)/dR_x) * D[kap * nbf + lam]`.
 * Either `J_deriv_out` or `K_deriv_out` may be NULL (at least one must be
 * non-NULL when `3 * natoms > 0 && nbf > 0`). Optional `dnorms` may be NULL.
 */
int libaoint_gpu_contract_fock_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_fock_deriv1`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `J_deriv_out` and/or `K_deriv_out`
 * of shape `[coord_end - coord_begin, nbf, nbf]`.
 */
int libaoint_gpu_contract_fock_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Multi-density / open-shell UHF batched 4-center 2-electron 1st nuclear
 * derivative skeleton Coulomb and/or Exchange AO matrix assembly
 * (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 1`, all 11 two-body
 * operators) contracting `ndens` packed `nbf x nbf` row-major host density
 * matrices `D_batch` (`[ndens, nbf, nbf]`) into zero-initialized row-major host
 * `J_deriv_batch_out` and/or `K_deriv_batch_out` of shape
 * `[ndens, 3 * natoms, nbf, nbf]`. Optional `dnorms_envelope` may be NULL.
 */
int libaoint_gpu_contract_fock_deriv1_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_fock_deriv1_batch`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `J_deriv_batch_out` and/or
 * `K_deriv_batch_out` of shape `[ndens, coord_end - coord_begin, nbf, nbf]`.
 */
int libaoint_gpu_contract_fock_deriv1_batch_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Directional 1st nuclear derivative 4-center 2-electron Fock contraction
 * (VJP, `braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 1`, matching bra
 * and ket basis, all 11 two-body operators) contracting `nbf x nbf` row-major
 * host density matrix `D` (symmetric or general) and length-`3 * natoms` host
 * nuclear-coordinate vector `v_coords` in bounded `O(nbf^2)` memory into
 * zero-initialized row-major host `J_vjp_out` and/or `K_vjp_out` (`nbf x nbf`,
 * at least one non-NULL when `nbf > 0`):
 *   `J_vjp_out[mu * nbf + nu] = sum_x v_coords[x] * sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D[kap * nbf + lam]`,
 *   `K_vjp_out[mu * nbf + nu] = sum_x v_coords[x] * sum_{kap, lam} (d(mu kap | nu lam)/dR_x) * D[kap * nbf + lam]`.
 */
int libaoint_gpu_contract_fock_deriv1_vjp(
    const libaoint_evaluator_t* ev,
    const double* D,
    const double* v_coords,
    double* J_vjp_out,
    double* K_vjp_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Multi-density batched directional 1st nuclear derivative 4-center Fock
 * contraction (VJP, `braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 1`,
 * all 11 two-body operators) contracting `ndens` packed `[nbf, nbf]` host
 * density matrices `D_batch` and `ndens` packed `[3 * natoms]` host
 * nuclear-coordinate vectors `v_coords_batch` into zero-initialized row-major
 * host `J_vjp_batch_out` and/or `K_vjp_batch_out` (`[ndens, nbf, nbf]`).
 */
int libaoint_gpu_contract_fock_deriv1_vjp_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    const double* v_coords_batch,
    double* J_vjp_batch_out,
    double* K_vjp_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* -------------------------------------------------------------------------
 * 2-center & 3-center DF 1st nuclear derivative skeleton contractions
 * (RI-CPHF / RI-CPKS & analytical RI-Hessian)
 * ------------------------------------------------------------------------- */

/* Contract 1st nuclear derivatives of 2-center DF integrals
 * (`braket == LIBAOINT_BRAKET_XS_XS`, `deriv_order == 1`, matching bra and ket
 * auxiliary basis, `natoms = max(0, n_atoms(bra_basis))`, `naux = n_bf(bra_basis)`)
 * on the GPU with length-`naux` auxiliary vector `c_aux` into zero-initialized
 * row-major host `w_aux_deriv_out` of shape `[3 * natoms, naux]`:
 *   `w_aux_deriv_out[x * naux + P] = sum_{Q} (d(P | Q)/dR_x) * c_aux[Q]`.
 */
int libaoint_gpu_contract_2c_deriv1_to_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_2c_deriv1_to_aux`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `w_aux_deriv_out` of shape
 * `[coord_end - coord_begin, naux]`.
 */
int libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Project an `nbf x nbf` row-major orbital density matrix `D` (symmetric or
 * general) onto the auxiliary basis using 1st nuclear derivatives of 3-center
 * DF integrals (`deriv_order == 1`, `braket == LIBAOINT_BRAKET_XS_XX` or
 * `LIBAOINT_BRAKET_XX_XS`, `natoms = max(0, max(obs_natoms, aux_natoms))`) on
 * the GPU into zero-initialized row-major host `v_aux_deriv_out` of shape
 * `[3 * natoms, naux]`:
 *   `v_aux_deriv_out[x * naux + P] = sum_{mu, nu} (d(P | mu nu)/dR_x) * D[mu * nbf + nu]`.
 * Optional `dnorms` (may be NULL) must match the orbital basis.
 */
int libaoint_gpu_contract_3c_deriv1_to_aux(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_3c_deriv1_to_aux`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `v_aux_deriv_out` of shape
 * `[coord_end - coord_begin, naux]`.
 */
int libaoint_gpu_contract_3c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Assemble symmetric `nbf x nbf` 3-center 1st nuclear derivative orbital
 * matrices on the GPU from length-`naux` auxiliary vector `c_aux` using 1st
 * nuclear derivatives of 3-center DF integrals (`deriv_order == 1`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`,
 * `natoms = max(0, max(obs_natoms, aux_natoms))`), writing zero-initialized
 * row-major host `J_3c_deriv_out` of shape `[3 * natoms, nbf, nbf]`:
 *   `J_3c_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{P} c_aux[P] * (d(P | mu nu)/dR_x)`.
 */
int libaoint_gpu_contract_3c_deriv1_from_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_3c_deriv1_from_aux`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `J_3c_deriv_out` of shape
 * `[coord_end - coord_begin, nbf, nbf]`.
 */
int libaoint_gpu_contract_3c_deriv1_from_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * 3-center DF MO-space 1st / 2nd nuclear derivative contractions &
 * 1st nuclear derivative 2-index MO transformations
 * (RI-K / RI-MP2 / double-hybrid DFT / RI-TDDFT / RI-CPHF & RI-Hessian)
 * ------------------------------------------------------------------------- */

/* Contract 1st nuclear derivatives of 3-center DF integrals (`deriv_order == 1`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`,
 * `natoms = max(0, max(obs_natoms, aux_natoms))`) directly on the GPU in
 * bounded VRAM with `nbf x nmo_bra` row-major `C_bra_mo`, `nbf x nmo_ket`
 * row-major `C_ket_mo` (may alias `C_bra_mo`), and row-major `Gamma_mo` of
 * shape `[naux, nmo_bra, nmo_ket]`, writing zero-initialized host `grad_out`
 * (`3 * natoms` elements):
 *   `grad_out[x] = sum_{P, mu, nu} (sum_{p, q} C_bra_mo[mu, p] * Gamma_mo[P, p, q] * C_ket_mo[nu, q]) * (d(P | mu nu)/dR_x)`.
 */
int libaoint_gpu_contract_3c_mo_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Auxiliary-shell-slice partitioned `libaoint_gpu_contract_3c_mo_deriv1` over
 * `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= nshells(aux_basis)`),
 * contracting `Gamma_mo` of shape `[naux_sub, nmo_bra, nmo_ket]` into
 * zero-initialized host `grad_out` (`3 * natoms` elements).
 */
int libaoint_gpu_contract_3c_mo_deriv1_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Contract 2nd nuclear derivatives of 3-center DF integrals (`deriv_order == 2`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`,
 * `natoms = max(0, max(obs_natoms, aux_natoms))`) directly on the GPU in
 * bounded VRAM with `nbf x nmo_bra` row-major `C_bra_mo`, `nbf x nmo_ket`
 * row-major `C_ket_mo` (may alias `C_bra_mo`), and row-major `Gamma_mo` of
 * shape `[naux, nmo_bra, nmo_ket]`, writing zero-initialized symmetric
 * row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements).
 */
int libaoint_gpu_contract_3c_mo_deriv2(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Auxiliary-shell-slice partitioned `libaoint_gpu_contract_3c_mo_deriv2` over
 * `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= nshells(aux_basis)`),
 * contracting `Gamma_mo` of shape `[naux_sub, nmo_bra, nmo_ket]` into
 * zero-initialized symmetric row-major host `hess_out`
 * (`(3 * natoms) x (3 * natoms)` elements).
 */
int libaoint_gpu_contract_3c_mo_deriv2_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Transform both orbital indices of 1st nuclear derivatives of 3-center DF
 * integrals (`deriv_order == 1`, `braket == LIBAOINT_BRAKET_XS_XX` or
 * `LIBAOINT_BRAKET_XX_XS`, `natoms = max(0, max(obs_natoms, aux_natoms))`)
 * directly on the GPU in a single fused pass with `nbf x nmo_bra` row-major
 * `C_bra_mo` and `nbf x nmo_ket` row-major `C_ket_mo` (may alias `C_bra_mo`)
 * into zero-initialized row-major host `B_mo_deriv_out` of shape
 * `[3 * natoms, naux, nmo_bra, nmo_ket]`:
 *   `B_mo_deriv_out[((x * naux + P) * nmo_bra + p) * nmo_ket + q] = sum_{mu, nu} (d(P | mu nu)/dR_x) * C_bra_mo[mu, p] * C_ket_mo[nu, q]`.
 */
int libaoint_gpu_contract_3c_mo_transform_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_3c_mo_transform_deriv1`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `B_mo_deriv_out` of shape
 * `[coord_end - coord_begin, naux, nmo_bra, nmo_ket]`.
 */
int libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * Direct bounded-VRAM RI-K response exchange (`d0`) & 1st nuclear derivative
 * half-transformation / skeleton RI-K exchange matrices (`d1`)
 * (RI-CPHF / RI-CPKS / RI-TDDFT & analytical RI-Hessian)
 * ------------------------------------------------------------------------- */

/* Assemble a general (potentially non-symmetric) `nbf x nbf` row-major bilinear
 * RI-K exchange matrix `K_out` (zero-initialized by this call) directly on the
 * GPU in bounded VRAM given 3-center DF integrals (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XS_XX` or `LIBAOINT_BRAKET_XX_XS`), `naux x naux`
 * row-major `metric_inv_aux`, and `nbf x nmo` row-major `C_left_mo` and
 * `C_right_mo` (`C_right_mo` may alias `C_left_mo`):
 *   `K_out[mu * nbf + nu] = sum_{P, Q, m} B_left[P, mu, m] * metric_inv_aux[P * naux + Q] * B_right[Q, nu, m]`.
 */
int libaoint_gpu_contract_3c_ri_exchange_asymmetric(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_mo,
    size_t nmo,
    double* K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Batched bilinear asymmetric / transition-density RI-K exchange matrix
 * assembly (`deriv_order == 0`, `braket == LIBAOINT_BRAKET_XS_XX` or
 * `LIBAOINT_BRAKET_XX_XS`), evaluating `nvecs` general `nbf x nbf` row-major
 * exchange matrices `K_batch_out` of shape `[nvecs, nbf, nbf]` (zero-initialized
 * by this call) for `nvecs` packed right-hand factor matrices `C_right_batch`
 * of shape `[nvecs, nbf, nmo]` sharing a common `nbf x nmo` left-hand factor
 * `C_left_mo`.
 */
int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    size_t nmo,
    size_t nvecs,
    const double* C_right_batch,
    double* K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Half-transform 1st nuclear derivatives of 3-center DF integrals
 * (`deriv_order == 1`, `braket == LIBAOINT_BRAKET_XS_XX` or
 * `LIBAOINT_BRAKET_XX_XS`, `natoms = max(0, max(obs_natoms, aux_natoms))`)
 * directly on the GPU in a single pass with `nbf x nmo` row-major `C_mo`,
 * writing zero-initialized row-major host `B_half_deriv_out` of shape
 * `[3 * natoms, naux, nbf, nmo]`:
 *   `B_half_deriv_out[((x * naux + P) * nbf + mu) * nmo + m] = sum_{sigma} (d(P | mu sigma)/dR_x) * C_mo[sigma * nmo + m]`.
 */
int libaoint_gpu_contract_3c_half_transform_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_mo,
    size_t nmo,
    double* B_half_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_3c_half_transform_deriv1`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `B_half_deriv_out` of shape
 * `[coord_end - coord_begin, naux, nbf, nmo]`.
 */
int libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* C_mo,
    size_t nmo,
    double* B_half_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Assemble 1st nuclear derivative RI-K skeleton exchange AO matrices directly
 * on the GPU in bounded VRAM without materializing 4D `[3 * natoms, naux, nbf, nmo]`
 * tensors, given 3-center `d0` evaluator `ev_3c_d0`, 3-center `d1` evaluator
 * `ev_3c_d1` on the same `(aux_basis, obs_basis)`, optional 2-center `d1`
 * evaluator `ev_2c_d1` (`LIBAOINT_BRAKET_XS_XS`, may be NULL to omit the
 * 2-center metric derivative term), `naux x naux` row-major `metric_inv_aux`,
 * and `nbf x nmo` row-major `C_mo`, writing zero-initialized row-major host
 * `K_deriv_out` of shape `[3 * natoms, nbf, nbf]`.
 */
int libaoint_gpu_contract_3c_ri_exchange_deriv1(
    const libaoint_evaluator_t* ev_3c_d0,
    const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Nuclear-coordinate-slice partitioned `libaoint_gpu_contract_3c_ri_exchange_deriv1`
 * over `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
 * writing zero-initialized row-major host `K_deriv_out` of shape
 * `[coord_end - coord_begin, nbf, nbf]`.
 */
int libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
    const libaoint_evaluator_t* ev_3c_d0,
    const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1,
    size_t coord_begin,
    size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * 4-center non-RI AO -> MO 2-index half-transformation & 4-index full MO
 * integral transformation (`O(N^5)` bounded-VRAM Yoshimine pipeline for exact
 * MP2 / double-hybrid DFT / CCSD / CASSCF)
 * ------------------------------------------------------------------------- */

/* Half-transform the two ket indices of 4-center two-electron integrals
 * (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 0`, matching `bra_basis`
 * and `ket_basis`, `nbf = n_bf(bra_basis)`) directly on the GPU in bounded VRAM
 * with `nbf x nmo_ket1` row-major `C_ket1_mo` and `nbf x nmo_ket2` row-major
 * `C_ket2_mo` (`C_ket2_mo` may alias `C_ket1_mo`), writing zero-initialized
 * row-major host `half_out` of shape `[nbf, nbf, nmo_ket1, nmo_ket2]`:
 *   `half_out[((mu * nbf + nu) * nmo_ket1 + r) * nmo_ket2 + s] = sum_{kap, lam} (mu nu | kap lam) * C_ket1_mo[kap, r] * C_ket2_mo[lam, s]`.
 */
int libaoint_gpu_contract_4c_half_transform(
    const libaoint_evaluator_t* ev,
    const double* C_ket1_mo,
    size_t nmo_ket1,
    const double* C_ket2_mo,
    size_t nmo_ket2,
    double* half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Bra-shell-slice partitioned `libaoint_gpu_contract_4c_half_transform` over
 * `[bra_sh_begin, bra_sh_end)` (`0 <= bra_sh_begin <= bra_sh_end <= nshells(bra_basis)`),
 * writing zero-initialized row-major host `half_out` of shape
 * `[nbf_bra_sub, nbf, nmo_ket1, nmo_ket2]`.
 */
int libaoint_gpu_contract_4c_half_transform_bra_shell_range(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    size_t nmo_ket1,
    const double* C_ket2_mo,
    size_t nmo_ket2,
    double* half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Transform all four indices of 4-center two-electron integrals
 * (`braket == LIBAOINT_BRAKET_XX_XX`, `deriv_order == 0`, matching `bra_basis`
 * and `ket_basis`, `nbf = n_bf(bra_basis)`) directly on the GPU in `O(N^5)`
 * operations and bounded VRAM given row-major `C1_mo [nbf, nmo_1]`,
 * `C2_mo [nbf, nmo_2]`, `C3_mo [nbf, nmo_3]`, and `C4_mo [nbf, nmo_4]` (any
 * subset of `C1_mo..C4_mo` may alias one another), writing zero-initialized
 * row-major host `eri_mo_out` of shape `[nmo_1, nmo_2, nmo_3, nmo_4]`:
 *   `eri_mo_out[((p * nmo_2 + q) * nmo_3 + r) * nmo_4 + s] = sum_{mu, nu, kap, lam} C1_mo[mu, p] * C2_mo[nu, q] * (mu nu | kap lam) * C3_mo[kap, r] * C4_mo[lam, s]`.
 */
int libaoint_gpu_contract_4c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C1_mo,
    size_t nmo_1,
    const double* C2_mo,
    size_t nmo_2,
    const double* C3_mo,
    size_t nmo_3,
    const double* C4_mo,
    size_t nmo_4,
    double* eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* First-MO-index range-partitioned `libaoint_gpu_contract_4c_mo_transform` over
 * `[p_begin, p_end)` (`0 <= p_begin <= p_end <= nmo_1`), writing zero-initialized
 * row-major host `eri_mo_out` of shape `[p_end - p_begin, nmo_2, nmo_3, nmo_4]`.
 */
int libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
    const libaoint_evaluator_t* ev,
    size_t p_begin,
    size_t p_end,
    const double* C1_mo,
    size_t nmo_1,
    const double* C2_mo,
    size_t nmo_2,
    const double* C3_mo,
    size_t nmo_3,
    const double* C4_mo,
    size_t nmo_4,
    double* eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* -------------------------------------------------------------------------
 * GPU Cauchy-Schwarz diagonal self-bound construction (host output)
 * ------------------------------------------------------------------------- */

/* Evaluate `N * (N + 1) / 2` (`N = nshells(bra_basis)`) canonical triangular
 * (`i * (i + 1) / 2 + j`, `0 <= j <= i < N`) unprescaled diagonal Cauchy-Schwarz
 * shell-pair self-bounds `upper_sqrt(max_{mu in i, nu in j} |(mu nu | mu nu)|)`
 * on the GPU (`braket == LIBAOINT_BRAKET_XX_XX`, matching `bra_basis` and
 * `ket_basis`, any definite-sign two-body operator, `l <= 6`), writing host
 * `pair_norms_out`.
 */
int libaoint_gpu_compute_pair_schwarz_norms(
    const libaoint_evaluator_t* ev,
    double* pair_norms_out,
    libaoint_gpu_workspace_t* ws);

/* Evaluate `naux_shells` unprescaled diagonal 2-center auxiliary Cauchy-Schwarz
 * shell self-bounds `upper_sqrt(max_{P_a in P} |(P_a | P_a)|)` on the GPU
 * (`braket` in {LIBAOINT_BRAKET_XS_XS, LIBAOINT_BRAKET_XS_XX,
 * LIBAOINT_BRAKET_XX_XS}, any definite-sign two-body operator, `l <= 7`),
 * writing host `aux_norms_out`.
 */
int libaoint_gpu_compute_aux_schwarz_norms(
    const libaoint_evaluator_t* ev,
    double* aux_norms_out,
    libaoint_gpu_workspace_t* ws);

/* -------------------------------------------------------------------------
 * Zero-copy device-resident pointer API (`*_device`)
 * All pointer parameters prefixed with `d_` MUST reside on the CUDA device
 * associated with `ws` (or CUDA managed / unified memory accessible there).
 * ------------------------------------------------------------------------- */

/* Device-resident `libaoint_gpu_evaluator_compute_matrix` (`deriv_order == 0`,
 * `braket` in {LIBAOINT_BRAKET_X_X, LIBAOINT_BRAKET_XS_XS}, all 22 one- and
 * two-body operators).
 */
int libaoint_gpu_evaluator_compute_matrix_device(
    const libaoint_evaluator_t* ev,
    double* d_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_evaluator_compute1e_block`
 * (`braket == LIBAOINT_BRAKET_X_X`, all 11 one-body operators, `deriv_order`
 * in {0, 1, 2}, single or dual basis).
 */
int libaoint_gpu_evaluator_compute1e_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_evaluator_compute2c_block`
 * (`braket == LIBAOINT_BRAKET_XS_XS`, all 11 two-body operators, `deriv_order`
 * in {0, 1, 2}).
 */
int libaoint_gpu_evaluator_compute2c_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_evaluator_compute3c_block`
 * (`braket` in {LIBAOINT_BRAKET_XS_XX, LIBAOINT_BRAKET_XX_XS}, all 11 two-body
 * operators, `deriv_order` in {0, 1, 2}).
 */
int libaoint_gpu_evaluator_compute3c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_evaluator_compute4c_block`
 * (`braket == LIBAOINT_BRAKET_XX_XX`, all 11 two-body operators, `deriv_order`
 * in {0, 1, 2}).
 */
int libaoint_gpu_evaluator_compute4c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_fock` (`deriv_order == 0`,
 * `braket == LIBAOINT_BRAKET_XX_XX`, all 11 two-body operators).
 */
int libaoint_gpu_contract_fock_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_J_out,
    double* d_K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Device-resident `libaoint_gpu_contract_fock_batch` (`[ndens, nbf, nbf]`). */
int libaoint_gpu_contract_fock_batch_device(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* d_D_batch,
    double* d_J_batch_out,
    double* d_K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Device-resident `libaoint_gpu_contract_2body_deriv1` (`3 * natoms` doubles). */
int libaoint_gpu_contract_2body_deriv1_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Device-resident `libaoint_gpu_contract_2body_deriv2`
 * (`(3 * natoms) x (3 * natoms)` doubles).
 */
int libaoint_gpu_contract_2body_deriv2_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Device-resident `libaoint_gpu_contract_3c_to_aux` (`naux` doubles). */
int libaoint_gpu_contract_3c_to_aux_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_v_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Device-resident `libaoint_gpu_contract_3c_to_aux_batch` (`[ndens, naux]`). */
int libaoint_gpu_contract_3c_to_aux_batch_device(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* d_D_batch,
    double* d_v_aux_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Device-resident `libaoint_gpu_contract_3c_from_aux` (`nbf x nbf`). */
int libaoint_gpu_contract_3c_from_aux_device(
    const libaoint_evaluator_t* ev,
    const double* d_c_aux,
    double* d_J_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_3c_from_aux_batch` (`[nvecs, nbf, nbf]`). */
int libaoint_gpu_contract_3c_from_aux_batch_device(
    const libaoint_evaluator_t* ev,
    size_t nvecs,
    const double* d_c_aux_batch,
    double* d_J_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_3c_half_transform` (`[naux, nbf, nmo]`). */
int libaoint_gpu_contract_3c_half_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_mo,
    size_t nmo,
    double* d_B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_3c_mo_transform`
 * (`[naux, nmo_bra, nmo_ket]`).
 */
int libaoint_gpu_contract_3c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_bra_mo,
    size_t nmo_bra,
    const double* d_C_ket_mo,
    size_t nmo_ket,
    double* d_B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_3c_ri_exchange` (`nbf x nbf`). */
int libaoint_gpu_contract_3c_ri_exchange_device(
    const libaoint_evaluator_t* ev,
    const double* d_metric_inv_aux,
    const double* d_C_mo,
    size_t nmo,
    double* d_K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch`
 * (`[nvecs, nbf, nbf]`).
 */
int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device(
    const libaoint_evaluator_t* ev,
    const double* d_metric_inv_aux,
    const double* d_C_left_mo,
    size_t nmo,
    size_t nvecs,
    const double* d_C_right_batch,
    double* d_K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_4c_half_transform`
 * (`[nbf, nbf, nmo_ket1, nmo_ket2]`).
 */
int libaoint_gpu_contract_4c_half_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_ket1_mo,
    size_t nmo_ket1,
    const double* d_C_ket2_mo,
    size_t nmo_ket2,
    double* d_half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_contract_4c_mo_transform`
 * (`[nmo_1, nmo_2, nmo_3, nmo_4]`).
 */
int libaoint_gpu_contract_4c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C1_mo,
    size_t nmo_1,
    const double* d_C2_mo,
    size_t nmo_2,
    const double* d_C3_mo,
    size_t nmo_3,
    const double* d_C4_mo,
    size_t nmo_4,
    double* d_eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff);

/* Device-resident `libaoint_gpu_compute_pair_schwarz_norms` (`N*(N+1)/2`). */
int libaoint_gpu_compute_pair_schwarz_norms_device(
    const libaoint_evaluator_t* ev,
    double* d_pair_norms_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_compute_aux_schwarz_norms` (`naux_shells`). */
int libaoint_gpu_compute_aux_schwarz_norms_device(
    const libaoint_evaluator_t* ev,
    double* d_aux_norms_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_contract_fock_deriv1_vjp` (`nbf x nbf`). */
int libaoint_gpu_contract_fock_deriv1_vjp_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    const double* d_v_coords,
    double* d_J_vjp_out,
    double* d_K_vjp_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms);

/* Device-resident `libaoint_gpu_contract_fock_deriv1_vjp_batch`
 * (`[ndens, nbf, nbf]`).
 */
int libaoint_gpu_contract_fock_deriv1_vjp_batch_device(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* d_D_batch,
    const double* d_v_coords_batch,
    double* d_J_vjp_batch_out,
    double* d_K_vjp_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope);

/* Device-resident `libaoint_gpu_contract_1body_deriv1` (`3 * natoms` doubles;
 * `charge_atoms` is an optional host mapping array of length `ncharge_atoms`).
 */
int libaoint_gpu_contract_1body_deriv1_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_grad_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Device-resident `libaoint_gpu_contract_1body_deriv2`
 * (`(3 * natoms) x (3 * natoms)` doubles; `charge_atoms` is an optional host
 * mapping array of length `ncharge_atoms`).
 */
int libaoint_gpu_contract_1body_deriv2_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_hess_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Device-resident `libaoint_gpu_compute_1body_deriv1_matrices`
 * (`[3 * natoms, ncomp, nbf, nbf]`; `charge_atoms` is an optional host mapping
 * array of length `ncharge_atoms`).
 */
int libaoint_gpu_compute_1body_deriv1_matrices_device(
    const libaoint_evaluator_t* ev,
    double* d_deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Device-resident `libaoint_gpu_compute_1body_deriv1_matrices_coord_range`
 * (`[coord_end - coord_begin, ncomp, nbf, nbf]`).
 */
int libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    double* d_deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms);

/* Device-resident `libaoint_gpu_contract_grid_potential_to_grids`
 * (`d_grids_xyz` holds `3 * ngrids` device doubles; `d_out` holds
 * `{1, 3, 6} * ngrids` device doubles for `deriv_order` in `{0, 1, 2}`).
 */
int libaoint_gpu_contract_grid_potential_to_grids_device(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* d_D,
    size_t ngrids,
    const double* d_grids_xyz,
    double* d_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_contract_grid_potential_from_grids`
 * (`deriv_order == 0`; `d_V_out` holds `nbf x nbf` symmetric device doubles).
 */
int libaoint_gpu_contract_grid_potential_from_grids_device(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    size_t ngrids,
    const double* d_grids_xyz,
    const double* d_weights,
    double* d_V_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_contract_grid_potential_deriv1`
 * (`deriv_order == 1`; `d_grad_atoms_out` (`3 * natoms`) and/or
 * `d_grad_grids_out` (`3 * ngrids`) may be NULL).
 */
int libaoint_gpu_contract_grid_potential_deriv1_device(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* d_D,
    size_t ngrids,
    const double* d_grids_xyz,
    const double* d_weights,
    double* d_grad_atoms_out,
    double* d_grad_grids_out,
    libaoint_gpu_workspace_t* ws);

/* Device-resident `libaoint_gpu_contract_grid_potential_deriv2`
 * (`deriv_order == 2`; `d_hess_atoms_out` (`(3*natoms)^2`),
 * `d_hess_grids_diag_out` (`6 * ngrids`), and `d_hess_atom_grid_out`
 * (`(3*natoms) x (3*ngrids)`) may individually be NULL).
 */
int libaoint_gpu_contract_grid_potential_deriv2_device(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* d_D,
    size_t ngrids,
    const double* d_grids_xyz,
    const double* d_weights,
    double* d_hess_atoms_out,
    double* d_hess_grids_diag_out,
    double* d_hess_atom_grid_out,
    libaoint_gpu_workspace_t* ws);

/* -------------------------------------------------------------------------
 * Unified Descriptor-Based GPU Contraction API (`*_ex`)
 * Unifies host / zero-copy device pointers, single / batch vectors,
 * full-domain / canonical bra-pair subranges, and d1 / d2 energy derivatives.
 * ------------------------------------------------------------------------- */

/* Memory space of input/output tensor pointers (matches libaoint::gpu::MemorySpace). */
typedef enum libaoint_gpu_memory_space {
    LIBAOINT_GPU_MEM_HOST = 0,
    LIBAOINT_GPU_MEM_DEVICE = 1
} libaoint_gpu_memory_space_t;

/* Optional half-open index subrange `[begin, end)` when `is_subrange != 0`,
 * or full canonical domain when `is_subrange == 0` (zero-initialized default).
 */
typedef struct libaoint_gpu_index_range {
    size_t begin;
    size_t end;
    int is_subrange;
} libaoint_gpu_index_range_t;

/* Descriptor for `libaoint_gpu_contract_fock_ex`.
 * Pass `desc == NULL` for defaults (`LIBAOINT_GPU_MEM_HOST`, full range,
 * `ndens = 1`, `cutoff = -1.0`, `dnorms = NULL`).
 */
typedef struct libaoint_gpu_fock_desc {
    int memory_space;
    libaoint_gpu_index_range_t bra_pair_range;
    size_t ndens;
    double cutoff;
    const libaoint_shell_block_norms_t* dnorms;
} libaoint_gpu_fock_desc_t;

/* Descriptor for `libaoint_gpu_contract_2body_deriv_ex` (`deriv_order` 1 or 2)
 * and `libaoint_gpu_contract_2body_deriv_uhf_ex` (spin-resolved UHF / UKS).
 * Pass `desc == NULL` for defaults (`LIBAOINT_GPU_MEM_HOST`, full range,
 * `j_scale = 1.0`, `k_scale = 0.0` for closed-shell or `1.0` for UHF,
 * `cutoff = -1.0`, `dnorms = NULL`, `dnorms_beta = NULL`).
 */
typedef struct libaoint_gpu_deriv_desc {
    int memory_space;
    libaoint_gpu_index_range_t bra_pair_range;
    double j_scale;
    double k_scale;
    double cutoff;
    const libaoint_shell_block_norms_t* dnorms;
    const libaoint_shell_block_norms_t* dnorms_beta;
} libaoint_gpu_deriv_desc_t;

/* Descriptor for `libaoint_gpu_contract_3c_to_aux_ex` and
 * `libaoint_gpu_contract_3c_from_aux_ex`.
 * Pass `desc == NULL` for defaults (`LIBAOINT_GPU_MEM_HOST`, `nvecs = 1`,
 * `cutoff = -1.0`, `dnorms = NULL`).
 */
typedef struct libaoint_gpu_df_aux_desc {
    int memory_space;
    size_t nvecs;
    double cutoff;
    const libaoint_shell_block_norms_t* dnorms;
} libaoint_gpu_df_aux_desc_t;

/* Descriptor for `libaoint_gpu_contract_3c_ri_exchange_ex`.
 * Pass `desc == NULL` for defaults (`LIBAOINT_GPU_MEM_HOST`, `nvecs = 1`,
 * `cutoff = -1.0`).
 */
typedef struct libaoint_gpu_ri_exchange_desc {
    int memory_space;
    size_t nvecs;
    double cutoff;
} libaoint_gpu_ri_exchange_desc_t;

/* Unified 4-center Fock contraction (`deriv_order == 0`, `LIBAOINT_BRAKET_XX_XX`,
 * single or `desc->ndens` batch, full or `desc->bra_pair_range`, host or device).
 */
int libaoint_gpu_contract_fock_ex(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J,
    double* K,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_fock_desc_t* desc);

/* Unified 4-center closed-shell / general nuclear derivative contraction
 * (`deriv_order == 1` -> `3 * natoms` gradient; `deriv_order == 2` ->
 * `(3 * natoms)^2` Hessian; full or `desc->bra_pair_range`, host or device).
 */
int libaoint_gpu_contract_2body_deriv_ex(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* deriv_out,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_deriv_desc_t* desc);

/* Unified 4-center open-shell UHF / UKS nuclear derivative contraction
 * (`deriv_order == 1` or `2`, full or `desc->bra_pair_range`, host or device).
 */
int libaoint_gpu_contract_2body_deriv_uhf_ex(
    const libaoint_evaluator_t* ev,
    const double* D_alpha,
    const double* D_beta,
    double* deriv_out,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_deriv_desc_t* desc);

/* Unified 3-center DF auxiliary projection (`[nvecs, nbf, nbf]` -> `[nvecs, naux]`,
 * host or device).
 */
int libaoint_gpu_contract_3c_to_aux_ex(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* v_aux_out,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_df_aux_desc_t* desc);

/* Unified 3-center DF Coulomb matrix assembly (`[nvecs, naux]` -> `[nvecs, nbf, nbf]`,
 * host or device).
 */
int libaoint_gpu_contract_3c_from_aux_ex(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* J_out,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_df_aux_desc_t* desc);

/* Unified 3-center RI-K orbital exchange assembly (`C_right_batch == NULL` with
 * `nvecs == 1` runs symmetric single-set RI-K; non-NULL runs general asymmetric
 * or batched `[nvecs, nbf, nmo]` response RI-K, host or device).
 */
int libaoint_gpu_contract_3c_ri_exchange_ex(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_batch,
    size_t nmo,
    double* K_batch_out,
    libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_ri_exchange_desc_t* desc);

#ifdef __cplusplus
}
#endif

#endif /* LIBAOINT_GPU_C_API_H */
