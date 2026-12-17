/* SPDX-License-Identifier: Apache-2.0
 *
 * Strict ISO C99 end-to-end test suite for the CUDA GPU C ABI
 * (<libaoint/gpu/c_api.h>):
 *   1. Runtime device queries, thread-local `libaoint_gpu_last_error()`,
 *      workspace lifecycle, caller-owned stream wrapping, and fallback policy
 *   2. Arbitrary-grid 1-electron electrostatic potential (`d0..d2`, RSH,
 *      shell-pair / single-basis / dual-basis overloads) vs CPU C API
 *   3. 3-center 1-electron overlap block evaluation (`d0..d2`, single-basis
 *      and 3-basis overloads) vs CPU C API
 *   4. Whole-matrix and shell-slice block Evaluator drivers (1-electron
 *      overlap, Gaussian-charge nuclear, sphemultipole, opVop; 2c DF xs_xs;
 *      3c DF xs_xx `d0..d2`) vs CPU C API
 *   5. Reusable `libaoint_shell_block_norms_t` and 4-center 2-electron direct
 *      contractions (`J`/`K` Fock `d0`, gradient `d1`, Hessian `d2`, full and
 *      2-shard `*_range` multi-stream sums) vs CPU C API
 *   6. `LIBAOINT_GPU_ERR_UNSUPPORTED` (`8`) under `LIBAOINT_GPU_FALLBACK_ERROR`
 *      and transparent CPU fallback under `LIBAOINT_GPU_FALLBACK_CPU`.
 */

#include <libaoint/gpu/c_api.h>

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failed = 0;

static void expect(int ok, const char* msg)
{
    if (!ok) {
        printf("FAIL: %s (gpu_err='%s', cpu_err='%s')\n",
               msg, libaoint_gpu_last_error(), libaoint_last_error());
        ++g_failed;
    }
}

static int arrays_close(
    const double* got,
    const double* ref,
    size_t n,
    double atol,
    double rtol,
    const char* label)
{
    size_t idx;
    double max_err = 0.0;
    size_t worst = 0;
    for (idx = 0; idx < n; ++idx) {
        const double diff = fabs(got[idx] - ref[idx]);
        const double tol = atol + rtol * fabs(ref[idx]);
        if (!(diff <= tol)) {
            if (diff > max_err) {
                max_err = diff;
                worst = idx;
            }
        }
    }
    if (max_err > 0.0) {
        printf("FAIL: %s mismatch at [%lu]: got=%.15e ref=%.15e diff=%.3e\n",
               label, (unsigned long)worst, got[worst], ref[worst], max_err);
        ++g_failed;
        return 0;
    }
    return 1;
}

static void test_workspace_and_errors(void)
{
    libaoint_gpu_workspace_t* gws = NULL;
    libaoint_gpu_workspace_t* gws_borrowed = NULL;
    libaoint_gpu_workspace_t* gws_default = NULL;
    int dev_id = -1;
    int pol = -1;
    void* owned_stream = NULL;
    void* borrowed_stream = NULL;

    expect(LIBAOINT_GPU_ERR_UNSUPPORTED == 8 &&
           LIBAOINT_GPU_FALLBACK_ERROR == 0 &&
           LIBAOINT_GPU_FALLBACK_CPU == 1,
           "GPU C ABI enum constants");

    expect(libaoint_gpu_workspace_create(-1, LIBAOINT_GPU_FALLBACK_ERROR) == NULL &&
           libaoint_gpu_last_error()[0] != '\0',
           "reject negative device_id");
    expect(libaoint_gpu_workspace_create(
               libaoint_gpu_device_count(), LIBAOINT_GPU_FALLBACK_ERROR) == NULL &&
           libaoint_gpu_last_error()[0] != '\0',
           "reject out-of-range device_id");
    expect(libaoint_gpu_workspace_create(0, 99) == NULL &&
           libaoint_gpu_last_error()[0] != '\0',
           "reject invalid fallback_policy in workspace_create");

    gws = libaoint_gpu_workspace_create(0, LIBAOINT_GPU_FALLBACK_ERROR);
    expect(gws != NULL && libaoint_gpu_last_error()[0] == '\0',
           "create GPU workspace on device 0");
    if (!gws) return;

    expect(libaoint_gpu_workspace_device_id(NULL, &dev_id) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_device_id(gws, NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_cuda_stream(NULL, &owned_stream) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_cuda_stream(gws, NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_fallback_policy(NULL, &pol) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_fallback_policy(gws, NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_set_fallback_policy(NULL, 0) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_synchronize(NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_release(NULL) == LIBAOINT_ERR_INVALID_ARG,
           "null argument validation on workspace accessors");

    expect(libaoint_gpu_workspace_device_id(gws, &dev_id) == LIBAOINT_OK && dev_id == 0,
           "workspace_device_id == 0");
    expect(libaoint_gpu_workspace_cuda_stream(gws, &owned_stream) == LIBAOINT_OK,
           "workspace_cuda_stream query");
    expect(libaoint_gpu_workspace_fallback_policy(gws, &pol) == LIBAOINT_OK &&
           pol == LIBAOINT_GPU_FALLBACK_ERROR,
           "initial workspace fallback_policy == ERROR");
    expect(libaoint_gpu_workspace_set_fallback_policy(gws, 42) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_last_error()[0] != '\0',
           "reject invalid fallback_policy in set_fallback_policy");
    expect(libaoint_gpu_workspace_set_fallback_policy(
               gws, LIBAOINT_GPU_FALLBACK_CPU) == LIBAOINT_OK &&
           libaoint_gpu_workspace_fallback_policy(gws, &pol) == LIBAOINT_OK &&
           pol == LIBAOINT_GPU_FALLBACK_CPU,
           "switch workspace fallback_policy to CPU");

    /* Wrap the caller-owned stream from `gws` as well as NULL (default stream) */
    gws_borrowed = libaoint_gpu_workspace_create_with_stream(
        0, owned_stream, LIBAOINT_GPU_FALLBACK_CPU);
    expect(gws_borrowed != NULL &&
           libaoint_gpu_workspace_cuda_stream(gws_borrowed, &borrowed_stream) == LIBAOINT_OK &&
           borrowed_stream == owned_stream &&
           libaoint_gpu_workspace_synchronize(gws_borrowed) == LIBAOINT_OK &&
           libaoint_gpu_workspace_release(gws_borrowed) == LIBAOINT_OK,
           "workspace_create_with_stream borrows stream and syncs/releases cleanly");
    libaoint_gpu_workspace_destroy(gws_borrowed);

    gws_default = libaoint_gpu_workspace_create_with_stream(
        0, NULL, LIBAOINT_GPU_FALLBACK_ERROR);
    borrowed_stream = (void*)&dev_id;
    expect(gws_default != NULL &&
           libaoint_gpu_workspace_cuda_stream(gws_default, &borrowed_stream) == LIBAOINT_OK &&
           borrowed_stream == NULL &&
           libaoint_gpu_workspace_synchronize(gws_default) == LIBAOINT_OK,
           "workspace_create_with_stream(NULL) binds default stream");
    libaoint_gpu_workspace_destroy(gws_default);

    expect(libaoint_gpu_workspace_synchronize(gws) == LIBAOINT_OK &&
           libaoint_gpu_workspace_release(gws) == LIBAOINT_OK,
           "workspace synchronize and release");
    libaoint_gpu_workspace_destroy(gws);
    libaoint_gpu_workspace_destroy(NULL);
}

static void test_grid_and_overlap3c(
    libaoint_gpu_workspace_t* gws,
    const libaoint_shell_t* const* obs_shells,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const double grids[12] = {
        0.15, -0.25, 0.40,
       -0.60,  0.30, 0.10,
        0.85,  0.55, -0.35,
        0.00,  0.00, 0.00
    };
    const size_t ngrids = 4;
    int deriv;

    /* 1. Grid electrostatic potential across d0, d1, d2 */
    for (deriv = 0; deriv <= 2; ++deriv) {
        libaoint_grid_engine_t* geng = libaoint_grid_engine_create(2, deriv);
        size_t nsets = 0;
        const size_t n1 = libaoint_shell_size(obs_shells[1]); /* p: 3 */
        const size_t n2 = libaoint_shell_size(obs_shells[2]); /* pure d: 5 */
        size_t total = 0;
        double* ref = NULL;
        double* got_pair = NULL;
        double* got_basis = NULL;
        double* got_dual = NULL;

        expect(geng != NULL, "create grid_engine");
        expect(libaoint_grid_engine_set_attenuation(geng, 0.35, 0.65, 0.50) == LIBAOINT_OK &&
               libaoint_grid_engine_prescale_by(geng, 1.25) == LIBAOINT_OK &&
               libaoint_grid_engine_nderiv_sets(geng, &nsets) == LIBAOINT_OK,
               "configure grid_engine RSH attenuation and prescale");

        total = nsets * ngrids * n1 * n2;
        ref = (double*)calloc(total, sizeof(double));
        got_pair = (double*)calloc(total, sizeof(double));
        got_basis = (double*)calloc(total, sizeof(double));
        got_dual = (double*)calloc(total, sizeof(double));

        expect(libaoint_grid_engine_compute(
                   geng, obs_shells[1], obs_shells[2], ngrids, grids, ref) == LIBAOINT_OK,
               "CPU grid_engine_compute reference");
        expect(libaoint_gpu_grid_engine_compute(
                   geng, obs_shells[1], obs_shells[2], ngrids, grids, got_pair, gws) == LIBAOINT_OK,
               "GPU grid_engine_compute shell-pair overload");
        expect(libaoint_gpu_grid_engine_compute_basis(
                   geng, obs_basis, 1, 2, ngrids, grids, got_basis, gws) == LIBAOINT_OK,
               "GPU grid_engine_compute_basis overload");
        expect(libaoint_gpu_grid_engine_compute_dual_basis(
                   geng, obs_basis, 1, NULL, 2, ngrids, grids, got_dual, gws) == LIBAOINT_OK,
               "GPU grid_engine_compute_dual_basis (NULL ket alias)");

        arrays_close(got_pair, ref, total, 1e-13, 1e-12, "GPU grid shell-pair vs CPU");
        arrays_close(got_basis, ref, total, 1e-13, 1e-12, "GPU grid basis vs CPU");
        arrays_close(got_dual, ref, total, 1e-13, 1e-12, "GPU grid dual_basis(NULL) vs CPU");

        if (deriv == 1) {
            /* Dual-basis with two distinct basis handles (obs shell 1 x aux shell 1) */
            const size_t n_aux1 = libaoint_basis_shell_size(aux_basis, 1);
            const size_t dual_tot = nsets * ngrids * n1 * n_aux1;
            const double alpha_aux_d[1] = {0.95};
            const double coeff_aux_d[1] = {1.0};
            const double o_aux_d[3] = {0.5, -0.2, 0.3};
            libaoint_shell_t* aux_d_sh =
                libaoint_shell_create(2, 1, 1, alpha_aux_d, coeff_aux_d, o_aux_d, 1);
            double* ref_d = (double*)calloc(dual_tot, sizeof(double));
            double* got_d = (double*)calloc(dual_tot, sizeof(double));
            expect(libaoint_grid_engine_compute(
                       geng, obs_shells[1], aux_d_sh, ngrids, grids, ref_d) == LIBAOINT_OK &&
                   libaoint_gpu_grid_engine_compute_dual_basis(
                       geng, obs_basis, 1, aux_basis, 1, ngrids, grids, got_d, gws) == LIBAOINT_OK,
                   "GPU grid_engine_compute_dual_basis (obs x aux)");
            arrays_close(got_d, ref_d, dual_tot, 1e-13, 1e-12, "GPU grid obs x aux vs CPU");
            free(ref_d);
            free(got_d);
            libaoint_shell_destroy(aux_d_sh);

            expect(libaoint_gpu_grid_engine_compute(
                       geng, obs_shells[1], obs_shells[2], 2, NULL, got_pair, gws) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "GPU grid rejects NULL grids_xyz when ngrids > 0");
        }

        free(ref);
        free(got_pair);
        free(got_basis);
        free(got_dual);
        libaoint_grid_engine_destroy(geng);
    }

    /* lmax_exceeded check on grid engine (max_l=1 with d-shell) */
    {
        libaoint_grid_engine_t* geng_lo = libaoint_grid_engine_create(1, 0);
        double tmp[15];
        expect(libaoint_gpu_grid_engine_compute_basis(
                   geng_lo, obs_basis, 0, 2, 1, grids, tmp, gws) == LIBAOINT_ERR_LMAX &&
               libaoint_gpu_last_error()[0] != '\0',
               "GPU grid_engine maps lmax_exceeded to LIBAOINT_ERR_LMAX");
        libaoint_grid_engine_destroy(geng_lo);
    }

    /* 2. 3-center 1-electron overlap block across d0, d1, d2 */
    for (deriv = 0; deriv <= 2; ++deriv) {
        libaoint_overlap3c_engine_t* oeng = libaoint_overlap3c_engine_create(2, deriv);
        size_t nsets = 0;
        size_t n1 = 0, n2 = 0, n3 = 0;
        size_t block_stride = 0, total = 0;
        double* got_single = NULL;
        double* got_multi = NULL;
        double* sh_buf = NULL;
        int s1, s2, s3;
        size_t off1;

        expect(oeng != NULL &&
               libaoint_overlap3c_engine_prescale_by(oeng, 0.85) == LIBAOINT_OK &&
               libaoint_overlap3c_engine_nderiv_sets(oeng, &nsets) == LIBAOINT_OK,
               "create and configure overlap3c_engine");
        expect(libaoint_basis_shell_range_nbf(obs_basis, 0, 3, &n1) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 1, 3, &n2) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 0, 2, &n3) == LIBAOINT_OK,
               "query shell_range_nbf for overlap3c slices");

        block_stride = n1 * n2 * n3;
        total = nsets * block_stride;
        got_single = (double*)calloc(total, sizeof(double));
        got_multi = (double*)calloc(total, sizeof(double));
        sh_buf = (double*)calloc(nsets * 5 * 5 * 5, sizeof(double));

        expect(libaoint_gpu_overlap3c_compute_block(
                   oeng, obs_basis, 0, 3, 1, 3, 0, 2, got_single, gws) == LIBAOINT_OK,
               "GPU overlap3c_compute_block");
        expect(libaoint_gpu_overlap3c_compute_block_multi(
                   oeng, obs_basis, 0, 3, obs_basis, 1, 3, obs_basis, 0, 2, got_multi, gws) ==
                   LIBAOINT_OK,
               "GPU overlap3c_compute_block_multi");
        arrays_close(got_single, got_multi, total, 1e-14, 1e-13,
                     "GPU overlap3c single vs multi");

        off1 = 0;
        for (s1 = 0; s1 < 3; ++s1) {
            const size_t sz1 = libaoint_shell_size(obs_shells[s1]);
            size_t off2 = 0;
            for (s2 = 1; s2 < 3; ++s2) {
                const size_t sz2 = libaoint_shell_size(obs_shells[s2]);
                size_t off3 = 0;
                for (s3 = 0; s3 < 2; ++s3) {
                    const size_t sz3 = libaoint_shell_size(obs_shells[s3]);
                    size_t d, i1, i2, i3;
                    expect(libaoint_overlap3c_engine_compute(
                               oeng, obs_shells[s1], obs_shells[s2], obs_shells[s3], sh_buf) ==
                               LIBAOINT_OK,
                           "CPU overlap3c_engine_compute reference");
                    for (d = 0; d < nsets; ++d) {
                        for (i1 = 0; i1 < sz1; ++i1) {
                            for (i2 = 0; i2 < sz2; ++i2) {
                                for (i3 = 0; i3 < sz3; ++i3) {
                                    const double ref_v =
                                        sh_buf[((d * sz1 + i1) * sz2 + i2) * sz3 + i3];
                                    const double got_v =
                                        got_single[d * block_stride +
                                                   ((off1 + i1) * n2 + (off2 + i2)) * n3 +
                                                   (off3 + i3)];
                                    if (fabs(got_v - ref_v) > 1e-12 + 1e-12 * fabs(ref_v)) {
                                        expect(0, "GPU overlap3c block element matches CPU");
                                    }
                                }
                            }
                        }
                    }
                    off3 += sz3;
                }
                off2 += sz2;
            }
            off1 += sz1;
        }

        free(got_single);
        free(got_multi);
        free(sh_buf);
        libaoint_overlap3c_engine_destroy(oeng);
    }
}

static void test_evaluator_matrices_and_df(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const double q_charges[2] = {6.0, 1.5};
    const double q_coords[6] = {0.0, 0.0, 0.0, 0.7, -0.3, 0.4};
    const double q_zetas[2] = {0.0, 3.5};
    const double mp_origin[3] = {0.1, -0.2, 0.3};
    const int ops_1e[4] = {
        LIBAOINT_OP_OVERLAP,
        LIBAOINT_OP_NUCLEAR,
        LIBAOINT_OP_SPHEMULTIPOLE,
        LIBAOINT_OP_OPVOP
    };
    size_t op_idx;
    int deriv;

    /* 1. 1-electron whole-matrix and sub-block assembly */
    for (op_idx = 0; op_idx < 4; ++op_idx) {
        const int op = ops_1e[op_idx];
        libaoint_evaluator_t* ev = libaoint_evaluator_create(
            obs_basis, NULL, op, LIBAOINT_BRAKET_X_X, 0, 0.0);
        size_t nsets = 0, sub_r = 0, sub_c = 0;
        double* ref_mat = NULL;
        double* got_mat = NULL;
        double* ref_blk = NULL;
        double* got_blk = NULL;

        expect(ev != NULL, "create 1-electron Evaluator");
        if (op == LIBAOINT_OP_NUCLEAR || op == LIBAOINT_OP_OPVOP) {
            expect(libaoint_evaluator_set_gaussian_charges(
                       ev, 2, q_charges, q_coords, q_zetas) == LIBAOINT_OK,
                   "set_gaussian_charges on 1e Evaluator");
        } else if (op == LIBAOINT_OP_SPHEMULTIPOLE) {
            expect(libaoint_evaluator_set_origin(ev, mp_origin) == LIBAOINT_OK,
                   "set_origin on sphemultipole Evaluator");
        }
        expect(libaoint_evaluator_nshellsets(ev, &nsets) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 0, 2, &sub_r) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 1, 3, &sub_c) == LIBAOINT_OK,
               "query 1e nshellsets and sub-block sizes");

        ref_mat = (double*)calloc(nsets * nbf * nbf, sizeof(double));
        got_mat = (double*)calloc(nsets * nbf * nbf, sizeof(double));
        ref_blk = (double*)calloc(nsets * sub_r * sub_c, sizeof(double));
        got_blk = (double*)calloc(nsets * sub_r * sub_c, sizeof(double));

        expect(libaoint_evaluator_compute_matrix(ev, ref_mat, cws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix(ev, got_mat, gws) == LIBAOINT_OK,
               "1e compute_matrix CPU and GPU");
        arrays_close(got_mat, ref_mat, nsets * nbf * nbf, 1e-13, 1e-12,
                     "1e compute_matrix GPU vs CPU");

        expect(libaoint_evaluator_compute_matrix_block(
                   ev, 0, 2, 1, 3, ref_blk, cws, -1.0) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix_block(
                   ev, 0, 2, 1, 3, got_blk, gws, -1.0) == LIBAOINT_OK,
               "1e compute_matrix_block CPU and GPU");
        arrays_close(got_blk, ref_blk, nsets * sub_r * sub_c, 1e-13, 1e-12,
                     "1e compute_matrix_block GPU vs CPU");

        free(ref_mat);
        free(got_mat);
        free(ref_blk);
        free(got_blk);
        libaoint_evaluator_destroy(ev);
    }

    /* 2. 2-center DF (`xs_xs`, `erf_coulomb`) matrix & sub-block */
    {
        libaoint_evaluator_t* ev2c = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_ERF_COULOMB, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
        size_t sub_a = 0;
        double* ref_2c = (double*)calloc(naux * naux, sizeof(double));
        double* got_2c = (double*)calloc(naux * naux, sizeof(double));
        double* ref_2c_blk = NULL;
        double* got_2c_blk = NULL;

        expect(ev2c != NULL &&
               libaoint_evaluator_set_omega(ev2c, 0.45) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(aux_basis, 0, 2, &sub_a) == LIBAOINT_OK,
               "configure 2c DF erf_coulomb Evaluator");
        ref_2c_blk = (double*)calloc(sub_a * naux, sizeof(double));
        got_2c_blk = (double*)calloc(sub_a * naux, sizeof(double));

        expect(libaoint_evaluator_compute_matrix(ev2c, ref_2c, cws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix(ev2c, got_2c, gws) == LIBAOINT_OK,
               "2c DF compute_matrix CPU and GPU");
        arrays_close(got_2c, ref_2c, naux * naux, 1e-13, 1e-12,
                     "2c DF compute_matrix GPU vs CPU");

        expect(libaoint_evaluator_compute_matrix_block(
                   ev2c, 0, 2, 0, 2, ref_2c_blk, cws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix_block(
                   ev2c, 0, 2, 0, 2, got_2c_blk, gws, 0.0) == LIBAOINT_OK,
               "2c DF compute_matrix_block CPU and GPU");
        arrays_close(got_2c_blk, ref_2c_blk, sub_a * sub_a, 1e-13, 1e-12,
                     "2c DF compute_matrix_block GPU vs CPU");

        free(ref_2c);
        free(got_2c);
        free(ref_2c_blk);
        free(got_2c_blk);
        libaoint_evaluator_destroy(ev2c);
    }

    /* 3. 3-center DF (`xs_xx`, `coulomb`) across deriv_order 0, 1, 2 */
    for (deriv = 0; deriv <= 2; ++deriv) {
        libaoint_evaluator_t* ev3c = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XX, deriv, 0.0);
        size_t nsets = 0, total = 0;
        double* ref_3c = NULL;
        double* got_3c = NULL;

        expect(ev3c != NULL &&
               libaoint_evaluator_nshellsets(ev3c, &nsets) == LIBAOINT_OK,
               "create 3c DF Evaluator");
        total = nsets * naux * nbf * nbf;
        ref_3c = (double*)calloc(total, sizeof(double));
        got_3c = (double*)calloc(total, sizeof(double));

        expect(libaoint_evaluator_compute3c_block(
                   ev3c, 0, 2, 0, 3, 0, 3, ref_3c, cws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute3c_block(
                   ev3c, 0, 2, 0, 3, 0, 3, got_3c, gws, 0.0) == LIBAOINT_OK,
               "3c DF compute3c_block CPU and GPU");
        arrays_close(got_3c, ref_3c, total, 1e-12, 1e-11,
                     "3c DF compute3c_block GPU vs CPU");

        free(ref_3c);
        free(got_3c);
        libaoint_evaluator_destroy(ev3c);
    }
}

static void test_contractions_and_fallback(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const int natoms = libaoint_basis_natoms(obs_basis);
    const size_t ncoords = (size_t)(3 * natoms);
    double* D = (double*)calloc(nbf * nbf, sizeof(double));
    libaoint_schwarz_t* sb = NULL;
    libaoint_shell_block_norms_t* dnorms = NULL;
    size_t r, c, idx;

    for (r = 0; r < nbf; ++r) {
        for (c = 0; c < nbf; ++c) {
            D[r * nbf + c] = 0.15 * sin((double)(r + 1) * 0.7 + (double)(c + 1) * 1.1) +
                             ((r == c) ? 0.45 : 0.0);
        }
    }

    expect(libaoint_gpu_shell_block_norms_create(NULL, D) == NULL &&
           libaoint_gpu_last_error()[0] != '\0',
           "shell_block_norms_create rejects NULL basis");
    expect(libaoint_gpu_shell_block_norms_create(obs_basis, NULL) == NULL &&
           libaoint_gpu_last_error()[0] != '\0',
           "shell_block_norms_create rejects NULL D when nbf > 0");
    libaoint_gpu_shell_block_norms_destroy(NULL);

    dnorms = libaoint_gpu_shell_block_norms_create(obs_basis, D);
    expect(dnorms != NULL && libaoint_gpu_last_error()[0] == '\0',
           "create reusable ShellBlockNorms handle");

    sb = libaoint_schwarz_create(obs_basis, NULL, LIBAOINT_OP_COULOMB, 2, LIBAOINT_CART_NORM_STANDARD);
    expect(sb != NULL, "create SchwarzBounds up to d2");

    /* 1. Fock contraction (d0): full + 2-shard range sum */
    {
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 1e-12);
        size_t npairs = 0, mid = 0;
        double* J_ref = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_ref = (double*)calloc(nbf * nbf, sizeof(double));
        double* J_gpu = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_gpu = (double*)calloc(nbf * nbf, sizeof(double));
        double* J_s0 = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_s0 = (double*)calloc(nbf * nbf, sizeof(double));
        double* J_s1 = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_s1 = (double*)calloc(nbf * nbf, sizeof(double));

        expect(ev0 != NULL &&
               libaoint_evaluator_set_schwarz_bounds(ev0, sb) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev0, &npairs) == LIBAOINT_OK &&
               npairs == 6,
               "query evaluator_num_bra_pairs == 6 for 3 shells");
        mid = npairs / 2;

        expect(libaoint_contract_fock(ev0, D, J_ref, K_ref, cws, 1e-12) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock(ev0, D, J_gpu, K_gpu, gws, 1e-12, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_range(
                   ev0, 0, mid, D, J_s0, K_s0, gws, 1e-12, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_range(
                   ev0, mid, npairs, D, J_s1, K_s1, gws, 1e-12, dnorms) == LIBAOINT_OK,
               "Fock full and range-partitioned contractions");
        for (idx = 0; idx < nbf * nbf; ++idx) {
            J_s0[idx] += J_s1[idx];
            K_s0[idx] += K_s1[idx];
        }
        arrays_close(J_gpu, J_ref, nbf * nbf, 1e-12, 1e-11, "GPU contract_fock J vs CPU");
        arrays_close(K_gpu, K_ref, nbf * nbf, 1e-12, 1e-11, "GPU contract_fock K vs CPU");
        arrays_close(J_s0, J_ref, nbf * nbf, 1e-12, 1e-11, "GPU contract_fock_range J sum vs CPU");
        arrays_close(K_s0, K_ref, nbf * nbf, 1e-12, 1e-11, "GPU contract_fock_range K sum vs CPU");

        free(J_ref);
        free(K_ref);
        free(J_gpu);
        free(K_gpu);
        free(J_s0);
        free(K_s0);
        free(J_s1);
        free(K_s1);
        libaoint_evaluator_destroy(ev0);
    }

    /* 2. 1st-derivative gradient contraction (d1): full + 2-shard range sum */
    {
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 1e-12);
        size_t npairs = 0, mid = 0;
        double* g_ref = (double*)calloc(ncoords, sizeof(double));
        double* g_gpu = (double*)calloc(ncoords, sizeof(double));
        double* g_s0 = (double*)calloc(ncoords, sizeof(double));
        double* g_s1 = (double*)calloc(ncoords, sizeof(double));

        expect(ev1 != NULL &&
               libaoint_evaluator_set_schwarz_bounds(ev1, sb) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev1, &npairs) == LIBAOINT_OK,
               "configure d1 contraction Evaluator");
        mid = npairs / 2;

        expect(libaoint_contract_2body_deriv1(
                   ev1, D, g_ref, cws, 1.0, 0.5, 1e-12) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1(
                   ev1, D, g_gpu, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1_range(
                   ev1, 0, mid, D, g_s0, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1_range(
                   ev1, mid, npairs, D, g_s1, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK,
               "deriv1 full and range-partitioned contractions");
        for (idx = 0; idx < ncoords; ++idx) {
            g_s0[idx] += g_s1[idx];
        }
        arrays_close(g_gpu, g_ref, ncoords, 1e-12, 1e-11, "GPU contract_2body_deriv1 vs CPU");
        arrays_close(g_s0, g_ref, ncoords, 1e-12, 1e-11, "GPU contract_2body_deriv1_range sum vs CPU");

        free(g_ref);
        free(g_gpu);
        free(g_s0);
        free(g_s1);
        libaoint_evaluator_destroy(ev1);
    }

    /* 3. 2nd-derivative Hessian contraction (d2): full + 2-shard range sum */
    {
        libaoint_evaluator_t* ev2 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 1e-12);
        const size_t nhess = ncoords * ncoords;
        size_t npairs = 0, mid = 0;
        double* h_ref = (double*)calloc(nhess, sizeof(double));
        double* h_gpu = (double*)calloc(nhess, sizeof(double));
        double* h_s0 = (double*)calloc(nhess, sizeof(double));
        double* h_s1 = (double*)calloc(nhess, sizeof(double));

        expect(ev2 != NULL &&
               libaoint_evaluator_set_schwarz_bounds(ev2, sb) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev2, &npairs) == LIBAOINT_OK,
               "configure d2 contraction Evaluator");
        mid = npairs / 2;

        expect(libaoint_contract_2body_deriv2(
                   ev2, D, h_ref, cws, 1.0, 0.5, 1e-12) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv2(
                   ev2, D, h_gpu, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv2_range(
                   ev2, 0, mid, D, h_s0, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv2_range(
                   ev2, mid, npairs, D, h_s1, gws, 1.0, 0.5, 1e-12, dnorms) == LIBAOINT_OK,
               "deriv2 full and range-partitioned contractions");
        for (idx = 0; idx < nhess; ++idx) {
            h_s0[idx] += h_s1[idx];
        }
        arrays_close(h_gpu, h_ref, nhess, 1e-11, 1e-10, "GPU contract_2body_deriv2 vs CPU");
        arrays_close(h_s0, h_ref, nhess, 1e-11, 1e-10, "GPU contract_2body_deriv2_range sum vs CPU");

        free(h_ref);
        free(h_gpu);
        free(h_s0);
        free(h_s1);
        libaoint_evaluator_destroy(ev2);
    }

    /* 4. Unsupported non-Coulomb 2-body operator (`LIBAOINT_OP_STG`):
     *    LIBAOINT_GPU_FALLBACK_ERROR -> LIBAOINT_GPU_ERR_UNSUPPORTED (8),
     *    LIBAOINT_GPU_FALLBACK_CPU   -> transparent CPU fallback matching CPU C API.
     */
    {
        libaoint_evaluator_t* ev_stg_fock = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        libaoint_evaluator_t* ev_stg_2c = libaoint_evaluator_create(
            obs_basis, obs_basis, LIBAOINT_OP_STG, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
        double* J_ref = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_ref = (double*)calloc(nbf * nbf, sizeof(double));
        double* J_fb = (double*)calloc(nbf * nbf, sizeof(double));
        double* K_fb = (double*)calloc(nbf * nbf, sizeof(double));
        double* M_ref = (double*)calloc(nbf * nbf, sizeof(double));
        double* M_fb = (double*)calloc(nbf * nbf, sizeof(double));

        expect(ev_stg_fock != NULL && ev_stg_2c != NULL &&
               libaoint_evaluator_set_omega(ev_stg_fock, 0.8) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev_stg_2c, 0.8) == LIBAOINT_OK,
               "configure Slater-type geminal (STG) Evaluators");

        expect(libaoint_gpu_workspace_set_fallback_policy(
                   gws, LIBAOINT_GPU_FALLBACK_ERROR) == LIBAOINT_OK,
               "set policy to LIBAOINT_GPU_FALLBACK_ERROR");
        expect(libaoint_gpu_contract_fock(
                   ev_stg_fock, D, J_fb, K_fb, gws, 0.0, NULL) ==
                   LIBAOINT_GPU_ERR_UNSUPPORTED &&
               libaoint_gpu_last_error()[0] != '\0',
               "contract_fock(STG) returns LIBAOINT_GPU_ERR_UNSUPPORTED under ERROR policy");
        expect(libaoint_gpu_evaluator_compute_matrix(ev_stg_2c, M_fb, gws) ==
                   LIBAOINT_GPU_ERR_UNSUPPORTED &&
               libaoint_gpu_last_error()[0] != '\0',
               "compute_matrix(STG, xs_xs) returns LIBAOINT_GPU_ERR_UNSUPPORTED under ERROR policy");

        expect(libaoint_gpu_workspace_set_fallback_policy(
                   gws, LIBAOINT_GPU_FALLBACK_CPU) == LIBAOINT_OK,
               "set policy to LIBAOINT_GPU_FALLBACK_CPU");
        expect(libaoint_contract_fock(ev_stg_fock, D, J_ref, K_ref, cws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock(
                   ev_stg_fock, D, J_fb, K_fb, gws, 0.0, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_last_error()[0] == '\0',
               "contract_fock(STG) succeeds via CPU fallback");
        arrays_close(J_fb, J_ref, nbf * nbf, 1e-13, 1e-13, "STG CPU fallback J");
        arrays_close(K_fb, K_ref, nbf * nbf, 1e-13, 1e-13, "STG CPU fallback K");

        expect(libaoint_evaluator_compute_matrix(ev_stg_2c, M_ref, cws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix(ev_stg_2c, M_fb, gws) == LIBAOINT_OK &&
               libaoint_gpu_last_error()[0] == '\0',
               "compute_matrix(STG, xs_xs) succeeds via CPU fallback");
        arrays_close(M_fb, M_ref, nbf * nbf, 1e-13, 1e-13, "STG 2c CPU fallback matrix");

        expect(libaoint_gpu_workspace_set_fallback_policy(
                   gws, LIBAOINT_GPU_FALLBACK_ERROR) == LIBAOINT_OK,
               "restore LIBAOINT_GPU_FALLBACK_ERROR");

        free(J_ref);
        free(K_ref);
        free(J_fb);
        free(K_fb);
        free(M_ref);
        free(M_fb);
        libaoint_evaluator_destroy(ev_stg_fock);
        libaoint_evaluator_destroy(ev_stg_2c);
    }

    libaoint_schwarz_destroy(sb);
    libaoint_gpu_shell_block_norms_destroy(dnorms);
    free(D);
}

int main(void)
{
    const double alpha_s[2] = {1.6, 0.45};
    const double coeff_s[2] = {0.6, 0.5};
    const double alpha_p[2] = {1.1, 0.35};
    const double coeff_p[2] = {0.65, 0.45};
    const double alpha_d[1] = {0.85};
    const double coeff_d[1] = {1.0};
    const double o0[3] = {0.0, 0.0, 0.0};
    const double o1[3] = {0.7, -0.3, 0.4};
    const double o2[3] = {-0.4, 0.6, -0.2};
    const int obs_atoms[3] = {0, 1, 2};

    const int aux_am[2] = {0, 2};
    const int aux_pure[2] = {0, 1};
    const size_t aux_nprim[2] = {1, 1};
    const double aux_exp[2] = {1.3, 0.95};
    const double aux_cf[2] = {1.0, 1.0};
    const double aux_orig[6] = {0.0, 0.0, 0.0, 0.5, -0.2, 0.3};
    const int aux_atoms[2] = {0, 1};

    libaoint_shell_t* sh_s = NULL;
    libaoint_shell_t* sh_p = NULL;
    libaoint_shell_t* sh_d = NULL;
    const libaoint_shell_t* obs_shells[3];
    libaoint_basis_t* obs_basis = NULL;
    libaoint_basis_t* aux_basis = NULL;
    libaoint_workspace_t* cws = NULL;
    libaoint_gpu_workspace_t* gws = NULL;

    libaoint_initialize();

    if (!libaoint_gpu_is_available() || libaoint_gpu_device_count() <= 0) {
        printf("test_gpu_c_api: SKIPPED (no CUDA GPU device available)\n");
        libaoint_finalize();
        return 77;
    }

    test_workspace_and_errors();

    sh_s = libaoint_shell_create(0, 0, 2, alpha_s, coeff_s, o0, 1);
    sh_p = libaoint_shell_create(1, 0, 2, alpha_p, coeff_p, o1, 1);
    sh_d = libaoint_shell_create(2, 1, 1, alpha_d, coeff_d, o2, 1);
    obs_shells[0] = sh_s;
    obs_shells[1] = sh_p;
    obs_shells[2] = sh_d;

    obs_basis = libaoint_basis_create_from_shells(3, obs_shells, obs_atoms);
    aux_basis = libaoint_basis_create_flat(
        2, aux_am, aux_pure, aux_nprim, aux_exp, aux_cf, aux_orig, 1, aux_atoms);
    cws = libaoint_workspace_create(4096);
    gws = libaoint_gpu_workspace_create(0, LIBAOINT_GPU_FALLBACK_ERROR);

    expect(sh_s != NULL && sh_p != NULL && sh_d != NULL &&
           obs_basis != NULL && aux_basis != NULL &&
           cws != NULL && gws != NULL,
           "initialize test basis sets and CPU/GPU workspaces");

    if (obs_basis && aux_basis && cws && gws) {
        test_grid_and_overlap3c(gws, obs_shells, obs_basis, aux_basis);
        test_evaluator_matrices_and_df(gws, cws, obs_basis, aux_basis);
        test_contractions_and_fallback(gws, cws, obs_basis);
    }

    libaoint_gpu_workspace_destroy(gws);
    libaoint_workspace_destroy(cws);
    libaoint_basis_destroy(aux_basis);
    libaoint_basis_destroy(obs_basis);
    libaoint_shell_destroy(sh_d);
    libaoint_shell_destroy(sh_p);
    libaoint_shell_destroy(sh_s);
    libaoint_finalize();

    if (g_failed == 0) {
        printf("test_gpu_c_api: ALL PASSED\n");
        return 0;
    }
    printf("test_gpu_c_api: %d FAILED\n", g_failed);
    return 1;
}
