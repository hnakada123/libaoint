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
    size_t e_cap = 0;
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
           libaoint_gpu_workspace_e_tilde_cache_limit_bytes(NULL, &e_cap) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_e_tilde_cache_limit_bytes(gws, NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(NULL, 0) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_synchronize(NULL) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_gpu_workspace_release(NULL) == LIBAOINT_ERR_INVALID_ARG,
           "null argument validation on workspace accessors");

    expect(libaoint_gpu_workspace_e_tilde_cache_limit_bytes(gws, &e_cap) == LIBAOINT_OK &&
           e_cap == (size_t)256 * 1024 * 1024,
           "default e_tilde_cache_limit_bytes == 256 MiB");
    expect(libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(gws, 0) == LIBAOINT_OK &&
           libaoint_gpu_workspace_e_tilde_cache_limit_bytes(gws, &e_cap) == LIBAOINT_OK &&
           e_cap == 0,
           "set e_tilde_cache_limit_bytes to 0");
    expect(libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(
               gws, (size_t)512 * 1024 * 1024) == LIBAOINT_OK &&
           libaoint_gpu_workspace_e_tilde_cache_limit_bytes(gws, &e_cap) == LIBAOINT_OK &&
           e_cap == (size_t)512 * 1024 * 1024,
           "set e_tilde_cache_limit_bytes to 512 MiB");
    expect(libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(
               gws, (size_t)256 * 1024 * 1024) == LIBAOINT_OK,
           "restore default e_tilde_cache_limit_bytes");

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

    /* 4. Native GPU evaluation of non-Coulomb 2-body operator (`LIBAOINT_OP_STG`)
     *    under default `LIBAOINT_GPU_FALLBACK_ERROR` and `LIBAOINT_GPU_FALLBACK_CPU`.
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
        expect(libaoint_contract_fock(ev_stg_fock, D, J_ref, K_ref, cws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock(
                   ev_stg_fock, D, J_fb, K_fb, gws, 0.0, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_last_error()[0] == '\0',
               "contract_fock(STG) runs natively under ERROR policy");
        arrays_close(J_fb, J_ref, nbf * nbf, 1e-13, 1e-12, "STG native GPU J");
        arrays_close(K_fb, K_ref, nbf * nbf, 1e-13, 1e-12, "STG native GPU K");

        expect(libaoint_evaluator_compute_matrix(ev_stg_2c, M_ref, cws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute_matrix(ev_stg_2c, M_fb, gws) == LIBAOINT_OK &&
               libaoint_gpu_last_error()[0] == '\0',
               "compute_matrix(STG, xs_xs) runs natively under ERROR policy");
        arrays_close(M_fb, M_ref, nbf * nbf, 1e-13, 1e-12, "STG 2c native GPU matrix");

        expect(libaoint_gpu_workspace_set_fallback_policy(
                   gws, LIBAOINT_GPU_FALLBACK_CPU) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock(
                   ev_stg_fock, D, J_fb, K_fb, gws, 0.0, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_workspace_set_fallback_policy(
                   gws, LIBAOINT_GPU_FALLBACK_ERROR) == LIBAOINT_OK,
               "contract_fock(STG) also succeeds under FALLBACK_CPU");
        arrays_close(J_fb, J_ref, nbf * nbf, 1e-13, 1e-12, "STG FALLBACK_CPU J");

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

static void test_phase7_1body_and_2c_deriv(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const int natoms_obs = libaoint_basis_natoms(obs_basis);
    const size_t ncoords_obs = (size_t)(3 * natoms_obs);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const int natoms_aux = libaoint_basis_natoms(aux_basis);
    const size_t ncoords_aux = (size_t)(3 * natoms_aux);

    /* 1. 2-center DF compute2c_block (d0..d2) & contract_2c_deriv{1,2} */
    {
        double* D_aux = (double*)calloc(naux * naux, sizeof(double));
        size_t r, c;
        int deriv;
        for (r = 0; r < naux; ++r) {
            for (c = 0; c < naux; ++c) {
                D_aux[r * naux + c] = 0.2 * cos((double)(r + 1) * 0.6 - (double)(c + 1) * 0.9);
            }
        }

        for (deriv = 0; deriv <= 2; ++deriv) {
            libaoint_evaluator_t* ev2c = libaoint_evaluator_create(
                aux_basis, aux_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XS, deriv, 0.0);
            size_t nsets = 0;
            double* got_blk = NULL;
            double* tile = NULL;
            int p, q;

            expect(ev2c != NULL &&
                   libaoint_evaluator_nshellsets(ev2c, &nsets) == LIBAOINT_OK,
                   "create 2c DF Evaluator d0..d2");
            got_blk = (double*)calloc(nsets * naux * naux, sizeof(double));
            tile = (double*)calloc(nsets * 5 * 5, sizeof(double));

            expect(libaoint_gpu_evaluator_compute2c_block(
                       ev2c, 0, 2, 0, 2, got_blk, gws, 0.0) == LIBAOINT_OK,
                   "GPU evaluator_compute2c_block d0..d2");

            for (p = 0; p < 2; ++p) {
                const size_t np = libaoint_basis_shell_size(aux_basis, p);
                const size_t bfp = libaoint_basis_shell_bf_offset(aux_basis, p);
                for (q = 0; q < 2; ++q) {
                    const size_t nq = libaoint_basis_shell_size(aux_basis, q);
                    const size_t bfq = libaoint_basis_shell_bf_offset(aux_basis, q);
                    int nz = 0;
                    size_t s, a, b;
                    expect(libaoint_evaluator_compute2c(
                               ev2c, p, q, tile, cws, 0.0, &nz) == LIBAOINT_OK && nz == 1,
                           "CPU compute2c reference");
                    for (s = 0; s < nsets; ++s) {
                        for (a = 0; a < np; ++a) {
                            for (b = 0; b < nq; ++b) {
                                const double gv =
                                    got_blk[s * naux * naux + (bfp + a) * naux + (bfq + b)];
                                const double rv = tile[s * np * nq + a * nq + b];
                                if (fabs(gv - rv) > 1e-12 + 1e-11 * fabs(rv)) {
                                    expect(0, "compute2c_block element matches CPU");
                                }
                            }
                        }
                    }
                }
            }

            if (deriv == 1) {
                double* g_gpu = (double*)calloc(ncoords_aux, sizeof(double));
                double* g_ref = (double*)calloc(ncoords_aux, sizeof(double));
                expect(libaoint_gpu_contract_2c_deriv1(
                           ev2c, D_aux, g_gpu, gws, 0.0, NULL) == LIBAOINT_OK,
                       "GPU contract_2c_deriv1");
                for (p = 0; p < 2; ++p) {
                    const int ap = libaoint_basis_shell_atom(aux_basis, p);
                    const size_t np = libaoint_basis_shell_size(aux_basis, p);
                    const size_t bfp = libaoint_basis_shell_bf_offset(aux_basis, p);
                    for (q = 0; q < 2; ++q) {
                        const int aq = libaoint_basis_shell_atom(aux_basis, q);
                        const size_t nq = libaoint_basis_shell_size(aux_basis, q);
                        const size_t bfq = libaoint_basis_shell_bf_offset(aux_basis, q);
                        size_t a, b;
                        int ax;
                        for (a = 0; a < np; ++a) {
                            for (b = 0; b < nq; ++b) {
                                const double w = D_aux[(bfp + a) * naux + (bfq + b)];
                                for (ax = 0; ax < 3; ++ax) {
                                    g_ref[3 * ap + ax] +=
                                        w * got_blk[(size_t)ax * naux * naux + (bfp + a) * naux + (bfq + b)];
                                    g_ref[3 * aq + ax] +=
                                        w * got_blk[(size_t)(3 + ax) * naux * naux + (bfp + a) * naux + (bfq + b)];
                                }
                            }
                        }
                    }
                }
                arrays_close(g_gpu, g_ref, ncoords_aux, 1e-12, 1e-11, "GPU contract_2c_deriv1 vs ref");
                free(g_gpu);
                free(g_ref);
            } else if (deriv == 2) {
                const size_t nhess = ncoords_aux * ncoords_aux;
                double* h_gpu = (double*)calloc(nhess, sizeof(double));
                double* h_ref = (double*)calloc(nhess, sizeof(double));
                expect(libaoint_gpu_contract_2c_deriv2(
                           ev2c, D_aux, h_gpu, gws, 0.0, NULL) == LIBAOINT_OK,
                       "GPU contract_2c_deriv2");
                for (p = 0; p < 2; ++p) {
                    const int ap = libaoint_basis_shell_atom(aux_basis, p);
                    const size_t np = libaoint_basis_shell_size(aux_basis, p);
                    const size_t bfp = libaoint_basis_shell_bf_offset(aux_basis, p);
                    for (q = 0; q < 2; ++q) {
                        const int aq = libaoint_basis_shell_atom(aux_basis, q);
                        const size_t nq = libaoint_basis_shell_size(aux_basis, q);
                        const size_t bfq = libaoint_basis_shell_bf_offset(aux_basis, q);
                        const int atoms_pq[2] = {ap, aq};
                        size_t a, b, s;
                        int c1, c2;
                        for (a = 0; a < np; ++a) {
                            for (b = 0; b < nq; ++b) {
                                const double w = D_aux[(bfp + a) * naux + (bfq + b)];
                                s = 0;
                                for (c1 = 0; c1 < 6; ++c1) {
                                    for (c2 = c1; c2 < 6; ++c2, ++s) {
                                        const size_t i1 = (size_t)(3 * atoms_pq[c1 / 3] + (c1 % 3));
                                        const size_t i2 = (size_t)(3 * atoms_pq[c2 / 3] + (c2 % 3));
                                        const double val =
                                            w * got_blk[s * naux * naux + (bfp + a) * naux + (bfq + b)];
                                        h_ref[i1 * ncoords_aux + i2] += val;
                                        if (c1 != c2) h_ref[i2 * ncoords_aux + i1] += val;
                                    }
                                }
                            }
                        }
                    }
                }
                arrays_close(h_gpu, h_ref, nhess, 1e-11, 1e-10, "GPU contract_2c_deriv2 vs ref");
                free(h_gpu);
                free(h_ref);
            }

            free(got_blk);
            free(tile);
            libaoint_evaluator_destroy(ev2c);
        }
        free(D_aux);
    }

    /* 2. 1-electron contract_1body_deriv{1,2} (kinetic + QM/MM Gaussian nuclear) */
    {
        const double q_charges[4] = {6.0, 1.5, 2.0, -0.5};
        const double q_coords[12] = {
            0.0, 0.0, 0.0,
            0.7, -0.3, 0.4,
           -0.4, 0.6, -0.2,
            1.8, 1.2, -0.9
        };
        const double q_zetas[4] = {0.0, 3.5, 0.0, 0.0};
        const int charge_atoms[4] = {0, 1, 2, -1};
        double* D = (double*)calloc(nbf * nbf, sizeof(double));
        size_t r, c;
        for (r = 0; r < nbf; ++r) {
            for (c = 0; c < nbf; ++c) {
                D[r * nbf + c] = 0.12 * sin((double)(r + 2) * 0.8 + (double)(c + 1) * 0.5);
            }
        }

        /* d1 nuclear with QM/MM charge_atoms */
        {
            libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
                obs_basis, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_X_X, 1, 0.0);
            double* g_gpu = (double*)calloc(ncoords_obs, sizeof(double));
            double* g_ref = (double*)calloc(ncoords_obs, sizeof(double));
            size_t nsets = 0;
            double* tile = NULL;
            int i, j;

            expect(ev1 != NULL &&
                   libaoint_evaluator_set_gaussian_charges(
                       ev1, 4, q_charges, q_coords, q_zetas) == LIBAOINT_OK &&
                   libaoint_evaluator_ncompact_shellsets(ev1, &nsets) == LIBAOINT_OK,
                   "configure nuclear d1 Evaluator with 4 QM/MM charges");

            /* Passing NULL charge_atoms when ncharges (4) != natoms (3) must fail */
            expect(libaoint_gpu_contract_1body_deriv1(ev1, D, g_gpu, gws, 0, NULL) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_1body_deriv1(ev1, D, g_gpu, gws, 2, charge_atoms) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "validate charge_atoms count in contract_1body_deriv1");

            expect(libaoint_gpu_contract_1body_deriv1(
                       ev1, D, g_gpu, gws, 4, charge_atoms) == LIBAOINT_OK,
                   "GPU contract_1body_deriv1 nuclear QM/MM");

            tile = (double*)calloc(nsets * 25, sizeof(double));
            for (i = 0; i < 3; ++i) {
                const int ai = libaoint_basis_shell_atom(obs_basis, i);
                const size_t ni = libaoint_basis_shell_size(obs_basis, i);
                const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
                for (j = 0; j < 3; ++j) {
                    const int aj = libaoint_basis_shell_atom(obs_basis, j);
                    const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                    const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                    size_t a, b, qc;
                    int ax;
                    expect(libaoint_evaluator_compute1_compact(ev1, i, j, tile, cws) == LIBAOINT_OK,
                           "CPU compute1_compact d1");
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            const double w = D[(bfi + a) * nbf + (bfj + b)];
                            const size_t elem = a * nj + b;
                            const size_t blk = ni * nj;
                            for (ax = 0; ax < 3; ++ax) {
                                g_ref[3 * ai + ax] += w * tile[(size_t)ax * blk + elem];
                                g_ref[3 * aj + ax] += w * tile[(size_t)(3 + ax) * blk + elem];
                            }
                            for (qc = 0; qc < 4; ++qc) {
                                if (charge_atoms[qc] >= 0) {
                                    for (ax = 0; ax < 3; ++ax) {
                                        g_ref[3 * charge_atoms[qc] + ax] +=
                                            w * tile[(6 + 3 * qc + (size_t)ax) * blk + elem];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            arrays_close(g_gpu, g_ref, ncoords_obs, 1e-12, 1e-11,
                         "GPU contract_1body_deriv1 nuclear vs CPU");
            free(tile);
            free(g_gpu);
            free(g_ref);
            libaoint_evaluator_destroy(ev1);
        }

        /* d2 kinetic (NULL charge_atoms) */
        {
            libaoint_evaluator_t* evk2 = libaoint_evaluator_create(
                obs_basis, NULL, LIBAOINT_OP_KINETIC, LIBAOINT_BRAKET_X_X, 2, 0.0);
            const size_t nhess = ncoords_obs * ncoords_obs;
            double* h_gpu = (double*)calloc(nhess, sizeof(double));
            double* h_ref = (double*)calloc(nhess, sizeof(double));
            double* tile = (double*)calloc(21 * 25, sizeof(double));
            int i, j;

            expect(evk2 != NULL &&
                   libaoint_gpu_contract_1body_deriv2(
                       evk2, D, h_gpu, gws, 0, NULL) == LIBAOINT_OK,
                   "GPU contract_1body_deriv2 kinetic");

            for (i = 0; i < 3; ++i) {
                const int ai = libaoint_basis_shell_atom(obs_basis, i);
                const size_t ni = libaoint_basis_shell_size(obs_basis, i);
                const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
                for (j = 0; j < 3; ++j) {
                    const int aj = libaoint_basis_shell_atom(obs_basis, j);
                    const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                    const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                    const int sh_a[2] = {ai, aj};
                    size_t a, b, s;
                    int c1, c2;
                    expect(libaoint_evaluator_compute1_compact(evk2, i, j, tile, cws) == LIBAOINT_OK,
                           "CPU compute1_compact kinetic d2");
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            const double w = D[(bfi + a) * nbf + (bfj + b)];
                            const size_t elem = a * nj + b;
                            const size_t blk = ni * nj;
                            s = 0;
                            for (c1 = 0; c1 < 6; ++c1) {
                                for (c2 = c1; c2 < 6; ++c2, ++s) {
                                    const size_t i1 = (size_t)(3 * sh_a[c1 / 3] + (c1 % 3));
                                    const size_t i2 = (size_t)(3 * sh_a[c2 / 3] + (c2 % 3));
                                    const double val = w * tile[s * blk + elem];
                                    h_ref[i1 * ncoords_obs + i2] += val;
                                    if (c1 != c2) h_ref[i2 * ncoords_obs + i1] += val;
                                }
                            }
                        }
                    }
                }
            }
            arrays_close(h_gpu, h_ref, nhess, 1e-11, 1e-10,
                         "GPU contract_1body_deriv2 kinetic vs CPU");
            free(tile);
            free(h_gpu);
            free(h_ref);
            libaoint_evaluator_destroy(evk2);
        }

        free(D);
    }
}

static void test_phase8_3c_contractions(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const int n_obs_at = libaoint_basis_natoms(obs_basis);
    const int n_aux_at = libaoint_basis_natoms(aux_basis);
    const int natoms = (n_obs_at > n_aux_at) ? n_obs_at : n_aux_at;
    const size_t ncoords = (size_t)(3 * natoms);
    double* D = (double*)calloc(nbf * nbf, sizeof(double));
    double* c_aux = (double*)calloc(naux, sizeof(double));
    libaoint_shell_block_norms_t* dnorms = NULL;
    size_t r, c;
    int bk_idx;

    for (r = 0; r < nbf; ++r) {
        for (c = 0; c < nbf; ++c) {
            D[r * nbf + c] = 0.14 * cos((double)(r + 1) * 0.6 - (double)(c + 2) * 0.5);
        }
    }
    for (r = 0; r < naux; ++r) {
        c_aux[r] = 0.22 * sin((double)(r + 1) * 0.9 + 0.3);
    }
    dnorms = libaoint_gpu_shell_block_norms_create(obs_basis, D);
    expect(dnorms != NULL,
           "create OBS shell_block_norms for 3c contractions");

    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;

        /* 1. d0: contract_3c_to_aux & contract_3c_from_aux */
        {
            libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
                bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 0, 0.0);
            const size_t vol = naux * nbf * nbf;
            double* blk = (double*)calloc(vol, sizeof(double));
            double* v_gpu = (double*)calloc(naux, sizeof(double));
            double* v_ref = (double*)calloc(naux, sizeof(double));
            double* j_gpu = (double*)calloc(nbf * nbf, sizeof(double));
            double* j_ref = (double*)calloc(nbf * nbf, sizeof(double));
            size_t p, mu, nu;

            expect(ev0 != NULL &&
                   libaoint_evaluator_set_erfx(ev0, 0.5, 0.85, 0.35) == LIBAOINT_OK &&
                   libaoint_evaluator_prescale_by(ev0, 1.1) == LIBAOINT_OK,
                   "configure 3c d0 erfx Evaluator");

            expect(libaoint_gpu_contract_3c_to_aux(ev0, D, v_gpu, gws, 0.0, dnorms) == LIBAOINT_OK,
                   "GPU contract_3c_to_aux");
            expect(libaoint_gpu_contract_3c_from_aux(ev0, c_aux, j_gpu, gws, 0.0) == LIBAOINT_OK,
                   "GPU contract_3c_from_aux");

            expect(libaoint_evaluator_compute3c_block(
                       ev0,
                       0, is_xs_xx ? 2 : 3,
                       0, 3,
                       0, is_xs_xx ? 3 : 2,
                       blk, cws, 0.0) == LIBAOINT_OK,
                   "CPU compute3c_block d0 reference");
            for (p = 0; p < naux; ++p) {
                for (mu = 0; mu < nbf; ++mu) {
                    for (nu = 0; nu < nbf; ++nu) {
                        const double val = is_xs_xx
                            ? blk[(p * nbf + mu) * nbf + nu]
                            : blk[(mu * nbf + nu) * naux + p];
                        v_ref[p] += val * D[mu * nbf + nu];
                        j_ref[mu * nbf + nu] += c_aux[p] * val;
                    }
                }
            }
            arrays_close(v_gpu, v_ref, naux, 1e-12, 1e-11, "GPU contract_3c_to_aux vs CPU");
            arrays_close(j_gpu, j_ref, nbf * nbf, 1e-12, 1e-11, "GPU contract_3c_from_aux vs CPU");

            free(blk);
            free(v_gpu);
            free(v_ref);
            free(j_gpu);
            free(j_ref);
            libaoint_evaluator_destroy(ev0);
        }

        /* 2. d1 & d2: contract_3c_deriv1 & contract_3c_deriv2 */
        {
            int deriv;
            for (deriv = 1; deriv <= 2; ++deriv) {
                libaoint_evaluator_t* evd = libaoint_evaluator_create(
                    bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, deriv, 0.0);
                const size_t nsets = (deriv == 1) ? 9u : 45u;
                const size_t vol = naux * nbf * nbf;
                const size_t out_len = (deriv == 1) ? ncoords : (ncoords * ncoords);
                double* blk = (double*)calloc(nsets * vol, sizeof(double));
                double* got = (double*)calloc(out_len, sizeof(double));
                double* ref = (double*)calloc(out_len, sizeof(double));
                int sp_sh, si_sh, sj_sh;

                expect(evd != NULL &&
                       libaoint_evaluator_set_erfx(evd, 0.5, 0.85, 0.35) == LIBAOINT_OK &&
                       libaoint_evaluator_prescale_by(evd, 1.1) == LIBAOINT_OK,
                       "configure 3c d1/d2 erfx Evaluator");

                if (deriv == 1) {
                    expect(libaoint_gpu_contract_3c_deriv1(
                               evd, c_aux, D, got, gws, 0.0, dnorms) == LIBAOINT_OK,
                           "GPU contract_3c_deriv1");
                } else {
                    expect(libaoint_gpu_contract_3c_deriv2(
                               evd, c_aux, D, got, gws, 0.0, dnorms) == LIBAOINT_OK,
                           "GPU contract_3c_deriv2");
                }

                expect(libaoint_evaluator_compute3c_block(
                           evd,
                           0, is_xs_xx ? 2 : 3,
                           0, 3,
                           0, is_xs_xx ? 3 : 2,
                           blk, cws, 0.0) == LIBAOINT_OK,
                       "CPU compute3c_block d1/d2 reference");

                for (sp_sh = 0; sp_sh < 2; ++sp_sh) {
                    const int ap = libaoint_basis_shell_atom(aux_basis, sp_sh);
                    const size_t np = libaoint_basis_shell_size(aux_basis, sp_sh);
                    const size_t bfp = libaoint_basis_shell_bf_offset(aux_basis, sp_sh);
                    for (si_sh = 0; si_sh < 3; ++si_sh) {
                        const int ai = libaoint_basis_shell_atom(obs_basis, si_sh);
                        const size_t ni = libaoint_basis_shell_size(obs_basis, si_sh);
                        const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, si_sh);
                        for (sj_sh = 0; sj_sh < 3; ++sj_sh) {
                            const int aj = libaoint_basis_shell_atom(obs_basis, sj_sh);
                            const size_t nj = libaoint_basis_shell_size(obs_basis, sj_sh);
                            const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, sj_sh);
                            const int slot_atoms[3] = {
                                is_xs_xx ? ap : ai,
                                is_xs_xx ? ai : aj,
                                is_xs_xx ? aj : ap
                            };
                            size_t a, b, cc;
                            for (a = 0; a < np; ++a) {
                                for (b = 0; b < ni; ++b) {
                                    for (cc = 0; cc < nj; ++cc) {
                                        const double w =
                                            c_aux[bfp + a] * D[(bfi + b) * nbf + (bfj + cc)];
                                        const size_t idx = is_xs_xx
                                            ? (((bfp + a) * nbf + (bfi + b)) * nbf + (bfj + cc))
                                            : (((bfi + b) * nbf + (bfj + cc)) * naux + (bfp + a));
                                        if (deriv == 1) {
                                            int slot, ax;
                                            for (slot = 0; slot < 3; ++slot) {
                                                for (ax = 0; ax < 3; ++ax) {
                                                    ref[3 * slot_atoms[slot] + ax] +=
                                                        w * blk[(size_t)(3 * slot + ax) * vol + idx];
                                                }
                                            }
                                        } else {
                                            size_t s = 0;
                                            int c1, c2;
                                            for (c1 = 0; c1 < 9; ++c1) {
                                                for (c2 = c1; c2 < 9; ++c2, ++s) {
                                                    const size_t i1 =
                                                        (size_t)(3 * slot_atoms[c1 / 3] + (c1 % 3));
                                                    const size_t i2 =
                                                        (size_t)(3 * slot_atoms[c2 / 3] + (c2 % 3));
                                                    const double val = w * blk[s * vol + idx];
                                                    ref[i1 * ncoords + i2] += val;
                                                    if (c1 != c2) ref[i2 * ncoords + i1] += val;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                arrays_close(got, ref, out_len,
                             (deriv == 1) ? 1e-11 : 1e-10,
                             (deriv == 1) ? 1e-11 : 1e-10,
                             "GPU contract_3c_deriv1/2 vs CPU");
                free(blk);
                free(got);
                free(ref);
                libaoint_evaluator_destroy(evd);
            }
        }
    }

    /* 3. Non-Coulomb (`LIBAOINT_OP_CGTG`) error vs CPU fallback */
    {
        const double gem_exp[1] = {0.75};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        double* v_gpu = (double*)calloc(naux, sizeof(double));
        expect(ev_nc != NULL &&
               libaoint_evaluator_set_geminal(ev_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create 3c cgtg Evaluator");
        expect(libaoint_gpu_contract_3c_to_aux(ev_nc, D, v_gpu, gws, 0.0, NULL) == LIBAOINT_OK,
               "contract_3c_to_aux runs cgtg natively under FALLBACK_ERROR");
        free(v_gpu);
        libaoint_evaluator_destroy(ev_nc);
    }

    libaoint_gpu_shell_block_norms_destroy(dnorms);
    free(c_aux);
    free(D);
}

static void test_phase9_batch_fock_and_uhf_deriv(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t mat_elems = nbf * nbf;
    const int natoms = libaoint_basis_natoms(obs_basis);
    const size_t ncoords = (size_t)(3 * natoms);
    const size_t nhess = ncoords * ncoords;
    const size_t ndens = 3u;

    double* D_batch = (double*)calloc(ndens * mat_elems, sizeof(double));
    double* Da = D_batch;
    double* Db = D_batch + mat_elems;
    double* Dtot = (double*)calloc(mat_elems, sizeof(double));
    libaoint_shell_block_norms_t* env_norms = NULL;
    libaoint_shell_block_norms_t* dna = NULL;
    libaoint_shell_block_norms_t* dnb = NULL;
    size_t p, q;

    for (p = 0; p < nbf; ++p) {
        for (q = 0; q < nbf; ++q) {
            /* m = 0 (Da): symmetric */
            D_batch[0 * mat_elems + p * nbf + q] =
                0.15 * cos(0.6 * (double)(p + q + 1));
            /* m = 1 (Db): non-symmetric */
            D_batch[1 * mat_elems + p * nbf + q] =
                0.11 * sin(0.8 * (double)(p + 1) - 0.35 * (double)(q + 2));
            /* m = 2: symmetric */
            D_batch[2 * mat_elems + p * nbf + q] =
                0.08 * sin(0.4 * (double)((p + 1) * (q + 1)));
            Dtot[p * nbf + q] = Da[p * nbf + q] + Db[p * nbf + q];
        }
    }

    expect(libaoint_gpu_shell_block_norms_create_batch(NULL, ndens, D_batch) == NULL &&
           libaoint_gpu_shell_block_norms_create_batch(obs_basis, ndens, NULL) == NULL,
           "validate null arguments in shell_block_norms_create_batch");
    env_norms = libaoint_gpu_shell_block_norms_create_batch(obs_basis, ndens, D_batch);
    dna = libaoint_gpu_shell_block_norms_create(obs_basis, Da);
    dnb = libaoint_gpu_shell_block_norms_create(obs_basis, Db);
    expect(env_norms != NULL && dna != NULL && dnb != NULL,
           "create batch envelope and spin ShellBlockNorms");

    /* 1. Multi-density batch Fock (`contract_fock_batch` & `contract_fock_batch_range`) */
    {
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            obs_basis, obs_basis, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        double* J_gpu = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* K_gpu = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* J_r0 = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* K_r0 = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* J_r1 = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* K_r1 = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* J_ref = (double*)calloc(mat_elems, sizeof(double));
        double* K_ref = (double*)calloc(mat_elems, sizeof(double));
        size_t npairs = 0, split = 0, m, idx;

        expect(ev0 != NULL &&
               libaoint_evaluator_set_erfx(ev0, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev0, 1.15) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev0, &npairs) == LIBAOINT_OK,
               "configure 4c batch Fock erfx Evaluator");
        split = npairs / 2u;

        expect(libaoint_gpu_contract_fock_batch(
                   NULL, ndens, D_batch, J_gpu, K_gpu, gws, 0.0, NULL) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_fock_batch(
                   ev0, ndens, NULL, J_gpu, K_gpu, gws, 0.0, NULL) ==
                   LIBAOINT_ERR_INVALID_ARG,
               "validate null arguments in contract_fock_batch");

        expect(libaoint_gpu_contract_fock_batch(
                   ev0, ndens, D_batch, J_gpu, K_gpu, gws, 0.0, env_norms) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_batch_range(
                   ev0, 0u, split, ndens, D_batch, J_r0, K_r0, gws, 0.0, env_norms) ==
                   LIBAOINT_OK &&
               libaoint_gpu_contract_fock_batch_range(
                   ev0, split, npairs, ndens, D_batch, J_r1, K_r1, gws, 0.0, env_norms) ==
                   LIBAOINT_OK,
               "GPU contract_fock_batch and contract_fock_batch_range");

        for (m = 0; m < ndens; ++m) {
            expect(libaoint_contract_fock(
                       ev0, D_batch + m * mat_elems, J_ref, K_ref, cws, 0.0) == LIBAOINT_OK,
                   "CPU libaoint_contract_fock reference");
            for (idx = 0; idx < mat_elems; ++idx) {
                J_r0[m * mat_elems + idx] += J_r1[m * mat_elems + idx];
                K_r0[m * mat_elems + idx] += K_r1[m * mat_elems + idx];
            }
            arrays_close(J_gpu + m * mat_elems, J_ref, mat_elems, 1e-12, 1e-11,
                         "C99 GPU contract_fock_batch J vs CPU");
            arrays_close(K_gpu + m * mat_elems, K_ref, mat_elems, 1e-12, 1e-11,
                         "C99 GPU contract_fock_batch K vs CPU");
            arrays_close(J_r0 + m * mat_elems, J_ref, mat_elems, 1e-12, 1e-11,
                         "C99 GPU contract_fock_batch_range J additivity");
            arrays_close(K_r0 + m * mat_elems, K_ref, mat_elems, 1e-12, 1e-11,
                         "C99 GPU contract_fock_batch_range K additivity");
        }

        free(J_gpu);
        free(K_gpu);
        free(J_r0);
        free(K_r0);
        free(J_r1);
        free(K_r1);
        free(J_ref);
        free(K_ref);
        libaoint_evaluator_destroy(ev0);
    }

    /* 2. Open-shell UHF d1 (`contract_2body_deriv1_uhf` & `*_range`) */
    {
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            obs_basis, obs_basis, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        const double js = 1.15;
        const double ks = 0.85;
        double* g_gpu = (double*)calloc(ncoords, sizeof(double));
        double* g_r0 = (double*)calloc(ncoords, sizeof(double));
        double* g_r1 = (double*)calloc(ncoords, sizeof(double));
        double* g_ref = (double*)calloc(ncoords, sizeof(double));
        double* g_tmp = (double*)calloc(ncoords, sizeof(double));
        size_t npairs = 0, split = 0, c;

        expect(ev1 != NULL &&
               libaoint_evaluator_set_erfx(ev1, 0.50, 0.80, 0.25) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev1, 1.10) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev1, &npairs) == LIBAOINT_OK,
               "configure 4c UHF d1 erfx Evaluator");
        split = npairs / 2u;

        expect(libaoint_gpu_contract_2body_deriv1_uhf(
                   ev1, Da, Db, g_gpu, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1_uhf_range(
                   ev1, 0u, split, Da, Db, g_r0, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1_uhf_range(
                   ev1, split, npairs, Da, Db, g_r1, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK,
               "GPU contract_2body_deriv1_uhf and range");

        expect(libaoint_contract_2body_deriv1(ev1, Dtot, g_ref, cws, js, 0.0, 0.0) ==
               LIBAOINT_OK &&
               libaoint_contract_2body_deriv1(ev1, Da, g_tmp, cws, 0.0, ks, 0.0) ==
               LIBAOINT_OK,
               "CPU 3-pass UHF d1 J + Ka");
        for (c = 0; c < ncoords; ++c) g_ref[c] += g_tmp[c];
        expect(libaoint_contract_2body_deriv1(ev1, Db, g_tmp, cws, 0.0, ks, 0.0) ==
               LIBAOINT_OK,
               "CPU 3-pass UHF d1 Kb");
        for (c = 0; c < ncoords; ++c) {
            g_ref[c] += g_tmp[c];
            g_r0[c] += g_r1[c];
        }
        arrays_close(g_gpu, g_ref, ncoords, 1e-11, 1e-11,
                     "C99 GPU contract_2body_deriv1_uhf vs 3-pass CPU");
        arrays_close(g_r0, g_ref, ncoords, 1e-11, 1e-11,
                     "C99 GPU contract_2body_deriv1_uhf_range additivity");

        free(g_gpu);
        free(g_r0);
        free(g_r1);
        free(g_ref);
        free(g_tmp);
        libaoint_evaluator_destroy(ev1);
    }

    /* 3. Open-shell UHF d2 (`contract_2body_deriv2_uhf` & `*_range`) + non-Coulomb fallback */
    {
        libaoint_evaluator_t* ev2 = libaoint_evaluator_create(
            obs_basis, obs_basis, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 0.0);
        const double js = 1.15;
        const double ks = 0.85;
        double* h_gpu = (double*)calloc(nhess, sizeof(double));
        double* h_r0 = (double*)calloc(nhess, sizeof(double));
        double* h_r1 = (double*)calloc(nhess, sizeof(double));
        double* h_ref = (double*)calloc(nhess, sizeof(double));
        double* h_tmp = (double*)calloc(nhess, sizeof(double));
        size_t npairs = 0, split = 0, idx;

        expect(ev2 != NULL &&
               libaoint_evaluator_set_erfx(ev2, 0.50, 0.80, 0.25) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev2, 1.10) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_num_bra_pairs(ev2, &npairs) == LIBAOINT_OK,
               "configure 4c UHF d2 erfx Evaluator");
        split = npairs / 2u;

        expect(libaoint_gpu_contract_2body_deriv2_uhf(
                   ev2, Da, Db, h_gpu, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv2_uhf_range(
                   ev2, 0u, split, Da, Db, h_r0, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv2_uhf_range(
                   ev2, split, npairs, Da, Db, h_r1, gws, js, ks, 0.0, dna, dnb) == LIBAOINT_OK,
               "GPU contract_2body_deriv2_uhf and range");

        expect(libaoint_contract_2body_deriv2(ev2, Dtot, h_ref, cws, js, 0.0, 0.0) ==
               LIBAOINT_OK &&
               libaoint_contract_2body_deriv2(ev2, Da, h_tmp, cws, 0.0, ks, 0.0) ==
               LIBAOINT_OK,
               "CPU 3-pass UHF d2 J + Ka");
        for (idx = 0; idx < nhess; ++idx) h_ref[idx] += h_tmp[idx];
        expect(libaoint_contract_2body_deriv2(ev2, Db, h_tmp, cws, 0.0, ks, 0.0) ==
               LIBAOINT_OK,
               "CPU 3-pass UHF d2 Kb");
        for (idx = 0; idx < nhess; ++idx) {
            h_ref[idx] += h_tmp[idx];
            h_r0[idx] += h_r1[idx];
        }
        arrays_close(h_gpu, h_ref, nhess, 1e-10, 1e-10,
                     "C99 GPU contract_2body_deriv2_uhf vs 3-pass CPU");
        arrays_close(h_r0, h_ref, nhess, 1e-10, 1e-10,
                     "C99 GPU contract_2body_deriv2_uhf_range additivity");

        /* Non-Coulomb (`LIBAOINT_OP_CGTG`) error vs CPU fallback */
        {
            const double gem_exp[1] = {0.75};
            const double gem_cf[1] = {1.0};
            libaoint_evaluator_t* ev_nc0 = libaoint_evaluator_create(
                obs_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
            libaoint_evaluator_t* ev_nc1 = libaoint_evaluator_create(
                obs_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
            libaoint_evaluator_t* ev_nc2 = libaoint_evaluator_create(
                obs_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 2, 0.0);
            double* J_fb = (double*)calloc(2u * mat_elems, sizeof(double));
            double* g_fb = (double*)calloc(ncoords, sizeof(double));
            double* h_fb = (double*)calloc(nhess, sizeof(double));

            expect(ev_nc0 != NULL && ev_nc1 != NULL && ev_nc2 != NULL &&
                   libaoint_evaluator_set_geminal(ev_nc0, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
                   libaoint_evaluator_set_geminal(ev_nc1, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
                   libaoint_evaluator_set_geminal(ev_nc2, 1, gem_exp, gem_cf) == LIBAOINT_OK,
                   "create 4c cgtg d0/d1/d2 Evaluators");

            expect(libaoint_gpu_contract_fock_batch(
                       ev_nc0, 2u, D_batch, J_fb, NULL, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv1_uhf(
                       ev_nc1, Da, Db, g_fb, gws, 1.0, 1.0, 0.0, NULL, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv2_uhf(
                       ev_nc2, Da, Db, h_fb, gws, 1.0, 1.0, 0.0, NULL, NULL) == LIBAOINT_OK,
                   "Phase 9 functions run cgtg natively on FALLBACK_ERROR");

            free(J_fb);
            free(g_fb);
            free(h_fb);
            libaoint_evaluator_destroy(ev_nc2);
            libaoint_evaluator_destroy(ev_nc1);
            libaoint_evaluator_destroy(ev_nc0);
        }

        free(h_gpu);
        free(h_r0);
        free(h_r1);
        free(h_ref);
        free(h_tmp);
        libaoint_evaluator_destroy(ev2);
    }

    libaoint_gpu_shell_block_norms_destroy(dnb);
    libaoint_gpu_shell_block_norms_destroy(dna);
    libaoint_gpu_shell_block_norms_destroy(env_norms);
    free(Dtot);
    free(D_batch);
}

static void test_phase10_grid_potential_contractions(
    libaoint_gpu_workspace_t* gws,
    const libaoint_shell_t* const obs_shells[3],
    const libaoint_basis_t* obs_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t mat_elems = nbf * nbf;
    const int natoms = libaoint_basis_natoms(obs_basis);
    const size_t ncoords_atoms = (size_t)(3 * natoms);
    const size_t nhess_atoms = ncoords_atoms * ncoords_atoms;
    const size_t ngrids = 7u;

    double grids_xyz[21];
    double weights[7];
    double* D = (double*)calloc(mat_elems, sizeof(double));
    size_t g, p, q;

    for (g = 0; g < ngrids; ++g) {
        const double t = 0.4 * (double)(g + 1);
        grids_xyz[3 * g + 0] = 1.2 * cos(t) + 0.15;
        grids_xyz[3 * g + 1] = -1.05 * sin(0.9 * t) + 0.2;
        grids_xyz[3 * g + 2] = 0.85 * cos(1.2 * t - 0.3) - 0.1;
        weights[g] = 0.35 * sin(1.1 * t + 0.25);
    }
    for (p = 0; p < nbf; ++p) {
        for (q = 0; q < nbf; ++q) {
            D[p * nbf + q] = 0.14 * sin(0.7 * (double)(p + 1) - 0.35 * (double)(q + 2));
        }
    }

    /* 1. d0: to_grids (ESP) & from_grids (V_out) */
    {
        libaoint_grid_engine_t* eng0 = libaoint_grid_engine_create(3, 0);
        double* esp_gpu = (double*)calloc(ngrids, sizeof(double));
        double* esp_ref = (double*)calloc(ngrids, sizeof(double));
        double* V_gpu = (double*)calloc(mat_elems, sizeof(double));
        double* V_ref = (double*)calloc(mat_elems, sizeof(double));
        double* tile = (double*)calloc(ngrids * 36u, sizeof(double));
        int i, j;

        expect(eng0 != NULL &&
               libaoint_grid_engine_set_attenuation(eng0, 0.30, 0.55, 0.50) == LIBAOINT_OK &&
               libaoint_grid_engine_prescale_by(eng0, 1.15) == LIBAOINT_OK,
               "configure grid engine d0");

        expect(libaoint_gpu_contract_grid_potential_to_grids(
                   NULL, obs_basis, D, ngrids, grids_xyz, esp_gpu, gws) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_grid_potential_from_grids(
                   eng0, obs_basis, ngrids, grids_xyz, NULL, V_gpu, gws) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_grid_potential_deriv1(
                   eng0, obs_basis, D, ngrids, grids_xyz, weights, NULL, NULL, gws) ==
                   LIBAOINT_ERR_LOGIC,
               "validate error handling on grid contraction C ABI");

        expect(libaoint_gpu_contract_grid_potential_to_grids(
                   eng0, obs_basis, D, ngrids, grids_xyz, esp_gpu, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_from_grids(
                   eng0, obs_basis, ngrids, grids_xyz, weights, V_gpu, gws) == LIBAOINT_OK,
               "GPU contract_grid_potential_to_grids and from_grids d0");

        for (i = 0; i < 3; ++i) {
            const size_t ni = libaoint_basis_shell_size(obs_basis, i);
            const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
            for (j = 0; j < 3; ++j) {
                const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                size_t a, b;
                expect(libaoint_grid_engine_compute(
                           eng0, obs_shells[i], obs_shells[j], ngrids, grids_xyz, tile) ==
                       LIBAOINT_OK,
                       "CPU grid_engine_compute d0");
                for (g = 0; g < ngrids; ++g) {
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            const double v = tile[(g * ni + a) * nj + b];
                            esp_ref[g] += D[(bfi + a) * nbf + (bfj + b)] * v;
                            V_ref[(bfi + a) * nbf + (bfj + b)] += weights[g] * v;
                        }
                    }
                }
            }
        }
        arrays_close(esp_gpu, esp_ref, ngrids, 1e-12, 1e-11,
                     "C99 GPU contract_grid_potential_to_grids d0");
        arrays_close(V_gpu, V_ref, mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_grid_potential_from_grids d0");

        free(tile);
        free(V_ref);
        free(V_gpu);
        free(esp_ref);
        free(esp_gpu);
        libaoint_grid_engine_destroy(eng0);
    }

    /* 2. d1: to_grids (`[ngrids, 3]`) & contract_grid_potential_deriv1 */
    {
        libaoint_grid_engine_t* eng1 = libaoint_grid_engine_create(3, 1);
        double* fld_gpu = (double*)calloc(3u * ngrids, sizeof(double));
        double* fld_ref = (double*)calloc(3u * ngrids, sizeof(double));
        double* ga_gpu = (double*)calloc(ncoords_atoms, sizeof(double));
        double* ga_ref = (double*)calloc(ncoords_atoms, sizeof(double));
        double* gg_gpu = (double*)calloc(3u * ngrids, sizeof(double));
        double* gg_ref = (double*)calloc(3u * ngrids, sizeof(double));
        double* tile = (double*)calloc(9u * ngrids * 36u, sizeof(double));
        int i, j;

        expect(eng1 != NULL &&
               libaoint_grid_engine_set_attenuation(eng1, 0.30, 0.55, 0.50) == LIBAOINT_OK &&
               libaoint_grid_engine_prescale_by(eng1, 1.15) == LIBAOINT_OK,
               "configure grid engine d1");

        expect(libaoint_gpu_contract_grid_potential_to_grids(
                   eng1, obs_basis, D, ngrids, grids_xyz, fld_gpu, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_deriv1(
                   eng1, obs_basis, D, ngrids, grids_xyz, weights, ga_gpu, gg_gpu, gws) ==
                   LIBAOINT_OK,
               "GPU contract_grid_potential_to_grids d1 and deriv1");

        for (i = 0; i < 3; ++i) {
            const int ai = libaoint_basis_shell_atom(obs_basis, i);
            const size_t ni = libaoint_basis_shell_size(obs_basis, i);
            const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
            for (j = 0; j < 3; ++j) {
                const int aj = libaoint_basis_shell_atom(obs_basis, j);
                const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                const size_t blk = ni * nj;
                size_t a, b;
                int ax;
                expect(libaoint_grid_engine_compute(
                           eng1, obs_shells[i], obs_shells[j], ngrids, grids_xyz, tile) ==
                       LIBAOINT_OK,
                       "CPU grid_engine_compute d1");
                for (g = 0; g < ngrids; ++g) {
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            const double d_mn = D[(bfi + a) * nbf + (bfj + b)];
                            const size_t elem = a * nj + b;
                            for (ax = 0; ax < 3; ++ax) {
                                const double dA = tile[((size_t)ax * ngrids + g) * blk + elem];
                                const double dB = tile[((size_t)(3 + ax) * ngrids + g) * blk + elem];
                                const double dG = tile[((size_t)(6 + ax) * ngrids + g) * blk + elem];
                                fld_ref[3u * g + (size_t)ax] += d_mn * dG;
                                gg_ref[3u * g + (size_t)ax] += weights[g] * d_mn * dG;
                                ga_ref[3 * ai + ax] += weights[g] * d_mn * dA;
                                ga_ref[3 * aj + ax] += weights[g] * d_mn * dB;
                            }
                        }
                    }
                }
            }
        }
        arrays_close(fld_gpu, fld_ref, 3u * ngrids, 1e-11, 1e-11,
                     "C99 GPU contract_grid_potential_to_grids d1");
        arrays_close(ga_gpu, ga_ref, ncoords_atoms, 1e-11, 1e-11,
                     "C99 GPU contract_grid_potential_deriv1 grad_atoms");
        arrays_close(gg_gpu, gg_ref, 3u * ngrids, 1e-11, 1e-11,
                     "C99 GPU contract_grid_potential_deriv1 grad_grids");

        free(tile);
        free(gg_ref);
        free(gg_gpu);
        free(ga_ref);
        free(ga_gpu);
        free(fld_ref);
        free(fld_gpu);
        libaoint_grid_engine_destroy(eng1);
    }

    /* 3. d2: to_grids (`[ngrids, 6]`) & contract_grid_potential_deriv2 */
    {
        libaoint_grid_engine_t* eng2 = libaoint_grid_engine_create(3, 2);
        const size_t ncross = ncoords_atoms * 3u * ngrids;
        double* efg_gpu = (double*)calloc(6u * ngrids, sizeof(double));
        double* efg_ref = (double*)calloc(6u * ngrids, sizeof(double));
        double* ha_gpu = (double*)calloc(nhess_atoms, sizeof(double));
        double* ha_ref = (double*)calloc(nhess_atoms, sizeof(double));
        double* hg_gpu = (double*)calloc(6u * ngrids, sizeof(double));
        double* hg_ref = (double*)calloc(6u * ngrids, sizeof(double));
        double* hag_gpu = (double*)calloc(ncross, sizeof(double));
        double* hag_ref = (double*)calloc(ncross, sizeof(double));
        double* tile = (double*)calloc(45u * ngrids * 36u, sizeof(double));
        int i, j;

        expect(eng2 != NULL &&
               libaoint_grid_engine_set_attenuation(eng2, 0.30, 0.55, 0.50) == LIBAOINT_OK &&
               libaoint_grid_engine_prescale_by(eng2, 1.15) == LIBAOINT_OK,
               "configure grid engine d2");

        expect(libaoint_gpu_contract_grid_potential_to_grids(
                   eng2, obs_basis, D, ngrids, grids_xyz, efg_gpu, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_deriv2(
                   eng2, obs_basis, D, ngrids, grids_xyz, weights,
                   ha_gpu, hg_gpu, hag_gpu, gws) == LIBAOINT_OK,
               "GPU contract_grid_potential_to_grids d2 and deriv2");

        for (i = 0; i < 3; ++i) {
            const int ai = libaoint_basis_shell_atom(obs_basis, i);
            const size_t ni = libaoint_basis_shell_size(obs_basis, i);
            const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
            for (j = 0; j < 3; ++j) {
                const int aj = libaoint_basis_shell_atom(obs_basis, j);
                const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                const size_t blk = ni * nj;
                const int slot_atoms[2] = {ai, aj};
                size_t a, b, s;
                int c1, c2;
                expect(libaoint_grid_engine_compute(
                           eng2, obs_shells[i], obs_shells[j], ngrids, grids_xyz, tile) ==
                       LIBAOINT_OK,
                       "CPU grid_engine_compute d2");
                for (g = 0; g < ngrids; ++g) {
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            const double d_mn = D[(bfi + a) * nbf + (bfj + b)];
                            const size_t elem = a * nj + b;
                            int gg_uv = 0;
                            s = 0;
                            for (c1 = 0; c1 < 9; ++c1) {
                                for (c2 = c1; c2 < 9; ++c2, ++s) {
                                    const double val = tile[(s * ngrids + g) * blk + elem];
                                    if (c1 >= 6 && c2 >= 6) {
                                        efg_ref[6u * g + (size_t)gg_uv] += d_mn * val;
                                        hg_ref[6u * g + (size_t)gg_uv] += weights[g] * d_mn * val;
                                        ++gg_uv;
                                    } else if (c1 < 6 && c2 < 6) {
                                        const size_t r1 =
                                            (size_t)(3 * slot_atoms[c1 / 3] + (c1 % 3));
                                        const size_t r2 =
                                            (size_t)(3 * slot_atoms[c2 / 3] + (c2 % 3));
                                        ha_ref[r1 * ncoords_atoms + r2] += weights[g] * d_mn * val;
                                        if (c1 != c2) {
                                            ha_ref[r2 * ncoords_atoms + r1] +=
                                                weights[g] * d_mn * val;
                                        }
                                    } else {
                                        const size_t r1 =
                                            (size_t)(3 * slot_atoms[c1 / 3] + (c1 % 3));
                                        const size_t cg = 3u * g + (size_t)(c2 - 6);
                                        hag_ref[r1 * (3u * ngrids) + cg] +=
                                            weights[g] * d_mn * val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        arrays_close(efg_gpu, efg_ref, 6u * ngrids, 1e-10, 1e-10,
                     "C99 GPU contract_grid_potential_to_grids d2");
        arrays_close(ha_gpu, ha_ref, nhess_atoms, 1e-10, 1e-10,
                     "C99 GPU contract_grid_potential_deriv2 hess_atoms");
        arrays_close(hg_gpu, hg_ref, 6u * ngrids, 1e-10, 1e-10,
                     "C99 GPU contract_grid_potential_deriv2 hess_grids_diag");
        arrays_close(hag_gpu, hag_ref, ncross, 1e-10, 1e-10,
                     "C99 GPU contract_grid_potential_deriv2 hess_atom_grid");

        free(tile);
        free(hag_ref);
        free(hag_gpu);
        free(hg_ref);
        free(hg_gpu);
        free(ha_ref);
        free(ha_gpu);
        free(efg_ref);
        free(efg_gpu);
        libaoint_grid_engine_destroy(eng2);
    }

    free(D);
}

static void test_phase11_overlap3c_contractions(
    libaoint_gpu_workspace_t* gws,
    const libaoint_shell_t* const* obs_shells,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const int natoms_obs = libaoint_basis_natoms(obs_basis);
    const int natoms_aux = libaoint_basis_natoms(aux_basis);
    const int natoms = (natoms_aux > natoms_obs) ? natoms_aux : natoms_obs;
    const size_t ncoords = (size_t)(3 * natoms);
    const size_t mat_elems = nbf * nbf;
    double* D = (double*)calloc(mat_elems, sizeof(double));
    double* c_aux = (double*)calloc(naux, sizeof(double));
    double* c_single = (double*)calloc(nbf, sizeof(double));
    libaoint_shell_block_norms_t* dnorms = NULL;
    size_t k;

    expect(D != NULL && c_aux != NULL && c_single != NULL,
           "allocate Phase 11 overlap3c contraction inputs");
    if (!D || !c_aux || !c_single) {
        free(c_single);
        free(c_aux);
        free(D);
        return;
    }

    for (k = 0; k < mat_elems; ++k) {
        D[k] = 0.21 * sin(0.39 * (double)(k + 1));
    }
    for (k = 0; k < naux; ++k) {
        c_aux[k] = 0.27 * cos(0.47 * (double)(k + 1));
    }
    for (k = 0; k < nbf; ++k) {
        c_single[k] = 0.24 * cos(0.31 * (double)(k + 2));
    }
    dnorms = libaoint_gpu_shell_block_norms_create(obs_basis, D);
    expect(dnorms != NULL, "create ShellBlockNorms for Phase 11 overlap3c");

    /* 1. d0: dual-basis (aux_basis, obs_basis) & single-basis (obs_basis, NULL) */
    {
        libaoint_overlap3c_engine_t* eng0 = libaoint_overlap3c_engine_create(3, 0);
        double* s_dual = (double*)calloc(naux, sizeof(double));
        double* V_dual = (double*)calloc(mat_elems, sizeof(double));
        double* blk_dual = (double*)calloc(naux * mat_elems, sizeof(double));
        double* s_ref = (double*)calloc(naux, sizeof(double));
        double* V_ref = (double*)calloc(mat_elems, sizeof(double));
        double* s_sing = (double*)calloc(nbf, sizeof(double));
        double* s_sing_ref = (double*)calloc(nbf, sizeof(double));
        double* tile = (double*)calloc(125u, sizeof(double));
        size_t p_idx, mu, nu;
        int p, i, j;

        expect(eng0 != NULL &&
               libaoint_overlap3c_engine_prescale_by(eng0, 1.16) == LIBAOINT_OK,
               "configure overlap3c engine d0");

        expect(libaoint_gpu_contract_overlap3c_to_aux(
                   NULL, aux_basis, obs_basis, D, s_dual, gws, -1.0, NULL) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_overlap3c_from_aux(
                   eng0, aux_basis, obs_basis, NULL, V_dual, gws, -1.0) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_overlap3c_deriv1(
                   eng0, aux_basis, obs_basis, c_aux, D, s_dual, gws, -1.0, NULL) ==
                   LIBAOINT_ERR_LOGIC,
               "validate error handling on overlap3c contraction C ABI");

        expect(libaoint_gpu_contract_overlap3c_to_aux(
                   eng0, aux_basis, obs_basis, D, s_dual, gws, 1e-14, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_overlap3c_from_aux(
                   eng0, aux_basis, obs_basis, c_aux, V_dual, gws, 1e-14) == LIBAOINT_OK &&
               libaoint_gpu_overlap3c_compute_block_multi(
                   eng0, aux_basis, 0, 2, obs_basis, 0, 3, obs_basis, 0, 3, blk_dual, gws) ==
                   LIBAOINT_OK,
               "GPU contract_overlap3c_to_aux and from_aux dual-basis d0");

        for (p_idx = 0; p_idx < naux; ++p_idx) {
            for (mu = 0; mu < nbf; ++mu) {
                for (nu = 0; nu < nbf; ++nu) {
                    const double v = blk_dual[(p_idx * nbf + mu) * nbf + nu];
                    s_ref[p_idx] += v * D[mu * nbf + nu];
                    V_ref[mu * nbf + nu] += c_aux[p_idx] * v;
                }
            }
        }
        arrays_close(s_dual, s_ref, naux, 1e-12, 1e-11,
                     "C99 GPU contract_overlap3c_to_aux dual d0");
        arrays_close(V_dual, V_ref, mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_overlap3c_from_aux dual d0");

        /* Single-basis alias (`obs_basis == NULL`) vs CPU `libaoint_overlap3c_engine_compute` */
        expect(libaoint_gpu_contract_overlap3c_to_aux(
                   eng0, obs_basis, NULL, D, s_sing, gws, -1.0, dnorms) == LIBAOINT_OK,
               "GPU contract_overlap3c_to_aux single-basis alias");
        for (p = 0; p < 3; ++p) {
            const size_t np = libaoint_basis_shell_size(obs_basis, p);
            const size_t bfp = libaoint_basis_shell_bf_offset(obs_basis, p);
            for (i = 0; i < 3; ++i) {
                const size_t ni = libaoint_basis_shell_size(obs_basis, i);
                const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
                for (j = 0; j < 3; ++j) {
                    const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                    const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                    size_t a, b, c;
                    expect(libaoint_overlap3c_engine_compute(
                               eng0, obs_shells[p], obs_shells[i], obs_shells[j], tile) ==
                           LIBAOINT_OK,
                           "CPU overlap3c_engine_compute d0");
                    for (a = 0; a < np; ++a)
                        for (b = 0; b < ni; ++b)
                            for (c = 0; c < nj; ++c)
                                s_sing_ref[bfp + a] +=
                                    tile[(a * ni + b) * nj + c] * D[(bfi + b) * nbf + (bfj + c)];
                }
            }
        }
        arrays_close(s_sing, s_sing_ref, nbf, 1e-12, 1e-11,
                     "C99 GPU contract_overlap3c_to_aux single-basis vs CPU");

        free(tile);
        free(s_sing_ref);
        free(s_sing);
        free(V_ref);
        free(s_ref);
        free(blk_dual);
        free(V_dual);
        free(s_dual);
        libaoint_overlap3c_engine_destroy(eng0);
    }

    /* 2. d1 & d2 single-basis (`obs_basis, NULL`) vs CPU `libaoint_overlap3c_engine_compute` */
    {
        libaoint_overlap3c_engine_t* eng1 = libaoint_overlap3c_engine_create(3, 1);
        libaoint_overlap3c_engine_t* eng2 = libaoint_overlap3c_engine_create(3, 2);
        double* g_gpu = (double*)calloc(ncoords, sizeof(double));
        double* g_ref = (double*)calloc(ncoords, sizeof(double));
        double* h_gpu = (double*)calloc(ncoords * ncoords, sizeof(double));
        double* h_ref = (double*)calloc(ncoords * ncoords, sizeof(double));
        double* tile1 = (double*)calloc(9u * 125u, sizeof(double));
        double* tile2 = (double*)calloc(45u * 125u, sizeof(double));
        int p, i, j;

        expect(eng1 != NULL && eng2 != NULL &&
               libaoint_overlap3c_engine_prescale_by(eng1, 1.11) == LIBAOINT_OK &&
               libaoint_overlap3c_engine_prescale_by(eng2, 1.07) == LIBAOINT_OK,
               "configure overlap3c engines d1 and d2");

        expect(libaoint_gpu_contract_overlap3c_deriv1(
                   eng1, obs_basis, NULL, c_single, D, g_gpu, gws, -1.0, dnorms) == LIBAOINT_OK &&
               libaoint_gpu_contract_overlap3c_deriv2(
                   eng2, obs_basis, NULL, c_single, D, h_gpu, gws, -1.0, dnorms) == LIBAOINT_OK,
               "GPU contract_overlap3c_deriv1 and deriv2");

        for (p = 0; p < 3; ++p) {
            const int ap = libaoint_basis_shell_atom(obs_basis, p);
            const size_t np = libaoint_basis_shell_size(obs_basis, p);
            const size_t bfp = libaoint_basis_shell_bf_offset(obs_basis, p);
            for (i = 0; i < 3; ++i) {
                const int ai = libaoint_basis_shell_atom(obs_basis, i);
                const size_t ni = libaoint_basis_shell_size(obs_basis, i);
                const size_t bfi = libaoint_basis_shell_bf_offset(obs_basis, i);
                for (j = 0; j < 3; ++j) {
                    const int aj = libaoint_basis_shell_atom(obs_basis, j);
                    const size_t nj = libaoint_basis_shell_size(obs_basis, j);
                    const size_t bfj = libaoint_basis_shell_bf_offset(obs_basis, j);
                    const size_t vol = np * ni * nj;
                    const int atoms3[3] = {ap, ai, aj};
                    size_t a, b, c;

                    expect(libaoint_overlap3c_engine_compute(
                               eng1, obs_shells[p], obs_shells[i], obs_shells[j], tile1) ==
                           LIBAOINT_OK &&
                           libaoint_overlap3c_engine_compute(
                               eng2, obs_shells[p], obs_shells[i], obs_shells[j], tile2) ==
                           LIBAOINT_OK,
                           "CPU overlap3c_engine_compute d1 and d2");

                    for (a = 0; a < np; ++a) {
                        for (b = 0; b < ni; ++b) {
                            for (c = 0; c < nj; ++c) {
                                const double w =
                                    c_single[bfp + a] * D[(bfi + b) * nbf + (bfj + c)];
                                const size_t idx = (a * ni + b) * nj + c;
                                int slot, ax, c1, c2;
                                size_t s = 0;
                                for (slot = 0; slot < 3; ++slot) {
                                    if (atoms3[slot] < 0) continue;
                                    for (ax = 0; ax < 3; ++ax) {
                                        g_ref[(size_t)(3 * atoms3[slot] + ax)] +=
                                            w * tile1[(size_t)(3 * slot + ax) * vol + idx];
                                    }
                                }
                                for (c1 = 0; c1 < 9; ++c1) {
                                    for (c2 = c1; c2 < 9; ++c2, ++s) {
                                        const int a1 = atoms3[c1 / 3];
                                        const int a2 = atoms3[c2 / 3];
                                        if (a1 >= 0 && a2 >= 0) {
                                            const size_t r1 = (size_t)(3 * a1 + (c1 % 3));
                                            const size_t r2 = (size_t)(3 * a2 + (c2 % 3));
                                            const double val = w * tile2[s * vol + idx];
                                            h_ref[r1 * ncoords + r2] += val;
                                            if (c1 != c2) {
                                                h_ref[r2 * ncoords + r1] += val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        arrays_close(g_gpu, g_ref, ncoords, 1e-11, 1e-10,
                     "C99 GPU contract_overlap3c_deriv1 vs CPU");
        arrays_close(h_gpu, h_ref, ncoords * ncoords, 1e-10, 1e-10,
                     "C99 GPU contract_overlap3c_deriv2 vs CPU");

        free(tile2);
        free(tile1);
        free(h_ref);
        free(h_gpu);
        free(g_ref);
        free(g_gpu);
        libaoint_overlap3c_engine_destroy(eng2);
        libaoint_overlap3c_engine_destroy(eng1);
    }

    libaoint_gpu_shell_block_norms_destroy(dnorms);
    free(c_single);
    free(c_aux);
    free(D);
}

static void test_phase12_3c_batch_and_half_transform(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t mat_elems = nbf * nbf;
    const size_t ndens = 6u; /* > 4 to cross kMaxDf3cBatchSubSize = 4 */
    const size_t nmo = 5u;

    double* D_batch = (double*)calloc(ndens * mat_elems, sizeof(double));
    double* c_aux_batch = (double*)calloc(ndens * naux, sizeof(double));
    double* C_mo = (double*)calloc(nbf * nmo, sizeof(double));
    libaoint_shell_block_norms_t* env_norms = NULL;
    size_t d, mu, nu, p, m;
    int bk_idx;

    for (mu = 0; mu < nbf; ++mu) {
        for (nu = 0; nu < nbf; ++nu) {
            /* d=0: symmetric */
            D_batch[0 * mat_elems + mu * nbf + nu] =
                0.15 * cos(0.6 * (double)(mu + nu + 1));
            /* d=1: general non-symmetric */
            D_batch[1 * mat_elems + mu * nbf + nu] =
                0.13 * sin(0.8 * (double)(mu + 1) - 0.35 * (double)(nu + 2));
            /* d=2: strictly upper-triangular */
            if (mu < nu) {
                D_batch[2 * mat_elems + mu * nbf + nu] =
                    0.18 * cos(0.5 * (double)(mu + 2 * nu + 1));
            }
            /* d=3: zero */
            /* d=4: symmetric */
            D_batch[4 * mat_elems + mu * nbf + nu] =
                0.11 * sin(0.45 * (double)((mu + 1) * (nu + 1)));
            /* d=5: strictly lower-triangular */
            if (mu > nu) {
                D_batch[5 * mat_elems + mu * nbf + nu] =
                    0.16 * sin(0.7 * (double)(2 * mu + nu + 1));
            }
        }
    }
    for (d = 0; d < ndens; ++d) {
        for (p = 0; p < naux; ++p) {
            c_aux_batch[d * naux + p] =
                (d == 3u) ? 0.0 : 0.21 * sin(0.75 * (double)(p + 1) + 0.4 * (double)(d + 1));
        }
    }
    for (nu = 0; nu < nbf; ++nu) {
        for (m = 0; m < nmo; ++m) {
            C_mo[nu * nmo + m] = 0.23 * cos(0.5 * (double)(nu + 1) + 0.8 * (double)(m + 1));
        }
    }

    env_norms = libaoint_gpu_shell_block_norms_create_batch(obs_basis, ndens, D_batch);
    expect(env_norms != NULL, "create batch envelope norms for Phase 12 3c contractions");

    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 0, 0.0);

        const size_t naux_0 = libaoint_basis_shell_size(aux_basis, 0);
        const size_t naux_1 = libaoint_basis_shell_size(aux_basis, 1);
        double* blk = (double*)calloc(naux * nbf * nbf, sizeof(double));
        double* v_gpu = (double*)calloc(ndens * naux, sizeof(double));
        double* v_ref = (double*)calloc(ndens * naux, sizeof(double));
        double* J_gpu = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* J_ref = (double*)calloc(ndens * mat_elems, sizeof(double));
        double* B_gpu = (double*)calloc(naux * nbf * nmo, sizeof(double));
        double* B_ref = (double*)calloc(naux * nbf * nmo, sizeof(double));
        double* B_r0 = (double*)calloc(naux_0 * nbf * nmo, sizeof(double));
        double* B_r1 = (double*)calloc(naux_1 * nbf * nmo, sizeof(double));

        expect(ev0 != NULL &&
               libaoint_evaluator_set_erfx(ev0, 0.5, 0.85, 0.35) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev0, 1.1) == LIBAOINT_OK,
               "configure Phase 12 3c d0 erfx Evaluator");

        if (bk_idx == 0) {
            expect(libaoint_gpu_contract_3c_to_aux_batch(
                       NULL, ndens, D_batch, v_gpu, gws, 0.0, NULL) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_to_aux_batch(
                       ev0, ndens, NULL, v_gpu, gws, 0.0, NULL) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_from_aux_batch(
                       ev0, ndens, NULL, J_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_half_transform(
                       ev0, NULL, nmo, B_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_half_transform_aux_range(
                       ev0, -1, 1, C_mo, nmo, B_r0, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_half_transform_aux_range(
                       ev0, 0, 99, C_mo, nmo, B_r0, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "validate null/range arguments in Phase 12 C99 entry points");

            /* Zero-count no-op checks */
            expect(libaoint_gpu_contract_3c_to_aux_batch(
                       ev0, 0u, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_from_aux_batch(
                       ev0, 0u, NULL, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_half_transform(
                       ev0, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_half_transform_aux_range(
                       ev0, 1, 1, C_mo, nmo, NULL, gws, 0.0) == LIBAOINT_OK,
                   "Phase 12 zero-count calls succeed cleanly");
        }

        expect(libaoint_gpu_contract_3c_to_aux_batch(
                   ev0, ndens, D_batch, v_gpu, gws, 0.0, env_norms) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_from_aux_batch(
                   ev0, ndens, c_aux_batch, J_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform(
                   ev0, C_mo, nmo, B_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform_aux_range(
                   ev0, 0, 1, C_mo, nmo, B_r0, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform_aux_range(
                   ev0, 1, 2, C_mo, nmo, B_r1, gws, 0.0) == LIBAOINT_OK,
               "GPU Phase 12 3c batch RI-J and MO half-transform C99 calls");

        expect(libaoint_evaluator_compute3c_block(
                   ev0,
                   0, is_xs_xx ? 2 : 3,
                   0, 3,
                   0, is_xs_xx ? 3 : 2,
                   blk, cws, 0.0) == LIBAOINT_OK,
               "CPU compute3c_block reference for Phase 12");

        for (p = 0; p < naux; ++p) {
            for (mu = 0; mu < nbf; ++mu) {
                for (nu = 0; nu < nbf; ++nu) {
                    const double val = is_xs_xx
                        ? blk[(p * nbf + mu) * nbf + nu]
                        : blk[(mu * nbf + nu) * naux + p];
                    for (d = 0; d < ndens; ++d) {
                        v_ref[d * naux + p] += val * D_batch[d * mat_elems + mu * nbf + nu];
                        J_ref[d * mat_elems + mu * nbf + nu] += c_aux_batch[d * naux + p] * val;
                    }
                    for (m = 0; m < nmo; ++m) {
                        B_ref[(p * nbf + mu) * nmo + m] += val * C_mo[nu * nmo + m];
                    }
                }
            }
        }

        arrays_close(v_gpu, v_ref, ndens * naux, 1e-12, 1e-11,
                     "C99 GPU contract_3c_to_aux_batch vs CPU");
        arrays_close(J_gpu, J_ref, ndens * mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_3c_from_aux_batch vs CPU");
        arrays_close(B_gpu, B_ref, naux * nbf * nmo, 1e-12, 1e-11,
                     "C99 GPU contract_3c_half_transform vs CPU");
        arrays_close(B_r0, B_gpu, naux_0 * nbf * nmo, 1e-14, 1e-14,
                     "C99 GPU contract_3c_half_transform_aux_range [0,1)");
        arrays_close(B_r1, B_gpu + naux_0 * nbf * nmo, naux_1 * nbf * nmo, 1e-14, 1e-14,
                     "C99 GPU contract_3c_half_transform_aux_range [1,2)");

        free(B_r1);
        free(B_r0);
        free(B_ref);
        free(B_gpu);
        free(J_ref);
        free(J_gpu);
        free(v_ref);
        free(v_gpu);
        free(blk);
        libaoint_evaluator_destroy(ev0);
    }

    /* Non-Coulomb (`LIBAOINT_OP_CGTG`) error vs CPU fallback across Phase 12 entry points */
    {
        const double gem_exp[1] = {0.75};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        double* v_fb = (double*)calloc(2u * naux, sizeof(double));
        double* J_fb = (double*)calloc(2u * mat_elems, sizeof(double));
        double* B_fb = (double*)calloc(naux * nbf * nmo, sizeof(double));

        expect(ev_nc != NULL &&
               libaoint_evaluator_set_geminal(ev_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create Phase 12 3c cgtg Evaluator");
        expect(libaoint_gpu_contract_3c_to_aux_batch(
                   ev_nc, 2u, D_batch, v_fb, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_from_aux_batch(
                   ev_nc, 2u, c_aux_batch, J_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform(
                   ev_nc, C_mo, nmo, B_fb, gws, 0.0) == LIBAOINT_OK,
               "Phase 12 3c functions run cgtg natively on FALLBACK_ERROR");

        free(B_fb);
        free(J_fb);
        free(v_fb);
        libaoint_evaluator_destroy(ev_nc);
    }

    libaoint_gpu_shell_block_norms_destroy(env_norms);
    free(C_mo);
    free(c_aux_batch);
    free(D_batch);
}

static void test_phase13_3c_mo_transform_and_ri_exchange(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t mat_elems = nbf * nbf;
    const size_t nocc = 4u;
    const size_t nvir = 7u;
    const size_t nocc_b = 2u;

    double* C_occ = (double*)calloc(nbf * nocc, sizeof(double));
    double* C_vir = (double*)calloc(nbf * nvir, sizeof(double));
    double* C_beta = (double*)calloc(nbf * nocc_b, sizeof(double));
    double* V_inv = (double*)calloc(naux * naux, sizeof(double));
    size_t mu, nu, p, q, i, a;
    int bk_idx;

    for (mu = 0; mu < nbf; ++mu) {
        for (i = 0; i < nocc; ++i) {
            C_occ[mu * nocc + i] = 0.22 * cos(0.5 * (double)(mu + 1) + 0.7 * (double)(i + 1));
        }
        for (a = 0; a < nvir; ++a) {
            C_vir[mu * nvir + a] = 0.18 * sin(0.6 * (double)(mu + 2) - 0.35 * (double)(a + 1));
        }
        for (i = 0; i < nocc_b; ++i) {
            C_beta[mu * nocc_b + i] = 0.19 * sin(0.65 * (double)(mu + 1) + 0.4 * (double)(i + 2));
        }
    }
    for (p = 0; p < naux; ++p) {
        V_inv[p * naux + p] = 1.25 + 0.03 * (double)p;
        for (q = p + 1; q < naux; ++q) {
            const double val = 0.04 * cos(0.3 * (double)(p + q + 1));
            V_inv[p * naux + q] = val;
            V_inv[q * naux + p] = val;
        }
    }

    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 0, 0.0);

        const size_t naux_0 = libaoint_basis_shell_size(aux_basis, 0);
        const size_t naux_1 = libaoint_basis_shell_size(aux_basis, 1);
        double* blk = (double*)calloc(naux * nbf * nbf, sizeof(double));
        double* B_ia_gpu = (double*)calloc(naux * nocc * nvir, sizeof(double));
        double* B_ia_ref = (double*)calloc(naux * nocc * nvir, sizeof(double));
        double* B_ij_gpu = (double*)calloc(naux * nocc * nocc, sizeof(double));
        double* B_ij_ref = (double*)calloc(naux * nocc * nocc, sizeof(double));
        double* B_r0 = (double*)calloc(naux_0 * nocc * nvir, sizeof(double));
        double* B_r1 = (double*)calloc(naux_1 * nocc * nvir, sizeof(double));
        double* K_gpu = (double*)calloc(mat_elems, sizeof(double));
        double* K_ref = (double*)calloc(mat_elems, sizeof(double));
        double* K_batch_gpu = (double*)calloc(3u * mat_elems, sizeof(double));
        double* K_beta_ref = (double*)calloc(mat_elems, sizeof(double));
        double* B_half_occ = (double*)calloc(naux * nbf * nocc, sizeof(double));
        double* B_half_beta = (double*)calloc(naux * nbf * nocc_b, sizeof(double));
        const double* c_sets[3];
        size_t nmo_sets[3];

        c_sets[0] = C_occ;
        c_sets[1] = NULL;
        c_sets[2] = C_beta;
        nmo_sets[0] = nocc;
        nmo_sets[1] = 0u;
        nmo_sets[2] = nocc_b;

        expect(ev0 != NULL &&
               libaoint_evaluator_set_erfx(ev0, 0.5, 0.85, 0.35) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev0, 1.1) == LIBAOINT_OK,
               "configure Phase 13 3c d0 erfx Evaluator");

        if (bk_idx == 0) {
            expect(libaoint_gpu_contract_3c_mo_transform(
                       NULL, C_occ, nocc, C_vir, nvir, B_ia_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_transform(
                       ev0, NULL, nocc, C_vir, nvir, B_ia_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_transform_aux_range(
                       ev0, -1, 1, C_occ, nocc, C_vir, nvir, B_r0, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_transform_aux_range(
                       ev0, 0, 99, C_occ, nocc, C_vir, nvir, B_r0, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_ri_exchange(
                       ev0, NULL, C_occ, nocc, K_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_ri_exchange_batch(
                       ev0, V_inv, 3u, NULL, nmo_sets, K_batch_gpu, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "validate null/range arguments in Phase 13 C99 entry points");

            expect(libaoint_gpu_contract_3c_mo_transform(
                       ev0, NULL, 0u, C_vir, nvir, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_mo_transform_aux_range(
                       ev0, 1, 1, C_occ, nocc, C_vir, nvir, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange(
                       ev0, V_inv, NULL, 0u, K_gpu, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange_batch(
                       ev0, V_inv, 0u, NULL, NULL, NULL, gws, 0.0) == LIBAOINT_OK,
                   "Phase 13 zero-count calls succeed cleanly");
        }

        expect(libaoint_gpu_contract_3c_mo_transform(
                   ev0, C_occ, nocc, C_vir, nvir, B_ia_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform(
                   ev0, C_occ, nocc, C_occ, nocc, B_ij_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_aux_range(
                   ev0, 0, 1, C_occ, nocc, C_vir, nvir, B_r0, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_aux_range(
                   ev0, 1, 2, C_occ, nocc, C_vir, nvir, B_r1, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange(
                   ev0, V_inv, C_occ, nocc, K_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_batch(
                   ev0, V_inv, 3u, c_sets, nmo_sets, K_batch_gpu, gws, 0.0) == LIBAOINT_OK,
               "GPU Phase 13 3c MO transform and direct RI-K C99 calls");

        expect(libaoint_evaluator_compute3c_block(
                   ev0,
                   0, is_xs_xx ? 2 : 3,
                   0, 3,
                   0, is_xs_xx ? 3 : 2,
                   blk, cws, 0.0) == LIBAOINT_OK,
               "CPU compute3c_block reference for Phase 13");

        for (p = 0; p < naux; ++p) {
            for (mu = 0; mu < nbf; ++mu) {
                for (nu = 0; nu < nbf; ++nu) {
                    const double val = is_xs_xx
                        ? blk[(p * nbf + mu) * nbf + nu]
                        : blk[(mu * nbf + nu) * naux + p];
                    for (i = 0; i < nocc; ++i) {
                        B_half_occ[(p * nbf + mu) * nocc + i] += val * C_occ[nu * nocc + i];
                    }
                    for (i = 0; i < nocc_b; ++i) {
                        B_half_beta[(p * nbf + mu) * nocc_b + i] += val * C_beta[nu * nocc_b + i];
                    }
                }
            }
        }

        for (p = 0; p < naux; ++p) {
            for (mu = 0; mu < nbf; ++mu) {
                for (i = 0; i < nocc; ++i) {
                    const double b_pmi = B_half_occ[(p * nbf + mu) * nocc + i];
                    for (a = 0; a < nvir; ++a) {
                        B_ia_ref[(p * nocc + i) * nvir + a] += b_pmi * C_vir[mu * nvir + a];
                    }
                    for (q = 0; q < nocc; ++q) {
                        B_ij_ref[(p * nocc + i) * nocc + q] += b_pmi * C_occ[mu * nocc + q];
                    }
                }
            }
        }

        for (p = 0; p < naux; ++p) {
            for (q = 0; q < naux; ++q) {
                const double vpq = V_inv[p * naux + q];
                for (mu = 0; mu < nbf; ++mu) {
                    for (nu = 0; nu < nbf; ++nu) {
                        double dot_a = 0.0;
                        double dot_b = 0.0;
                        for (i = 0; i < nocc; ++i) {
                            dot_a += B_half_occ[(p * nbf + mu) * nocc + i] *
                                     B_half_occ[(q * nbf + nu) * nocc + i];
                        }
                        for (i = 0; i < nocc_b; ++i) {
                            dot_b += B_half_beta[(p * nbf + mu) * nocc_b + i] *
                                     B_half_beta[(q * nbf + nu) * nocc_b + i];
                        }
                        K_ref[mu * nbf + nu] += vpq * dot_a;
                        K_beta_ref[mu * nbf + nu] += vpq * dot_b;
                    }
                }
            }
        }

        arrays_close(B_ia_gpu, B_ia_ref, naux * nocc * nvir, 1e-12, 1e-11,
                     "C99 GPU contract_3c_mo_transform (P|ia)");
        arrays_close(B_ij_gpu, B_ij_ref, naux * nocc * nocc, 1e-12, 1e-11,
                     "C99 GPU contract_3c_mo_transform aliased (P|ij)");
        arrays_close(B_r0, B_ia_gpu, naux_0 * nocc * nvir, 1e-14, 1e-14,
                     "C99 GPU contract_3c_mo_transform_aux_range [0,1)");
        arrays_close(B_r1, B_ia_gpu + naux_0 * nocc * nvir, naux_1 * nocc * nvir, 1e-14, 1e-14,
                     "C99 GPU contract_3c_mo_transform_aux_range [1,2)");
        arrays_close(K_gpu, K_ref, mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_3c_ri_exchange vs CPU");
        arrays_close(K_batch_gpu, K_ref, mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_3c_ri_exchange_batch alpha");
        arrays_close(K_batch_gpu + 2u * mat_elems, K_beta_ref, mat_elems, 1e-12, 1e-11,
                     "C99 GPU contract_3c_ri_exchange_batch beta");

        free(B_half_beta);
        free(B_half_occ);
        free(K_beta_ref);
        free(K_batch_gpu);
        free(K_ref);
        free(K_gpu);
        free(B_r1);
        free(B_r0);
        free(B_ij_ref);
        free(B_ij_gpu);
        free(B_ia_ref);
        free(B_ia_gpu);
        free(blk);
        libaoint_evaluator_destroy(ev0);
    }

    /* Non-Coulomb (`LIBAOINT_OP_CGTG`) error vs CPU fallback */
    {
        const double gem_exp[1] = {0.75};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        double* B_fb = (double*)calloc(naux * nocc * nvir, sizeof(double));
        double* K_fb = (double*)calloc(mat_elems, sizeof(double));

        expect(ev_nc != NULL &&
               libaoint_evaluator_set_geminal(ev_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create Phase 13 3c cgtg Evaluator");
        expect(libaoint_gpu_contract_3c_mo_transform(
                   ev_nc, C_occ, nocc, C_vir, nvir, B_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange(
                   ev_nc, V_inv, C_occ, nocc, K_fb, gws, 0.0) == LIBAOINT_OK,
               "Phase 13 3c functions run cgtg natively on FALLBACK_ERROR");

        free(K_fb);
        free(B_fb);
        libaoint_evaluator_destroy(ev_nc);
    }

    free(V_inv);
    free(C_beta);
    free(C_vir);
    free(C_occ);
}

static void test_phase14_cphf_deriv1_matrices(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const int natoms = libaoint_basis_natoms(obs_basis);
    const size_t ncoords = (size_t)(3 * natoms);
    const size_t mat_elems = nbf * nbf;
    const size_t tot_1comp = ncoords * mat_elems;
    double* D_sym = (double*)calloc(mat_elems, sizeof(double));
    double* D_gen = (double*)calloc(mat_elems, sizeof(double));
    size_t p, q;

    expect(D_sym != NULL && D_gen != NULL, "allocate Phase 14 density matrices");
    if (!D_sym || !D_gen) {
        free(D_gen);
        free(D_sym);
        return;
    }

    for (p = 0; p < nbf; ++p) {
        for (q = 0; q < nbf; ++q) {
            D_sym[p * nbf + q] = 0.15 * cos(0.43 * (double)(p + q + 1));
            D_gen[p * nbf + q] = 0.13 * sin(0.61 * (double)(p + 1) - 0.29 * (double)(q + 2));
        }
    }

    /* 1. 1-body d1 matrices: nuclear QM/MM + opVop + coord_range + error checks */
    {
        const double q_charges[4] = {3.0, 2.0, 1.5, -0.6};
        const double q_coords[12] = {
            0.0, 0.0, 0.0,
            0.7, -0.3, 0.4,
            -0.4, 0.6, -0.2,
            1.1, -0.8, 0.7
        };
        const double q_zetas[4] = {0.0, 3.2, 0.0, 0.0};
        const int charge_atoms[4] = {0, 1, 2, -1};

        libaoint_evaluator_t* ev_nuc = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_X_X, 1, 0.0);
        libaoint_evaluator_t* ev_opv = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_OPVOP, LIBAOINT_BRAKET_X_X, 1, 0.0);
        libaoint_evaluator_t* ev_d0 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_OVERLAP, LIBAOINT_BRAKET_X_X, 0, 0.0);

        double* V_d = (double*)calloc(tot_1comp, sizeof(double));
        double* V_cat = (double*)calloc(tot_1comp, sizeof(double));
        double* g_ref = (double*)calloc(ncoords, sizeof(double));
        double* g_dot = (double*)calloc(ncoords, sizeof(double));
        double* O_opv = (double*)calloc(4u * tot_1comp, sizeof(double));
        double* D_4c = (double*)calloc(4u * mat_elems, sizeof(double));
        size_t x, idx;

        expect(ev_nuc != NULL && ev_opv != NULL && ev_d0 != NULL &&
               V_d != NULL && V_cat != NULL && g_ref != NULL &&
               g_dot != NULL && O_opv != NULL && D_4c != NULL,
               "allocate Phase 14 1-body d1 C99 buffers");

        expect(libaoint_evaluator_set_gaussian_charges(
                   ev_nuc, 4, q_charges, q_coords, q_zetas) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev_nuc, 1.12) == LIBAOINT_OK &&
               libaoint_evaluator_set_gaussian_charges(
                   ev_opv, 4, q_charges, q_coords, q_zetas) == LIBAOINT_OK,
               "configure Phase 14 nuclear & opVop d1 Evaluators");

        expect(libaoint_gpu_compute_1body_deriv1_matrices(
                   NULL, V_d, gws, 0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_compute_1body_deriv1_matrices(
                   ev_d0, V_d, gws, 0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_compute_1body_deriv1_matrices(
                   ev_nuc, V_d, gws, 0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
                   ev_nuc, 5u, 3u, V_d, gws, 4, charge_atoms) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
                   ev_nuc, 0u, ncoords + 1u, V_d, gws, 4, charge_atoms) == LIBAOINT_ERR_INVALID_ARG,
               "validate error handling on compute_1body_deriv1_matrices C ABI");

        expect(libaoint_gpu_compute_1body_deriv1_matrices(
                   ev_nuc, V_d, gws, 4, charge_atoms) == LIBAOINT_OK &&
               libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
                   ev_nuc, 0u, 4u, V_cat, gws, 4, charge_atoms) == LIBAOINT_OK &&
               libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
                   ev_nuc, 4u, ncoords, V_cat + 4u * mat_elems, gws, 4, charge_atoms) ==
                   LIBAOINT_OK &&
               libaoint_gpu_contract_1body_deriv1(
                   ev_nuc, D_gen, g_ref, gws, 4, charge_atoms) == LIBAOINT_OK,
               "run C99 compute_1body_deriv1_matrices and coord_range on nuclear QM/MM");

        arrays_close(V_cat, V_d, tot_1comp, 1e-13, 1e-13,
                     "C99 compute_1body_deriv1_matrices_coord_range concatenation");

        for (x = 0; x < ncoords; ++x) {
            double s = 0.0;
            for (idx = 0; idx < mat_elems; ++idx) {
                s += D_gen[idx] * V_d[x * mat_elems + idx];
            }
            g_dot[x] = s;
        }
        arrays_close(g_dot, g_ref, ncoords, 1e-12, 1e-11,
                     "C99 nuclear d1 <D, V^(x)> matches contract_1body_deriv1");

        /* 4-component relativistic opVop */
        for (idx = 0; idx < 4u * mat_elems; ++idx) {
            D_4c[idx] = 0.11 * sin(0.37 * (double)(idx + 1));
        }
        expect(libaoint_gpu_compute_1body_deriv1_matrices(
                   ev_opv, O_opv, gws, 4, charge_atoms) == LIBAOINT_OK &&
               libaoint_gpu_contract_1body_deriv1(
                   ev_opv, D_4c, g_ref, gws, 4, charge_atoms) == LIBAOINT_OK,
               "run C99 compute_1body_deriv1_matrices on 4-comp opVop");
        for (x = 0; x < ncoords; ++x) {
            double s = 0.0;
            for (idx = 0; idx < 4u * mat_elems; ++idx) {
                s += D_4c[idx] * O_opv[x * 4u * mat_elems + idx];
            }
            g_dot[x] = s;
        }
        arrays_close(g_dot, g_ref, ncoords, 1e-12, 1e-11,
                     "C99 opVop d1 <D, O^(x)> matches contract_1body_deriv1");

        free(D_4c);
        free(O_opv);
        free(g_dot);
        free(g_ref);
        free(V_cat);
        free(V_d);
        libaoint_evaluator_destroy(ev_d0);
        libaoint_evaluator_destroy(ev_opv);
        libaoint_evaluator_destroy(ev_nuc);
    }

    /* 2. 4c 2-body d1 skeleton Fock: sym & non-sym D, J-only/K-only, coord_range, fallback */
    {
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        libaoint_shell_block_norms_t* dn_sym =
            libaoint_gpu_shell_block_norms_create(obs_basis, D_sym);
        double* J_d = (double*)calloc(tot_1comp, sizeof(double));
        double* K_d = (double*)calloc(tot_1comp, sizeof(double));
        double* J_sub = (double*)calloc(4u * mat_elems, sizeof(double));
        double* K_sub = (double*)calloc(4u * mat_elems, sizeof(double));
        double* g_cpu = (double*)calloc(ncoords, sizeof(double));
        double* g_tr = (double*)calloc(ncoords, sizeof(double));
        size_t x, idx;

        expect(ev1 != NULL && dn_sym != NULL &&
               libaoint_evaluator_set_erfx(ev1, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev1, 1.07) == LIBAOINT_OK,
               "configure Phase 14 4c erfx_coulomb d1 Evaluator");

        expect(libaoint_gpu_contract_fock_deriv1(
                   NULL, D_sym, J_d, K_d, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_fock_deriv1(
                   ev1, D_sym, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_fock_deriv1(
                   ev1, D_sym, J_d, J_d, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_fock_deriv1_coord_range(
                   ev1, 4u, 2u, D_sym, J_d, K_d, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG,
               "validate error handling on contract_fock_deriv1 C ABI");

        /* Symmetric D + coord_range J-only / K-only */
        expect(libaoint_gpu_contract_fock_deriv1(
                   ev1, D_sym, J_d, K_d, gws, 0.0, dn_sym) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1_coord_range(
                   ev1, 2u, 6u, D_sym, J_sub, NULL, gws, 0.0, dn_sym) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1_coord_range(
                   ev1, 2u, 6u, D_sym, NULL, K_sub, gws, 0.0, dn_sym) == LIBAOINT_OK &&
               libaoint_contract_2body_deriv1(
                   ev1, D_sym, g_cpu, cws, 1.20, 0.80, 0.0) == LIBAOINT_OK,
               "run C99 contract_fock_deriv1 (symmetric D)");

        arrays_close(J_sub, J_d + 2u * mat_elems, 4u * mat_elems, 1e-13, 1e-12,
                     "C99 contract_fock_deriv1_coord_range J-only slice");
        arrays_close(K_sub, K_d + 2u * mat_elems, 4u * mat_elems, 1e-13, 1e-12,
                     "C99 contract_fock_deriv1_coord_range K-only slice");

        for (x = 0; x < ncoords; ++x) {
            double tr = 0.0;
            for (idx = 0; idx < mat_elems; ++idx) {
                tr += 0.5 * D_sym[idx] *
                      (1.20 * J_d[x * mat_elems + idx] - 0.80 * K_d[x * mat_elems + idx]);
            }
            g_tr[x] = tr;
        }
        arrays_close(g_tr, g_cpu, ncoords, 1e-12, 1e-11,
                     "C99 contract_fock_deriv1 sym D trace matches CPU contract_2body_deriv1");

        /* Non-symmetric D */
        expect(libaoint_gpu_contract_fock_deriv1(
                   ev1, D_gen, J_d, K_d, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_contract_2body_deriv1(
                   ev1, D_gen, g_cpu, cws, 1.10, 0.90, 0.0) == LIBAOINT_OK,
               "run C99 contract_fock_deriv1 (general non-symmetric D)");
        for (x = 0; x < ncoords; ++x) {
            double tr = 0.0;
            for (idx = 0; idx < mat_elems; ++idx) {
                tr += 0.5 * D_gen[idx] *
                      (1.10 * J_d[x * mat_elems + idx] - 0.90 * K_d[x * mat_elems + idx]);
            }
            g_tr[x] = tr;
        }
        arrays_close(g_tr, g_cpu, ncoords, 1e-12, 1e-11,
                     "C99 contract_fock_deriv1 non-sym D trace matches CPU contract_2body_deriv1");

        /* Non-Coulomb (`LIBAOINT_OP_CGTG`) FallbackPolicy verification */
        {
            const double g_exp[2] = {1.1, 0.6};
            const double g_cf[2] = {0.5, -0.25};
            libaoint_evaluator_t* ev_nc = libaoint_evaluator_create(
                obs_basis, NULL, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
            expect(ev_nc != NULL &&
                   libaoint_evaluator_set_geminal(ev_nc, 2, g_exp, g_cf) == LIBAOINT_OK,
                   "create Phase 14 4c cgtg d1 Evaluator");
            expect(libaoint_gpu_contract_fock_deriv1(
                       ev_nc, D_gen, J_d, K_d, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_contract_2body_deriv1(
                       ev_nc, D_gen, g_cpu, cws, 1.0, 1.0, 0.0) == LIBAOINT_OK,
                   "contract_fock_deriv1 runs cgtg natively on FALLBACK_ERROR");
            for (x = 0; x < ncoords; ++x) {
                double tr = 0.0;
                for (idx = 0; idx < mat_elems; ++idx) {
                    tr += 0.5 * D_gen[idx] *
                          (J_d[x * mat_elems + idx] - K_d[x * mat_elems + idx]);
                }
                g_tr[x] = tr;
            }
            arrays_close(g_tr, g_cpu, ncoords, 1e-12, 1e-11,
                         "C99 contract_fock_deriv1 FALLBACK_CPU matches CPU contract_2body_deriv1");
            libaoint_evaluator_destroy(ev_nc);
        }

        free(g_tr);
        free(g_cpu);
        free(K_sub);
        free(J_sub);
        free(K_d);
        free(J_d);
        libaoint_gpu_shell_block_norms_destroy(dn_sym);
        libaoint_evaluator_destroy(ev1);
    }

    free(D_gen);
    free(D_sym);
}

static void test_phase15_df_cphf_deriv1(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t mat_elems = nbf * nbf;
    const int natoms_aux = libaoint_basis_natoms(aux_basis);
    const int natoms_obs = libaoint_basis_natoms(obs_basis);
    const int natoms_3c = (natoms_obs > natoms_aux) ? natoms_obs : natoms_aux;
    const size_t ncoords_2c = (size_t)(3 * natoms_aux);
    const size_t ncoords_3c = (size_t)(3 * natoms_3c);

    double* c_aux = (double*)calloc(naux, sizeof(double));
    double* b_aux = (double*)calloc(naux, sizeof(double));
    double* D_aux_bc = (double*)calloc(naux * naux, sizeof(double));
    double* D_sym = (double*)calloc(mat_elems, sizeof(double));
    double* D_gen = (double*)calloc(mat_elems, sizeof(double));
    libaoint_shell_block_norms_t* dn_gen = NULL;
    size_t p, q, mu, nu, x, idx;
    int bk_idx;

    for (p = 0; p < naux; ++p) {
        c_aux[p] = 0.21 * sin(0.60 * (double)(p + 1));
        b_aux[p] = 0.16 * cos(0.45 * (double)(p + 2));
    }
    for (p = 0; p < naux; ++p) {
        for (q = 0; q < naux; ++q) {
            D_aux_bc[p * naux + q] = b_aux[p] * c_aux[q];
        }
    }
    for (mu = 0; mu < nbf; ++mu) {
        for (nu = 0; nu < nbf; ++nu) {
            D_sym[mu * nbf + nu] = 0.14 * cos(0.50 * (double)(mu + nu + 1));
            D_gen[mu * nbf + nu] = 0.12 * sin(0.70 * (double)(mu + 1) - 0.30 * (double)(nu + 2));
        }
    }
    dn_gen = libaoint_gpu_shell_block_norms_create(obs_basis, D_gen);
    expect(dn_gen != NULL, "create Phase 15 general D ShellBlockNorms");

    /* 1. 2-center `libaoint_gpu_contract_2c_deriv1_to_aux*` */
    {
        libaoint_evaluator_t* ev2c_0 = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
        libaoint_evaluator_t* ev2c_1 = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XS_XS, 1, 0.0);
        double* w_gpu = (double*)calloc(ncoords_2c * naux, sizeof(double));
        double* w_cat = (double*)calloc(ncoords_2c * naux, sizeof(double));
        double* w_ref = (double*)calloc(ncoords_2c * naux, sizeof(double));
        double* g2c = (double*)calloc(ncoords_2c, sizeof(double));
        double* g_dot = (double*)calloc(ncoords_2c, sizeof(double));
        size_t max_buf = 0;
        double* tile = NULL;
        int nsh_aux = libaoint_basis_nshells(aux_basis);
        int sh_p, sh_q;

        expect(ev2c_0 != NULL && ev2c_1 != NULL &&
               libaoint_evaluator_set_erfx(ev2c_1, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev2c_1, 1.15) == LIBAOINT_OK &&
               libaoint_evaluator_max_buffer_size(ev2c_1, &max_buf) == LIBAOINT_OK,
               "configure Phase 15 2c d1 Evaluator");
        tile = (double*)calloc(max_buf, sizeof(double));

        /* Error handling checks */
        expect(libaoint_gpu_contract_2c_deriv1_to_aux(NULL, c_aux, w_gpu, gws, 0.0) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_2c_deriv1_to_aux(ev2c_1, NULL, w_gpu, gws, 0.0) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_2c_deriv1_to_aux(ev2c_1, c_aux, NULL, gws, 0.0) ==
                   LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_2c_deriv1_to_aux(ev2c_0, c_aux, w_gpu, gws, 0.0) ==
                   LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
                   ev2c_1, 3u, 2u, c_aux, w_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
                   ev2c_1, 0u, ncoords_2c + 1u, c_aux, w_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG,
               "validate error handling in libaoint_gpu_contract_2c_deriv1_to_aux*");

        expect(libaoint_gpu_contract_2c_deriv1_to_aux(
                   ev2c_1, c_aux, w_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
                   ev2c_1, 0u, 2u, c_aux, w_cat, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
                   ev2c_1, 2u, ncoords_2c, c_aux, w_cat + 2u * naux, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_2c_deriv1(
                   ev2c_1, D_aux_bc, g2c, gws, 0.0, NULL) == LIBAOINT_OK,
               "run C99 libaoint_gpu_contract_2c_deriv1_to_aux and coord_range");

        for (sh_p = 0; sh_p < nsh_aux; ++sh_p) {
            const int ap = libaoint_basis_shell_atom(aux_basis, sh_p);
            const size_t sz_p = libaoint_basis_shell_size(aux_basis, sh_p);
            const size_t bf_p = libaoint_basis_shell_bf_offset(aux_basis, sh_p);
            for (sh_q = 0; sh_q < nsh_aux; ++sh_q) {
                const int aq = libaoint_basis_shell_atom(aux_basis, sh_q);
                const size_t sz_q = libaoint_basis_shell_size(aux_basis, sh_q);
                const size_t bf_q = libaoint_basis_shell_bf_offset(aux_basis, sh_q);
                const size_t blk_sz = sz_p * sz_q;
                int atoms_pq[2];
                int nz = 0, slot, ax;
                size_t a, b;
                if (ap == aq) continue;
                expect(libaoint_evaluator_compute2c(
                           ev2c_1, sh_p, sh_q, tile, cws, 0.0, &nz) == LIBAOINT_OK,
                       "CPU compute2c reference for Phase 15");
                if (!nz) continue;
                atoms_pq[0] = ap;
                atoms_pq[1] = aq;
                for (slot = 0; slot < 2; ++slot) {
                    if (atoms_pq[slot] < 0) continue;
                    for (ax = 0; ax < 3; ++ax) {
                        const size_t cx = (size_t)(3 * atoms_pq[slot] + ax);
                        const double* blk = tile + (size_t)(3 * slot + ax) * blk_sz;
                        for (a = 0; a < sz_p; ++a) {
                            for (b = 0; b < sz_q; ++b) {
                                w_ref[cx * naux + bf_p + a] += blk[a * sz_q + b] * c_aux[bf_q + b];
                            }
                        }
                    }
                }
            }
        }

        arrays_close(w_gpu, w_ref, ncoords_2c * naux, 1e-12, 1e-11,
                     "C99 contract_2c_deriv1_to_aux vs CPU compute2c");
        arrays_close(w_cat, w_gpu, ncoords_2c * naux, 1e-14, 1e-14,
                     "C99 contract_2c_deriv1_to_aux_coord_range slice concatenation");

        for (x = 0; x < ncoords_2c; ++x) {
            double s = 0.0;
            for (p = 0; p < naux; ++p) s += b_aux[p] * w_gpu[x * naux + p];
            g_dot[x] = s;
        }
        arrays_close(g_dot, g2c, ncoords_2c, 1e-12, 1e-11,
                     "C99 b^T * contract_2c_deriv1_to_aux(c) == contract_2c_deriv1(b * c^T)");

        free(tile);
        free(g_dot);
        free(g2c);
        free(w_ref);
        free(w_cat);
        free(w_gpu);
        libaoint_evaluator_destroy(ev2c_1);
        libaoint_evaluator_destroy(ev2c_0);
    }

    /* 2. 3-center `libaoint_gpu_contract_3c_deriv1_to_aux*` and `*_from_aux*`
     *    across both `LIBAOINT_BRAKET_XS_XX` and `LIBAOINT_BRAKET_XX_XS` */
    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;
        libaoint_evaluator_t* ev3c_1 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 1, 0.0);
        double* v_gpu = (double*)calloc(ncoords_3c * naux, sizeof(double));
        double* v_sub = (double*)calloc(4u * naux, sizeof(double));
        double* v_ref = (double*)calloc(ncoords_3c * naux, sizeof(double));
        double* J3_gpu = (double*)calloc(ncoords_3c * mat_elems, sizeof(double));
        double* J3_sub = (double*)calloc(4u * mat_elems, sizeof(double));
        double* J3_ref = (double*)calloc(ncoords_3c * mat_elems, sizeof(double));
        double* g3c = (double*)calloc(ncoords_3c, sizeof(double));
        double* g_cv = (double*)calloc(ncoords_3c, sizeof(double));
        double* g_dj = (double*)calloc(ncoords_3c, sizeof(double));
        size_t max_buf = 0;
        double* tile = NULL;
        int nsh_aux = libaoint_basis_nshells(aux_basis);
        int nsh_obs = libaoint_basis_nshells(obs_basis);
        int sh_p, sh_i, sh_j;

        expect(ev3c_1 != NULL &&
               libaoint_evaluator_set_erfx(ev3c_1, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev3c_1, 1.15) == LIBAOINT_OK &&
               libaoint_evaluator_max_buffer_size(ev3c_1, &max_buf) == LIBAOINT_OK,
               "configure Phase 15 3c d1 Evaluator");
        tile = (double*)calloc(max_buf, sizeof(double));

        if (bk_idx == 0) {
            expect(libaoint_gpu_contract_3c_deriv1_to_aux(
                       NULL, D_gen, v_gpu, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_deriv1_to_aux(
                       ev3c_1, NULL, v_gpu, gws, 0.0, NULL) == LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_deriv1_from_aux(
                       NULL, c_aux, J3_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_deriv1_from_aux(
                       ev3c_1, NULL, J3_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_deriv1_from_aux_coord_range(
                       ev3c_1, 4u, 2u, c_aux, J3_sub, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG,
                   "validate error handling in libaoint_gpu_contract_3c_deriv1_*");
        }

        expect(libaoint_gpu_contract_3c_deriv1_to_aux(
                   ev3c_1, D_gen, v_gpu, gws, 0.0, dn_gen) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1_to_aux_coord_range(
                   ev3c_1, 2u, 6u, D_gen, v_sub, gws, 0.0, dn_gen) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1_from_aux(
                   ev3c_1, c_aux, J3_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1_from_aux_coord_range(
                   ev3c_1, 2u, 6u, c_aux, J3_sub, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1(
                   ev3c_1, c_aux, D_gen, g3c, gws, 0.0, dn_gen) == LIBAOINT_OK,
               "run C99 libaoint_gpu_contract_3c_deriv1_to_aux* and *_from_aux*");

        for (sh_p = 0; sh_p < nsh_aux; ++sh_p) {
            const int ap = libaoint_basis_shell_atom(aux_basis, sh_p);
            const size_t sz_p = libaoint_basis_shell_size(aux_basis, sh_p);
            const size_t bf_p = libaoint_basis_shell_bf_offset(aux_basis, sh_p);
            for (sh_i = 0; sh_i < nsh_obs; ++sh_i) {
                const int ai = libaoint_basis_shell_atom(obs_basis, sh_i);
                const size_t sz_i = libaoint_basis_shell_size(obs_basis, sh_i);
                const size_t bf_i = libaoint_basis_shell_bf_offset(obs_basis, sh_i);
                for (sh_j = 0; sh_j < nsh_obs; ++sh_j) {
                    const int aj = libaoint_basis_shell_atom(obs_basis, sh_j);
                    const size_t sz_j = libaoint_basis_shell_size(obs_basis, sh_j);
                    const size_t bf_j = libaoint_basis_shell_bf_offset(obs_basis, sh_j);
                    const size_t blk_sz = sz_p * sz_i * sz_j;
                    int slot_atoms[3];
                    int nz = 0, rc, slot, ax;
                    size_t a, b, c;
                    if (ap == ai && ai == aj) continue;
                    rc = is_xs_xx
                        ? libaoint_evaluator_compute3c(ev3c_1, sh_p, sh_i, sh_j, tile, cws, 0.0, &nz)
                        : libaoint_evaluator_compute3c(ev3c_1, sh_i, sh_j, sh_p, tile, cws, 0.0, &nz);
                    expect(rc == LIBAOINT_OK, "CPU compute3c reference for Phase 15");
                    if (!nz) continue;
                    slot_atoms[0] = is_xs_xx ? ap : ai;
                    slot_atoms[1] = is_xs_xx ? ai : aj;
                    slot_atoms[2] = is_xs_xx ? aj : ap;
                    for (slot = 0; slot < 3; ++slot) {
                        if (slot_atoms[slot] < 0) continue;
                        for (ax = 0; ax < 3; ++ax) {
                            const size_t cx = (size_t)(3 * slot_atoms[slot] + ax);
                            const double* blk = tile + (size_t)(3 * slot + ax) * blk_sz;
                            for (a = 0; a < sz_p; ++a) {
                                const double ca = c_aux[bf_p + a];
                                for (b = 0; b < sz_i; ++b) {
                                    const size_t o1 = bf_i + b;
                                    for (c = 0; c < sz_j; ++c) {
                                        const size_t o2 = bf_j + c;
                                        const size_t elem = is_xs_xx
                                            ? ((a * sz_i + b) * sz_j + c)
                                            : ((b * sz_j + c) * sz_p + a);
                                        const double val = blk[elem];
                                        v_ref[cx * naux + bf_p + a] += val * D_gen[o1 * nbf + o2];
                                        J3_ref[(cx * nbf + o1) * nbf + o2] += ca * val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        arrays_close(v_gpu, v_ref, ncoords_3c * naux, 1e-12, 1e-11,
                     "C99 contract_3c_deriv1_to_aux vs CPU compute3c");
        arrays_close(J3_gpu, J3_ref, ncoords_3c * mat_elems, 1e-12, 1e-11,
                     "C99 contract_3c_deriv1_from_aux vs CPU compute3c");
        arrays_close(v_sub, v_gpu + 2u * naux, 4u * naux, 1e-13, 1e-12,
                     "C99 contract_3c_deriv1_to_aux_coord_range [2,6)");
        arrays_close(J3_sub, J3_gpu + 2u * mat_elems, 4u * mat_elems, 1e-13, 1e-12,
                     "C99 contract_3c_deriv1_from_aux_coord_range [2,6)");

        for (x = 0; x < ncoords_3c; ++x) {
            double cv = 0.0, dj = 0.0;
            for (p = 0; p < naux; ++p) cv += c_aux[p] * v_gpu[x * naux + p];
            for (idx = 0; idx < mat_elems; ++idx) dj += D_gen[idx] * J3_gpu[x * mat_elems + idx];
            g_cv[x] = cv;
            g_dj[x] = dj;
        }
        arrays_close(g_cv, g3c, ncoords_3c, 1e-12, 1e-11,
                     "C99 c^T * v_aux_deriv == contract_3c_deriv1");
        arrays_close(g_dj, g3c, ncoords_3c, 1e-12, 1e-11,
                     "C99 Tr[D^T * J_3c_deriv] == contract_3c_deriv1");

        free(tile);
        free(g_dj);
        free(g_cv);
        free(g3c);
        free(J3_ref);
        free(J3_sub);
        free(J3_gpu);
        free(v_ref);
        free(v_sub);
        free(v_gpu);
        libaoint_evaluator_destroy(ev3c_1);
    }

    /* 3. Non-Coulomb (`LIBAOINT_OP_CGTG`) FallbackPolicy across Phase 15 entry points */
    {
        const double gem_exp[1] = {0.80};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev2c_nc = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XS, 1, 0.0);
        libaoint_evaluator_t* ev3c_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 1, 0.0);
        double* w_fb = (double*)calloc(ncoords_2c * naux, sizeof(double));
        double* v_fb = (double*)calloc(ncoords_3c * naux, sizeof(double));
        double* J_fb = (double*)calloc(ncoords_3c * mat_elems, sizeof(double));

        expect(ev2c_nc != NULL && ev3c_nc != NULL &&
               libaoint_evaluator_set_geminal(ev2c_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
               libaoint_evaluator_set_geminal(ev3c_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create Phase 15 2c/3c cgtg d1 Evaluators");
        expect(libaoint_gpu_contract_2c_deriv1_to_aux(
                   ev2c_nc, c_aux, w_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1_to_aux(
                   ev3c_nc, D_sym, v_fb, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1_from_aux(
                   ev3c_nc, c_aux, J_fb, gws, 0.0) == LIBAOINT_OK,
               "Phase 15 functions run cgtg natively on FALLBACK_ERROR");

        for (x = 0; x < ncoords_3c; ++x) {
            double cv = 0.0, dj = 0.0;
            for (p = 0; p < naux; ++p) cv += c_aux[p] * v_fb[x * naux + p];
            for (idx = 0; idx < mat_elems; ++idx) dj += D_sym[idx] * J_fb[x * mat_elems + idx];
            arrays_close(&cv, &dj, 1u, 1e-13, 1e-12,
                         "C99 Phase 15 FALLBACK_CPU bilinear identity");
        }

        free(J_fb);
        free(v_fb);
        free(w_fb);
        libaoint_evaluator_destroy(ev3c_nc);
        libaoint_evaluator_destroy(ev2c_nc);
    }

    libaoint_gpu_shell_block_norms_destroy(dn_gen);
    free(D_gen);
    free(D_sym);
    free(D_aux_bc);
    free(b_aux);
    free(c_aux);
}

static void test_phase16_3c_mo_deriv(
    libaoint_gpu_workspace_t* gws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t naux_0 = libaoint_basis_shell_size(aux_basis, 0);
    const int natoms_aux = libaoint_basis_natoms(aux_basis);
    const int natoms_obs = libaoint_basis_natoms(obs_basis);
    const int natoms = (natoms_obs > natoms_aux) ? natoms_obs : natoms_aux;
    const size_t ncoords = (size_t)(3 * natoms);
    const size_t nhess = ncoords * ncoords;
    const size_t nocc = 3u;
    const size_t nvir = 5u;
    const size_t mo_pair = nocc * nvir;

    double* C_occ = (double*)calloc(nbf * nocc, sizeof(double));
    double* C_vir = (double*)calloc(nbf * nvir, sizeof(double));
    double* Gamma_gen = (double*)calloc(naux * mo_pair, sizeof(double));
    double* Gamma_r1 = (double*)calloc(naux * mo_pair, sizeof(double));
    double* c_vec = (double*)calloc(naux, sizeof(double));
    double* M_ia = (double*)calloc(mo_pair, sizeof(double));
    double* D_ao_r1 = (double*)calloc(nbf * nbf, sizeof(double));
    size_t mu, nu, i, a, p, idx, x;
    int bk_idx;

    for (mu = 0; mu < nbf; ++mu) {
        for (i = 0; i < nocc; ++i) {
            C_occ[mu * nocc + i] = 0.21 * cos(0.50 * (double)(mu + 1) + 0.65 * (double)(i + 1));
        }
        for (a = 0; a < nvir; ++a) {
            C_vir[mu * nvir + a] = 0.17 * sin(0.60 * (double)(mu + 2) - 0.35 * (double)(a + 1));
        }
    }
    for (idx = 0; idx < naux * mo_pair; ++idx) {
        Gamma_gen[idx] = 0.15 * sin(0.41 * (double)(idx + 1));
    }
    for (p = 0; p < naux; ++p) {
        c_vec[p] = 0.23 * cos(0.45 * (double)(p + 1));
    }
    for (idx = 0; idx < mo_pair; ++idx) {
        M_ia[idx] = 0.18 * sin(0.55 * (double)(idx + 2));
    }
    for (p = 0; p < naux; ++p) {
        for (idx = 0; idx < mo_pair; ++idx) {
            Gamma_r1[p * mo_pair + idx] = c_vec[p] * M_ia[idx];
        }
    }
    for (mu = 0; mu < nbf; ++mu) {
        for (nu = 0; nu < nbf; ++nu) {
            double s = 0.0;
            for (i = 0; i < nocc; ++i) {
                for (a = 0; a < nvir; ++a) {
                    s += C_occ[mu * nocc + i] * M_ia[i * nvir + a] * C_vir[nu * nvir + a];
                }
            }
            D_ao_r1[mu * nbf + nu] = s;
        }
    }

    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 0, 0.0);
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 1, 0.0);
        libaoint_evaluator_t* ev2 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_ERFX_COULOMB, braket, 2, 0.0);

        double* B_d1 = (double*)calloc(ncoords * naux * mo_pair, sizeof(double));
        double* B_sub = (double*)calloc(4u * naux * mo_pair, sizeof(double));
        double* g_mo = (double*)calloc(ncoords, sizeof(double));
        double* g_dual = (double*)calloc(ncoords, sizeof(double));
        double* g_r0 = (double*)calloc(ncoords, sizeof(double));
        double* g_r1 = (double*)calloc(ncoords, sizeof(double));
        double* g_rank1_mo = (double*)calloc(ncoords, sizeof(double));
        double* g_rank1_ao = (double*)calloc(ncoords, sizeof(double));
        double* h_rank1_mo = (double*)calloc(nhess, sizeof(double));
        double* h_rank1_ao = (double*)calloc(nhess, sizeof(double));
        double* h_r0 = (double*)calloc(nhess, sizeof(double));
        double* h_r1 = (double*)calloc(nhess, sizeof(double));

        expect(ev0 != NULL && ev1 != NULL && ev2 != NULL &&
               libaoint_evaluator_set_erfx(ev1, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev1, 1.15) == LIBAOINT_OK &&
               libaoint_evaluator_set_erfx(ev2, 0.55, 0.85, 0.30) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev2, 1.10) == LIBAOINT_OK,
               "configure Phase 16 3c d1/d2 Evaluators");

        if (bk_idx == 0) {
            expect(libaoint_gpu_contract_3c_mo_deriv1(
                       NULL, C_occ, nocc, C_vir, nvir, Gamma_gen, g_mo, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_deriv1(
                       ev0, C_occ, nocc, C_vir, nvir, Gamma_gen, g_mo, gws, 0.0) ==
                       LIBAOINT_ERR_LOGIC &&
                   libaoint_gpu_contract_3c_mo_deriv1_aux_range(
                       ev1, -1, 1, C_occ, nocc, C_vir, nvir, Gamma_gen, g_mo, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_deriv2(
                       ev1, C_occ, nocc, C_vir, nvir, Gamma_r1, h_rank1_mo, gws, 0.0) ==
                       LIBAOINT_ERR_LOGIC &&
                   libaoint_gpu_contract_3c_mo_transform_deriv1(
                       NULL, C_occ, nocc, C_vir, nvir, B_d1, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range(
                       ev1, 5u, 2u, C_occ, nocc, C_vir, nvir, B_sub, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "validate error handling in Phase 16 C99 functions");
        }

        expect(libaoint_gpu_contract_3c_mo_transform_deriv1(
                   ev1, C_occ, nocc, C_vir, nvir, B_d1, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range(
                   ev1, 2u, 6u, C_occ, nocc, C_vir, nvir, B_sub, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv1(
                   ev1, C_occ, nocc, C_vir, nvir, Gamma_gen, g_mo, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv1_aux_range(
                   ev1, 0, 1, C_occ, nocc, C_vir, nvir, Gamma_gen, g_r0, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv1_aux_range(
                   ev1, 1, 2, C_occ, nocc, C_vir, nvir,
                   Gamma_gen + naux_0 * mo_pair, g_r1, gws, 0.0) == LIBAOINT_OK,
               "run Phase 16 C99 d1 MO transform and d1 MO contraction calls");

        arrays_close(B_sub, B_d1 + 2u * naux * mo_pair, 4u * naux * mo_pair, 1e-13, 1e-12,
                     "C99 contract_3c_mo_transform_deriv1_coord_range [2,6)");

        for (x = 0; x < ncoords; ++x) {
            double dot = 0.0;
            const double* Bx = B_d1 + x * naux * mo_pair;
            for (idx = 0; idx < naux * mo_pair; ++idx) dot += Gamma_gen[idx] * Bx[idx];
            g_dual[x] = dot;
            g_r0[x] += g_r1[x];
        }
        arrays_close(g_mo, g_dual, ncoords, 1e-12, 1e-11,
                     "C99 contract_3c_mo_deriv1 == <Gamma, contract_3c_mo_transform_deriv1>");
        arrays_close(g_r0, g_mo, ncoords, 1e-13, 1e-12,
                     "C99 contract_3c_mo_deriv1_aux_range additivity");

        expect(libaoint_gpu_contract_3c_mo_deriv1(
                   ev1, C_occ, nocc, C_vir, nvir, Gamma_r1, g_rank1_mo, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv1(
                   ev1, c_vec, D_ao_r1, g_rank1_ao, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv2(
                   ev2, C_occ, nocc, C_vir, nvir, Gamma_r1, h_rank1_mo, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv2_aux_range(
                   ev2, 0, 1, C_occ, nocc, C_vir, nvir, Gamma_r1, h_r0, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv2_aux_range(
                   ev2, 1, 2, C_occ, nocc, C_vir, nvir,
                   Gamma_r1 + naux_0 * mo_pair, h_r1, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_deriv2(
                   ev2, c_vec, D_ao_r1, h_rank1_ao, gws, 0.0, NULL) == LIBAOINT_OK,
               "run Phase 16 C99 rank-1 d1/d2 consistency calls");

        for (idx = 0; idx < nhess; ++idx) h_r0[idx] += h_r1[idx];
        arrays_close(g_rank1_mo, g_rank1_ao, ncoords, 1e-12, 1e-11,
                     "C99 contract_3c_mo_deriv1 rank-1 matches contract_3c_deriv1");
        arrays_close(h_rank1_mo, h_rank1_ao, nhess, 1e-12, 1e-11,
                     "C99 contract_3c_mo_deriv2 rank-1 matches contract_3c_deriv2");
        arrays_close(h_r0, h_rank1_mo, nhess, 1e-13, 1e-12,
                     "C99 contract_3c_mo_deriv2_aux_range additivity");

        free(h_r1);
        free(h_r0);
        free(h_rank1_ao);
        free(h_rank1_mo);
        free(g_rank1_ao);
        free(g_rank1_mo);
        free(g_r1);
        free(g_r0);
        free(g_dual);
        free(g_mo);
        free(B_sub);
        free(B_d1);
        libaoint_evaluator_destroy(ev2);
        libaoint_evaluator_destroy(ev1);
        libaoint_evaluator_destroy(ev0);
    }

    /* Non-Coulomb (`LIBAOINT_OP_CGTG`) FallbackPolicy verification */
    {
        const double gem_exp[1] = {0.75};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev1_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 1, 0.0);
        libaoint_evaluator_t* ev2_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 2, 0.0);
        double* g_fb = (double*)calloc(ncoords, sizeof(double));
        double* h_fb = (double*)calloc(nhess, sizeof(double));
        double* B_fb = (double*)calloc(ncoords * naux * mo_pair, sizeof(double));

        expect(ev1_nc != NULL && ev2_nc != NULL &&
               libaoint_evaluator_set_geminal(ev1_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
               libaoint_evaluator_set_geminal(ev2_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create Phase 16 3c cgtg d1/d2 Evaluators");
        expect(libaoint_gpu_contract_3c_mo_deriv1(
                   ev1_nc, C_occ, nocc, C_vir, nvir, Gamma_gen, g_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_deriv2(
                   ev2_nc, C_occ, nocc, C_vir, nvir, Gamma_gen, h_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_deriv1(
                   ev1_nc, C_occ, nocc, C_vir, nvir, B_fb, gws, 0.0) == LIBAOINT_OK,
               "Phase 16 C99 functions run cgtg natively on FALLBACK_ERROR");

        for (x = 0; x < ncoords; ++x) {
            double dot = 0.0;
            for (idx = 0; idx < naux * mo_pair; ++idx) {
                dot += Gamma_gen[idx] * B_fb[x * naux * mo_pair + idx];
            }
            arrays_close(&g_fb[x], &dot, 1u, 1e-13, 1e-12,
                         "C99 Phase 16 FALLBACK_CPU <Gamma, B^{(x)}> == g_mo[x]");
        }

        free(B_fb);
        free(h_fb);
        free(g_fb);
        libaoint_evaluator_destroy(ev2_nc);
        libaoint_evaluator_destroy(ev1_nc);
    }

    free(D_ao_r1);
    free(M_ia);
    free(c_vec);
    free(Gamma_r1);
    free(Gamma_gen);
    free(C_vir);
    free(C_occ);
}

static void test_phase17_rik_response_and_deriv1(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t nbf2 = nbf * nbf;
    const int natoms_aux = libaoint_basis_natoms(aux_basis);
    const int natoms_obs = libaoint_basis_natoms(obs_basis);
    const int natoms = (natoms_obs > natoms_aux) ? natoms_obs : natoms_aux;
    const size_t ncoords = (size_t)(3 * natoms);
    const size_t nmo = 3u;
    const size_t nvecs = 2u;

    double* C_left = (double*)calloc(nbf * nmo, sizeof(double));
    double* C_right = (double*)calloc(nvecs * nbf * nmo, sizeof(double));
    double* D_left = (double*)calloc(nbf2, sizeof(double));
    double* M_sym = (double*)calloc(naux * naux, sizeof(double));
    double* V_mat = (double*)calloc(naux * naux, sizeof(double));
    double* V_inv = (double*)calloc(naux * naux, sizeof(double));
    double* L_mat = (double*)calloc(naux * naux, sizeof(double));
    size_t mu, nu, m, p, q, b, x, idx;
    int bk_idx;

    for (mu = 0; mu < nbf; ++mu) {
        for (m = 0; m < nmo; ++m) {
            C_left[mu * nmo + m] = 0.22 * cos(0.45 * (double)(mu + 1) + 0.6 * (double)(m + 1));
            for (b = 0; b < nvecs; ++b) {
                C_right[(b * nbf + mu) * nmo + m] =
                    0.18 * sin(0.55 * (double)(mu + b + 1) - 0.35 * (double)(m + 1));
            }
        }
    }
    for (mu = 0; mu < nbf; ++mu) {
        for (nu = 0; nu < nbf; ++nu) {
            double s = 0.0;
            for (m = 0; m < nmo; ++m) s += C_left[mu * nmo + m] * C_left[nu * nmo + m];
            D_left[mu * nbf + nu] = s;
        }
    }
    for (p = 0; p < naux; ++p) {
        M_sym[p * naux + p] = 1.20 + 0.04 * (double)p;
        for (q = p + 1u; q < naux; ++q) {
            const double v = 0.05 * cos(0.35 * (double)(p + q + 1));
            M_sym[p * naux + q] = v;
            M_sym[q * naux + p] = v;
        }
    }

    /* Invert exact 2c Coulomb metric `V_mat` for analytical RI-K energy gradient check */
    {
        libaoint_evaluator_t* ev2_0 = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
        expect(ev2_0 != NULL &&
               libaoint_evaluator_compute_matrix(ev2_0, V_mat, cws) == LIBAOINT_OK,
               "compute Phase 17 2c Coulomb metric");
        for (p = 0; p < naux; ++p) {
            for (q = 0; q <= p; ++q) {
                double s = V_mat[p * naux + q];
                size_t k;
                for (k = 0; k < q; ++k) s -= L_mat[p * naux + k] * L_mat[q * naux + k];
                L_mat[p * naux + q] = (p == q) ? sqrt(s > 1e-14 ? s : 1e-14) : (s / L_mat[q * naux + q]);
            }
        }
        for (q = 0; q < naux; ++q) {
            double* y = (double*)calloc(naux, sizeof(double));
            for (p = 0; p < naux; ++p) {
                double s = (p == q) ? 1.0 : 0.0;
                size_t k;
                for (k = 0; k < p; ++k) s -= L_mat[p * naux + k] * y[k];
                y[p] = s / L_mat[p * naux + p];
            }
            for (idx = 0; idx < naux; ++idx) {
                const size_t i = naux - 1u - idx;
                double s = y[i];
                size_t k;
                for (k = i + 1u; k < naux; ++k) s -= L_mat[k * naux + i] * V_inv[k * naux + q];
                V_inv[i * naux + q] = s / L_mat[i * naux + i];
            }
            free(y);
        }
        libaoint_evaluator_destroy(ev2_0);
    }

    for (bk_idx = 0; bk_idx < 2; ++bk_idx) {
        const int is_xs_xx = (bk_idx == 0);
        const int braket = is_xs_xx ? LIBAOINT_BRAKET_XS_XX : LIBAOINT_BRAKET_XX_XS;
        const libaoint_basis_t* bra = is_xs_xx ? aux_basis : obs_basis;
        const libaoint_basis_t* ket = is_xs_xx ? obs_basis : aux_basis;
        libaoint_evaluator_t* ev0 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_COULOMB, braket, 0, 0.0);
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            bra, ket, LIBAOINT_OP_COULOMB, braket, 1, 0.0);
        libaoint_evaluator_t* ev2_1 = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XS, 1, 0.0);

        const size_t hd_plane = naux * nbf * nmo;
        double* K_ali = (double*)calloc(nbf2, sizeof(double));
        double* K_sym_ref = (double*)calloc(nbf2, sizeof(double));
        double* K_batch = (double*)calloc(nvecs * nbf2, sizeof(double));
        double* B_left = (double*)calloc(hd_plane, sizeof(double));
        double* B_right = (double*)calloc(hd_plane, sizeof(double));
        double* K_ref_b = (double*)calloc(nbf2, sizeof(double));
        double* B_hd = (double*)calloc(ncoords * hd_plane, sizeof(double));
        double* B_hd_sub = (double*)calloc(4u * hd_plane, sizeof(double));
        double* B_mo_d1 = (double*)calloc(ncoords * naux * nmo * nmo, sizeof(double));
        double* B_mo_from_hd = (double*)calloc(ncoords * naux * nmo * nmo, sizeof(double));
        double* K_d1_full = (double*)calloc(ncoords * nbf2, sizeof(double));
        double* K_d1_sub = (double*)calloc(4u * nbf2, sizeof(double));
        double* K_d1_3c = (double*)calloc(ncoords * nbf2, sizeof(double));
        double* B_ij = (double*)calloc(naux * nmo * nmo, sizeof(double));
        double* Gamma_rik = (double*)calloc(naux * nmo * nmo, sizeof(double));
        double* M_2c = (double*)calloc(naux * naux, sizeof(double));
        double* g_3c = (double*)calloc(ncoords, sizeof(double));
        double* g_2c = (double*)calloc(ncoords, sizeof(double));
        double* g_from_k3c = (double*)calloc(ncoords, sizeof(double));
        double* g_from_kfull = (double*)calloc(ncoords, sizeof(double));
        double* g_ref_tot = (double*)calloc(ncoords, sizeof(double));

        expect(ev0 != NULL && ev1 != NULL && ev2_1 != NULL,
               "create Phase 17 3c/2c Coulomb Evaluators");

        if (bk_idx == 0) {
            expect(libaoint_gpu_contract_3c_ri_exchange_asymmetric(
                       NULL, M_sym, C_left, C_left, nmo, K_ali, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_ri_exchange_asymmetric(
                       ev1, M_sym, C_left, C_left, nmo, K_ali, gws, 0.0) ==
                       LIBAOINT_ERR_LOGIC &&
                   libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
                       ev0, M_sym, NULL, nmo, nvecs, C_right, K_batch, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_half_transform_deriv1(
                       ev0, C_left, nmo, B_hd, gws, 0.0) ==
                       LIBAOINT_ERR_LOGIC &&
                   libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
                       ev1, 5u, 2u, C_left, nmo, B_hd_sub, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG &&
                   libaoint_gpu_contract_3c_ri_exchange_deriv1(
                       ev1, ev1, ev2_1, V_inv, C_left, nmo, K_d1_full, gws, 0.0) ==
                       LIBAOINT_ERR_LOGIC &&
                   libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
                       ev0, ev1, ev2_1, 6u, 3u, V_inv, C_left, nmo, K_d1_sub, gws, 0.0) ==
                       LIBAOINT_ERR_INVALID_ARG,
                   "validate error handling in Phase 17 C99 functions");

            /* Zero-count no-op checks */
            expect(libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
                       ev0, M_sym, NULL, nmo, 0u, NULL, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
                       ev1, 2u, 2u, C_left, nmo, NULL, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
                       ev0, ev1, ev2_1, 2u, 2u, V_inv, C_left, nmo, NULL, gws, 0.0) ==
                       LIBAOINT_OK,
                   "Phase 17 C99 zero-count calls succeed cleanly");
        }

        expect(libaoint_gpu_contract_3c_ri_exchange_asymmetric(
                   ev0, M_sym, C_left, C_left, nmo, K_ali, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange(
                   ev0, M_sym, C_left, nmo, K_sym_ref, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
                   ev0, M_sym, C_left, nmo, nvecs, C_right, K_batch, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform(
                   ev0, C_left, nmo, B_left, gws, 0.0) == LIBAOINT_OK,
               "run Phase 17 C99 asymmetric RI-K calls");

        arrays_close(K_ali, K_sym_ref, nbf2, 1e-13, 1e-12,
                     "C99 contract_3c_ri_exchange_asymmetric aliased == symmetric RI-K");

        for (b = 0; b < nvecs; ++b) {
            expect(libaoint_gpu_contract_3c_half_transform(
                       ev0, C_right + b * nbf * nmo, nmo, B_right, gws, 0.0) == LIBAOINT_OK,
                   "half_transform right factor for Phase 17 C99 reference");
            for (idx = 0; idx < nbf2; ++idx) K_ref_b[idx] = 0.0;
            for (p = 0; p < naux; ++p) {
                for (q = 0; q < naux; ++q) {
                    const double mpq = M_sym[p * naux + q];
                    for (mu = 0; mu < nbf; ++mu) {
                        for (nu = 0; nu < nbf; ++nu) {
                            double dot = 0.0;
                            for (m = 0; m < nmo; ++m) {
                                dot += B_left[(p * nbf + mu) * nmo + m] *
                                       B_right[(q * nbf + nu) * nmo + m];
                            }
                            K_ref_b[mu * nbf + nu] += mpq * dot;
                        }
                    }
                }
            }
            arrays_close(K_batch + b * nbf2, K_ref_b, nbf2, 1e-12, 1e-11,
                         "C99 contract_3c_ri_exchange_asymmetric_batch vs half_transform ref");
        }

        expect(libaoint_gpu_contract_3c_half_transform_deriv1(
                   ev1, C_right, nmo, B_hd, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
                   ev1, 2u, 6u, C_right, nmo, B_hd_sub, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_deriv1(
                   ev1, C_left, nmo, C_right, nmo, B_mo_d1, gws, 0.0) == LIBAOINT_OK,
               "run Phase 17 C99 3c half_transform_deriv1 calls");

        arrays_close(B_hd_sub, B_hd + 2u * hd_plane, 4u * hd_plane, 1e-13, 1e-12,
                     "C99 contract_3c_half_transform_deriv1_coord_range [2,6)");

        for (x = 0; x < ncoords; ++x) {
            for (p = 0; p < naux; ++p) {
                size_t pm, qm;
                for (pm = 0; pm < nmo; ++pm) {
                    for (qm = 0; qm < nmo; ++qm) {
                        double dot = 0.0;
                        for (mu = 0; mu < nbf; ++mu) {
                            dot += C_left[mu * nmo + pm] *
                                   B_hd[((x * naux + p) * nbf + mu) * nmo + qm];
                        }
                        B_mo_from_hd[((x * naux + p) * nmo + pm) * nmo + qm] = dot;
                    }
                }
            }
        }
        arrays_close(B_mo_from_hd, B_mo_d1, ncoords * naux * nmo * nmo, 1e-12, 1e-11,
                     "C99 C_left^T * B_half_deriv == contract_3c_mo_transform_deriv1");

        expect(libaoint_gpu_contract_3c_ri_exchange_deriv1(
                   ev0, ev1, ev2_1, V_inv, C_left, nmo, K_d1_full, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
                   ev0, ev1, ev2_1, 2u, 6u, V_inv, C_left, nmo, K_d1_sub, gws, 0.0) ==
                   LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_deriv1(
                   ev0, ev1, NULL, V_inv, C_left, nmo, K_d1_3c, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform(
                   ev0, C_left, nmo, C_left, nmo, B_ij, gws, 0.0) == LIBAOINT_OK,
               "run Phase 17 C99 contract_3c_ri_exchange_deriv1 calls");

        arrays_close(K_d1_sub, K_d1_full + 2u * nbf2, 4u * nbf2, 1e-13, 1e-12,
                     "C99 contract_3c_ri_exchange_deriv1_coord_range [2,6)");

        for (p = 0; p < naux; ++p) {
            for (idx = 0; idx < nmo * nmo; ++idx) {
                double s = 0.0;
                for (q = 0; q < naux; ++q) s -= V_inv[p * naux + q] * B_ij[q * nmo * nmo + idx];
                Gamma_rik[p * nmo * nmo + idx] = s;
            }
        }
        for (p = 0; p < naux; ++p) {
            for (q = 0; q < naux; ++q) {
                double s = 0.0;
                for (idx = 0; idx < nmo * nmo; ++idx) {
                    s += Gamma_rik[p * nmo * nmo + idx] * Gamma_rik[q * nmo * nmo + idx];
                }
                M_2c[p * naux + q] = 0.5 * s;
            }
        }
        expect(libaoint_gpu_contract_3c_mo_deriv1(
                   ev1, C_left, nmo, C_left, nmo, Gamma_rik, g_3c, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_2c_deriv1(
                   ev2_1, M_2c, g_2c, gws, 0.0, NULL) == LIBAOINT_OK,
               "compute Phase 17 C99 analytical RI-K gradient reference");

        for (x = 0; x < ncoords; ++x) {
            double t3 = 0.0, tf = 0.0;
            for (idx = 0; idx < nbf2; ++idx) {
                t3 -= 0.5 * D_left[idx] * K_d1_3c[x * nbf2 + idx];
                tf -= 0.5 * D_left[idx] * K_d1_full[x * nbf2 + idx];
            }
            g_from_k3c[x] = t3;
            g_from_kfull[x] = tf;
            g_ref_tot[x] = g_3c[x] + g_2c[x];
        }
        arrays_close(g_from_k3c, g_3c, ncoords, 1e-12, 1e-11,
                     "C99 -0.5 * Tr[D * K^{RI,(x),3c}] == contract_3c_mo_deriv1");
        arrays_close(g_from_kfull, g_ref_tot, ncoords, 1e-12, 1e-11,
                     "C99 -0.5 * Tr[D * K^{RI,(x)}] == full analytical RI-K gradient");

        free(g_ref_tot);
        free(g_from_kfull);
        free(g_from_k3c);
        free(g_2c);
        free(g_3c);
        free(M_2c);
        free(Gamma_rik);
        free(B_ij);
        free(K_d1_3c);
        free(K_d1_sub);
        free(K_d1_full);
        free(B_mo_from_hd);
        free(B_mo_d1);
        free(B_hd_sub);
        free(B_hd);
        free(K_ref_b);
        free(B_right);
        free(B_left);
        free(K_batch);
        free(K_sym_ref);
        free(K_ali);
        libaoint_evaluator_destroy(ev2_1);
        libaoint_evaluator_destroy(ev1);
        libaoint_evaluator_destroy(ev0);
    }

    /* Non-Coulomb (`LIBAOINT_OP_CGTG`) FallbackPolicy verification */
    {
        const double gem_exp[1] = {0.75};
        const double gem_cf[1] = {1.0};
        libaoint_evaluator_t* ev0_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        libaoint_evaluator_t* ev1_nc = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XX, 1, 0.0);
        libaoint_evaluator_t* ev2_nc = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XS_XS, 1, 0.0);
        double* K_fb = (double*)calloc(nbf2, sizeof(double));
        double* Bhd_fb = (double*)calloc(ncoords * naux * nbf * nmo, sizeof(double));
        double* Kd1_fb = (double*)calloc(ncoords * nbf2, sizeof(double));

        expect(ev0_nc != NULL && ev1_nc != NULL && ev2_nc != NULL &&
               libaoint_evaluator_set_geminal(ev0_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
               libaoint_evaluator_set_geminal(ev1_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK &&
               libaoint_evaluator_set_geminal(ev2_nc, 1, gem_exp, gem_cf) == LIBAOINT_OK,
               "create Phase 17 cgtg Evaluators");

        expect(libaoint_gpu_contract_3c_ri_exchange_asymmetric(
                   ev0_nc, M_sym, C_left, C_right, nmo, K_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform_deriv1(
                   ev1_nc, C_left, nmo, Bhd_fb, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_deriv1(
                   ev0_nc, ev1_nc, ev2_nc, V_inv, C_left, nmo, Kd1_fb, gws, 0.0) == LIBAOINT_OK,
               "Phase 17 C99 functions run cgtg natively on FALLBACK_ERROR");

        free(Kd1_fb);
        free(Bhd_fb);
        free(K_fb);
        libaoint_evaluator_destroy(ev2_nc);
        libaoint_evaluator_destroy(ev1_nc);
        libaoint_evaluator_destroy(ev0_nc);
    }

    free(L_mat);
    free(V_inv);
    free(V_mat);
    free(M_sym);
    free(D_left);
    free(C_right);
    free(C_left);
}

static void test_phase18_4c_block_and_mo_transform(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const int nsh = libaoint_basis_nshells(obs_basis);
    const size_t n1 = 2u;
    const size_t n2 = 3u;
    const size_t n3 = 2u;
    const size_t n4 = 3u;
    double* C1 = (double*)calloc(nbf * n1, sizeof(double));
    double* C2 = (double*)calloc(nbf * n2, sizeof(double));
    double* C3 = (double*)calloc(nbf * n3, sizeof(double));
    double* C4 = (double*)calloc(nbf * n4, sizeof(double));
    size_t mu, p, q, r, s, nu, kap, lam, idx;

    for (mu = 0; mu < nbf; ++mu) {
        for (p = 0; p < n1; ++p) C1[mu * n1 + p] = 0.23 * sin(0.60 * (double)(mu + 1) + 0.35 * (double)(p + 1));
        for (q = 0; q < n2; ++q) C2[mu * n2 + q] = 0.21 * cos(0.50 * (double)(mu + 2) - 0.40 * (double)(q + 1));
        for (r = 0; r < n3; ++r) C3[mu * n3 + r] = 0.25 * sin(0.75 * (double)(mu + 1) - 0.30 * (double)(r + 2));
        for (s = 0; s < n4; ++s) C4[mu * n4 + s] = 0.19 * cos(0.45 * (double)(mu + 3) + 0.55 * (double)(s + 1));
    }

    /* 1. `libaoint_gpu_evaluator_compute4c_block` (`d0`, `d1`, `d2`, and dual-basis) */
    {
        int d_ord;
        for (d_ord = 0; d_ord <= 2; ++d_ord) {
            libaoint_evaluator_t* ev = libaoint_evaluator_create(
                obs_basis, NULL, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, d_ord, 0.0);
            size_t nsets = 0u;
            size_t max_buf = 0u;
            size_t sub2 = 0u, sub3 = 0u;
            size_t vol = 0u;
            double* got = NULL;
            double* ref = NULL;
            double* tile = NULL;
            int i1, i2, i3, i4;

            expect(ev != NULL &&
                   libaoint_evaluator_set_erfx(ev, 0.55, 0.40, 0.60) == LIBAOINT_OK &&
                   libaoint_evaluator_prescale_by(ev, 0.90) == LIBAOINT_OK &&
                   libaoint_evaluator_nshellsets(ev, &nsets) == LIBAOINT_OK &&
                   libaoint_evaluator_max_buffer_size(ev, &max_buf) == LIBAOINT_OK &&
                   libaoint_basis_shell_range_nbf(obs_basis, 1, nsh, &sub2) == LIBAOINT_OK &&
                   libaoint_basis_shell_range_nbf(obs_basis, 0, nsh - 1, &sub3) == LIBAOINT_OK,
                   "configure Phase 18 4c block Evaluator");

            vol = nbf * sub2 * sub3 * nbf;
            got = (double*)calloc(nsets * vol, sizeof(double));
            ref = (double*)calloc(nsets * vol, sizeof(double));
            tile = (double*)calloc(max_buf, sizeof(double));

            if (d_ord == 0) {
                expect(libaoint_gpu_evaluator_compute4c_block(
                           NULL, 0, nsh, 0, nsh, 0, nsh, 0, nsh, got, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
                       libaoint_gpu_evaluator_compute4c_block(
                           ev, 0, nsh + 1, 0, nsh, 0, nsh, 0, nsh, got, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
                       libaoint_gpu_evaluator_compute4c_block(
                           ev, 0, nsh, 1, nsh, 0, nsh - 1, 0, nsh, NULL, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG,
                       "validate error handling on libaoint_gpu_evaluator_compute4c_block");
            }

            expect(libaoint_gpu_evaluator_compute4c_block(
                       ev, 0, nsh, 1, nsh, 0, nsh - 1, 0, nsh, got, gws, 0.0) == LIBAOINT_OK,
                   "run libaoint_gpu_evaluator_compute4c_block");

            {
                const size_t bf2_0 = libaoint_basis_shell_bf_offset(obs_basis, 1);
                for (i1 = 0; i1 < nsh; ++i1) {
                    const size_t sz1 = libaoint_basis_shell_size(obs_basis, i1);
                    const size_t r1 = libaoint_basis_shell_bf_offset(obs_basis, i1);
                    for (i2 = 1; i2 < nsh; ++i2) {
                        const size_t sz2 = libaoint_basis_shell_size(obs_basis, i2);
                        const size_t r2 = libaoint_basis_shell_bf_offset(obs_basis, i2) - bf2_0;
                        for (i3 = 0; i3 < nsh - 1; ++i3) {
                            const size_t sz3 = libaoint_basis_shell_size(obs_basis, i3);
                            const size_t r3 = libaoint_basis_shell_bf_offset(obs_basis, i3);
                            for (i4 = 0; i4 < nsh; ++i4) {
                                int nz = 0;
                                const size_t sz4 = libaoint_basis_shell_size(obs_basis, i4);
                                const size_t r4 = libaoint_basis_shell_bf_offset(obs_basis, i4);
                                const size_t bsz = sz1 * sz2 * sz3 * sz4;
                                size_t set_i, a, b, c, d;
                                expect(libaoint_evaluator_compute2(
                                           ev, i1, i2, i3, i4, tile, cws, 0.0, &nz) == LIBAOINT_OK,
                                       "CPU reference compute2 for Phase 18 C99 test");
                                if (!nz) continue;
                                for (set_i = 0; set_i < nsets; ++set_i) {
                                    double* dst = ref + set_i * vol;
                                    const double* src = tile + set_i * bsz;
                                    for (a = 0; a < sz1; ++a) {
                                        for (b = 0; b < sz2; ++b) {
                                            for (c = 0; c < sz3; ++c) {
                                                for (d = 0; d < sz4; ++d) {
                                                    dst[(((r1 + a) * sub2 + (r2 + b)) * sub3 + (r3 + c)) * nbf + (r4 + d)] =
                                                        src[((a * sz2 + b) * sz3 + c) * sz4 + d];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            arrays_close(got, ref, nsets * vol, 1e-12, 1e-11,
                         "C99 compute4c_block matches CPU compute2 across d0..d2");

            free(tile);
            free(ref);
            free(got);
            libaoint_evaluator_destroy(ev);
        }

        /* Dual-basis `(obs_basis, aux_basis)` 4c block check */
        {
            const int nsh_aux = libaoint_basis_nshells(aux_basis);
            const size_t naux = libaoint_basis_nbf(aux_basis);
            const size_t vol_du = nbf * nbf * naux * naux;
            libaoint_evaluator_t* ev_du = libaoint_evaluator_create(
                obs_basis, aux_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
            double* got_du = (double*)calloc(vol_du, sizeof(double));
            double* ref_du = (double*)calloc(vol_du, sizeof(double));
            size_t max_b = 0u;
            double* tile = NULL;
            int i1, i2, i3, i4;

            expect(ev_du != NULL &&
                   libaoint_evaluator_max_buffer_size(ev_du, &max_b) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute4c_block(
                       ev_du, 0, nsh, 0, nsh, 0, nsh_aux, 0, nsh_aux, got_du, gws, 0.0) == LIBAOINT_OK,
                   "run dual-basis C99 compute4c_block");
            tile = (double*)calloc(max_b, sizeof(double));
            for (i1 = 0; i1 < nsh; ++i1) {
                const size_t sz1 = libaoint_basis_shell_size(obs_basis, i1);
                const size_t r1 = libaoint_basis_shell_bf_offset(obs_basis, i1);
                for (i2 = 0; i2 < nsh; ++i2) {
                    const size_t sz2 = libaoint_basis_shell_size(obs_basis, i2);
                    const size_t r2 = libaoint_basis_shell_bf_offset(obs_basis, i2);
                    for (i3 = 0; i3 < nsh_aux; ++i3) {
                        const size_t sz3 = libaoint_basis_shell_size(aux_basis, i3);
                        const size_t r3 = libaoint_basis_shell_bf_offset(aux_basis, i3);
                        for (i4 = 0; i4 < nsh_aux; ++i4) {
                            int nz = 0;
                            const size_t sz4 = libaoint_basis_shell_size(aux_basis, i4);
                            const size_t r4 = libaoint_basis_shell_bf_offset(aux_basis, i4);
                            size_t a, b, c, d;
                            expect(libaoint_evaluator_compute2(
                                       ev_du, i1, i2, i3, i4, tile, cws, 0.0, &nz) == LIBAOINT_OK,
                                   "CPU dual-basis compute2");
                            if (!nz) continue;
                            for (a = 0; a < sz1; ++a) {
                                for (b = 0; b < sz2; ++b) {
                                    for (c = 0; c < sz3; ++c) {
                                        for (d = 0; d < sz4; ++d) {
                                            ref_du[(((r1 + a) * nbf + (r2 + b)) * naux + (r3 + c)) * naux + (r4 + d)] =
                                                tile[((a * sz2 + b) * sz3 + c) * sz4 + d];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            arrays_close(got_du, ref_du, vol_du, 1e-13, 1e-12,
                         "C99 dual-basis compute4c_block matches CPU compute2");
            free(tile);
            free(ref_du);
            free(got_du);
            libaoint_evaluator_destroy(ev_du);
        }
    }

    /* 2. `libaoint_gpu_contract_4c_half_transform*` & `libaoint_gpu_contract_4c_mo_transform*` */
    {
        libaoint_evaluator_t* ev = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_ERFX_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        const size_t half_len = nbf * nbf * n3 * n4;
        const size_t mo_len = n1 * n2 * n3 * n4;
        double* ao_4c = (double*)calloc(nbf * nbf * nbf * nbf, sizeof(double));
        double* half_gpu = (double*)calloc(half_len, sizeof(double));
        double* half_cat = (double*)calloc(half_len, sizeof(double));
        double* half_ref = (double*)calloc(half_len, sizeof(double));
        double* mo_gpu = (double*)calloc(mo_len, sizeof(double));
        double* mo_cat = (double*)calloc(mo_len, sizeof(double));
        double* mo_ref = (double*)calloc(mo_len, sizeof(double));
        size_t n_sh0 = 0u;

        expect(ev != NULL &&
               libaoint_evaluator_set_erfx(ev, 0.55, 0.40, 0.60) == LIBAOINT_OK &&
               libaoint_evaluator_prescale_by(ev, 0.90) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 0, 1, &n_sh0) == LIBAOINT_OK,
               "configure Phase 18 MO transform Evaluator");

        expect(libaoint_gpu_contract_4c_half_transform(
                   NULL, C3, n3, C4, n4, half_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_4c_half_transform(
                   ev, C3, n3, C4, n4, C3, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_4c_half_transform_bra_shell_range(
                   ev, 2, 1, C3, n3, C4, n4, half_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_4c_mo_transform(
                   ev, C1, n1, C2, n2, C3, n3, C4, n4, C1, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
                   ev, 2u, 1u, C1, n1, C2, n2, C3, n3, C4, n4, mo_gpu, gws, 0.0) == LIBAOINT_ERR_INVALID_ARG,
               "validate error handling on Phase 18 MO transform C ABI");

        expect(libaoint_gpu_evaluator_compute4c_block(
                   ev, 0, nsh, 0, nsh, 0, nsh, 0, nsh, ao_4c, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_half_transform(
                   ev, C3, n3, C4, n4, half_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_half_transform_bra_shell_range(
                   ev, 0, 1, C3, n3, C4, n4, half_cat, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_half_transform_bra_shell_range(
                   ev, 1, nsh, C3, n3, C4, n4, half_cat + n_sh0 * nbf * n3 * n4, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_mo_transform(
                   ev, C1, n1, C2, n2, C3, n3, C4, n4, mo_gpu, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
                   ev, 0u, 1u, C1, n1, C2, n2, C3, n3, C4, n4, mo_cat, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
                   ev, 1u, n1, C1, n1, C2, n2, C3, n3, C4, n4, mo_cat + n2 * n3 * n4, gws, 0.0) == LIBAOINT_OK,
               "run Phase 18 C99 half_transform and mo_transform drivers");

        for (mu = 0; mu < nbf; ++mu) {
            for (nu = 0; nu < nbf; ++nu) {
                for (kap = 0; kap < nbf; ++kap) {
                    for (lam = 0; lam < nbf; ++lam) {
                        const double g = ao_4c[((mu * nbf + nu) * nbf + kap) * nbf + lam];
                        for (r = 0; r < n3; ++r) {
                            const double gcr = g * C3[kap * n3 + r];
                            for (s = 0; s < n4; ++s) {
                                half_ref[((mu * nbf + nu) * n3 + r) * n4 + s] += gcr * C4[lam * n4 + s];
                            }
                        }
                    }
                }
            }
        }
        for (p = 0; p < n1; ++p) {
            for (q = 0; q < n2; ++q) {
                for (mu = 0; mu < nbf; ++mu) {
                    const double cp = C1[mu * n1 + p];
                    for (nu = 0; nu < nbf; ++nu) {
                        const double cpq = cp * C2[nu * n2 + q];
                        const double* hr = half_ref + (mu * nbf + nu) * n3 * n4;
                        double* mr = mo_ref + (p * n2 + q) * n3 * n4;
                        for (idx = 0; idx < n3 * n4; ++idx) mr[idx] += cpq * hr[idx];
                    }
                }
            }
        }

        arrays_close(half_gpu, half_ref, half_len, 1e-13, 1e-12,
                     "C99 contract_4c_half_transform matches AO reference");
        arrays_close(half_cat, half_gpu, half_len, 1e-14, 1e-13,
                     "C99 contract_4c_half_transform_bra_shell_range concat");
        arrays_close(mo_gpu, mo_ref, mo_len, 1e-13, 1e-12,
                     "C99 contract_4c_mo_transform matches reference");
        arrays_close(mo_cat, mo_gpu, mo_len, 1e-14, 1e-13,
                     "C99 contract_4c_mo_transform_bra_mo_range concat");

        /* Non-Coulomb (`LIBAOINT_OP_CGTG`) FallbackPolicy verification */
        {
            const double g_exp[2] = {1.1, 0.6};
            const double g_cf[2] = {0.5, -0.25};
            libaoint_evaluator_t* ev_nc = libaoint_evaluator_create(
                obs_basis, NULL, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
            expect(ev_nc != NULL &&
                   libaoint_evaluator_set_geminal(ev_nc, 2, g_exp, g_cf) == LIBAOINT_OK,
                   "create Phase 18 4c cgtg Evaluator");
            expect(libaoint_gpu_evaluator_compute4c_block(
                       ev_nc, 0, nsh, 0, nsh, 0, nsh, 0, nsh, ao_4c, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_half_transform(
                       ev_nc, C3, n3, C4, n4, half_gpu, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_mo_transform(
                       ev_nc, C1, n1, C2, n2, C3, n3, C4, n4, mo_gpu, gws, 0.0) == LIBAOINT_OK,
                   "Phase 18 drivers run cgtg natively on FALLBACK_ERROR");
            {
                double ref0 = 0.0;
                for (mu = 0; mu < nbf; ++mu) {
                    for (nu = 0; nu < nbf; ++nu) {
                        ref0 += C1[mu * n1] * C2[nu * n2] * half_gpu[(mu * nbf + nu) * n3 * n4];
                    }
                }
                arrays_close(&mo_gpu[0], &ref0, 1u, 1e-13, 1e-12,
                             "C99 Phase 18 FALLBACK_CPU half vs full MO consistency");
            }
            libaoint_evaluator_destroy(ev_nc);
        }

        free(mo_ref);
        free(mo_cat);
        free(mo_gpu);
        free(half_ref);
        free(half_cat);
        free(half_gpu);
        free(ao_4c);
        libaoint_evaluator_destroy(ev);
    }

    free(C4);
    free(C3);
    free(C2);
    free(C1);
}

static void test_complete_coverage_c99(
    libaoint_gpu_workspace_t* gws,
    libaoint_workspace_t* cws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const int nsh = libaoint_basis_nshells(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const int naux_sh = libaoint_basis_nshells(aux_basis);
    const int natoms = libaoint_basis_natoms(obs_basis);
    const size_t ncoords = 3u * (size_t)natoms;
    const size_t mat_elems = nbf * nbf;
    const size_t npairs = ((size_t)nsh * ((size_t)nsh + 1u)) / 2u;
    const int general_ops[7] = {
        LIBAOINT_OP_DELTA,
        LIBAOINT_OP_CGTG,
        LIBAOINT_OP_CGTG_X_COULOMB,
        LIBAOINT_OP_DELCGTG2,
        LIBAOINT_OP_R12,
        LIBAOINT_OP_STG,
        LIBAOINT_OP_STG_X_COULOMB
    };
    const double g_exp[2] = {1.15, 0.55};
    const double g_cf[2] = {0.45, -0.25};
    double* D1 = (double*)calloc(mat_elems, sizeof(double));
    double* D2 = (double*)calloc(mat_elems, sizeof(double));
    double* D_batch = (double*)calloc(2u * mat_elems, sizeof(double));
    size_t i, j, idx;
    int op_k;

    for (i = 0; i < nbf; ++i) {
        for (j = 0; j < nbf; ++j) {
            D1[i * nbf + j] = 0.07 * (double)((i + 1u) + (j + 1u));
            D2[i * nbf + j] = 0.04 * (double)(2 * (int)(i + 1u) - (int)(j + 1u));
            D_batch[i * nbf + j] = D1[i * nbf + j];
            D_batch[mat_elems + i * nbf + j] = D2[i * nbf + j];
        }
    }

    /* 1. All 7 general two-body operators under LIBAOINT_GPU_FALLBACK_ERROR */
    for (op_k = 0; op_k < 7; ++op_k) {
        const int op = general_ops[op_k];
        libaoint_evaluator_t* ev4 = libaoint_evaluator_create(
            obs_basis, NULL, op, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        double* J_gpu = (double*)calloc(mat_elems, sizeof(double));
        double* K_gpu = (double*)calloc(mat_elems, sizeof(double));
        double* J_cpu = (double*)calloc(mat_elems, sizeof(double));
        double* K_cpu = (double*)calloc(mat_elems, sizeof(double));

        expect(ev4 != NULL, "create general 2-body C99 Evaluator");
        if (op == LIBAOINT_OP_CGTG || op == LIBAOINT_OP_CGTG_X_COULOMB ||
            op == LIBAOINT_OP_DELCGTG2) {
            expect(libaoint_evaluator_set_geminal(ev4, 2u, g_exp, g_cf) == LIBAOINT_OK,
                   "set geminal on general 2-body C99 Evaluator");
        } else if (op == LIBAOINT_OP_STG || op == LIBAOINT_OP_STG_X_COULOMB) {
            expect(libaoint_evaluator_set_omega(ev4, 0.7) == LIBAOINT_OK,
                   "set omega on STG/Yukawa C99 Evaluator");
        }

        expect(libaoint_gpu_contract_fock(ev4, D1, J_gpu, K_gpu, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_contract_fock(ev4, D1, J_cpu, K_cpu, cws, 0.0) == LIBAOINT_OK,
               "native GPU general 2-body contract_fock vs CPU");
        arrays_close(J_gpu, J_cpu, mat_elems, 1e-13, 1e-12, "general 2-body C99 J");
        arrays_close(K_gpu, K_cpu, mat_elems, 1e-13, 1e-12, "general 2-body C99 K");

        free(K_cpu);
        free(J_cpu);
        free(K_gpu);
        free(J_gpu);
        libaoint_evaluator_destroy(ev4);
    }

    /* 2. `libaoint_gpu_evaluator_compute1e_block` & `compute1e_compact_block` (`d2` nuclear) */
    {
        const double q_vals[3] = {4.0, 0.0, 2.5};
        const double q_xyz[9] = {
            0.0, 0.0, 0.0,
            0.35, -0.15, 0.20,
            0.7, -0.3, 0.4
        };
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_X_X, 2, 0.0);
        size_t sub_bra = 0, sub_ket = 0, nfull = 0, ncomp = 0, max_buf = 0;
        double* full_gpu = NULL;
        double* comp_gpu = NULL;
        double* sh_buf = NULL;
        int si, sj;
        size_t r_off = 0;

        expect(ev1 != NULL &&
               libaoint_evaluator_set_point_charges(ev1, 3u, q_vals, q_xyz) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 0, 2, &sub_bra) == LIBAOINT_OK &&
               libaoint_basis_shell_range_nbf(obs_basis, 1, 3, &sub_ket) == LIBAOINT_OK &&
               libaoint_evaluator_nshellsets(ev1, &nfull) == LIBAOINT_OK &&
               libaoint_evaluator_ncompact_shellsets(ev1, &ncomp) == LIBAOINT_OK &&
               libaoint_evaluator_max_buffer_size(ev1, &max_buf) == LIBAOINT_OK,
               "configure d2 nuclear Evaluator for C99 compute1e_block");
        expect(ncomp < nfull, "d2 nuclear compact shellsets < full shellsets");

        full_gpu = (double*)calloc(nfull * sub_bra * sub_ket, sizeof(double));
        comp_gpu = (double*)calloc(ncomp * sub_bra * sub_ket, sizeof(double));
        sh_buf = (double*)calloc(max_buf, sizeof(double));

        expect(libaoint_gpu_evaluator_compute1e_block(
                   ev1, 0, 2, 1, 3, full_gpu, gws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute1e_compact_block(
                   ev1, 0, 2, 1, 3, comp_gpu, gws) == LIBAOINT_OK,
               "C99 compute1e_block and compute1e_compact_block");

        for (si = 0; si < 2; ++si) {
            const size_t ni = libaoint_basis_shell_size(obs_basis, si);
            size_t c_off = 0;
            for (sj = 1; sj < 3; ++sj) {
                const size_t nj = libaoint_basis_shell_size(obs_basis, sj);
                size_t set_k, a, b;
                expect(libaoint_evaluator_compute1(ev1, si, sj, sh_buf, cws) == LIBAOINT_OK,
                       "CPU compute1 reference");
                for (set_k = 0; set_k < nfull; ++set_k) {
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            arrays_close(
                                &full_gpu[(set_k * sub_bra + (r_off + a)) * sub_ket + (c_off + b)],
                                &sh_buf[(set_k * ni + a) * nj + b],
                                1u, 1e-12, 1e-12, "C99 compute1e_block element");
                        }
                    }
                }
                expect(libaoint_evaluator_compute1_compact(ev1, si, sj, sh_buf, cws) == LIBAOINT_OK,
                       "CPU compute1_compact reference");
                for (set_k = 0; set_k < ncomp; ++set_k) {
                    for (a = 0; a < ni; ++a) {
                        for (b = 0; b < nj; ++b) {
                            arrays_close(
                                &comp_gpu[(set_k * sub_bra + (r_off + a)) * sub_ket + (c_off + b)],
                                &sh_buf[(set_k * ni + a) * nj + b],
                                1u, 1e-12, 1e-12, "C99 compute1e_compact_block element");
                        }
                    }
                }
                c_off += nj;
            }
            r_off += ni;
        }

        free(sh_buf);
        free(comp_gpu);
        free(full_gpu);
        libaoint_evaluator_destroy(ev1);
    }

    /* 3. `libaoint_gpu_contract_fock_deriv1_batch` & `_coord_range` */
    {
        libaoint_evaluator_t* ev_d1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        const size_t slice = ncoords * mat_elems;
        const size_t sub_c = 4u;
        double* Jb = (double*)calloc(2u * slice, sizeof(double));
        double* Kb = (double*)calloc(2u * slice, sizeof(double));
        double* J1 = (double*)calloc(slice, sizeof(double));
        double* K1 = (double*)calloc(slice, sizeof(double));
        double* J2 = (double*)calloc(slice, sizeof(double));
        double* K2 = (double*)calloc(slice, sizeof(double));
        double* Jsub = (double*)calloc(2u * sub_c * mat_elems, sizeof(double));
        double* Ksub = (double*)calloc(2u * sub_c * mat_elems, sizeof(double));

        expect(ev_d1 != NULL &&
               libaoint_evaluator_set_omega(ev_d1, 0.65) == LIBAOINT_OK,
               "create d1 Yukawa Evaluator for batch Fock deriv1");
        expect(libaoint_gpu_contract_fock_deriv1_batch(
                   ev_d1, 2u, D_batch, Jb, Kb, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1(
                   ev_d1, D1, J1, K1, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1(
                   ev_d1, D2, J2, K2, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1_batch_coord_range(
                   ev_d1, 2u, 2u + sub_c, 2u, D_batch, Jsub, Ksub, gws, 0.0, NULL) == LIBAOINT_OK,
               "C99 contract_fock_deriv1_batch and coord_range");
        arrays_close(Jb, J1, slice, 1e-12, 1e-12, "C99 batch Fock deriv1 J[0]");
        arrays_close(Kb, K1, slice, 1e-12, 1e-12, "C99 batch Fock deriv1 K[0]");
        arrays_close(Jb + slice, J2, slice, 1e-12, 1e-12, "C99 batch Fock deriv1 J[1]");
        arrays_close(Kb + slice, K2, slice, 1e-12, 1e-12, "C99 batch Fock deriv1 K[1]");
        arrays_close(Jsub, Jb + 2u * mat_elems, sub_c * mat_elems, 1e-13, 1e-13,
                     "C99 batch Fock deriv1 coord_range J[0]");
        arrays_close(Jsub + sub_c * mat_elems, Jb + slice + 2u * mat_elems,
                     sub_c * mat_elems, 1e-13, 1e-13,
                     "C99 batch Fock deriv1 coord_range J[1]");

        free(Ksub);
        free(Jsub);
        free(K2);
        free(J2);
        free(K1);
        free(J1);
        free(Kb);
        free(Jb);
        libaoint_evaluator_destroy(ev_d1);
    }

    /* 4. `libaoint_gpu_compute_pair_schwarz_norms` & `compute_aux_schwarz_norms` */
    {
        libaoint_schwarz_t* sb = libaoint_schwarz_create_omega(
            obs_basis, aux_basis, LIBAOINT_OP_STG_X_COULOMB, 0, 0.65,
            LIBAOINT_CART_NORM_STANDARD);
        libaoint_evaluator_t* ev4_yuk = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        libaoint_evaluator_t* ev3_yuk = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        libaoint_evaluator_t* ev_r12 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_R12, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        double* pnorms = (double*)calloc(npairs, sizeof(double));
        double* anorms = (double*)calloc((size_t)naux_sh, sizeof(double));
        int si, sj, p;
        size_t tri = 0;

        expect(sb != NULL && ev4_yuk != NULL && ev3_yuk != NULL && ev_r12 != NULL &&
               libaoint_evaluator_set_omega(ev4_yuk, 0.65) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev3_yuk, 0.65) == LIBAOINT_OK,
               "create Yukawa SchwarzBounds and Evaluators");
        expect(libaoint_gpu_compute_pair_schwarz_norms(ev4_yuk, pnorms, gws) == LIBAOINT_OK &&
               libaoint_gpu_compute_aux_schwarz_norms(ev3_yuk, anorms, gws) == LIBAOINT_OK,
               "C99 GPU compute_pair_schwarz_norms and compute_aux_schwarz_norms");

        for (si = 0; si < nsh; ++si) {
            for (sj = 0; sj <= si; ++sj, ++tri) {
                double eri_b = 0.0;
                const double sq = pnorms[tri] * pnorms[tri];
                expect(libaoint_schwarz_eri_bound(sb, si, sj, &eri_b) == LIBAOINT_OK,
                       "query CPU schwarz_eri_bound");
                arrays_close(&sq, &eri_b, 1u, 1e-13, 1e-12, "C99 GPU pair Schwarz^2 vs CPU");
            }
        }
        for (p = 0; p < naux_sh; ++p) {
            double aux_b = 0.0;
            const double sq = anorms[p] * anorms[p];
            expect(libaoint_schwarz_aux_pair_bound_d0(sb, p, p, &aux_b) == LIBAOINT_OK,
                   "query CPU schwarz_aux_pair_bound_d0");
            arrays_close(&sq, &aux_b, 1u, 1e-13, 1e-12, "C99 GPU aux Schwarz^2 vs CPU");
        }
        expect(libaoint_gpu_compute_pair_schwarz_norms(ev_r12, pnorms, gws) ==
                   LIBAOINT_ERR_INVALID_ARG,
               "C99 compute_pair_schwarz_norms rejects indefinite r12");

        free(anorms);
        free(pnorms);
        libaoint_evaluator_destroy(ev_r12);
        libaoint_evaluator_destroy(ev3_yuk);
        libaoint_evaluator_destroy(ev4_yuk);
        libaoint_schwarz_destroy(sb);
    }

    /* 5. All 21 `libaoint_gpu_*_device` zero-copy C99 entry points:
     *    always verify null/logic/empty-slice contracts, and when running under
     *    host-emulated device pointers (`LIBAOINT_HOST_EMUL_DEVICE_PTRS=1`),
     *    verify full numerical evaluation across all 21 functions!
     */
    {
        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_KINETIC, LIBAOINT_BRAKET_X_X, 0, 0.0);
        libaoint_evaluator_t* ev2c = libaoint_evaluator_create(
            aux_basis, aux_basis, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
        libaoint_evaluator_t* ev3c = libaoint_evaluator_create(
            aux_basis, obs_basis, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
        libaoint_evaluator_t* ev4c = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        libaoint_evaluator_t* ev4c_d1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        libaoint_evaluator_t* ev4c_d2 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 0.0);
        const char* host_emul = getenv("LIBAOINT_HOST_EMUL_DEVICE_PTRS");

        expect(ev1 != NULL && ev2c != NULL && ev3c != NULL &&
               ev4c != NULL && ev4c_d1 != NULL && ev4c_d2 != NULL &&
               libaoint_evaluator_set_omega(ev2c, 0.6) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev3c, 0.6) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev4c, 0.6) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev4c_d1, 0.6) == LIBAOINT_OK &&
               libaoint_evaluator_set_omega(ev4c_d2, 0.6) == LIBAOINT_OK,
               "create Evaluators for C99 *_device checks");

        /* Null / BraKet / empty-slice checks across all 21 *_device C99 functions */
        expect(libaoint_gpu_evaluator_compute_matrix_device(NULL, NULL, gws) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_evaluator_compute_matrix_device(ev3c, NULL, gws) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_evaluator_compute1e_block_device(ev1, 1, 1, 0, 2, NULL, gws) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute2c_block_device(ev2c, 1, 1, 0, 2, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute3c_block_device(ev3c, 1, 1, 0, 2, 0, 2, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_evaluator_compute4c_block_device(ev4c, 1, 1, 0, 2, 0, 2, 0, 2, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_device(ev3c, NULL, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_fock_batch_device(ev4c, 0u, NULL, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_2body_deriv1_device(ev4c, NULL, NULL, gws, 1.0, 0.0, 0.0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_2body_deriv2_device(ev4c, NULL, NULL, gws, 1.0, 0.0, 0.0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_3c_to_aux_device(ev4c, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_3c_to_aux_batch_device(ev3c, 0u, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_from_aux_device(ev4c, NULL, NULL, gws, 0.0) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_3c_from_aux_batch_device(ev3c, 0u, NULL, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_half_transform_device(ev3c, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_mo_transform_device(ev3c, NULL, 0u, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_3c_ri_exchange_device(ev4c, NULL, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device(ev3c, NULL, NULL, 0u, 0u, NULL, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_half_transform_device(ev4c, NULL, 0u, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_contract_4c_mo_transform_device(ev4c, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, gws, 0.0) == LIBAOINT_OK &&
               libaoint_gpu_compute_pair_schwarz_norms_device(ev3c, NULL, gws) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_compute_aux_schwarz_norms_device(ev4c, NULL, gws) == LIBAOINT_ERR_LOGIC,
               "all 21 C99 *_device entry points validate arguments and empty slices");

        if (host_emul != NULL && host_emul[0] == '1') {
            const size_t nmo = 2u;
            double* m1_d = (double*)calloc(mat_elems, sizeof(double));
            double* m1_h = (double*)calloc(mat_elems, sizeof(double));
            double* b1_d = (double*)calloc(mat_elems, sizeof(double));
            double* m2_d = (double*)calloc(naux * naux, sizeof(double));
            double* m2_h = (double*)calloc(naux * naux, sizeof(double));
            double* b3_d = (double*)calloc(naux * mat_elems, sizeof(double));
            double* b3_h = (double*)calloc(naux * mat_elems, sizeof(double));
            double* b4_d = (double*)calloc(mat_elems * mat_elems, sizeof(double));
            double* b4_h = (double*)calloc(mat_elems * mat_elems, sizeof(double));
            double* J_d = (double*)calloc(mat_elems, sizeof(double));
            double* K_d = (double*)calloc(mat_elems, sizeof(double));
            double* J_h = (double*)calloc(mat_elems, sizeof(double));
            double* K_h = (double*)calloc(mat_elems, sizeof(double));
            double* Jb_d = (double*)calloc(2u * mat_elems, sizeof(double));
            double* Kb_d = (double*)calloc(2u * mat_elems, sizeof(double));
            double* Jb_h = (double*)calloc(2u * mat_elems, sizeof(double));
            double* Kb_h = (double*)calloc(2u * mat_elems, sizeof(double));
            double* g_d = (double*)calloc(ncoords, sizeof(double));
            double* g_h = (double*)calloc(ncoords, sizeof(double));
            double* h_d = (double*)calloc(ncoords * ncoords, sizeof(double));
            double* h_h = (double*)calloc(ncoords * ncoords, sizeof(double));
            double* v_d = (double*)calloc(naux, sizeof(double));
            double* v_h = (double*)calloc(naux, sizeof(double));
            double* vb_d = (double*)calloc(2u * naux, sizeof(double));
            double* vb_h = (double*)calloc(2u * naux, sizeof(double));
            double* c_vec = (double*)calloc(2u * naux, sizeof(double));
            double* J3_d = (double*)calloc(mat_elems, sizeof(double));
            double* J3_h = (double*)calloc(mat_elems, sizeof(double));
            double* J3b_d = (double*)calloc(2u * mat_elems, sizeof(double));
            double* J3b_h = (double*)calloc(2u * mat_elems, sizeof(double));
            double* C_mo = (double*)calloc(2u * nbf * nmo, sizeof(double));
            double* M_inv = (double*)calloc(naux * naux, sizeof(double));
            double* Bh_d = (double*)calloc(naux * nbf * nmo, sizeof(double));
            double* Bh_h = (double*)calloc(naux * nbf * nmo, sizeof(double));
            double* Bm_d = (double*)calloc(naux * nmo * nmo, sizeof(double));
            double* Bm_h = (double*)calloc(naux * nmo * nmo, sizeof(double));
            double* Kr_d = (double*)calloc(mat_elems, sizeof(double));
            double* Kr_h = (double*)calloc(mat_elems, sizeof(double));
            double* Krb_d = (double*)calloc(2u * mat_elems, sizeof(double));
            double* Krb_h = (double*)calloc(2u * mat_elems, sizeof(double));
            double* H4_d = (double*)calloc(mat_elems * nmo * nmo, sizeof(double));
            double* H4_h = (double*)calloc(mat_elems * nmo * nmo, sizeof(double));
            double* M4_d = (double*)calloc(nmo * nmo * nmo * nmo, sizeof(double));
            double* M4_h = (double*)calloc(nmo * nmo * nmo * nmo, sizeof(double));
            double* ps_d = (double*)calloc(npairs, sizeof(double));
            double* ps_h = (double*)calloc(npairs, sizeof(double));
            double* as_d = (double*)calloc((size_t)naux_sh, sizeof(double));
            double* as_h = (double*)calloc((size_t)naux_sh, sizeof(double));

            for (idx = 0; idx < 2u * naux; ++idx) c_vec[idx] = 0.1 * (double)(idx + 1u);
            for (idx = 0; idx < 2u * nbf * nmo; ++idx) C_mo[idx] = 0.08 * (double)((idx % 7u) + 1u);
            for (i = 0; i < naux; ++i) M_inv[i * naux + i] = 1.0 + 0.1 * (double)i;

            expect(libaoint_gpu_evaluator_compute_matrix_device(ev1, m1_d, gws) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute_matrix(ev1, m1_h, gws) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute1e_block_device(ev1, 0, nsh, 0, nsh, b1_d, gws) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute2c_block_device(ev2c, 0, naux_sh, 0, naux_sh, m2_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute2c_block(ev2c, 0, naux_sh, 0, naux_sh, m2_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute3c_block_device(ev3c, 0, naux_sh, 0, nsh, 0, nsh, b3_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute3c_block(ev3c, 0, naux_sh, 0, nsh, 0, nsh, b3_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute4c_block_device(ev4c, 0, nsh, 0, nsh, 0, nsh, 0, nsh, b4_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_evaluator_compute4c_block(ev4c, 0, nsh, 0, nsh, 0, nsh, 0, nsh, b4_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_fock_device(ev4c, D1, J_d, K_d, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_fock(ev4c, D1, J_h, K_h, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_fock_batch_device(ev4c, 2u, D_batch, Jb_d, Kb_d, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_fock_batch(ev4c, 2u, D_batch, Jb_h, Kb_h, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv1_device(ev4c_d1, D1, g_d, gws, 1.0, 0.5, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv1(ev4c_d1, D1, g_h, gws, 1.0, 0.5, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv2_device(ev4c_d2, D1, h_d, gws, 1.0, 0.5, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_2body_deriv2(ev4c_d2, D1, h_h, gws, 1.0, 0.5, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_to_aux_device(ev3c, D1, v_d, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_to_aux(ev3c, D1, v_h, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_to_aux_batch_device(ev3c, 2u, D_batch, vb_d, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_to_aux_batch(ev3c, 2u, D_batch, vb_h, gws, 0.0, NULL) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_from_aux_device(ev3c, c_vec, J3_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_from_aux(ev3c, c_vec, J3_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_from_aux_batch_device(ev3c, 2u, c_vec, J3b_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_from_aux_batch(ev3c, 2u, c_vec, J3b_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_half_transform_device(ev3c, C_mo, nmo, Bh_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_half_transform(ev3c, C_mo, nmo, Bh_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_mo_transform_device(ev3c, C_mo, nmo, C_mo + nbf * nmo, nmo, Bm_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_mo_transform(ev3c, C_mo, nmo, C_mo + nbf * nmo, nmo, Bm_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange_device(ev3c, M_inv, C_mo, nmo, Kr_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange(ev3c, M_inv, C_mo, nmo, Kr_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device(ev3c, M_inv, C_mo, nmo, 2u, C_mo, Krb_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(ev3c, M_inv, C_mo, nmo, 2u, C_mo, Krb_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_half_transform_device(ev4c, C_mo, nmo, C_mo + nbf * nmo, nmo, H4_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_half_transform(ev4c, C_mo, nmo, C_mo + nbf * nmo, nmo, H4_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_mo_transform_device(ev4c, C_mo, nmo, C_mo, nmo, C_mo + nbf * nmo, nmo, C_mo + nbf * nmo, nmo, M4_d, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_contract_4c_mo_transform(ev4c, C_mo, nmo, C_mo, nmo, C_mo + nbf * nmo, nmo, C_mo + nbf * nmo, nmo, M4_h, gws, 0.0) == LIBAOINT_OK &&
                   libaoint_gpu_compute_pair_schwarz_norms_device(ev4c, ps_d, gws) == LIBAOINT_OK &&
                   libaoint_gpu_compute_pair_schwarz_norms(ev4c, ps_h, gws) == LIBAOINT_OK &&
                   libaoint_gpu_compute_aux_schwarz_norms_device(ev3c, as_d, gws) == LIBAOINT_OK &&
                   libaoint_gpu_compute_aux_schwarz_norms(ev3c, as_h, gws) == LIBAOINT_OK,
                   "all 21 C99 *_device entry points execute under host emulation");

            arrays_close(m1_d, m1_h, mat_elems, 1e-13, 1e-13, "*_device compute_matrix");
            arrays_close(b1_d, m1_h, mat_elems, 1e-13, 1e-13, "*_device compute1e_block");
            arrays_close(m2_d, m2_h, naux * naux, 1e-13, 1e-13, "*_device compute2c_block");
            arrays_close(b3_d, b3_h, naux * mat_elems, 1e-13, 1e-13, "*_device compute3c_block");
            arrays_close(b4_d, b4_h, mat_elems * mat_elems, 1e-13, 1e-13, "*_device compute4c_block");
            arrays_close(J_d, J_h, mat_elems, 1e-13, 1e-13, "*_device contract_fock J");
            arrays_close(K_d, K_h, mat_elems, 1e-13, 1e-13, "*_device contract_fock K");
            arrays_close(Jb_d, Jb_h, 2u * mat_elems, 1e-13, 1e-13, "*_device contract_fock_batch J");
            arrays_close(Kb_d, Kb_h, 2u * mat_elems, 1e-13, 1e-13, "*_device contract_fock_batch K");
            arrays_close(g_d, g_h, ncoords, 1e-13, 1e-13, "*_device contract_2body_deriv1");
            arrays_close(h_d, h_h, ncoords * ncoords, 1e-13, 1e-13, "*_device contract_2body_deriv2");
            arrays_close(v_d, v_h, naux, 1e-13, 1e-13, "*_device contract_3c_to_aux");
            arrays_close(vb_d, vb_h, 2u * naux, 1e-13, 1e-13, "*_device contract_3c_to_aux_batch");
            arrays_close(J3_d, J3_h, mat_elems, 1e-13, 1e-13, "*_device contract_3c_from_aux");
            arrays_close(J3b_d, J3b_h, 2u * mat_elems, 1e-13, 1e-13, "*_device contract_3c_from_aux_batch");
            arrays_close(Bh_d, Bh_h, naux * nbf * nmo, 1e-13, 1e-13, "*_device contract_3c_half_transform");
            arrays_close(Bm_d, Bm_h, naux * nmo * nmo, 1e-13, 1e-13, "*_device contract_3c_mo_transform");
            arrays_close(Kr_d, Kr_h, mat_elems, 1e-13, 1e-13, "*_device contract_3c_ri_exchange");
            arrays_close(Krb_d, Krb_h, 2u * mat_elems, 1e-13, 1e-13, "*_device contract_3c_ri_exchange_asymmetric_batch");
            arrays_close(H4_d, H4_h, mat_elems * nmo * nmo, 1e-13, 1e-13, "*_device contract_4c_half_transform");
            arrays_close(M4_d, M4_h, nmo * nmo * nmo * nmo, 1e-13, 1e-13, "*_device contract_4c_mo_transform");
            arrays_close(ps_d, ps_h, npairs, 1e-13, 1e-13, "*_device compute_pair_schwarz_norms");
            arrays_close(as_d, as_h, (size_t)naux_sh, 1e-13, 1e-13, "*_device compute_aux_schwarz_norms");

            free(as_h); free(as_d); free(ps_h); free(ps_d);
            free(M4_h); free(M4_d); free(H4_h); free(H4_d);
            free(Krb_h); free(Krb_d); free(Kr_h); free(Kr_d);
            free(Bm_h); free(Bm_d); free(Bh_h); free(Bh_d);
            free(M_inv); free(C_mo);
            free(J3b_h); free(J3b_d); free(J3_h); free(J3_d);
            free(c_vec); free(vb_h); free(vb_d); free(v_h); free(v_d);
            free(h_h); free(h_d); free(g_h); free(g_d);
            free(Kb_h); free(Kb_d); free(Jb_h); free(Jb_d);
            free(K_h); free(J_h); free(K_d); free(J_d);
            free(b4_h); free(b4_d); free(b3_h); free(b3_d);
            free(m2_h); free(m2_d); free(b1_d); free(m1_h); free(m1_d);
        }

        libaoint_evaluator_destroy(ev4c_d2);
        libaoint_evaluator_destroy(ev4c_d1);
        libaoint_evaluator_destroy(ev4c);
        libaoint_evaluator_destroy(ev3c);
        libaoint_evaluator_destroy(ev2c);
        libaoint_evaluator_destroy(ev1);
    }

    free(D_batch);
    free(D2);
    free(D1);
}

static void test_descriptor_v2_contractions_c99(
    libaoint_gpu_workspace_t* gws,
    const libaoint_basis_t* obs_basis,
    const libaoint_basis_t* aux_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t naux = libaoint_basis_nbf(aux_basis);
    const size_t mat = nbf * nbf;
    const size_t nc = 3u * (size_t)libaoint_basis_natoms(obs_basis);
    double* D = (double*)calloc(2u * mat, sizeof(double));
    double* J1 = (double*)calloc(2u * mat, sizeof(double));
    double* K1 = (double*)calloc(2u * mat, sizeof(double));
    double* J2 = (double*)calloc(2u * mat, sizeof(double));
    double* K2 = (double*)calloc(2u * mat, sizeof(double));
    double* g1 = (double*)calloc(nc, sizeof(double));
    double* g2 = (double*)calloc(nc, sizeof(double));
    double* v1 = (double*)calloc(naux, sizeof(double));
    double* v2 = (double*)calloc(naux, sizeof(double));
    double* minv = (double*)calloc(naux * naux, sizeof(double));
    double* cmo = (double*)calloc(nbf * 2u, sizeof(double));
    libaoint_evaluator_t* ev4_0 = libaoint_evaluator_create(
        obs_basis, obs_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
    libaoint_evaluator_t* ev4_1 = libaoint_evaluator_create(
        obs_basis, obs_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
    libaoint_evaluator_t* ev3_0 = libaoint_evaluator_create(
        aux_basis, obs_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
    libaoint_gpu_fock_desc_t fdesc;
    libaoint_gpu_deriv_desc_t ddesc;
    size_t i;

    for (i = 0; i < 2u * mat; ++i) D[i] = 0.08 * (double)((i % 7u) + 1u);
    for (i = 0; i < naux; ++i) minv[i * naux + i] = 1.0;
    for (i = 0; i < nbf * 2u; ++i) cmo[i] = 0.12;

    memset(&fdesc, 0, sizeof(fdesc));
    fdesc.memory_space = LIBAOINT_GPU_MEM_HOST;
    fdesc.ndens = 2u;
    fdesc.cutoff = 0.0;
    expect(libaoint_gpu_contract_fock_ex(ev4_0, D, J1, K1, gws, &fdesc) == LIBAOINT_OK &&
           libaoint_gpu_contract_fock_batch(ev4_0, 2u, D, J2, K2, gws, 0.0, NULL) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_fock_ex batch");
    arrays_close(J1, J2, 2u * mat, 1e-13, 1e-13, "libaoint_gpu_contract_fock_ex J");
    arrays_close(K1, K2, 2u * mat, 1e-13, 1e-13, "libaoint_gpu_contract_fock_ex K");

    memset(&ddesc, 0, sizeof(ddesc));
    ddesc.memory_space = LIBAOINT_GPU_MEM_HOST;
    ddesc.j_scale = 1.0;
    ddesc.k_scale = 0.5;
    ddesc.cutoff = 0.0;
    expect(libaoint_gpu_contract_2body_deriv_ex(ev4_1, D, g1, gws, &ddesc) == LIBAOINT_OK &&
           libaoint_gpu_contract_2body_deriv1(ev4_1, D, g2, gws, 1.0, 0.5, 0.0, NULL) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_2body_deriv_ex");
    arrays_close(g1, g2, nc, 1e-13, 1e-13, "libaoint_gpu_contract_2body_deriv_ex d1");

    expect(libaoint_gpu_contract_2body_deriv_uhf_ex(ev4_1, D, D + mat, g1, gws, NULL) == LIBAOINT_OK &&
           libaoint_gpu_contract_2body_deriv1_uhf(
               ev4_1, D, D + mat, g2, gws, 1.0, 1.0, -1.0, NULL, NULL) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_2body_deriv_uhf_ex");
    arrays_close(g1, g2, nc, 1e-13, 1e-13, "libaoint_gpu_contract_2body_deriv_uhf_ex d1");

    expect(libaoint_gpu_contract_3c_to_aux_ex(ev3_0, D, v1, gws, NULL) == LIBAOINT_OK &&
           libaoint_gpu_contract_3c_to_aux(ev3_0, D, v2, gws, -1.0, NULL) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_3c_to_aux_ex");
    arrays_close(v1, v2, naux, 1e-13, 1e-13, "libaoint_gpu_contract_3c_to_aux_ex");

    expect(libaoint_gpu_contract_3c_from_aux_ex(ev3_0, v1, J1, gws, NULL) == LIBAOINT_OK &&
           libaoint_gpu_contract_3c_from_aux(ev3_0, v1, J2, gws, -1.0) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_3c_from_aux_ex");
    arrays_close(J1, J2, mat, 1e-13, 1e-13, "libaoint_gpu_contract_3c_from_aux_ex");

    expect(libaoint_gpu_contract_3c_ri_exchange_ex(ev3_0, minv, cmo, NULL, 2u, K1, gws, NULL) ==
               LIBAOINT_OK &&
           libaoint_gpu_contract_3c_ri_exchange(ev3_0, minv, cmo, 2u, K2, gws, -1.0) == LIBAOINT_OK,
           "C99 libaoint_gpu_contract_3c_ri_exchange_ex");
    arrays_close(K1, K2, mat, 1e-13, 1e-13, "libaoint_gpu_contract_3c_ri_exchange_ex");

    libaoint_evaluator_destroy(ev3_0);
    libaoint_evaluator_destroy(ev4_1);
    libaoint_evaluator_destroy(ev4_0);
    free(cmo);
    free(minv);
    free(v2);
    free(v1);
    free(g2);
    free(g1);
    free(K2);
    free(J2);
    free(K1);
    free(J1);
    free(D);
}

static void test_vjp_and_new_device_contracts_c99(
    libaoint_gpu_workspace_t* gws,
    const libaoint_basis_t* obs_basis)
{
    const size_t nbf = libaoint_basis_nbf(obs_basis);
    const size_t mat = nbf * nbf;
    const size_t nc = 3u * (size_t)libaoint_basis_natoms(obs_basis);
    double* D_batch = (double*)calloc(2u * mat, sizeof(double));
    double* v_batch = (double*)calloc(2u * nc, sizeof(double));
    double* J_full = (double*)calloc(2u * nc * mat, sizeof(double));
    double* K_full = (double*)calloc(2u * nc * mat, sizeof(double));
    double* J_vjp = (double*)calloc(2u * mat, sizeof(double));
    double* K_vjp = (double*)calloc(2u * mat, sizeof(double));
    double* J_ref = (double*)calloc(2u * mat, sizeof(double));
    double* K_ref = (double*)calloc(2u * mat, sizeof(double));
    double* J_single = (double*)calloc(mat, sizeof(double));
    double* K_single = (double*)calloc(mat, sizeof(double));
    size_t r, c, dm, x, m;
    int oi;

    for (r = 0; r < nbf; ++r) {
        for (c = 0; c < nbf; ++c) {
            D_batch[r * nbf + c] = 0.06 * (double)(r + c + 1u);
            D_batch[mat + r * nbf + c] = 0.05 * (double)(2u * r + 1u) - 0.02 * (double)c;
        }
    }
    for (x = 0; x < nc; ++x) {
        v_batch[x] = 0.25 * sin(0.8 * (double)(x + 1u));
        v_batch[nc + x] = -0.30 * cos(1.1 * (double)(x + 1u));
    }

    for (oi = 0; oi < 2; ++oi) {
        const int op = (oi == 0) ? LIBAOINT_OP_COULOMB : LIBAOINT_OP_STG_X_COULOMB;
        libaoint_evaluator_t* ev = libaoint_evaluator_create(
            obs_basis, NULL, op, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        expect(ev != NULL, "create d1 Evaluator for C99 VJP");
        if (oi == 1) {
            expect(libaoint_evaluator_set_omega(ev, 0.65) == LIBAOINT_OK,
                   "set_omega on Yukawa C99 VJP Evaluator");
        }

        expect(libaoint_gpu_contract_fock_deriv1_batch(
                   ev, 2u, D_batch, J_full, K_full, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1_vjp(
                   ev, D_batch, v_batch, J_single, K_single, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_fock_deriv1_vjp_batch(
                   ev, 2u, D_batch, v_batch, J_vjp, K_vjp, gws, 0.0, NULL) == LIBAOINT_OK,
               "C99 contract_fock_deriv1_vjp and vjp_batch");

        memset(J_ref, 0, 2u * mat * sizeof(double));
        memset(K_ref, 0, 2u * mat * sizeof(double));
        for (dm = 0; dm < 2u; ++dm) {
            for (x = 0; x < nc; ++x) {
                const double vx = v_batch[dm * nc + x];
                const double* Jx = J_full + (dm * nc + x) * mat;
                const double* Kx = K_full + (dm * nc + x) * mat;
                for (m = 0; m < mat; ++m) {
                    J_ref[dm * mat + m] += vx * Jx[m];
                    K_ref[dm * mat + m] += vx * Kx[m];
                }
            }
        }
        arrays_close(J_single, J_ref, mat, 1e-12, 1e-11, "C99 VJP single J");
        arrays_close(K_single, K_ref, mat, 1e-12, 1e-11, "C99 VJP single K");
        arrays_close(J_vjp, J_ref, 2u * mat, 1e-12, 1e-11, "C99 VJP batch J");
        arrays_close(K_vjp, K_ref, 2u * mat, 1e-12, 1e-11, "C99 VJP batch K");

        libaoint_evaluator_destroy(ev);
    }

    /* Validation and empty-slice contracts for all 10 new C99 *_device functions */
    {
        libaoint_basis_t* empty_basis =
            libaoint_basis_create_from_shells(0u, NULL, NULL);
        libaoint_evaluator_t* ev4_d0 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
        libaoint_evaluator_t* ev4_d1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        libaoint_evaluator_t* ev1_d1 = libaoint_evaluator_create(
            obs_basis, NULL, LIBAOINT_OP_OVERLAP, LIBAOINT_BRAKET_X_X, 1, 0.0);
        libaoint_grid_engine_t* geng0 = libaoint_grid_engine_create(2, 0);
        libaoint_grid_engine_t* geng1 = libaoint_grid_engine_create(2, 1);
        libaoint_grid_engine_t* geng2 = libaoint_grid_engine_create(2, 2);

        expect(empty_basis != NULL &&
               libaoint_gpu_contract_fock_deriv1_vjp_device(
                   ev4_d0, NULL, NULL, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_fock_deriv1_vjp_batch_device(
                   ev4_d1, 0u, NULL, NULL, NULL, NULL, gws, 0.0, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_1body_deriv1_device(
                   ev4_d1, NULL, NULL, gws, 0u, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_1body_deriv2_device(
                   ev1_d1, NULL, NULL, gws, 0u, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_compute_1body_deriv1_matrices_device(
                   ev4_d1, NULL, gws, 0u, NULL) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device(
                   ev1_d1, 2u, 2u, NULL, gws, 0u, NULL) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_to_grids_device(
                   geng0, obs_basis, NULL, 0u, NULL, NULL, gws) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_grid_potential_to_grids_device(
                   geng0, empty_basis, NULL, 0u, NULL, NULL, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_from_grids_device(
                   geng1, obs_basis, 0u, NULL, NULL, NULL, gws) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_grid_potential_from_grids_device(
                   geng0, empty_basis, 0u, NULL, NULL, NULL, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_deriv1_device(
                   geng0, obs_basis, NULL, 0u, NULL, NULL, NULL, NULL, gws) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_grid_potential_deriv2_device(
                   geng0, obs_basis, NULL, 0u, NULL, NULL, NULL, NULL, NULL, gws) == LIBAOINT_ERR_LOGIC &&
               libaoint_gpu_contract_grid_potential_deriv1_device(
                   geng1, obs_basis, NULL, 0u, NULL, NULL, NULL, NULL, gws) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_grid_potential_deriv1_device(
                   geng1, empty_basis, NULL, 0u, NULL, NULL, NULL, NULL, gws) == LIBAOINT_OK &&
               libaoint_gpu_contract_grid_potential_deriv2_device(
                   geng2, obs_basis, NULL, 0u, NULL, NULL, NULL, NULL, NULL, gws) == LIBAOINT_ERR_INVALID_ARG &&
               libaoint_gpu_contract_grid_potential_deriv2_device(
                   geng2, empty_basis, NULL, 0u, NULL, NULL, NULL, NULL, NULL, gws) == LIBAOINT_OK,
               "C99 new *_device entry points validate arguments and empty slices");

        libaoint_grid_engine_destroy(geng2);
        libaoint_grid_engine_destroy(geng1);
        libaoint_grid_engine_destroy(geng0);
        libaoint_evaluator_destroy(ev1_d1);
        libaoint_evaluator_destroy(ev4_d1);
        libaoint_evaluator_destroy(ev4_d0);
        libaoint_basis_destroy(empty_basis);
    }

    free(K_single);
    free(J_single);
    free(K_ref);
    free(J_ref);
    free(K_vjp);
    free(J_vjp);
    free(K_full);
    free(J_full);
    free(v_batch);
    free(D_batch);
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
        test_phase7_1body_and_2c_deriv(gws, cws, obs_basis, aux_basis);
        test_phase8_3c_contractions(gws, cws, obs_basis, aux_basis);
        test_phase9_batch_fock_and_uhf_deriv(gws, cws, obs_basis);
        test_phase10_grid_potential_contractions(gws, obs_shells, obs_basis);
        test_phase11_overlap3c_contractions(gws, obs_shells, obs_basis, aux_basis);
        test_phase12_3c_batch_and_half_transform(gws, cws, obs_basis, aux_basis);
        test_phase13_3c_mo_transform_and_ri_exchange(gws, cws, obs_basis, aux_basis);
        test_phase14_cphf_deriv1_matrices(gws, cws, obs_basis);
        test_phase15_df_cphf_deriv1(gws, cws, obs_basis, aux_basis);
        test_phase16_3c_mo_deriv(gws, obs_basis, aux_basis);
        test_phase17_rik_response_and_deriv1(gws, cws, obs_basis, aux_basis);
        test_phase18_4c_block_and_mo_transform(gws, cws, obs_basis, aux_basis);
        test_complete_coverage_c99(gws, cws, obs_basis, aux_basis);
        test_descriptor_v2_contractions_c99(gws, obs_basis, aux_basis);
        test_vjp_and_new_device_contracts_c99(gws, obs_basis);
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
