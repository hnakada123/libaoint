/* SPDX-License-Identifier: Apache-2.0
 *
 * Strict C99 test for the thin C ABI (include/libaoint/c_api.h).
 */

#include <libaoint/c_api.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failed = 0;

static void expect(int ok, const char* msg)
{
    if (!ok) {
        printf("FAIL: %s (last_error: %s)\n", msg, libaoint_last_error());
        ++g_failed;
    }
}

int main(void)
{
    const double alpha_s[2] = {1.5, 0.4};
    const double coeff_s[2] = {0.6, 0.5};
    const double alpha_p[2] = {1.1, 0.35};
    const double coeff_p[2] = {0.7, 0.4};
    const double alpha_d[1] = {0.8};
    const double coeff_d[1] = {1.0};
    const double O1[3] = {0.0, 0.0, 0.0};
    const double O2[3] = {0.6, -0.4, 0.5};
    const double O3[3] = {-0.3, 0.8, 0.2};

    libaoint_shell_t* s_sh = NULL;
    libaoint_shell_t* p_sh = NULL;
    libaoint_shell_t* d_sh = NULL;

    libaoint_initialize();

    expect(libaoint_version() != NULL && strlen(libaoint_version()) > 0, "version string non-empty");
    expect(libaoint_max_am(0) == 6 && libaoint_max_am(1) == 5 && libaoint_max_am(2) == 4,
           "max_am(0..2) == 6, 5, 4");
    expect(libaoint_max_am_fitting(0) == 7 && libaoint_max_am_fitting(2) == 5,
           "max_am_fitting");

    s_sh = libaoint_shell_create(0, 0, 2, alpha_s, coeff_s, O1, 1);
    p_sh = libaoint_shell_create(1, 0, 2, alpha_p, coeff_p, O2, 1);
    d_sh = libaoint_shell_create(2, 1, 1, alpha_d, coeff_d, O3, 1);
    expect(s_sh != NULL && p_sh != NULL && d_sh != NULL, "shell creation");
    expect(libaoint_shell_l(d_sh) == 2 && libaoint_shell_pure(d_sh) == 1 &&
           libaoint_shell_size(d_sh) == 5 && libaoint_shell_nprim(p_sh) == 2,
           "shell metadata accessors");

    /* 1. 1-body overlap + nuclear (point & Gaussian) + opVop d1 */
    {
        libaoint_engine_t* ovlp = libaoint_engine_create(
            LIBAOINT_OP_OVERLAP, LIBAOINT_BRAKET_AUTO, 2, 2, 0, 0.0);
        const double* const* ptrs = NULL;
        size_t nsets = 0;
        expect(ovlp != NULL, "create overlap engine");
        expect(libaoint_engine_compute1(ovlp, s_sh, s_sh, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 1 && fabs(ptrs[0][0] - 1.0) < 1e-13,
               "overlap <s|s> == 1.0");
        libaoint_engine_destroy(ovlp);
    }

    {
        const double q[2] = {8.0, 1.0};
        const double xyz[6] = {0.0, 0.0, 0.0, 0.6, -0.4, 0.5};
        const double zetas[2] = {0.0, 4.0};
        libaoint_engine_t* nuc = libaoint_engine_create(
            LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_AUTO, 2, 2, 1, 0.0);
        libaoint_engine_t* opv = libaoint_engine_create(
            LIBAOINT_OP_OPVOP, LIBAOINT_BRAKET_AUTO, 2, 2, 1, 0.0);
        const double* const* ptrs = NULL;
        size_t nsets = 0;
        double sum_x = 0.0;
        size_t ctr;

        expect(nuc != NULL && opv != NULL, "create nuclear & opVop d1 engines");
        expect(libaoint_engine_set_gaussian_charges(nuc, 2, q, xyz, zetas) == LIBAOINT_OK,
               "set_gaussian_charges on nuclear");
        expect(libaoint_engine_compute1(nuc, p_sh, d_sh, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 12,
               "nuclear d1 with 2 Gaussian charges -> 12 sets");
        for (ctr = 0; ctr < 4; ++ctr) sum_x += ptrs[ctr * 3][0];
        expect(fabs(sum_x) < 1e-12, "nuclear d1 Gaussian charges translational invariance");

        expect(libaoint_engine_set_point_charges(opv, 2, q, xyz) == LIBAOINT_OK,
               "set_point_charges on opVop");
        expect(libaoint_engine_compute1(opv, p_sh, d_sh, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 48,
               "opVop d1 with 2 charges -> 48 sets");
        sum_x = 0.0;
        for (ctr = 0; ctr < 4; ++ctr) sum_x += ptrs[(ctr * 3) * 4 + 0][0];
        expect(fabs(sum_x) < 1e-11, "opVop d1 translational invariance");

        libaoint_engine_destroy(nuc);
        libaoint_engine_destroy(opv);
    }

    /* 2. 2-body ERI (4c d0/d1 + DF 2c/3c with NULL unit slots + RSH erf/erfc) */
    {
        libaoint_engine_t* e4 = libaoint_engine_create(
            LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 2, 1, 1e-15);
        libaoint_engine_t* e3 = libaoint_engine_create(
            LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XX, 2, 2, 0, 1e-15);
        libaoint_engine_t* e2 = libaoint_engine_create(
            LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XS, 2, 2, 0, 1e-15);
        libaoint_engine_t* erf_e = libaoint_engine_create(
            LIBAOINT_OP_ERF_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 2, 0, 0.0);
        libaoint_engine_t* erfc_e = libaoint_engine_create(
            LIBAOINT_OP_ERFC_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 2, 0, 0.0);
        libaoint_engine_t* c_e = libaoint_engine_create(
            LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 2, 0, 0.0);
        const double* const* ptrs = NULL;
        size_t nsets = 0;
        double sum_x = 0.0;
        double v_erf, v_erfc, v_c;

        expect(libaoint_engine_compute2(e4, s_sh, p_sh, d_sh, s_sh, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 12 && ptrs[0] != NULL,
               "4c Coulomb d1 via C API");
        sum_x = ptrs[0][0] + ptrs[3][0] + ptrs[6][0] + ptrs[9][0];
        expect(fabs(sum_x) < 1e-12, "4c Coulomb d1 translational invariance via C API");

        expect(libaoint_engine_compute2(e3, d_sh, NULL, s_sh, p_sh, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 1 && ptrs[0] != NULL,
               "3c DF xs_xx with NULL unit slot");
        expect(libaoint_engine_compute2(e2, d_sh, NULL, d_sh, NULL, &ptrs, &nsets) == LIBAOINT_OK &&
               nsets == 1 && ptrs[0] != NULL && ptrs[0][0] > 0.0,
               "2c DF xs_xs with NULL unit slots");

        expect(libaoint_engine_set_omega(erf_e, 0.4) == LIBAOINT_OK &&
               libaoint_engine_set_omega(erfc_e, 0.4) == LIBAOINT_OK,
               "set_omega on erf/erfc engines");
        expect(libaoint_engine_compute2(erf_e, s_sh, p_sh, d_sh, s_sh, &ptrs, &nsets) == LIBAOINT_OK,
               "erf compute2");
        v_erf = ptrs[0][0];
        expect(libaoint_engine_compute2(erfc_e, s_sh, p_sh, d_sh, s_sh, &ptrs, &nsets) == LIBAOINT_OK,
               "erfc compute2");
        v_erfc = ptrs[0][0];
        expect(libaoint_engine_compute2(c_e, s_sh, p_sh, d_sh, s_sh, &ptrs, &nsets) == LIBAOINT_OK,
               "coulomb compute2");
        v_c = ptrs[0][0];
        expect(fabs((v_erf + v_erfc) - v_c) < 1e-13, "erf + erfc == coulomb via C API");

        libaoint_engine_destroy(e4);
        libaoint_engine_destroy(e3);
        libaoint_engine_destroy(e2);
        libaoint_engine_destroy(erf_e);
        libaoint_engine_destroy(erfc_e);
        libaoint_engine_destroy(c_e);
    }

    /* 3. Grid potential engine (d0 & d1) compared against single-charge nuclear */
    {
        const double grids[6] = {0.2, -0.5, 0.7, -0.8, 0.3, -0.4};
        double out_g[9 * 2 * 3 * 5];
        libaoint_grid_engine_t* ge = libaoint_grid_engine_create(2, 1);
        libaoint_engine_t* ne = libaoint_engine_create(
            LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_AUTO, 2, 2, 1, 0.0);
        const double neg_one = -1.0;
        const double* const* ptrs = NULL;
        size_t nsets = 0, s, k;
        double max_diff = 0.0;

        expect(ge != NULL && libaoint_grid_engine_nderiv_sets(ge, &nsets) == LIBAOINT_OK &&
               nsets == 9,
               "grid engine d1 nderiv_sets == 9");
        expect(libaoint_grid_engine_compute(ge, p_sh, d_sh, 2, grids, out_g) == LIBAOINT_OK,
               "grid engine d1 compute");
        expect(libaoint_engine_set_point_charges(ne, 1, &neg_one, grids + 3) == LIBAOINT_OK &&
               libaoint_engine_compute1(ne, p_sh, d_sh, &ptrs, &nsets) == LIBAOINT_OK,
               "single-charge nuclear reference");
        for (s = 0; s < 9; ++s) {
            for (k = 0; k < 15; ++k) {
                double diff = fabs(out_g[(s * 2 + 1) * 15 + k] - ptrs[s][k]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        expect(max_diff < 1e-13, "C API grid engine matches nuclear d1");

        libaoint_grid_engine_destroy(ge);
        libaoint_engine_destroy(ne);
    }

    /* 4. 3-center 1-electron overlap engine (d0 & d1) */
    {
        double out3[9 * 1 * 3 * 5];
        libaoint_overlap3c_engine_t* o3 = libaoint_overlap3c_engine_create(2, 1);
        size_t nsets = 0, k;
        double max_ti = 0.0;

        expect(o3 != NULL && libaoint_overlap3c_engine_nderiv_sets(o3, &nsets) == LIBAOINT_OK &&
               nsets == 9,
               "overlap3c d1 nderiv_sets == 9");
        expect(libaoint_overlap3c_engine_compute(o3, s_sh, p_sh, d_sh, out3) == LIBAOINT_OK,
               "overlap3c d1 compute");
        for (k = 0; k < 15; ++k) {
            double s0 = fabs(out3[0 * 15 + k] + out3[3 * 15 + k] + out3[6 * 15 + k]);
            if (s0 > max_ti) max_ti = s0;
        }
        expect(max_ti < 1e-13, "C API overlap3c d1 translational invariance");
        libaoint_overlap3c_engine_destroy(o3);
    }

    /* 5. Error handling (no C++ exception escapes across C ABI) */
    {
        libaoint_engine_t* bad = libaoint_engine_create(999, LIBAOINT_BRAKET_AUTO, 1, 1, 0, 0.0);
        expect(bad == NULL && strlen(libaoint_last_error()) > 0,
               "invalid operator returns NULL and sets last_error");
        bad = libaoint_engine_create(LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 9, 0, 0.0);
        expect(bad == NULL && strlen(libaoint_last_error()) > 0,
               "lmax overflow returns NULL and sets last_error");
        expect(libaoint_engine_set_precision(NULL, 1e-12) == LIBAOINT_ERR_INVALID_ARG,
               "null handle returns LIBAOINT_ERR_INVALID_ARG");
    }

    libaoint_shell_destroy(s_sh);
    libaoint_shell_destroy(p_sh);
    libaoint_shell_destroy(d_sh);
    libaoint_finalize();

    if (g_failed == 0) {
        printf("test_c_api (C99): ALL PASSED\n");
        return 0;
    }
    printf("test_c_api (C99): %d FAILED\n", g_failed);
    return 1;
}
