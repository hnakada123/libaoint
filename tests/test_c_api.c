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
    expect(LIBAOINT_SHG_STANDARD == 1 &&
           LIBAOINT_SHG_GAUSSIAN == 2 &&
           LIBAOINT_SHG_MOLDEN == 3,
           "LIBAOINT_SHG_* enum values match C++ SHGShellOrdering");
    expect(libaoint_set_solid_harmonics_ordering(LIBAOINT_SHG_STANDARD) == LIBAOINT_OK &&
           libaoint_set_solid_harmonics_ordering(0) == LIBAOINT_ERR_INVALID_ARG &&
           libaoint_last_error()[0] != '\0',
           "set_solid_harmonics_ordering validates Policy B codes");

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

    /* 6. Phase 3 C99 ABI: BasisContext, Workspace, Evaluator, SchwarzBounds,
     *    Deriv1Screener (Bilinear & Class), whole-matrix, and atom-grouped d1/d2
     */
    {
        const int am[4] = {0, 1, 2, 0};
        const int pure[4] = {0, 0, 1, 0};
        const size_t nprims[4] = {2, 2, 1, 1};
        const double exps[6] = {1.5, 0.4, 1.1, 0.35, 0.8, 0.45};
        const double cfs[6] = {0.6, 0.5, 0.7, 0.4, 1.0, 1.0};
        const double origs[12] = {
            0.0,  0.0, 0.0,
            0.6, -0.4, 0.5,
           -0.3,  0.8, 0.2,
            7.5,  0.0, 0.0
        };
        const int s2a[4] = {0, 1, 2, 3};

        const libaoint_shell_t* aux_list[2];
        const int aux_s2a[2] = {0, 2};
        aux_list[0] = s_sh;
        aux_list[1] = d_sh;

        libaoint_basis_t* basis = libaoint_basis_create_flat(
            4, am, pure, nprims, exps, cfs, origs, 1, s2a);
        libaoint_basis_t* aux_basis = libaoint_basis_create_from_shells(
            2, aux_list, aux_s2a);
        libaoint_workspace_t* ws = libaoint_workspace_create(256);

        expect(basis != NULL && aux_basis != NULL && ws != NULL,
               "basis_create_flat / basis_create_from_shells / workspace_create");
        expect(libaoint_basis_nshells(basis) == 4 &&
               libaoint_basis_nbf(basis) == 10 &&
               libaoint_basis_natoms(basis) == 4 &&
               libaoint_basis_max_l(basis) == 2 &&
               libaoint_basis_shell_size(basis, 2) == 5 &&
               libaoint_basis_shell_bf_offset(basis, 3) == 9 &&
               libaoint_basis_shell_atom(basis, 2) == 2,
               "libaoint_basis_* metadata accessors");

        /* 6a. Whole-matrix overlap & compact nuclear d2 */
        {
            double smat[100];
            size_t i;
            libaoint_evaluator_t* ev_s = libaoint_evaluator_create(
                basis, NULL, LIBAOINT_OP_OVERLAP, LIBAOINT_BRAKET_AUTO, 0, 0.0);
            expect(ev_s != NULL, "create overlap evaluator");
            expect(libaoint_evaluator_compute_matrix(ev_s, smat, ws) == LIBAOINT_OK,
                   "evaluator_compute_matrix(overlap)");
            for (i = 0; i < 10; ++i) {
                expect(fabs(smat[i * 10 + i] - 1.0) < 1e-13, "S_ii == 1.0");
                if (i + 1 < 10) {
                    expect(fabs(smat[i * 10 + (i + 1)] - smat[(i + 1) * 10 + i]) < 1e-15,
                           "S symmetric");
                }
            }
            libaoint_evaluator_destroy(ev_s);
        }

        {
            const double q[3] = {8.0, 6.0, 7.0};
            const double qxyz[9] = {0.0, 0.0, 0.0, 0.6, -0.4, 0.5, -0.3, 0.8, 0.2};
            size_t nfull = 0, ncomp = 0;
            double* cbuf = NULL;
            libaoint_evaluator_t* ev_v2 = libaoint_evaluator_create(
                basis, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_AUTO, 2, 0.0);
            expect(ev_v2 != NULL &&
                   libaoint_evaluator_set_point_charges(ev_v2, 3, q, qxyz) == LIBAOINT_OK,
                   "nuclear d2 evaluator with 3 charges");
            expect(libaoint_evaluator_nshellsets(ev_v2, &nfull) == LIBAOINT_OK &&
                   libaoint_evaluator_ncompact_shellsets(ev_v2, &ncomp) == LIBAOINT_OK &&
                   nfull == 120 && ncomp == (21 + 24 * 3),
                   "compact nuclear d2 shellset count == 93 vs 120");
            cbuf = (double*)malloc(ncomp * 15 * sizeof(double));
            expect(cbuf != NULL &&
                   libaoint_evaluator_compute1_compact(ev_v2, 1, 2, cbuf, ws) == LIBAOINT_OK,
                   "compute1_compact(nuclear d2)");
            free(cbuf);
            libaoint_evaluator_destroy(ev_v2);
        }

        /* 6b. SchwarzBounds, 3c/2c DF, and early-destroy safety on attached SchwarzBounds */
        {
            libaoint_schwarz_t* sch = libaoint_schwarz_create(
                basis, aux_basis, LIBAOINT_OP_COULOMB, 1, LIBAOINT_CART_NORM_STANDARD);
            libaoint_evaluator_t* ev_4c = libaoint_evaluator_create(
                basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
            libaoint_evaluator_t* ev_3c = libaoint_evaluator_create(
                aux_basis, basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
            libaoint_evaluator_t* ev_2c = libaoint_evaluator_create(
                aux_basis, aux_basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XS, 0, 0.0);
            double e22 = 0.0, qbnd = 0.0, tbnd = 0.0, pbnd = 0.0;
            libaoint_shell_pair_bound_t pairs[10];
            size_t npairs = 0;
            double buf4[25], buf3[75], mat2[36];
            int nz = 0;

            expect(libaoint_schwarz_supports_operator(LIBAOINT_OP_COULOMB) == 1 &&
                   libaoint_schwarz_supports_operator(LIBAOINT_OP_R12) == 0,
                   "schwarz_supports_operator");
            expect(sch != NULL && ev_4c != NULL && ev_3c != NULL && ev_2c != NULL,
                   "create schwarz & 4c/3c/2c evaluators");
            expect(libaoint_schwarz_eri_bound(sch, 2, 2, &e22) == LIBAOINT_OK && e22 > 0.0 &&
                   libaoint_schwarz_quartet_bound_d0(sch, 2, 1, 0, 3, &qbnd) == LIBAOINT_OK &&
                   libaoint_schwarz_triplet_bound_d0(sch, 1, 1, 2, &tbnd) == LIBAOINT_OK &&
                   libaoint_schwarz_aux_pair_bound_d0(sch, 1, 0, &pbnd) == LIBAOINT_OK,
                   "schwarz bound queries");
            expect(libaoint_schwarz_significant_pairs_d0(sch, 1e-8, pairs, 10, &npairs) == LIBAOINT_OK &&
                   npairs > 0 && npairs <= 10 && pairs[0].norm >= pairs[npairs - 1].norm,
                   "schwarz_significant_pairs_d0 sorted descending");

            expect(libaoint_evaluator_compute3c(ev_3c, 1, 1, 2, buf3, ws, 0.0, &nz) == LIBAOINT_OK &&
                   nz == 1 && fabs(buf3[0]) <= tbnd * (1.0 + 1e-12),
                   "compute3c bounded by triplet_bound_d0");
            expect(libaoint_evaluator_compute_matrix(ev_2c, mat2, ws) == LIBAOINT_OK &&
                   mat2[0] > 0.0 && fabs(mat2[1] - mat2[6]) < 1e-14,
                   "2c DF compute_matrix symmetric positive");

            /* Attach Schwarz bounds, destroy `sch` handle, and verify `ev_4c` still works */
            expect(libaoint_evaluator_set_schwarz_bounds(ev_4c, sch) == LIBAOINT_OK,
                   "evaluator_set_schwarz_bounds");

            /* 6c. Deriv1Screener (Bilinear + BOUND), atom-grouped d1, masked d1 & d2 */
            {
                double qbnd_d1 = 0.0;
                libaoint_deriv1_screener_t* scr_bil = libaoint_deriv1_screener_create(
                    sch, 1e-8, 1.5);
                libaoint_deriv1_screener_scratch_t* s_work =
                    libaoint_deriv1_screener_scratch_create();
                libaoint_evaluator_t* ev_d1 = libaoint_evaluator_create(
                    basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
                libaoint_evaluator_t* ev_d2 = libaoint_evaluator_create(
                    basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 0.0);
                libaoint_deriv1_candidate_t batch[8];
                size_t cursor = 0, written = 0, total_cands = 0;

                expect(libaoint_schwarz_max_quartet_bound_d1(sch, 2, 1, 0, 1, &qbnd_d1) == LIBAOINT_OK &&
                       qbnd_d1 > 0.0,
                       "schwarz_max_quartet_bound_d1");
                expect(scr_bil != NULL && s_work != NULL &&
                       ev_d1 != NULL && ev_d2 != NULL,
                       "create deriv1 screener & d1/d2 evaluators");
                expect(libaoint_deriv1_screener_num_bra_pairs(scr_bil) == 10,
                       "num_bra_pairs == 4*5/2 == 10");

                while (1) {
                    size_t c;
                    expect(libaoint_deriv1_screener_next_batch(
                               scr_bil, &cursor, s_work, batch, 8, &written) == LIBAOINT_OK,
                           "deriv1_screener_next_batch");
                    if (written == 0) break;
                    total_cands += written;
                    for (c = 0; c < written; ++c) {
                        libaoint_quartet_atom_plan_t plan;
                        double gstorage[12 * 625];
                        double* gptrs[12];
                        int g, ax, d1_nz = 0;
                        size_t nq = libaoint_basis_shell_size(basis, batch[c].i) *
                                    libaoint_basis_shell_size(basis, batch[c].j) *
                                    libaoint_basis_shell_size(basis, batch[c].k) *
                                    libaoint_basis_shell_size(basis, batch[c].l);

                        expect(libaoint_evaluator_plan_deriv1_atoms(
                                   ev_d1,
                                   batch[c].i, batch[c].j, batch[c].k, batch[c].l,
                                   batch[c].axis_mask,
                                   sch, 1e-8, 1.5,
                                   &plan) == LIBAOINT_OK,
                               "plan_deriv1_atoms via C99");
                        if (plan.group_count <= 1 || plan.active_axes == 0) continue;

                        for (g = 0; g < 12; ++g) gptrs[g] = NULL;
                        for (g = 0; g < plan.group_count; ++g) {
                            if (g == plan.skipped_group) continue;
                            for (ax = 0; ax < 3; ++ax) {
                                if (plan.axis_mask_of_group[g] & (1u << ax)) {
                                    gptrs[3 * g + ax] = gstorage + (size_t)(3 * g + ax) * nq;
                                }
                            }
                        }
                        expect(libaoint_evaluator_compute_deriv1_atoms(
                                   ev_d1,
                                   batch[c].i, batch[c].j, batch[c].k, batch[c].l,
                                   &plan, gptrs, ws, 0.0, &d1_nz) == LIBAOINT_OK &&
                               d1_nz == 1,
                               "compute_deriv1_atoms via C99");
                    }
                }
                expect(total_cands > 0, "deriv1 screener yielded candidates");

                /* Masked d1 & d2 single-slot / single-block evaluation */
                {
                    double slot_d1[15];
                    double* d1_ptrs[12];
                    double slot_d2[15];
                    double* d2_ptrs[144];
                    int idx, m_nz = 0;
                    for (idx = 0; idx < 12; ++idx) d1_ptrs[idx] = NULL;
                    d1_ptrs[0] = slot_d1; /* centre A, x-axis only */
                    expect(libaoint_evaluator_compute_deriv1_masked(
                               ev_d1, 0, 1, 2, 0, 0x1u, d1_ptrs, ws, 0.0, &m_nz) == LIBAOINT_OK &&
                           m_nz == 1 && fabs(slot_d1[0]) > 0.0,
                           "compute_deriv1_masked single component via C99");

                    for (idx = 0; idx < 144; ++idx) d2_ptrs[idx] = NULL;
                    d2_ptrs[0 * 12 + 3] = slot_d2; /* d^2 / (dA_x dB_x) */
                    expect(libaoint_evaluator_compute_deriv2_masked(
                               ev_d2, 0, 1, 2, 0, 0x3u, d2_ptrs, ws, 0.0, &m_nz) == LIBAOINT_OK &&
                           m_nz == 1,
                           "compute_deriv2_masked single block via C99");
                }

                libaoint_evaluator_destroy(ev_d2);
                libaoint_evaluator_destroy(ev_d1);
                libaoint_deriv1_screener_scratch_destroy(s_work);
                libaoint_deriv1_screener_destroy(scr_bil);
            }

            libaoint_schwarz_destroy(sch);
            /* Distant quartet (3, 0 | 3, 0) vs (3, 0 | 0, 0) with attached copy */
            expect(libaoint_evaluator_compute2(ev_4c, 3, 0, 3, 0, buf4, ws, 1e-3, &nz) == LIBAOINT_OK &&
                   nz == 0,
                   "distant quartet screened out after C schwarz handle destroyed");
            expect(libaoint_evaluator_compute2(ev_4c, 0, 0, 0, 0, buf4, ws, 1e-3, &nz) == LIBAOINT_OK &&
                   nz == 1 && buf4[0] > 0.1,
                   "on-site quartet survives after C schwarz handle destroyed");

            libaoint_evaluator_destroy(ev_2c);
            libaoint_evaluator_destroy(ev_3c);
            libaoint_evaluator_destroy(ev_4c);

            /* 6. C99 shell_range_nbf, DF d1/d2 Schwarz bounds, fallback screening, and block APIs */
            {
                libaoint_schwarz_t* sch0 = libaoint_schwarz_create(
                    basis, aux_basis, LIBAOINT_OP_COULOMB, 0, LIBAOINT_CART_NORM_STANDARD);
                libaoint_schwarz_t* sch2 = libaoint_schwarz_create(
                    basis, aux_basis, LIBAOINT_OP_COULOMB, 2, LIBAOINT_CART_NORM_STANDARD);
                libaoint_evaluator_t* ev_ovlp = libaoint_evaluator_create(
                    basis, NULL, LIBAOINT_OP_OVERLAP, LIBAOINT_BRAKET_AUTO, 0, 0.0);
                libaoint_evaluator_t* ev_3c_b = libaoint_evaluator_create(
                    aux_basis, basis, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XS_XX, 0, 0.0);
                libaoint_evaluator_t* ev_scr = libaoint_evaluator_create(
                    basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 1e-10);
                size_t rnbf1 = 0, rnbf2 = 0, aux_rnbf = 0;
                double bval1 = 0.0, bval2 = 0.0, bval3 = 0.0, bval4 = 0.0;
                double full_s[100];
                double sub_s[100];
                double blk3c[200];
                double one3c[200];
                int scr_nz = 1;
                size_t r, c_idx;

                expect(sch0 != NULL && sch2 != NULL && ev_ovlp != NULL &&
                       ev_3c_b != NULL && ev_scr != NULL,
                       "create C99 block & DF deriv schwarz handles");
                expect(libaoint_schwarz_memory_bytes(sch0) > 0 &&
                       libaoint_schwarz_memory_bytes(sch0) * 5 < libaoint_schwarz_memory_bytes(sch2),
                       "C99 schwarz memory_bytes d0 << d2");

                expect(libaoint_schwarz_aux_deriv1_bound(sch2, 0, 0, &bval1) == LIBAOINT_OK &&
                       libaoint_schwarz_aux_deriv2_bound(sch2, 0, 0, 0, &bval2) == LIBAOINT_OK &&
                       libaoint_schwarz_max_triplet_bound_d1(sch2, 0, 0, 1, &bval3) == LIBAOINT_OK &&
                       libaoint_schwarz_max_triplet_bound_d2(sch2, 0, 0, 1, &bval4) == LIBAOINT_OK &&
                       bval1 > 0.0 && bval2 > 0.0 && bval3 > 0.0 && bval4 > 0.0,
                       "C99 3c DF d1/d2 Schwarz bounds positive");
                expect(libaoint_schwarz_max_aux_pair_bound_d1(sch2, 0, 1, &bval1) == LIBAOINT_OK &&
                       libaoint_schwarz_max_aux_pair_bound_d2(sch2, 0, 1, &bval2) == LIBAOINT_OK &&
                       bval1 > 0.0 && bval2 > 0.0,
                       "C99 2c DF d1/d2 Schwarz bounds positive");

                expect(libaoint_basis_shell_range_nbf(basis, 1, 3, &rnbf1) == LIBAOINT_OK &&
                       libaoint_basis_shell_range_nbf(basis, 0, 2, &rnbf2) == LIBAOINT_OK &&
                       rnbf1 == 8 && rnbf2 == 4,
                       "C99 libaoint_basis_shell_range_nbf");

                expect(libaoint_evaluator_compute_matrix(ev_ovlp, full_s, ws) == LIBAOINT_OK &&
                       libaoint_evaluator_compute_matrix_block(
                           ev_ovlp, 1, 3, 0, 2, sub_s, ws, -1.0) == LIBAOINT_OK,
                       "C99 compute_matrix_block");
                for (r = 0; r < rnbf1; ++r) {
                    for (c_idx = 0; c_idx < rnbf2; ++c_idx) {
                        const size_t full_nbf = libaoint_basis_nbf(basis);
                        const size_t off_r = libaoint_basis_shell_bf_offset(basis, 1);
                        if (fabs(sub_s[r * rnbf2 + c_idx] -
                                 full_s[(off_r + r) * full_nbf + c_idx]) > 1e-14) {
                            expect(0, "C99 compute_matrix_block element mismatch");
                        }
                    }
                }

                expect(libaoint_basis_shell_range_nbf(aux_basis, 1, 2, &aux_rnbf) == LIBAOINT_OK &&
                       aux_rnbf == 5,
                       "C99 aux shell_range_nbf");
                expect(libaoint_evaluator_compute3c_block(
                           ev_3c_b, 1, 2, 0, 1, 1, 2, blk3c, ws, -1.0) == LIBAOINT_OK &&
                       libaoint_evaluator_compute3c(
                           ev_3c_b, 1, 0, 1, one3c, ws, -1.0, &scr_nz) == LIBAOINT_OK &&
                       scr_nz == 1,
                       "C99 compute3c_block single-triplet slice");
                for (r = 0; r < 5 * 1 * 3; ++r) {
                    if (fabs(blk3c[r] - one3c[r]) > 1e-14) {
                        expect(0, "C99 compute3c_block element mismatch");
                    }
                }

                expect(libaoint_evaluator_set_screening_method(
                           ev_scr, LIBAOINT_SCREEN_CONSERVATIVE) == LIBAOINT_OK &&
                       libaoint_evaluator_compute2(
                           ev_scr, 3, 0, 3, 0, buf4, ws, -1.0, &scr_nz) == LIBAOINT_OK &&
                       scr_nz == 0,
                       "C99 evaluator fallback Conservative screening skips distant quartet");

                /* 7. Fail-fast C99 setter validation & shell AM cap */
                {
                    const double ex_bad = 1.0, co_bad = 1.0, o_bad[3] = {0.0, 0.0, 0.0};
                    const double nan_val = HUGE_VAL - HUGE_VAL;
                    libaoint_engine_t* eng_cgtg = libaoint_engine_create(
                        LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 1, 0, 0, 0.0);
                    libaoint_engine_t* eng_erf = libaoint_engine_create(
                        LIBAOINT_OP_ERF_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0, 0, 0.0);
                    libaoint_evaluator_t* ev_cgtg = libaoint_evaluator_create(
                        basis, NULL, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
                    libaoint_evaluator_t* ev_erf = libaoint_evaluator_create(
                        basis, NULL, LIBAOINT_OP_ERF_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
                    expect(libaoint_shell_create(33, 0, 1, &ex_bad, &co_bad, o_bad, 1) == NULL &&
                           libaoint_last_error()[0] != '\0' &&
                           libaoint_shell_create(0, 0, 16385, &ex_bad, &co_bad, o_bad, 0) == NULL &&
                           libaoint_last_error()[0] != '\0',
                           "C99 shell_create rejects am > 32 and nprim > 16384");
                    {
                        const double huge_ex = 1.0e308, huge_co = 1.0;
                        libaoint_shell_t* huge_g =
                            libaoint_shell_create(4, 0, 1, &huge_ex, &huge_co, o_bad, 0);
                        libaoint_engine_t* eng_yuk = libaoint_engine_create(
                            LIBAOINT_OP_STG_X_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 4, 0, 0.0);
                        const double* const* y_ptrs = NULL;
                        size_t y_nsets = 0;
                        expect(huge_g != NULL && eng_yuk != NULL &&
                               libaoint_engine_set_omega(eng_yuk, 1.0) == LIBAOINT_OK &&
                               libaoint_engine_compute2(
                                   eng_yuk, huge_g, huge_g, huge_g, huge_g,
                                   &y_ptrs, &y_nsets) == LIBAOINT_ERR_INVALID_ARG,
                               "C99 stg_x_coulomb overflowing exponents return LIBAOINT_ERR_INVALID_ARG");
                        libaoint_engine_destroy(eng_yuk);
                        libaoint_shell_destroy(huge_g);
                    }
                    expect(eng_cgtg != NULL && eng_erf != NULL &&
                           ev_cgtg != NULL && ev_erf != NULL &&
                           libaoint_engine_set_omega(eng_cgtg, 0.5) == LIBAOINT_ERR_BAD_PARAMS &&
                           libaoint_engine_set_omega(eng_erf, nan_val) == LIBAOINT_ERR_INVALID_ARG &&
                           libaoint_engine_prescale_by(eng_erf, HUGE_VAL) == LIBAOINT_ERR_INVALID_ARG &&
                           libaoint_evaluator_set_omega(ev_cgtg, 0.5) == LIBAOINT_ERR_BAD_PARAMS &&
                           libaoint_evaluator_set_omega(ev_erf, nan_val) == LIBAOINT_ERR_INVALID_ARG &&
                           libaoint_evaluator_prescale_by(ev_erf, HUGE_VAL) == LIBAOINT_ERR_INVALID_ARG,
                           "C99 engine and evaluator setters fail fast on invalid params and non-finite prescale");
                    libaoint_evaluator_destroy(ev_erf);
                    libaoint_evaluator_destroy(ev_cgtg);
                    libaoint_engine_destroy(eng_erf);
                    libaoint_engine_destroy(eng_cgtg);
                }

                /* 8. Per-instance SHG ordering setters, NULL-query diagnostics, and C contractions */
                {
                    libaoint_evaluator_t* ev_fock = libaoint_evaluator_create(
                        basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
                    libaoint_evaluator_t* ev_g1 = libaoint_evaluator_create(
                        basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
                    libaoint_evaluator_t* ev_h2 = libaoint_evaluator_create(
                        basis, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 2, 0.0);
                    double D_c[100], J_c[100], K_c[100], g_c[12], h_c[144];
                    double ti_x = 0.0;
                    size_t idx_c;

                    expect(libaoint_shell_l(NULL) == -1 && libaoint_last_error()[0] != '\0' &&
                           libaoint_basis_nshells(NULL) == 0 && libaoint_last_error()[0] != '\0' &&
                           libaoint_schwarz_memory_bytes(NULL) == 0 && libaoint_last_error()[0] != '\0',
                           "C99 NULL-handle metadata queries record last_error");
                    expect(libaoint_basis_nshells(basis) == 4 && libaoint_last_error()[0] == '\0',
                           "C99 valid metadata query clears last_error");

                    expect(ev_fock != NULL && ev_g1 != NULL && ev_h2 != NULL &&
                           libaoint_evaluator_set_solid_harmonics_ordering(
                               ev_fock, LIBAOINT_SHG_MOLDEN) == LIBAOINT_OK &&
                           libaoint_evaluator_set_solid_harmonics_ordering(
                               ev_fock, LIBAOINT_SHG_STANDARD) == LIBAOINT_OK,
                           "C99 per-instance evaluator_set_solid_harmonics_ordering");

                    for (idx_c = 0; idx_c < 100; ++idx_c) D_c[idx_c] = 0.0;
                    for (idx_c = 0; idx_c < 10; ++idx_c) D_c[idx_c * 10 + idx_c] = 0.2;

                    expect(libaoint_contract_fock(ev_fock, D_c, J_c, K_c, ws, 0.0) == LIBAOINT_OK &&
                           J_c[0] > 0.0 && K_c[0] > 0.0 && fabs(J_c[1] - J_c[10]) < 1e-14,
                           "C99 libaoint_contract_fock");
                    expect(libaoint_contract_fock(ev_fock, D_c, D_c, K_c, ws, 0.0) ==
                               LIBAOINT_ERR_INVALID_ARG &&
                           libaoint_evaluator_set_schwarz_bounds(ev_g1, sch0) ==
                               LIBAOINT_ERR_INVALID_ARG,
                           "C99 contract_fock aliasing and under-ordered SchwarzBounds rejected");
                    expect(libaoint_contract_2body_deriv1(
                               ev_g1, D_c, g_c, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK,
                           "C99 libaoint_contract_2body_deriv1");
                    ti_x = g_c[0] + g_c[3] + g_c[6] + g_c[9];
                    expect(fabs(ti_x) < 1e-13,
                           "C99 libaoint_contract_2body_deriv1 translational invariance");
                    expect(libaoint_contract_2body_deriv2(
                               ev_h2, D_c, h_c, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK &&
                           fabs(h_c[1] - h_c[12]) < 1e-12,
                           "C99 libaoint_contract_2body_deriv2 symmetric");

                    /* 9. Unified `libaoint_params_desc_t`, status-returning `get_*` getters,
                     *    `libaoint_schwarz_create_desc` (CGTG + SHG ordering), and `*_range` contractions */
                    {
                        double J_r0[100], K_r0[100], J_r1[100], K_r1[100];
                        double g_r0[12], g_r1[12], h_r0[144], h_r1[144];
                        size_t npairs = 0, split = 0, k;
                        double max_j_err = 0.0, max_k_err = 0.0, max_g_err = 0.0, max_h_err = 0.0;

                        expect(libaoint_evaluator_get_num_bra_pairs(ev_fock, &npairs) == LIBAOINT_OK &&
                               npairs == 10u &&
                               libaoint_evaluator_get_num_bra_pairs(NULL, &npairs) ==
                                   LIBAOINT_ERR_INVALID_ARG,
                               "C99 libaoint_evaluator_get_num_bra_pairs");
                        split = npairs / 2u;

                        expect(libaoint_contract_fock_range(
                                   ev_fock, 0u, split, D_c, J_r0, K_r0, ws, 0.0) == LIBAOINT_OK &&
                               libaoint_contract_fock_range(
                                   ev_fock, split, npairs, D_c, J_r1, K_r1, ws, 0.0) == LIBAOINT_OK &&
                               libaoint_contract_2body_deriv1_range(
                                   ev_g1, 0u, split, D_c, g_r0, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK &&
                               libaoint_contract_2body_deriv1_range(
                                   ev_g1, split, npairs, D_c, g_r1, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK &&
                               libaoint_contract_2body_deriv2_range(
                                   ev_h2, 0u, split, D_c, h_r0, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK &&
                               libaoint_contract_2body_deriv2_range(
                                   ev_h2, split, npairs, D_c, h_r1, ws, 1.0, 0.5, 0.0) == LIBAOINT_OK,
                               "C99 libaoint_contract_{fock,2body_deriv1,2body_deriv2}_range");

                        for (k = 0; k < 100u; ++k) {
                            const double ej = fabs((J_r0[k] + J_r1[k]) - J_c[k]);
                            const double ek = fabs((K_r0[k] + K_r1[k]) - K_c[k]);
                            if (ej > max_j_err) max_j_err = ej;
                            if (ek > max_k_err) max_k_err = ek;
                        }
                        for (k = 0; k < 12u; ++k) {
                            const double eg = fabs((g_r0[k] + g_r1[k]) - g_c[k]);
                            if (eg > max_g_err) max_g_err = eg;
                        }
                        for (k = 0; k < 144u; ++k) {
                            const double eh = fabs((h_r0[k] + h_r1[k]) - h_c[k]);
                            if (eh > max_h_err) max_h_err = eh;
                        }
                        expect(max_j_err < 1e-13 && max_k_err < 1e-13 &&
                               max_g_err < 1e-12 && max_h_err < 1e-11,
                               "C99 range contractions sum to full contractions");
                    }

                    {
                        /* Status-returning shell, basis, Schwarz, and screener getters */
                        int out_i = -99, out_pure = -1, out_at = -99;
                        size_t out_sz = 0, out_np = 0, out_bytes = 0;
                        double out_orig[3] = {0.0, 0.0, 0.0};
                        const libaoint_shell_t* float_arr[1];
                        libaoint_basis_t* float_basis = NULL;
                        libaoint_deriv1_screener_t* sc1_tmp =
                            libaoint_deriv1_screener_create(sch2, 1e-10, 1.0);
                        libaoint_deriv2_screener_t* sc2_tmp =
                            libaoint_deriv2_screener_create(sch2, 1e-10, 1.0, 1);

                        float_arr[0] = d_sh;
                        float_basis = libaoint_basis_create_from_shells(1u, float_arr, NULL);

                        expect(libaoint_shell_get_l(d_sh, &out_i) == LIBAOINT_OK && out_i == 2 &&
                               libaoint_shell_get_pure(d_sh, &out_pure) == LIBAOINT_OK && out_pure == 1 &&
                               libaoint_shell_get_size(d_sh, &out_sz) == LIBAOINT_OK && out_sz == 5u &&
                               libaoint_shell_get_nprim(s_sh, &out_np) == LIBAOINT_OK && out_np == 2u &&
                               libaoint_shell_get_origin(p_sh, out_orig) == LIBAOINT_OK &&
                               fabs(out_orig[0] - 0.6) < 1e-15 &&
                               libaoint_shell_get_l(NULL, &out_i) == LIBAOINT_ERR_INVALID_ARG,
                               "C99 libaoint_shell_get_* collision-free status getters");

                        expect(float_basis != NULL &&
                               libaoint_basis_get_nshells(basis, &out_i) == LIBAOINT_OK && out_i == 4 &&
                               libaoint_basis_get_nbf(basis, &out_sz) == LIBAOINT_OK && out_sz == 10u &&
                               libaoint_basis_get_natoms(basis, &out_i) == LIBAOINT_OK && out_i == 4 &&
                               libaoint_basis_get_max_l(basis, &out_i) == LIBAOINT_OK && out_i == 2 &&
                               libaoint_basis_get_max_nprim(basis, &out_np) == LIBAOINT_OK && out_np == 2u &&
                               libaoint_basis_get_max_shell_size(basis, &out_sz) == LIBAOINT_OK && out_sz == 5u &&
                               libaoint_basis_get_shell_l(basis, 2, &out_i) == LIBAOINT_OK && out_i == 2 &&
                               libaoint_basis_get_shell_pure(basis, 2, &out_pure) == LIBAOINT_OK && out_pure == 1 &&
                               libaoint_basis_get_shell_size(basis, 1, &out_sz) == LIBAOINT_OK && out_sz == 3u &&
                               libaoint_basis_get_shell_nprim(basis, 0, &out_np) == LIBAOINT_OK && out_np == 2u &&
                               libaoint_basis_get_shell_bf_offset(basis, 2, &out_sz) == LIBAOINT_OK && out_sz == 4u &&
                               libaoint_basis_get_shell_atom(float_basis, 0, &out_at) == LIBAOINT_OK && out_at == -1 &&
                               libaoint_basis_get_shell_origin(basis, 1, out_orig) == LIBAOINT_OK &&
                               fabs(out_orig[1] + 0.4) < 1e-15 &&
                               libaoint_basis_get_shell_atom(basis, 99, &out_at) == LIBAOINT_ERR_INVALID_ARG &&
                               libaoint_basis_get_nshells(NULL, &out_i) == LIBAOINT_ERR_INVALID_ARG,
                               "C99 libaoint_basis_get_* distinguishes floating atom == -1 from errors");

                        expect(sc1_tmp != NULL && sc2_tmp != NULL &&
                               libaoint_schwarz_get_memory_bytes(sch2, &out_bytes) == LIBAOINT_OK &&
                               out_bytes > 0u &&
                               libaoint_deriv1_screener_get_num_bra_pairs(sc1_tmp, &out_np) == LIBAOINT_OK &&
                               out_np == 10u &&
                               libaoint_deriv2_screener_get_num_bra_pairs(sc2_tmp, &out_np) == LIBAOINT_OK &&
                               out_np == 10u &&
                               libaoint_schwarz_get_memory_bytes(NULL, &out_bytes) ==
                                   LIBAOINT_ERR_INVALID_ARG,
                               "C99 Schwarz & screener status-returning getters");

                        libaoint_deriv2_screener_destroy(sc2_tmp);
                        libaoint_deriv1_screener_destroy(sc1_tmp);
                        libaoint_basis_destroy(float_basis);
                    }

                    {
                        /* `libaoint_params_desc_t`, `libaoint_engine_set_params_desc`,
                         * `libaoint_evaluator_set_params_desc`, `libaoint_schwarz_supports_operator_desc`,
                         * and `libaoint_schwarz_create_desc` */
                        const double gem_exp[2] = {1.2, 0.45};
                        const double gem_pos[2] = {0.7, 0.3};
                        const double gem_mix[2] = {0.7, -0.9};
                        libaoint_params_desc_t desc;
                        int sup = 0;
                        libaoint_schwarz_t* sch_cgtg = NULL;
                        libaoint_engine_t* eng_cgtg = libaoint_engine_create(
                            LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 2, 2, 0, 0.0);
                        libaoint_evaluator_t* ev_cgtg = libaoint_evaluator_create(
                            basis, NULL, LIBAOINT_OP_CGTG, LIBAOINT_BRAKET_XX_XX, 0, 0.0);
                        const double* const* e_ptrs = NULL;
                        size_t e_nsets = 0;
                        double ev_buf[625];
                        int nz = 0;
                        double bval = 0.0;

                        libaoint_params_desc_init(&desc);
                        expect(desc.kind == LIBAOINT_PARAM_NONE, "libaoint_params_desc_init");

                        desc.kind = LIBAOINT_PARAM_SCALAR;
                        desc.scalar = 0.5;
                        expect(libaoint_evaluator_set_params_desc(ev_fock, &desc) ==
                               LIBAOINT_ERR_BAD_PARAMS,
                               "set_params_desc rejects scalar on parameterless LIBAOINT_OP_COULOMB");

                        libaoint_params_desc_init(&desc);
                        desc.kind = LIBAOINT_PARAM_GEMINAL;
                        desc.ngeminal_terms = 2u;
                        desc.geminal_exponents = gem_exp;
                        desc.geminal_coeffs = gem_pos;

                        expect(libaoint_schwarz_supports_operator_desc(
                                   LIBAOINT_OP_CGTG, &desc, &sup) == LIBAOINT_OK && sup == 1,
                               "libaoint_schwarz_supports_operator_desc positive CGTG");

                        sch_cgtg = libaoint_schwarz_create_desc(
                            basis, aux_basis, LIBAOINT_OP_CGTG, 1, &desc,
                            LIBAOINT_CART_NORM_STANDARD, LIBAOINT_SHG_GAUSSIAN);
                        expect(sch_cgtg != NULL &&
                               libaoint_schwarz_eri_bound(sch_cgtg, 2, 0, &bval) == LIBAOINT_OK &&
                               bval > 0.0,
                               "libaoint_schwarz_create_desc builds CGTG bounds with Gaussian SHG ordering");

                        expect(eng_cgtg != NULL && ev_cgtg != NULL &&
                               libaoint_engine_set_params_desc(eng_cgtg, &desc) == LIBAOINT_OK &&
                               libaoint_evaluator_set_params_desc(ev_cgtg, &desc) == LIBAOINT_OK &&
                               libaoint_evaluator_set_solid_harmonics_ordering(
                                   ev_cgtg, LIBAOINT_SHG_GAUSSIAN) == LIBAOINT_OK &&
                               libaoint_evaluator_set_schwarz_bounds(ev_cgtg, sch_cgtg) == LIBAOINT_OK &&
                               libaoint_engine_set_solid_harmonics_ordering(
                                   eng_cgtg, LIBAOINT_SHG_GAUSSIAN) == LIBAOINT_OK &&
                               libaoint_engine_compute2(
                                   eng_cgtg, d_sh, s_sh, d_sh, s_sh, &e_ptrs, &e_nsets) == LIBAOINT_OK &&
                               libaoint_evaluator_compute2(
                                   ev_cgtg, 2, 0, 2, 0, ev_buf, ws, 0.0, &nz) == LIBAOINT_OK &&
                               nz == 1 && fabs(e_ptrs[0][0] - ev_buf[0]) < 1e-14,
                               "engine_set_params_desc & evaluator_set_params_desc match on CGTG");

                        desc.geminal_coeffs = gem_mix;
                        expect(libaoint_schwarz_supports_operator_desc(
                                   LIBAOINT_OP_CGTG, &desc, &sup) == LIBAOINT_OK && sup == 0 &&
                               libaoint_schwarz_create_desc(
                                   basis, NULL, LIBAOINT_OP_CGTG, 0, &desc,
                                   LIBAOINT_CART_NORM_STANDARD, LIBAOINT_SHG_STANDARD) == NULL,
                               "indefinite mixed-sign CGTG rejected by Schwarz descriptor APIs");

                        libaoint_evaluator_destroy(ev_cgtg);
                        libaoint_engine_destroy(eng_cgtg);
                        libaoint_schwarz_destroy(sch_cgtg);
                    }

                    libaoint_evaluator_destroy(ev_h2);
                    libaoint_evaluator_destroy(ev_g1);
                    libaoint_evaluator_destroy(ev_fock);
                }

                libaoint_evaluator_destroy(ev_scr);
                libaoint_evaluator_destroy(ev_3c_b);
                libaoint_evaluator_destroy(ev_ovlp);
                libaoint_schwarz_destroy(sch2);
                libaoint_schwarz_destroy(sch0);
            }
        }

        libaoint_workspace_destroy(ws);
        libaoint_basis_destroy(aux_basis);
        libaoint_basis_destroy(basis);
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
