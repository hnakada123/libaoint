// SPDX-License-Identifier: Apache-2.0
//
// Strict ISO C++17 conformance & Policy B separation-of-concerns tests:
//   - standalone C++17 header compilation for decoupled public headers
//     (`workspace.h`, `operator_params.h`, `context.h`, `evaluator.h`,
//      `schwarz.h`, `contraction.h`, `grid_potential.h`, `overlap_3c.h`,
//      `deriv_map.h`, `tensor.h`, `c_api.h`),
//   - per-instance `SHGShellOrdering` (`Standard`, `Gaussian`, `MOLDEN`)
//     including `MOLDEN == Gaussian` compatibility with `SchwarzBounds`,
//   - consistent `ScreeningMethod::Invalid` behaviour across `Engine` and
//     `Evaluator` (disables heuristic pair screening),
//   - thread-safe per-call `enforce_unit_norm` on `Shell` and `BasisContext::from_flat`.

#include <libaoint/span.h>
#include <libaoint/workspace.h>
#include <libaoint/operator_params.h>
#include <libaoint/context.h>
#include <libaoint/evaluator.h>
#include <libaoint/schwarz.h>
#include <libaoint/contraction.h>
#include <libaoint/grid_potential.h>
#include <libaoint/overlap_3c.h>
#include <libaoint/deriv_map.h>
#include <libaoint/tensor.h>
#include <libaoint/c_api.h>
#include <libaoint/gpu/workspace.h>
#include <libaoint/gpu/grid_potential.h>
#include <libaoint/gpu/overlap_3c.h>
#include <libaoint/gpu/evaluator.h>
#include <libaoint/gpu/contraction.h>
#include <libaoint/gpu/device_api.h>
#include <libaoint/gpu/c_api.h>
#include <libaoint/gpu.hpp>
#include <libaoint.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool ok, const char* msg)
{
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_per_instance_shg_ordering_and_molden_equiv()
{
    using namespace libaoint;

    const Shell s_sh({1.4, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}});
    const Shell d_sh({0.85}, {{2, true, {1.0}}}, {{0.7, -0.3, 0.4}});
    const std::vector<Shell> shells{s_sh, d_sh};
    const std::vector<int> atoms{0, 1};
    const BasisContext ctx(shells, atoms);

    // Keep global ordering at Standard while creating per-instance Gaussian & MOLDEN objects.
    set_solid_harmonics_ordering(SHGShellOrdering_Standard);

    Evaluator ev_std(ctx, Operator::coulomb, 0, 0.0);
    Evaluator ev_gau(ctx, Operator::coulomb, 0, 0.0);
    Evaluator ev_mol(ctx, Operator::coulomb, 0, 0.0);
    ev_gau.set(SHGShellOrdering_Gaussian);
    ev_mol.set(SHGShellOrdering_MOLDEN);

    // SchwarzBounds built with Gaussian ordering must attach cleanly to MOLDEN Evaluator (M-6.3)
    SchwarzBounds sb_gau(ctx, Operator::coulomb, 0, default_parameters{},
                         CartesianShellNormalization::standard,
                         SHGShellOrdering_Gaussian);
    expect(sb_gau.solid_harmonics_ordering() == SHGShellOrdering_Gaussian,
           "SchwarzBounds records explicit SHGShellOrdering");
    ev_mol.set_schwarz_bounds(&sb_gau);
    ev_gau.set_schwarz_bounds(&sb_gau);
    expect(ev_mol.schwarz_bounds() != nullptr &&
           ev_mol.schwarz_bounds()->solid_harmonics_ordering() == SHGShellOrdering_Gaussian,
           "Evaluator(MOLDEN) accepts SchwarzBounds(Gaussian)");

    Workspace ws;
    ws.reserve(256);
    std::vector<double> out_std(ev_std.max_buffer_size(), 0.0);
    std::vector<double> out_gau(ev_gau.max_buffer_size(), 0.0);
    std::vector<double> out_mol(ev_mol.max_buffer_size(), 0.0);
    expect(ev_std.compute2(1, 0, 1, 0, out_std.data(), ws, 0.0) &&
           ev_gau.compute2(1, 0, 1, 0, out_gau.data(), ws, 0.0) &&
           ev_mol.compute2(1, 0, 1, 0, out_mol.data(), ws, 0.0),
           "compute2 on Standard, Gaussian, and MOLDEN Evaluators");

    // Gaussian and MOLDEN orderings are identical; Standard differs on d-shell m-order.
    expect(out_gau == out_mol, "MOLDEN and Gaussian solid-harmonic orderings match bit-for-bit");
    expect(out_std != out_gau, "per-instance Gaussian ordering differs from Standard on d shells");
    double rsh_f = 0.0, rsh_e = 0.0, rsh_w = 0.0;
    expect(ev_std.try_get_rsh_params(rsh_f, rsh_e, rsh_w) &&
           rsh_f == 1.0 && rsh_e == 0.0 && rsh_w == 0.0,
           "Evaluator::try_get_rsh_params on Operator::coulomb");
    Evaluator ev_yuk(ctx, Operator::yukawa, 0, 0.0, 0.5);
    expect(!ev_yuk.try_get_rsh_params(rsh_f, rsh_e, rsh_w),
           "Evaluator::try_get_rsh_params returns false on non-RSH operator");

    // 1-body nuclear/Gaussian-charge & multipole origin public const queries
    const GaussianCharges gcharges{
        {3.0, {{0.0, 0.0, 0.0}}, 0.0},
        {1.5, {{0.7, -0.3, 0.4}}, 2.5},
    };
    const std::array<double, 3> erfx_p{{0.6, 0.85, 0.30}};
    Evaluator ev_erfx_nuc(ctx, Operator::erfx_nuclear, 0, 0.0,
                          std::make_tuple(erfx_p, gcharges));
    double nuc_f = 0.0, nuc_e = 0.0, nuc_w = 0.0;
    const GaussianCharge* qc_ptr = nullptr;
    std::size_t qc_n = 0;
    expect(ev_erfx_nuc.try_get_nuclear_params(nuc_f, nuc_e, nuc_w, qc_ptr, qc_n) &&
           std::abs(nuc_f - 0.30) < 1e-15 &&
           std::abs(nuc_e - 0.55) < 1e-15 &&
           std::abs(nuc_w - 0.60) < 1e-15 &&
           qc_n == 2 && qc_ptr != nullptr &&
           std::abs(qc_ptr[0].charge - 3.0) < 1e-15 &&
           std::abs(qc_ptr[1].zeta - 2.5) < 1e-15,
           "Evaluator::try_get_nuclear_params on erfx_nuclear with GaussianCharges");
    expect(!ev_std.try_get_nuclear_params(nuc_f, nuc_e, nuc_w, qc_ptr, qc_n),
           "Evaluator::try_get_nuclear_params returns false on 2-body operator");

    const std::array<double, 3> mp_orig{{0.15, -0.35, 0.80}};
    Evaluator ev_sphe(ctx, Operator::sphemultipole, 0, 0.0, mp_orig);
    std::array<double, 3> got_orig{{0.0, 0.0, 0.0}};
    expect(ev_sphe.try_get_multipole_origin(got_orig) && got_orig == mp_orig,
           "Evaluator::try_get_multipole_origin on Operator::sphemultipole");
    Evaluator ev_ovlp(ctx, Operator::overlap, 0, 0.0);
    expect(!ev_ovlp.try_get_multipole_origin(got_orig) &&
           !ev_ovlp.try_get_nuclear_params(nuc_f, nuc_e, nuc_w, qc_ptr, qc_n),
           "1-body queries return false on Operator::overlap");
    ws.release();

    // Verify per-instance SHGShellOrdering on Engine, GridPotentialEngine, ThreeCenterOverlapEngine
    Engine eng_std(Operator::overlap, 2, 2, 0);
    Engine eng_gau(Operator::overlap, 2, 2, 0);
    eng_gau.set(SHGShellOrdering_Gaussian);
    const auto* p_std = eng_std.compute(s_sh, d_sh)[0];
    const auto* p_gau = eng_gau.compute(s_sh, d_sh)[0];
    bool eng_diff = false;
    for (std::size_t k = 0; k < 5; ++k) {
        if (std::abs(p_std[k] - p_gau[k]) > 1e-12) eng_diff = true;
    }
    expect(eng_diff, "Engine per-instance set(SHGShellOrdering) overrides global ordering");

    const std::array<double, 3> grid_pt{{0.25, -0.4, 0.6}};
    GridPotentialEngine ge_gau(2, 0), ge_mol(2, 0);
    ge_gau.set_erfx(0.45, 0.75, 0.25);
    expect(std::abs(ge_gau.full_scale() - 0.25) < 1e-15 &&
           std::abs(ge_gau.erf_scale() - 0.50) < 1e-15 &&
           std::abs(ge_gau.omega() - 0.45) < 1e-15,
           "GridPotentialEngine attenuation const getters");
    ge_gau.set_coulomb();
    ge_gau.set(SHGShellOrdering_Gaussian);
    ge_mol.set(SHGShellOrdering_MOLDEN);
    double g1[5]{}, g2[5]{};
    ge_gau.compute(ctx, 0, 1, &grid_pt, 1, g1, ws);
    ge_mol.compute(ctx, 0, 1, &grid_pt, 1, g2, ws);
    for (int k = 0; k < 5; ++k) {
        expect(g1[k] == g2[k], "GridPotentialEngine Gaussian == MOLDEN");
    }

    ThreeCenterOverlapEngine o3_std(2, 0), o3_gau(2, 0);
    o3_gau.set(SHGShellOrdering_Gaussian);
    double o_std[5]{}, o_gau[5]{};
    o3_std.compute(ctx, 0, 0, 1, o_std, ws);
    o3_gau.compute(ctx, 0, 0, 1, o_gau, ws);
    bool o3_diff = false;
    for (int k = 0; k < 5; ++k) {
        if (std::abs(o_std[k] - o_gau[k]) > 1e-12) o3_diff = true;
    }
    expect(o3_diff, "ThreeCenterOverlapEngine per-instance set(SHGShellOrdering)");
}

void test_screening_method_invalid_consistency()
{
    using namespace libaoint;

    // Distant shell pair that Original/Conservative pair screening skips at precision = 1e-8,
    // but ScreeningMethod::Invalid must NOT skip via heuristic pair screening (M-4.1).
    const Shell s_a({2.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
    const Shell s_b({2.0}, {{0, false, {1.0}}}, {{6.0, 0.0, 0.0}});
    const BasisContext ctx(std::vector<Shell>{s_a, s_b});

    Engine eng_cons(Operator::coulomb, 1, 0, 0, 1e-8);
    eng_cons.set(ScreeningMethod::Conservative);
    expect(eng_cons.compute(s_a, s_b, s_a, s_b)[0] == nullptr,
           "Engine(Conservative) screens out distant (ab|ab)");

    Engine eng_inv(Operator::coulomb, 1, 0, 0, 1e-8);
    eng_inv.set(ScreeningMethod::Invalid);
    const double* p_inv = eng_inv.compute(s_a, s_b, s_a, s_b)[0];
    expect(p_inv != nullptr,
           "Engine(ScreeningMethod::Invalid) disables pair screening consistently with Evaluator");

    Evaluator ev_inv(ctx, Operator::coulomb, 0, 1e-8);
    ev_inv.set(ScreeningMethod::Invalid);
    Workspace ws;
    double v_ev = 0.0;
    expect(ev_inv.compute2(0, 1, 0, 1, &v_ev, ws, 1e-8),
           "Evaluator(ScreeningMethod::Invalid) disables fallback heuristic quartet skipping");
}

void test_per_call_enforce_unit_norm()
{
    using namespace libaoint;

    // Unnormalized 2-primitive contraction without modifying global do_enforce_unit_normalization
    expect(Shell::do_enforce_unit_normalization(), "global unit norm remains true by default");
    const Shell sh_unit({1.8, 0.5}, {{0, false, {0.3, 0.2}}}, {{0.0, 0.0, 0.0}},
                        /*embed_norm=*/true, /*enforce_unit_norm=*/true);
    const Shell sh_raw({1.8, 0.5}, {{0, false, {0.3, 0.2}}}, {{0.0, 0.0, 0.0}},
                       /*embed_norm=*/true, /*enforce_unit_norm=*/false);

    Engine ovlp(Operator::overlap, 2, 0, 0);
    const double s_unit = ovlp.compute(sh_unit, sh_unit)[0][0];
    const double s_raw = ovlp.compute(sh_raw, sh_raw)[0][0];
    expect(std::abs(s_unit - 1.0) < 1e-14 && std::abs(s_raw - 1.0) > 0.1,
           "5-arg Shell(..., embed_norm, enforce_unit_norm) controls unit normalization locally");

    const int am[1] = {0};
    const int pure[1] = {0};
    const std::size_t npr[1] = {2};
    const double exps[2] = {1.8, 0.5};
    const double cfs[2] = {0.3, 0.2};
    const double org[3] = {0.0, 0.0, 0.0};
    const BasisContext ctx_raw = BasisContext::from_flat(
        1, am, pure, npr, exps, cfs, org, /*embed_norm=*/true, /*enforce_unit_norm=*/false);
    Evaluator ev_ov(ctx_raw, Operator::overlap, 0, 0.0);
    Workspace ws;
    double v_ctx = 0.0;
    ev_ov.compute1(0, 0, &v_ctx, ws);
    expect(std::abs(v_ctx - s_raw) < 1e-14,
           "BasisContext::from_flat(..., embed_norm, enforce_unit_norm) matches 5-arg Shell");

    // Compile-time ISO C++17 signature verification of CUDA-header-free `libaoint::gpu` APIs
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_matrix),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_matrix signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_matrix_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute_matrix_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute3c_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int, int, int, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute3c_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv1_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&,
                     double, double, double, const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv1_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv2),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv2 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv2_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&,
                     double, double, double, const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv2_range signature");

    using Ovlp3cMultiFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&, int, int,
        const libaoint::BasisContext&, int, int,
        const libaoint::BasisContext&, int, int,
        double*, libaoint::gpu::Workspace&);
    using Ovlp3cSingleFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        int, int, int, int, int, int,
        double*, libaoint::gpu::Workspace&);
    static_assert(
        std::is_same<
            decltype(static_cast<Ovlp3cMultiFn>(&libaoint::gpu::compute_overlap_3c_block)),
            Ovlp3cMultiFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cSingleFn>(&libaoint::gpu::compute_overlap_3c_block)),
            Ovlp3cSingleFn>::value,
        "gpu::compute_overlap_3c_block overload signatures");

    static_assert(
        libaoint::gpu::Workspace::default_e_tilde_cache_limit_bytes == 256u * 1024u * 1024u &&
        std::is_same<
            decltype(&libaoint::gpu::Workspace::set_e_tilde_cache_limit_bytes),
            libaoint::gpu::Workspace& (libaoint::gpu::Workspace::*)(std::size_t) noexcept>::value &&
        std::is_same<
            decltype(&libaoint::gpu::Workspace::e_tilde_cache_limit_bytes),
            std::size_t (libaoint::gpu::Workspace::*)() const noexcept>::value &&
        std::is_same<
            decltype(&libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes),
            int (*)(libaoint_gpu_workspace_t*, std::size_t)>::value &&
        std::is_same<
            decltype(&libaoint_gpu_workspace_e_tilde_cache_limit_bytes),
            int (*)(const libaoint_gpu_workspace_t*, std::size_t*)>::value,
        "GPU Workspace e_tilde cache limit C++17 & C99 ABI signatures");

    static_assert(
        static_cast<int>(LIBAOINT_GPU_FALLBACK_ERROR) ==
            static_cast<int>(libaoint::gpu::FallbackPolicy::error) &&
        static_cast<int>(LIBAOINT_GPU_FALLBACK_CPU) ==
            static_cast<int>(libaoint::gpu::FallbackPolicy::cpu_fallback) &&
        static_cast<int>(LIBAOINT_GPU_ERR_UNSUPPORTED) == 8,
        "GPU C ABI enum values match libaoint::gpu::FallbackPolicy");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_overlap3c_compute_block_multi),
            int (*)(const libaoint_overlap3c_engine_t*,
                    const libaoint_basis_t*, int, int,
                    const libaoint_basis_t*, int, int,
                    const libaoint_basis_t*, int, int,
                    double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_overlap3c_compute_block_multi C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute2c_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute2c_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_1body_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::contract_1body_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_1body_deriv2),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::contract_1body_deriv2 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2c_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2c_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2c_deriv2),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2c_deriv2 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute2c_block),
            int (*)(const libaoint_evaluator_t*, int, int, int, int, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_evaluator_compute2c_block C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_1body_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_contract_1body_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_1body_deriv2),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_contract_1body_deriv2 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2c_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2c_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2c_deriv2),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2c_deriv2 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_to_aux),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_to_aux signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_from_aux),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_from_aux signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv2),
            void (*)(const libaoint::Evaluator&, const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_deriv2 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_to_aux),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_to_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_from_aux),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_from_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv2),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_deriv2 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_batch_shell_block_norms),
            libaoint::ShellBlockNorms (*)(
                const libaoint::BasisContext&, std::size_t, const double*)>::value,
        "gpu::compute_batch_shell_block_norms signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_batch),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_batch_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t, std::size_t,
                     const double*, double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_batch_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv1_uhf),
            void (*)(const libaoint::Evaluator&, const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv1_uhf signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv1_uhf_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv1_uhf_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv2_uhf),
            void (*)(const libaoint::Evaluator&, const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv2_uhf signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv2_uhf_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv2_uhf_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_shell_block_norms_create_batch),
            libaoint_shell_block_norms_t* (*)(
                const libaoint_basis_t*, std::size_t, const double*)>::value,
        "libaoint_gpu_shell_block_norms_create_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_batch),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_batch_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t, std::size_t,
                    const double*, double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_batch_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv1_uhf),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv1_uhf C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv1_uhf_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv1_uhf_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv2_uhf),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv2_uhf C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv2_uhf_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv2_uhf_range C ABI signature");

    using GridToGridsPtrFn = void (*)(
        const libaoint::GridPotentialEngine&,
        const libaoint::BasisContext&,
        const double*,
        const std::array<double, 3>*,
        std::size_t,
        double*,
        libaoint::gpu::Workspace&);
    using GridToGridsVecFn = void (*)(
        const libaoint::GridPotentialEngine&,
        const libaoint::BasisContext&,
        const double*,
        const std::vector<std::array<double, 3>>&,
        double*,
        libaoint::gpu::Workspace&);
    using GridFromGridsPtrFn = void (*)(
        const libaoint::GridPotentialEngine&,
        const libaoint::BasisContext&,
        const std::array<double, 3>*,
        const double*,
        std::size_t,
        double*,
        libaoint::gpu::Workspace&);
    using GridDeriv1PtrFn = void (*)(
        const libaoint::GridPotentialEngine&,
        const libaoint::BasisContext&,
        const double*,
        const std::array<double, 3>*,
        const double*,
        std::size_t,
        double*,
        double*,
        libaoint::gpu::Workspace&);
    using GridDeriv2PtrFn = void (*)(
        const libaoint::GridPotentialEngine&,
        const libaoint::BasisContext&,
        const double*,
        const std::array<double, 3>*,
        const double*,
        std::size_t,
        double*,
        double*,
        libaoint::gpu::Workspace&,
        double*);
    static_assert(
        std::is_same<
            decltype(static_cast<GridToGridsPtrFn>(&libaoint::gpu::contract_grid_potential_to_grids)),
            GridToGridsPtrFn>::value &&
        std::is_same<
            decltype(static_cast<GridToGridsVecFn>(&libaoint::gpu::contract_grid_potential_to_grids)),
            GridToGridsVecFn>::value &&
        std::is_same<
            decltype(static_cast<GridFromGridsPtrFn>(&libaoint::gpu::contract_grid_potential_from_grids)),
            GridFromGridsPtrFn>::value &&
        std::is_same<
            decltype(static_cast<GridDeriv1PtrFn>(&libaoint::gpu::contract_grid_potential_deriv1)),
            GridDeriv1PtrFn>::value &&
        std::is_same<
            decltype(static_cast<GridDeriv2PtrFn>(&libaoint::gpu::contract_grid_potential_deriv2)),
            GridDeriv2PtrFn>::value,
        "gpu::contract_grid_potential_* overload signatures");

    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_to_grids),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_to_grids C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_from_grids),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    std::size_t, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_from_grids C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_deriv1),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_deriv2),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, const double*,
                    double*, double*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_deriv2 C ABI signature");

    using Ovlp3cToAuxDualFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const libaoint::BasisContext&,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double,
        const libaoint::ShellBlockNorms*);
    using Ovlp3cToAuxSingleFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double,
        const libaoint::ShellBlockNorms*);
    using Ovlp3cFromAuxDualFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const libaoint::BasisContext&,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double);
    using Ovlp3cFromAuxSingleFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double);
    using Ovlp3cDerivDualFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const libaoint::BasisContext&,
        const double*,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double,
        const libaoint::ShellBlockNorms*);
    using Ovlp3cDerivSingleFn = void (*)(
        const libaoint::ThreeCenterOverlapEngine&,
        const libaoint::BasisContext&,
        const double*,
        const double*,
        double*,
        libaoint::gpu::Workspace&,
        double,
        const libaoint::ShellBlockNorms*);

    static_assert(
        std::is_same<
            decltype(static_cast<Ovlp3cToAuxDualFn>(&libaoint::gpu::contract_overlap_3c_to_aux)),
            Ovlp3cToAuxDualFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cToAuxSingleFn>(&libaoint::gpu::contract_overlap_3c_to_aux)),
            Ovlp3cToAuxSingleFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cFromAuxDualFn>(&libaoint::gpu::contract_overlap_3c_from_aux)),
            Ovlp3cFromAuxDualFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cFromAuxSingleFn>(&libaoint::gpu::contract_overlap_3c_from_aux)),
            Ovlp3cFromAuxSingleFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cDerivDualFn>(&libaoint::gpu::contract_overlap_3c_deriv1)),
            Ovlp3cDerivDualFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cDerivSingleFn>(&libaoint::gpu::contract_overlap_3c_deriv1)),
            Ovlp3cDerivSingleFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cDerivDualFn>(&libaoint::gpu::contract_overlap_3c_deriv2)),
            Ovlp3cDerivDualFn>::value &&
        std::is_same<
            decltype(static_cast<Ovlp3cDerivSingleFn>(&libaoint::gpu::contract_overlap_3c_deriv2)),
            Ovlp3cDerivSingleFn>::value,
        "gpu::contract_overlap_3c_* overload signatures");

    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_overlap3c_to_aux),
            int (*)(const libaoint_overlap3c_engine_t*, const libaoint_basis_t*,
                    const libaoint_basis_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_overlap3c_to_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_overlap3c_from_aux),
            int (*)(const libaoint_overlap3c_engine_t*, const libaoint_basis_t*,
                    const libaoint_basis_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_overlap3c_from_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_overlap3c_deriv1),
            int (*)(const libaoint_overlap3c_engine_t*, const libaoint_basis_t*,
                    const libaoint_basis_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_overlap3c_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_overlap3c_deriv2),
            int (*)(const libaoint_overlap3c_engine_t*, const libaoint_basis_t*,
                    const libaoint_basis_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_overlap3c_deriv2 C ABI signature");

    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_to_aux_batch),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_to_aux_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_from_aux_batch),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_from_aux_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_half_transform),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_half_transform signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_half_transform_aux_range),
            void (*)(const libaoint::Evaluator&, int, int, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_half_transform_aux_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_to_aux_batch),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_to_aux_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_from_aux_batch),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_from_aux_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_half_transform),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_half_transform C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_half_transform_aux_range),
            int (*)(const libaoint_evaluator_t*, int, int, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_half_transform_aux_range C ABI signature");

    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_transform),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_transform signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_transform_aux_range),
            void (*)(const libaoint::Evaluator&, int, int,
                     const double*, std::size_t, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_transform_aux_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange),
            void (*)(const libaoint::Evaluator&, const double*, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_batch),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double* const*, const std::size_t*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_transform),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_transform C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_transform_aux_range),
            int (*)(const libaoint_evaluator_t*, int, int,
                    const double*, std::size_t, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_transform_aux_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_batch),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double* const*, const std::size_t*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_1body_deriv1_matrices),
            void (*)(const libaoint::Evaluator&, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::compute_1body_deriv1_matrices signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_1body_deriv1_matrices_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::compute_1body_deriv1_matrices_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_1body_deriv1_matrices),
            int (*)(const libaoint_evaluator_t*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_compute_1body_deriv1_matrices C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_1body_deriv1_matrices_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_compute_1body_deriv1_matrices_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2c_deriv1_to_aux),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_2c_deriv1_to_aux signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2c_deriv1_to_aux_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_2c_deriv1_to_aux_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv1_to_aux),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_deriv1_to_aux signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv1_to_aux_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_deriv1_to_aux_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv1_from_aux),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_deriv1_from_aux signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_deriv1_from_aux_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_deriv1_from_aux_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2c_deriv1_to_aux),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_2c_deriv1_to_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2c_deriv1_to_aux_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_2c_deriv1_to_aux_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv1_to_aux),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_deriv1_to_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv1_to_aux_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_deriv1_to_aux_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv1_from_aux),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_deriv1_from_aux C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_deriv1_from_aux_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_deriv1_from_aux_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_deriv1_aux_range),
            void (*)(const libaoint::Evaluator&, int, int,
                     const double*, std::size_t, const double*, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_deriv1_aux_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_deriv2),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_deriv2 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_deriv2_aux_range),
            void (*)(const libaoint::Evaluator&, int, int,
                     const double*, std::size_t, const double*, std::size_t,
                     const double*, double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_deriv2_aux_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_transform_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_transform_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_transform_deriv1_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, std::size_t, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_transform_deriv1_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_deriv1_aux_range),
            int (*)(const libaoint_evaluator_t*, int, int,
                    const double*, std::size_t, const double*, std::size_t,
                    const double*, double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_deriv1_aux_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_deriv2),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_deriv2 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_deriv2_aux_range),
            int (*)(const libaoint_evaluator_t*, int, int,
                    const double*, std::size_t, const double*, std::size_t,
                    const double*, double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_deriv2_aux_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_transform_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_transform_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, std::size_t, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_asymmetric),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_asymmetric signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     std::size_t, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_asymmetric_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_half_transform_deriv1),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_half_transform_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_half_transform_deriv1_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_half_transform_deriv1_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_deriv1),
            void (*)(const libaoint::Evaluator&, const libaoint::Evaluator&,
                     const libaoint::Evaluator*, const double*, const double*,
                     std::size_t, double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_deriv1 signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_deriv1_coord_range),
            void (*)(const libaoint::Evaluator&, const libaoint::Evaluator&,
                     const libaoint::Evaluator*, std::size_t, std::size_t,
                     const double*, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_deriv1_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_asymmetric),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_asymmetric C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    std::size_t, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_half_transform_deriv1),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_half_transform_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_half_transform_deriv1_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_half_transform_deriv1_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_deriv1),
            int (*)(const libaoint_evaluator_t*, const libaoint_evaluator_t*,
                    const libaoint_evaluator_t*, const double*, const double*,
                    std::size_t, double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_deriv1 C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range),
            int (*)(const libaoint_evaluator_t*, const libaoint_evaluator_t*,
                    const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute4c_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int, int, int, int, int,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute4c_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_half_transform),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_half_transform signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_half_transform_bra_shell_range),
            void (*)(const libaoint::Evaluator&, int, int, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_half_transform_bra_shell_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_mo_transform),
            void (*)(const libaoint::Evaluator&,
                     const double*, std::size_t, const double*, std::size_t,
                     const double*, std::size_t, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_mo_transform signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_mo_transform_bra_mo_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t,
                     const double*, std::size_t, const double*, std::size_t,
                     const double*, std::size_t, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_mo_transform_bra_mo_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute4c_block),
            int (*)(const libaoint_evaluator_t*, int, int, int, int, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_evaluator_compute4c_block C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_half_transform),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_half_transform C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_half_transform_bra_shell_range),
            int (*)(const libaoint_evaluator_t*, int, int, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_half_transform_bra_shell_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_mo_transform),
            int (*)(const libaoint_evaluator_t*,
                    const double*, std::size_t, const double*, std::size_t,
                    const double*, std::size_t, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_mo_transform C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_mo_transform_bra_mo_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, std::size_t, const double*, std::size_t,
                    const double*, std::size_t, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_mo_transform_bra_mo_range C ABI signature");

    // Stage B, Stage C, and Zero-Copy Device API (`*_device`) signature checks
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute1e_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int,
                     double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute1e_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute1e_compact_block),
            void (*)(const libaoint::Evaluator&, int, int, int, int,
                     double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute1e_compact_block signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_batch),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*,
                     double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_batch_coord_range),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t, std::size_t,
                     const double*, double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_batch_coord_range signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_pair_schwarz_norms),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_pair_schwarz_norms signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_aux_schwarz_norms),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_aux_schwarz_norms signature");

    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_matrix_device),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_matrix_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute1e_block_device),
            void (*)(const libaoint::Evaluator&, int, int, int, int,
                     double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute1e_block_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute2c_block_device),
            void (*)(const libaoint::Evaluator&, int, int, int, int,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute2c_block_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute3c_block_device),
            void (*)(const libaoint::Evaluator&, int, int, int, int, int, int,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute3c_block_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute4c_block_device),
            void (*)(const libaoint::Evaluator&, int, int, int, int, int, int, int, int,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::compute4c_block_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_device),
            void (*)(const libaoint::Evaluator&, const double*, double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_batch_device),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_batch_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv1_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv1_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv2_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double, double, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_2body_deriv2_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_to_aux_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_to_aux_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_to_aux_batch_device),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_3c_to_aux_batch_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_from_aux_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_from_aux_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_from_aux_batch_device),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_from_aux_batch_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_half_transform_device),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_half_transform_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_mo_transform_device),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_mo_transform_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_device),
            void (*)(const libaoint::Evaluator&, const double*, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch_device),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     std::size_t, std::size_t, const double*, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_3c_ri_exchange_asymmetric_batch_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_half_transform_device),
            void (*)(const libaoint::Evaluator&, const double*, std::size_t,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_half_transform_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_4c_mo_transform_device),
            void (*)(const libaoint::Evaluator&,
                     const double*, std::size_t, const double*, std::size_t,
                     const double*, std::size_t, const double*, std::size_t,
                     double*, libaoint::gpu::Workspace&, double)>::value,
        "gpu::contract_4c_mo_transform_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_pair_schwarz_norms_device),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_pair_schwarz_norms_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_aux_schwarz_norms_device),
            void (*)(const libaoint::Evaluator&, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::compute_aux_schwarz_norms_device signature");

    // Matching C99 ABI signatures
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute1e_block),
            int (*)(const libaoint_evaluator_t*, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_evaluator_compute1e_block C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute1e_compact_block),
            int (*)(const libaoint_evaluator_t*, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_evaluator_compute1e_compact_block C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_batch),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*,
                    double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_batch_coord_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t, std::size_t,
                    const double*, double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_batch_coord_range C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_pair_schwarz_norms),
            int (*)(const libaoint_evaluator_t*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_compute_pair_schwarz_norms C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_aux_schwarz_norms),
            int (*)(const libaoint_evaluator_t*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_compute_aux_schwarz_norms C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute_matrix_device),
            int (*)(const libaoint_evaluator_t*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_evaluator_compute_matrix_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute1e_block_device),
            int (*)(const libaoint_evaluator_t*, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_evaluator_compute1e_block_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute2c_block_device),
            int (*)(const libaoint_evaluator_t*, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_evaluator_compute2c_block_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute3c_block_device),
            int (*)(const libaoint_evaluator_t*, int, int, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_evaluator_compute3c_block_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_evaluator_compute4c_block_device),
            int (*)(const libaoint_evaluator_t*, int, int, int, int, int, int, int, int,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_evaluator_compute4c_block_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_batch_device),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_batch_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv1_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv1_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv2_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double, double, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_2body_deriv2_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_to_aux_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_to_aux_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_to_aux_batch_device),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_3c_to_aux_batch_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_from_aux_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_from_aux_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_from_aux_batch_device),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_from_aux_batch_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_half_transform_device),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_half_transform_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_mo_transform_device),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_mo_transform_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_device),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    std::size_t, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_half_transform_device),
            int (*)(const libaoint_evaluator_t*, const double*, std::size_t,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_half_transform_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_4c_mo_transform_device),
            int (*)(const libaoint_evaluator_t*,
                    const double*, std::size_t, const double*, std::size_t,
                    const double*, std::size_t, const double*, std::size_t,
                    double*, libaoint_gpu_workspace_t*, double)>::value,
        "libaoint_gpu_contract_4c_mo_transform_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_pair_schwarz_norms_device),
            int (*)(const libaoint_evaluator_t*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_compute_pair_schwarz_norms_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_aux_schwarz_norms_device),
            int (*)(const libaoint_evaluator_t*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_compute_aux_schwarz_norms_device C ABI signature");

    // GPU Options v2 C++17 & C99 descriptor ABI signatures + CPU C99 descriptor/range ABI
    static_assert(
        static_cast<int>(LIBAOINT_GPU_MEM_HOST) ==
            static_cast<int>(libaoint::gpu::MemorySpace::host) &&
        static_cast<int>(LIBAOINT_GPU_MEM_DEVICE) ==
            static_cast<int>(libaoint::gpu::MemorySpace::device),
        "GPU MemorySpace enum matches C99 LIBAOINT_GPU_MEM_*");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_ex),
            void (*)(const libaoint::Evaluator&, const double*, double*, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::FockOptions&)>::value,
        "gpu::contract_fock_ex signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::EnergyDerivOptions&)>::value,
        "gpu::contract_2body_deriv signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_2body_deriv_uhf),
            void (*)(const libaoint::Evaluator&, const double*, const double*, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::EnergyDerivOptions&)>::value,
        "gpu::contract_2body_deriv_uhf signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_to_aux_ex),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::DfAuxOptions&)>::value,
        "gpu::contract_3c_to_aux_ex signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_from_aux_ex),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::DfAuxOptions&)>::value,
        "gpu::contract_3c_from_aux_ex signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_3c_ri_exchange_ex),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&, const libaoint::gpu::RiExchangeOptions&)>::value,
        "gpu::contract_3c_ri_exchange_ex signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_ex),
            int (*)(const libaoint_evaluator_t*, const double*, double*, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_fock_desc_t*)>::value,
        "libaoint_gpu_contract_fock_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv_ex),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_deriv_desc_t*)>::value,
        "libaoint_gpu_contract_2body_deriv_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_2body_deriv_uhf_ex),
            int (*)(const libaoint_evaluator_t*, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_deriv_desc_t*)>::value,
        "libaoint_gpu_contract_2body_deriv_uhf_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_to_aux_ex),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_df_aux_desc_t*)>::value,
        "libaoint_gpu_contract_3c_to_aux_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_from_aux_ex),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_df_aux_desc_t*)>::value,
        "libaoint_gpu_contract_3c_from_aux_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_3c_ri_exchange_ex),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    const double*, std::size_t, double*,
                    libaoint_gpu_workspace_t*, const libaoint_gpu_ri_exchange_desc_t*)>::value,
        "libaoint_gpu_contract_3c_ri_exchange_ex C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_engine_set_params_desc),
            int (*)(libaoint_engine_t*, const libaoint_params_desc_t*)>::value &&
        std::is_same<
            decltype(&libaoint_evaluator_set_params_desc),
            int (*)(libaoint_evaluator_t*, const libaoint_params_desc_t*)>::value &&
        std::is_same<
            decltype(&libaoint_schwarz_create_desc),
            libaoint_schwarz_t* (*)(const libaoint_basis_t*, const libaoint_basis_t*,
                                    int, int, const libaoint_params_desc_t*, int, int)>::value &&
        std::is_same<
            decltype(&libaoint_contract_fock_range),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t,
                    const double*, double*, double*, libaoint_workspace_t*, double)>::value,
        "CPU C99 descriptor & range ABI signatures");

    // Step 2 differentiable AI / zero-copy device API & VJP Fock contraction signatures
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_vjp),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_vjp signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_vjp_batch),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, const double*,
                     double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_vjp_batch signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_vjp_device),
            void (*)(const libaoint::Evaluator&, const double*, const double*,
                     double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_vjp_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_fock_deriv1_vjp_batch_device),
            void (*)(const libaoint::Evaluator&, std::size_t, const double*, const double*,
                     double*, double*, libaoint::gpu::Workspace&, double,
                     const libaoint::ShellBlockNorms*)>::value,
        "gpu::contract_fock_deriv1_vjp_batch_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_1body_deriv1_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::contract_1body_deriv1_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_1body_deriv2_device),
            void (*)(const libaoint::Evaluator&, const double*, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::contract_1body_deriv2_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_1body_deriv1_matrices_device),
            void (*)(const libaoint::Evaluator&, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::compute_1body_deriv1_matrices_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::compute_1body_deriv1_matrices_coord_range_device),
            void (*)(const libaoint::Evaluator&, std::size_t, std::size_t, double*,
                     libaoint::gpu::Workspace&, const int*)>::value,
        "gpu::compute_1body_deriv1_matrices_coord_range_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_grid_potential_to_grids_device),
            void (*)(const libaoint::GridPotentialEngine&, const libaoint::BasisContext&,
                     const double*, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&)>::value,
        "gpu::contract_grid_potential_to_grids_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_grid_potential_from_grids_device),
            void (*)(const libaoint::GridPotentialEngine&, const libaoint::BasisContext&,
                     const double*, const double*, std::size_t, double*,
                     libaoint::gpu::Workspace&)>::value,
        "gpu::contract_grid_potential_from_grids_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_grid_potential_deriv1_device),
            void (*)(const libaoint::GridPotentialEngine&, const libaoint::BasisContext&,
                     const double*, const double*, const double*, std::size_t,
                     double*, double*, libaoint::gpu::Workspace&)>::value,
        "gpu::contract_grid_potential_deriv1_device signature");
    static_assert(
        std::is_same<
            decltype(&libaoint::gpu::contract_grid_potential_deriv2_device),
            void (*)(const libaoint::GridPotentialEngine&, const libaoint::BasisContext&,
                     const double*, const double*, const double*, std::size_t,
                     double*, double*, libaoint::gpu::Workspace&, double*)>::value,
        "gpu::contract_grid_potential_deriv2_device signature");

    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_vjp),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_vjp C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_vjp_batch),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_vjp_batch C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_vjp_device),
            int (*)(const libaoint_evaluator_t*, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_vjp_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_fock_deriv1_vjp_batch_device),
            int (*)(const libaoint_evaluator_t*, std::size_t, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*, double,
                    const libaoint_shell_block_norms_t*)>::value,
        "libaoint_gpu_contract_fock_deriv1_vjp_batch_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_1body_deriv1_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_contract_1body_deriv1_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_1body_deriv2_device),
            int (*)(const libaoint_evaluator_t*, const double*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_contract_1body_deriv2_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_1body_deriv1_matrices_device),
            int (*)(const libaoint_evaluator_t*, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_compute_1body_deriv1_matrices_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device),
            int (*)(const libaoint_evaluator_t*, std::size_t, std::size_t, double*,
                    libaoint_gpu_workspace_t*, std::size_t, const int*)>::value,
        "libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_to_grids_device),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, double*,
                    libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_to_grids_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_from_grids_device),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    std::size_t, const double*, const double*, double*,
                    libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_from_grids_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_deriv1_device),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, const double*,
                    double*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_deriv1_device C ABI signature");
    static_assert(
        std::is_same<
            decltype(&libaoint_gpu_contract_grid_potential_deriv2_device),
            int (*)(const libaoint_grid_engine_t*, const libaoint_basis_t*,
                    const double*, std::size_t, const double*, const double*,
                    double*, double*, double*, libaoint_gpu_workspace_t*)>::value,
        "libaoint_gpu_contract_grid_potential_deriv2_device C ABI signature");
}

}  // namespace

int main()
{
    libaoint::initialize();
    test_per_instance_shg_ordering_and_molden_equiv();
    test_screening_method_invalid_consistency();
    test_per_call_enforce_unit_norm();
    libaoint::finalize();

    if (g_failed == 0) {
        std::printf("test_cxx17_headers: ALL PASSED\n");
        return 0;
    }
    std::printf("test_cxx17_headers: %d FAILED\n", g_failed);
    return 1;
}
