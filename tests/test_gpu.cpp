// SPDX-License-Identifier: Apache-2.0
//
// Automated verification of the CUDA GPU backend (`libaoint::gpu`):
//   1. `gpu::Workspace` lifecycle, stream wrapping, and `FallbackPolicy`
//   2. `gpu::compute_grid_potential` across `deriv_order` 0..2, `l` 0..6,
//      Coulomb & range-separated (`erf`, `erfc`, `erfx`), Cartesian & spherical
//      conventions, and multi-chunk grid batches (> 65,536 points)
//   3. `gpu::contract_fock` and `gpu::contract_fock_range` across `s`..`i`
//      shells (`l <= 6`), symmetric & general density matrices, `J`-only /
//      `K`-only / `J+K`, `SchwarzBounds`, `ScreeningMethod::Invalid`, range
//      partitioning, and SCF multi-iteration basis-cache reuse
//   4. `gpu::compute_matrix`, `gpu::compute_matrix_block`, and
//      `gpu::compute3c_block` across 2c DF (`l <= 7` `k` shells) and 3c DF
//      (`xs_xx` & `xx_xs`, `d0` `l_aux <= 7, l_obs <= 6` and `d1` `nsets = 9`),
//      overlapping/disjoint slices, RSH, and `SchwarzBounds` zero-fill
//   5. `gpu::contract_2body_deriv1` and `gpu::contract_2body_deriv1_range`
//      across `s`..`h` shells (`l <= 5`), symmetric & non-symmetric `D`,
//      `j_scale`/`k_scale`, translational invariance, floating centers, and RSH.

#include "test_common.hpp"

#include <libaoint.hpp>
#include <libaoint/gpu.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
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

template <class Ex, class Fn>
void expect_throws(Fn&& fn, const char* msg)
{
    bool caught = false;
    try {
        fn();
    } catch (const Ex&) {
        caught = true;
    } catch (...) {
        caught = false;
    }
    expect(caught, msg);
}

void test_workspace_and_fallback_policy()
{
    using namespace libaoint;

    expect(gpu::device_count() > 0, "gpu::device_count() > 0");
    expect_throws<std::invalid_argument>(
        [] { gpu::Workspace bad_neg(-1); },
        "reject negative GPU device_id");
    expect_throws<std::invalid_argument>(
        [] { gpu::Workspace bad_hi(gpu::device_count()); },
        "reject out-of-range GPU device_id");

    gpu::Workspace ws(0);
    expect(ws.device_id() == 0, "Workspace::device_id() == 0");
    expect(ws.cuda_stream() != nullptr, "Workspace::cuda_stream() non-null");
    expect(ws.fallback_policy() == gpu::FallbackPolicy::error,
           "default FallbackPolicy::error");

    // External stream wrapper using `ws.cuda_stream()`
    gpu::Workspace wrapped = gpu::Workspace::from_cuda_stream(
        0, ws.cuda_stream(), gpu::FallbackPolicy::cpu_fallback);
    expect(wrapped.cuda_stream() == ws.cuda_stream(), "external stream preserved");
    expect(wrapped.fallback_policy() == gpu::FallbackPolicy::cpu_fallback,
           "FallbackPolicy::cpu_fallback stored");
    wrapped.synchronize();
    wrapped.release();

    // Non-RSH operator (`Operator::yukawa`) tests `FallbackPolicy::error` vs `cpu_fallback`.
    const std::vector<Shell> shells{
        Shell{{1.3, 0.4}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}},
        Shell{{0.9}, {{1, false, {1.0}}}, {0.0, 0.0, 1.4}},
    };
    const BasisContext ctx(shells);
    const std::size_t nbf = ctx.nbf();
    std::vector<double> D(nbf * nbf, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            D[p * nbf + q] = 0.1 * static_cast<double>((p + 1) * (q + 1));
        }
    }

    Evaluator ev_yuk(ctx, Operator::yukawa, 0, 1e-14, 0.6);
    std::vector<double> J_gpu(nbf * nbf), K_gpu(nbf * nbf);
    // Native GPU evaluation under default `FallbackPolicy::error`
    gpu::contract_fock(ev_yuk, D.data(), J_gpu.data(), K_gpu.data(), ws);

    Workspace cpu_ws;
    std::vector<double> J_cpu(nbf * nbf), K_cpu(nbf * nbf);
    contract_fock(ev_yuk, D.data(), J_cpu.data(), K_cpu.data(), cpu_ws);
    libaoint_test::Stats st;
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
        st.check(J_gpu[i], J_cpu[i], 1e-13, 1e-12, "yukawa native GPU J");
        st.check(K_gpu[i], K_cpu[i], 1e-13, 1e-12, "yukawa native GPU K");
    }

    ws.set_fallback_policy(gpu::FallbackPolicy::cpu_fallback);
    gpu::contract_fock(ev_yuk, D.data(), J_gpu.data(), K_gpu.data(), ws);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
        st.check(J_gpu[i], J_cpu[i], 1e-13, 1e-12, "yukawa cpu_fallback policy J");
        st.check(K_gpu[i], K_cpu[i], 1e-13, 1e-12, "yukawa cpu_fallback policy K");
    }
    st.report("GPU Workspace & native Yukawa Fock");
    if (st.failed > 0) ++g_failed;
}

void test_grid_potential_gpu()
{
    using namespace libaoint;

    std::mt19937 rng(20261217);
    std::uniform_real_distribution<double> ug(-2.5, 2.5);

    std::vector<std::array<double, 3>> grids(73);
    for (auto& g : grids) {
        g = {ug(rng), ug(rng), ug(rng)};
    }
    // Include very close and distant points to hit [0, 40), [40, 72), and [72, inf) Boys regimes.
    grids[0] = {0.0, 0.0, 0.0};
    grids[1] = {4.5, -3.2, 2.8};
    grids[2] = {15.0, -12.0, 10.0};

    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws;
    libaoint_test::Stats st;

    for (int deriv = 0; deriv <= 2; ++deriv) {
        const int lmax = max_am(deriv);
        std::vector<std::tuple<int, bool, int, bool>> cases = {
            {0, false, 0, false},
            {1, false, 2, false},
            {2, true, 2, false},
            {3, true, 1, false},
            {lmax, true, lmax, true},
            {lmax, false, std::max(0, lmax - 1), false},
        };

        for (const auto& [la, pa, lb, pb] : cases) {
            const Shell sa = libaoint_test::make_libaoint_shell(
                libaoint_test::random_shell(rng, la, pa, 3, /*mixed_sign=*/true));
            const Shell sb = libaoint_test::make_libaoint_shell(
                libaoint_test::random_shell(rng, lb, pb, 3, /*mixed_sign=*/true));
            const BasisContext ctx({sa, sb});

            for (int mode = 0; mode < 3; ++mode) {
                GridPotentialEngine eng(lmax, deriv);
                if (mode == 0) {
                    eng.set_coulomb();
                    eng.set(CartesianShellNormalization::standard);
                    eng.set(SHGShellOrdering_Standard);
                } else if (mode == 1) {
                    eng.set_erfc(0.55);
                    eng.set(CartesianShellNormalization::uniform);
                    eng.set(SHGShellOrdering_Gaussian);
                    eng.prescale_by(1.25);
                } else {
                    eng.set_erfx(0.4, 0.8, 0.3);
                    eng.set(SHGShellOrdering_MOLDEN);
                    eng.prescale_by(-0.75);
                }

                const std::size_t n_elems =
                    eng.nderiv_sets() * grids.size() * sa.size() * sb.size();
                std::vector<double> ref(n_elems, -1.0);
                std::vector<double> got(n_elems, -2.0);

                eng.compute(ctx, 0, 1, grids.data(), grids.size(), ref.data(), cpu_ws);
                gpu::compute_grid_potential(
                    eng, ctx, 0, 1, grids.data(), grids.size(), got.data(), gpu_ws);

                for (std::size_t k = 0; k < n_elems; ++k) {
                    st.check(got[k], ref[k], 1e-12, 1e-12, "grid_potential d" + std::to_string(deriv));
                }
            }
        }
    }

    // Multi-chunk test (`ngrids = 70000 > 65536`) + `ngrids = 0` boundary check
    {
        const Shell sa = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, 2, true, 2));
        const Shell sb = libaoint_test::make_libaoint_shell(
            libaoint_test::random_shell(rng, 1, false, 2));
        GridPotentialEngine eng(2, 1);
        eng.set_erf(0.65);

        double dummy = 42.0;
        gpu::compute_grid_potential(eng, sa, sb, nullptr, 0, &dummy, gpu_ws);
        expect(dummy == 42.0, "ngrids == 0 leaves output untouched");

        const std::size_t big_n = 70000;
        std::vector<std::array<double, 3>> big_grids(big_n);
        for (auto& g : big_grids) g = {ug(rng), ug(rng), ug(rng)};

        const std::size_t n_elems = eng.nderiv_sets() * big_n * sa.size() * sb.size();
        std::vector<double> ref(n_elems), got(n_elems);
        eng.compute(sa, sb, big_grids, ref.data(), cpu_ws);
        gpu::compute_grid_potential(eng, sa, sb, big_grids, got.data(), gpu_ws);
        for (std::size_t k = 0; k < n_elems; k += 37) {
            st.check(got[k], ref[k], 1e-12, 1e-12, "grid_potential multi-chunk");
        }
    }

    st.report("GPU GridPotentialEngine (d0..d2, l<=6)");
    if (st.failed > 0) ++g_failed;
}

void test_fock_contraction_gpu()
{
    using namespace libaoint;

    std::mt19937 rng(987654);

    // 1. Mixed low/medium-L molecular basis (s, p, d, f, g; mixed pure & Cartesian)
    std::vector<Shell> shells;
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 3)));
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 3)));
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true, 2)));
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, false, 2)));
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 3, true, 2)));
    shells.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true, 1)));
    // Coincident-center shell pair to exercise AB == 0 / CD == 0 VRR paths
    shells.push_back(Shell{{1.15, 0.35}, {{1, false, {0.65, 0.45}}}, shells[1].O});

    const BasisContext ctx(shells);
    const std::size_t nbf = ctx.nbf();

    std::uniform_real_distribution<double> ud(-0.6, 0.6);
    std::vector<double> D_sym(nbf * nbf, 0.0);
    std::vector<double> D_gen(nbf * nbf, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            D_gen[p * nbf + q] = ud(rng);
        }
    }
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = p; q < nbf; ++q) {
            const double v = 0.5 * (D_gen[p * nbf + q] + D_gen[q * nbf + p]);
            D_sym[p * nbf + q] = v;
            D_sym[q * nbf + p] = v;
        }
    }

    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws;
    libaoint_test::Stats st;

    // Test Coulomb, erf_coulomb, erfc_coulomb, erfx_coulomb (both definite & indefinite!)
    for (int op_case = 0; op_case < 4; ++op_case) {
        Evaluator ev = [&]() {
            if (op_case == 0) return Evaluator(ctx, Operator::coulomb, 0, 1e-13);
            if (op_case == 1) return Evaluator(ctx, Operator::erf_coulomb, 0, 1e-13, 0.5);
            if (op_case == 2) return Evaluator(ctx, Operator::erfc_coulomb, 0, 1e-13, 0.45);
            // Indefinite mixed-sign erfx_coulomb (lambda = 0.5, sigma = -0.3)
            return Evaluator(ctx, Operator::erfx_coulomb, 0, 1e-13,
                             std::array<double, 3>{{0.6, 0.5, -0.3}});
        }();

        if (op_case == 1) {
            ev.set(CartesianShellNormalization::uniform);
            ev.set(SHGShellOrdering_Gaussian);
            ev.prescale_by(0.85);
        } else if (op_case == 3) {
            ev.set(ScreeningMethod::Invalid);
        }

        std::unique_ptr<SchwarzBounds> sb;
        if (op_case == 0) {
            sb = std::make_unique<SchwarzBounds>(ctx, Operator::coulomb, 0);
            ev.set_schwarz_bounds(sb.get());
        }

        for (int sym_case = 0; sym_case < 2; ++sym_case) {
            const double* D = (sym_case == 0) ? D_sym.data() : D_gen.data();
            const double cut = (op_case == 0) ? 1e-11 : -1.0;

            std::vector<double> J_ref(nbf * nbf), K_ref(nbf * nbf);
            std::vector<double> J_got(nbf * nbf), K_got(nbf * nbf);
            contract_fock(ev, D, J_ref.data(), K_ref.data(), cpu_ws, cut);
            gpu::contract_fock(ev, D, J_got.data(), K_got.data(), gpu_ws, cut);

            for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                st.check(J_got[idx], J_ref[idx], 1e-11, 1e-11, "fock J");
                st.check(K_got[idx], K_ref[idx], 1e-11, 1e-11, "fock K");
            }
        }

        // J-only, K-only, and range-partitioned sum check on `op_case == 0`
        if (op_case == 0) {
            std::vector<double> J_only_ref(nbf * nbf), J_only_got(nbf * nbf);
            std::vector<double> K_only_ref(nbf * nbf), K_only_got(nbf * nbf);
            contract_fock(ev, D_sym.data(), J_only_ref.data(), nullptr, cpu_ws, 1e-12);
            gpu::contract_fock(ev, D_sym.data(), J_only_got.data(), nullptr, gpu_ws, 1e-12);
            contract_fock(ev, D_sym.data(), nullptr, K_only_ref.data(), cpu_ws, 1e-12);
            gpu::contract_fock(ev, D_sym.data(), nullptr, K_only_got.data(), gpu_ws, 1e-12);

            const std::size_t mid = ev.num_bra_pairs() / 2;
            std::vector<double> J_lo(nbf * nbf), K_lo(nbf * nbf);
            std::vector<double> J_hi(nbf * nbf), K_hi(nbf * nbf);
            gpu::contract_fock_range(
                ev, 0, mid, D_sym.data(), J_lo.data(), K_lo.data(), gpu_ws, 1e-12);
            gpu::contract_fock_range(
                ev, mid, ev.num_bra_pairs(), D_sym.data(), J_hi.data(), K_hi.data(), gpu_ws, 1e-12);

            for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
                st.check(J_only_got[idx], J_only_ref[idx], 1e-11, 1e-11, "J-only");
                st.check(K_only_got[idx], K_only_ref[idx], 1e-11, 1e-11, "K-only");
                st.check(J_lo[idx] + J_hi[idx], J_only_ref[idx], 1e-11, 1e-11, "range sum J");
                st.check(K_lo[idx] + K_hi[idx], K_only_ref[idx], 1e-11, 1e-11, "range sum K");
            }
        }
    }

    // 2. Ultra-high-L (`h` and `i` shells, `l = 5, 6`) exercising global VRR scratch (`(ii|ii)`)
    {
        const std::vector<Shell> hi_shells{
            Shell{{0.75}, {{5, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.60}, {{6, true, {1.0}}}, {0.4, -0.3, 0.8}},
        };
        const BasisContext hi_ctx(hi_shells);
        const std::size_t hi_nbf = hi_ctx.nbf();
        std::vector<double> hi_D(hi_nbf * hi_nbf);
        for (std::size_t p = 0; p < hi_nbf; ++p) {
            for (std::size_t q = p; q < hi_nbf; ++q) {
                const double v = ud(rng);
                hi_D[p * hi_nbf + q] = v;
                hi_D[q * hi_nbf + p] = v;
            }
        }
        Evaluator hi_ev(hi_ctx, Operator::coulomb, 0, 0.0);
        std::vector<double> hi_J_ref(hi_nbf * hi_nbf), hi_K_ref(hi_nbf * hi_nbf);
        std::vector<double> hi_J_got(hi_nbf * hi_nbf), hi_K_got(hi_nbf * hi_nbf);
        contract_fock(hi_ev, hi_D.data(), hi_J_ref.data(), hi_K_ref.data(), cpu_ws);
        gpu::contract_fock(hi_ev, hi_D.data(), hi_J_got.data(), hi_K_got.data(), gpu_ws);
        for (std::size_t idx = 0; idx < hi_nbf * hi_nbf; ++idx) {
            st.check(hi_J_got[idx], hi_J_ref[idx], 1e-11, 1e-11, "high-L (h,i) J");
            st.check(hi_K_got[idx], hi_K_ref[idx], 1e-11, 1e-11, "high-L (h,i) K");
        }
    }

    st.report("GPU contract_fock (s..i shells, RSH, sym/gen)");
    if (st.failed > 0) ++g_failed;
}

void test_df_2c_and_3c_gpu()
{
    using namespace libaoint;

    std::mt19937 rng(20260417);
    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws;
    libaoint_test::Stats st;

    // Auxiliary basis up to `l = 7` (`k` shell) for `d0` 2c & 3c DF
    std::vector<Shell> aux_d0;
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 2)));
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 2)));
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true, 2)));
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 3, false, 1)));
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 5, true, 1)));
    aux_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 7, true, 1)));
    // Far-away s shell to test screening zero-fill
    aux_d0.push_back(Shell{{4.0}, {{0, false, {1.0}}}, {40.0, 0.0, 0.0}});
    const BasisContext aux_ctx_d0(aux_d0);

    // Distinct ket auxiliary basis for asymmetric 2c DF test
    std::vector<Shell> aux_ket_vec;
    aux_ket_vec.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 2)));
    aux_ket_vec.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true, 1)));
    aux_ket_vec.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, false, 1)));
    const BasisContext aux_ket_ctx(aux_ket_vec);

    // Orbital basis up to `l = 6` (`i` shell) for `d0` 3c DF
    std::vector<Shell> obs_d0;
    obs_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 2)));
    obs_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 2)));
    obs_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true, 2)));
    obs_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true, 1)));
    obs_d0.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, true, 1)));
    obs_d0.push_back(Shell{{3.5}, {{0, false, {1.0}}}, {-40.0, 0.0, 0.0}});
    const BasisContext obs_ctx_d0(obs_d0);

    // 1. 2-centre DF `compute_matrix` & `compute_matrix_block`
    for (int op_case = 0; op_case < 3; ++op_case) {
        Evaluator ev = [&]() {
            if (op_case == 0) {
                return Evaluator(aux_ctx_d0, aux_ctx_d0, Operator::coulomb, 0, 0.0,
                                 default_parameters{}, BraKet::xs_xs);
            }
            if (op_case == 1) {
                return Evaluator(aux_ctx_d0, aux_ctx_d0, Operator::erfc_coulomb, 0, 1e-10,
                                 0.55, BraKet::xs_xs);
            }
            return Evaluator(aux_ctx_d0, aux_ket_ctx, Operator::erfx_coulomb, 0, 0.0,
                             std::array<double, 3>{{0.45, 0.7, 0.2}}, BraKet::xs_xs);
        }();

        if (op_case == 1) {
            ev.set(CartesianShellNormalization::uniform);
            ev.set(SHGShellOrdering_Gaussian);
            ev.prescale_by(0.9);
            ev.set(ScreeningMethod::Conservative);
        }

        std::unique_ptr<SchwarzBounds> sb;
        if (op_case == 0) {
            sb = std::make_unique<SchwarzBounds>(obs_ctx_d0, aux_ctx_d0, Operator::coulomb, 0);
            ev.set_schwarz_bounds(sb.get());
        }

        const std::size_t n_bra = ev.bra_basis().nbf();
        const std::size_t n_ket = ev.ket_basis().nbf();
        std::vector<double> mat_ref(n_bra * n_ket, -9.0);
        std::vector<double> mat_got(n_bra * n_ket, -8.0);
        ev.compute_matrix(mat_ref.data(), cpu_ws);
        gpu::compute_matrix(ev, mat_got.data(), gpu_ws);
        for (std::size_t i = 0; i < n_bra * n_ket; ++i) {
            st.check(mat_got[i], mat_ref[i], 1e-12, 1e-12, "2c compute_matrix");
        }

        if (op_case == 0) {
            // Partially overlapping sub-block `[1, 6) x [2, 7)` with Schwarz cutoff
            const std::size_t sb_bra = aux_ctx_d0.shell_range_nbf(1, 6);
            const std::size_t sb_ket = aux_ctx_d0.shell_range_nbf(2, 7);
            std::vector<double> blk_ref(sb_bra * sb_ket, -7.0);
            std::vector<double> blk_got(sb_bra * sb_ket, -6.0);
            ev.compute_matrix_block(1, 6, 2, 7, blk_ref.data(), cpu_ws, 1e-9);
            gpu::compute_matrix_block(ev, 1, 6, 2, 7, blk_got.data(), gpu_ws, 1e-9);
            for (std::size_t i = 0; i < sb_bra * sb_ket; ++i) {
                st.check(blk_got[i], blk_ref[i], 1e-12, 1e-12, "2c compute_matrix_block");
            }
        }
    }

    // Non-Coulomb 2-centre DF (`BraKet::xs_xs`) runs natively under `FallbackPolicy::error`
    {
        Evaluator ev_yuk2c(aux_ctx_d0, Operator::yukawa, 0, 0.0, 0.5, BraKet::xs_xs);
        std::vector<double> Y_got(aux_ctx_d0.nbf() * aux_ctx_d0.nbf(), 0.0);
        std::vector<double> Y_ref(aux_ctx_d0.nbf() * aux_ctx_d0.nbf(), 0.0);
        gpu::compute_matrix(ev_yuk2c, Y_got.data(), gpu_ws);
        ev_yuk2c.compute_matrix(Y_ref.data(), cpu_ws);
        for (std::size_t idx = 0; idx < Y_got.size(); ++idx) {
            st.check(Y_got[idx], Y_ref[idx], 1e-12, 1e-12, "native 2c yukawa compute_matrix");
        }
    }

    // 2. 3-centre DF `compute3c_block` at `deriv_order == 0` (`l_aux <= 7, l_obs <= 6`)
    {
        SchwarzBounds sb3(obs_ctx_d0, aux_ctx_d0, Operator::erf_coulomb, 0, 0.5);
        Evaluator ev_xs(aux_ctx_d0, obs_ctx_d0, Operator::erf_coulomb, 0, 0.0,
                        0.5, BraKet::xs_xx);
        Evaluator ev_xx(obs_ctx_d0, aux_ctx_d0, Operator::erf_coulomb, 0, 0.0,
                        0.5, BraKet::xx_xs);
        ev_xs.set_schwarz_bounds(&sb3);
        ev_xx.set_schwarz_bounds(&sb3);
        ev_xs.prescale_by(1.15);
        ev_xx.prescale_by(1.15);

        // Overlapping `[1, 5) x [2, 6)` and non-overlapping `[0, 2) x [3, 6)` orbital slices
        const std::array<std::tuple<int, int, int, int>, 2> slices{{
            {1, 5, 2, 6},
            {0, 2, 3, 6},
        }};
        for (const auto& [i0, i1, j0, j1] : slices) {
            const int p0 = 0, p1 = static_cast<int>(aux_ctx_d0.nshells());
            const std::size_t np = aux_ctx_d0.shell_range_nbf(p0, p1);
            const std::size_t ni = obs_ctx_d0.shell_range_nbf(i0, i1);
            const std::size_t nj = obs_ctx_d0.shell_range_nbf(j0, j1);

            std::vector<double> ref_xs(np * ni * nj, -3.0), got_xs(np * ni * nj, -4.0);
            ev_xs.compute3c_block(p0, p1, i0, i1, j0, j1, ref_xs.data(), cpu_ws, 1e-9);
            gpu::compute3c_block(ev_xs, p0, p1, i0, i1, j0, j1, got_xs.data(), gpu_ws, 1e-9);
            for (std::size_t k = 0; k < ref_xs.size(); ++k) {
                st.check(got_xs[k], ref_xs[k], 1e-12, 1e-12, "3c d0 xs_xx");
            }

            std::vector<double> ref_xx(ni * nj * np, -3.0), got_xx(ni * nj * np, -4.0);
            ev_xx.compute3c_block(i0, i1, j0, j1, p0, p1, ref_xx.data(), cpu_ws, 1e-9);
            gpu::compute3c_block(ev_xx, i0, i1, j0, j1, p0, p1, got_xx.data(), gpu_ws, 1e-9);
            for (std::size_t k = 0; k < ref_xx.size(); ++k) {
                st.check(got_xx[k], ref_xx[k], 1e-12, 1e-12, "3c d0 xx_xs");
            }
        }
    }

    // 3. 3-centre DF `compute3c_block` at `deriv_order == 1` (`nsets = 9`, `l_aux <= 6, l_obs <= 5`)
    {
        std::vector<Shell> aux_d1(aux_d0.begin(), aux_d0.begin() + 5);
        aux_d1.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, true, 1)));
        const BasisContext aux_ctx_d1(aux_d1);

        std::vector<Shell> obs_d1(obs_d0.begin(), obs_d0.begin() + 4);
        obs_d1.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 5, true, 1)));
        const BasisContext obs_ctx_d1(obs_d1);

        Evaluator ev_xs(aux_ctx_d1, obs_ctx_d1, Operator::erfx_coulomb, 1, 0.0,
                        std::array<double, 3>{{0.5, 0.8, 0.25}}, BraKet::xs_xx);
        Evaluator ev_xx(obs_ctx_d1, aux_ctx_d1, Operator::erfx_coulomb, 1, 0.0,
                        std::array<double, 3>{{0.5, 0.8, 0.25}}, BraKet::xx_xs);
        ev_xs.set(SHGShellOrdering_Gaussian);
        ev_xx.set(SHGShellOrdering_Gaussian);

        const int p0 = 0, p1 = aux_ctx_d1.nshells();
        const int i0 = 0, i1 = 4;
        const int j0 = 1, j1 = obs_ctx_d1.nshells();
        const std::size_t np = aux_ctx_d1.shell_range_nbf(p0, p1);
        const std::size_t ni = obs_ctx_d1.shell_range_nbf(i0, i1);
        const std::size_t nj = obs_ctx_d1.shell_range_nbf(j0, j1);

        std::vector<double> ref_xs(9 * np * ni * nj, -1.0), got_xs(9 * np * ni * nj, -2.0);
        ev_xs.compute3c_block(p0, p1, i0, i1, j0, j1, ref_xs.data(), cpu_ws);
        gpu::compute3c_block(ev_xs, p0, p1, i0, i1, j0, j1, got_xs.data(), gpu_ws);
        for (std::size_t k = 0; k < ref_xs.size(); ++k) {
            st.check(got_xs[k], ref_xs[k], 1e-12, 1e-12, "3c d1 xs_xx");
        }

        std::vector<double> ref_xx(9 * ni * nj * np, -1.0), got_xx(9 * ni * nj * np, -2.0);
        ev_xx.compute3c_block(i0, i1, j0, j1, p0, p1, ref_xx.data(), cpu_ws);
        gpu::compute3c_block(ev_xx, i0, i1, j0, j1, p0, p1, got_xx.data(), gpu_ws);
        for (std::size_t k = 0; k < ref_xx.size(); ++k) {
            st.check(got_xx[k], ref_xx[k], 1e-12, 1e-12, "3c d1 xx_xs");
        }
    }

    // 4. 3-centre DF `compute3c_block` at `deriv_order == 2` (`nsets = 45`, `l_aux <= 5, l_obs <= 4`)
    {
        std::vector<Shell> aux_d2(aux_d0.begin(), aux_d0.begin() + 5);
        aux_d2.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 5, true, 1)));
        const BasisContext aux_ctx_d2(aux_d2);

        std::vector<Shell> obs_d2(obs_d0.begin(), obs_d0.begin() + 4);
        obs_d2.push_back(libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true, 1)));
        const BasisContext obs_ctx_d2(obs_d2);

        const std::array<double, 3> erfx_p{{0.5, 0.85, 0.25}};
        SchwarzBounds sb_d2(obs_ctx_d2, aux_ctx_d2, Operator::erfx_coulomb, 2, erfx_p,
                            CartesianShellNormalization::uniform, SHGShellOrdering_Gaussian);
        Evaluator ev_xs(aux_ctx_d2, obs_ctx_d2, Operator::erfx_coulomb, 2, 0.0,
                        erfx_p, BraKet::xs_xx);
        Evaluator ev_xx(obs_ctx_d2, aux_ctx_d2, Operator::erfx_coulomb, 2, 0.0,
                        erfx_p, BraKet::xx_xs);
        ev_xs.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(1.1);
        ev_xx.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(1.1);
        ev_xs.set_schwarz_bounds(&sb_d2);
        ev_xx.set_schwarz_bounds(&sb_d2);

        const int p0 = 0, p1 = aux_ctx_d2.nshells();
        const int i0 = 0, i1 = 4;
        const int j0 = 1, j1 = obs_ctx_d2.nshells();
        const std::size_t np = aux_ctx_d2.shell_range_nbf(p0, p1);
        const std::size_t ni = obs_ctx_d2.shell_range_nbf(i0, i1);
        const std::size_t nj = obs_ctx_d2.shell_range_nbf(j0, j1);

        std::vector<double> ref_xs(45 * np * ni * nj, -1.0), got_xs(45 * np * ni * nj, -2.0);
        ev_xs.compute3c_block(p0, p1, i0, i1, j0, j1, ref_xs.data(), cpu_ws, 1e-10);
        gpu::compute3c_block(ev_xs, p0, p1, i0, i1, j0, j1, got_xs.data(), gpu_ws, 1e-10);
        for (std::size_t k = 0; k < ref_xs.size(); ++k) {
            st.check(got_xs[k], ref_xs[k], 1e-11, 1e-11, "3c d2 xs_xx");
        }

        std::vector<double> ref_xx(45 * ni * nj * np, -1.0), got_xx(45 * ni * nj * np, -2.0);
        ev_xx.compute3c_block(i0, i1, j0, j1, p0, p1, ref_xx.data(), cpu_ws, 1e-10);
        gpu::compute3c_block(ev_xx, i0, i1, j0, j1, p0, p1, got_xx.data(), gpu_ws, 1e-10);
        for (std::size_t k = 0; k < ref_xx.size(); ++k) {
            st.check(got_xx[k], ref_xx[k], 1e-11, 1e-11, "3c d2 xx_xs");
        }
    }

    st.report("GPU 2c/3c DF (compute_matrix*, compute3c_block d0/d1/d2)");
    if (st.failed > 0) ++g_failed;
}

void test_contract_2body_deriv1_gpu()
{
    using namespace libaoint;

    std::mt19937 rng(771234);
    std::uniform_real_distribution<double> ud(-0.45, 0.45);
    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws;
    libaoint_test::Stats st;

    // 1. Multi-atom basis (`s..g` shells, coincident shells on same atom -> 1-atom & 2-atom quartets)
    std::vector<Shell> shells;
    shells.push_back(Shell{{1.8, 0.5}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}});
    shells.push_back(Shell{{0.9, 0.3}, {{1, false, {0.7, 0.4}}}, {0.0, 0.0, 0.0}});
    shells.push_back(Shell{{0.85}, {{2, true, {1.0}}}, {1.1, -0.4, 0.3}});
    shells.push_back(Shell{{0.65}, {{2, false, {1.0}}}, {1.1, -0.4, 0.3}});
    shells.push_back(Shell{{0.75}, {{3, true, {1.0}}}, {-0.6, 1.2, -0.5}});
    shells.push_back(Shell{{0.55}, {{4, true, {1.0}}}, {0.3, 0.7, 1.4}});
    const std::vector<int> atoms{0, 0, 1, 1, 2, 3};
    const BasisContext ctx(shells, atoms);
    const std::size_t nbf = ctx.nbf();
    const int natoms = ctx.natoms();

    std::vector<double> D_sym(nbf * nbf, 0.0);
    std::vector<double> D_gen(nbf * nbf, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            D_gen[p * nbf + q] = ud(rng);
        }
    }
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = p; q < nbf; ++q) {
            const double v = 0.5 * (D_gen[p * nbf + q] + D_gen[q * nbf + p]);
            D_sym[p * nbf + q] = v;
            D_sym[q * nbf + p] = v;
        }
    }

    for (int op_case = 0; op_case < 3; ++op_case) {
        Evaluator ev = [&]() {
            if (op_case == 0) return Evaluator(ctx, Operator::coulomb, 1, 0.0);
            if (op_case == 1) return Evaluator(ctx, Operator::erf_coulomb, 1, 1e-13, 0.55);
            return Evaluator(ctx, Operator::erfx_coulomb, 1, 0.0,
                             std::array<double, 3>{{0.45, 0.75, -0.25}});
        }();

        if (op_case == 1) {
            ev.set(CartesianShellNormalization::uniform);
            ev.set(SHGShellOrdering_Gaussian);
            ev.prescale_by(0.8);
            SchwarzBounds sb1(ctx, Operator::erf_coulomb, 1, 0.55,
                              CartesianShellNormalization::uniform,
                              SHGShellOrdering_Gaussian);
            ev.set_schwarz_bounds(&sb1);
        }

        const std::array<std::pair<double, double>, 3> jk_scales{{
            {1.0, 0.0},
            {0.0, 1.0},
            {1.0, 0.5},
        }};
        for (const auto& [js, ks] : jk_scales) {
            for (int sym_case = 0; sym_case < 2; ++sym_case) {
                const double* D = (sym_case == 0) ? D_sym.data() : D_gen.data();
                const double cut = (op_case == 1) ? 1e-11 : 0.0;

                std::vector<double> g_ref(3 * static_cast<std::size_t>(natoms), -1.0);
                std::vector<double> g_got(3 * static_cast<std::size_t>(natoms), -2.0);
                contract_2body_deriv1(ev, D, g_ref.data(), cpu_ws, js, ks, cut);
                gpu::contract_2body_deriv1(ev, D, g_got.data(), gpu_ws, js, ks, cut);

                double sum_xyz[3]{0.0, 0.0, 0.0};
                for (int a = 0; a < natoms; ++a) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const auto idx = static_cast<std::size_t>(3 * a + ax);
                        st.check(g_got[idx], g_ref[idx], 1e-11, 1e-11, "contract_2body_deriv1");
                        sum_xyz[ax] += g_got[idx];
                    }
                }
                if (cut == 0.0) {
                    for (int ax = 0; ax < 3; ++ax) {
                        st.check(sum_xyz[ax], 0.0, 1e-12, 1e-12, "deriv1 translational invariance");
                    }
                }
            }
        }

        if (op_case == 0) {
            const std::size_t mid = ev.num_bra_pairs() / 2;
            std::vector<double> g_full(3 * static_cast<std::size_t>(natoms));
            std::vector<double> g_lo(3 * static_cast<std::size_t>(natoms));
            std::vector<double> g_hi(3 * static_cast<std::size_t>(natoms));
            gpu::contract_2body_deriv1(ev, D_sym.data(), g_full.data(), gpu_ws, 1.0, 0.4, 1e-12);
            gpu::contract_2body_deriv1_range(
                ev, 0, mid, D_sym.data(), g_lo.data(), gpu_ws, 1.0, 0.4, 1e-12);
            gpu::contract_2body_deriv1_range(
                ev, mid, ev.num_bra_pairs(), D_sym.data(), g_hi.data(), gpu_ws, 1.0, 0.4, 1e-12);
            for (std::size_t idx = 0; idx < g_full.size(); ++idx) {
                st.check(g_lo[idx] + g_hi[idx], g_full[idx], 1e-11, 1e-11, "deriv1 range sum");
            }
        }
    }

    // 2. High-L `h` shells (`l = 5`, exercising global VRR scratch `(hh|hh)`) + floating center (`atom = -1`)
    {
        const std::vector<Shell> h_shells{
            Shell{{0.70}, {{5, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.55}, {{5, true, {1.0}}}, {0.5, -0.4, 0.7}},
            Shell{{0.90}, {{1, false, {1.0}}}, {-0.6, 0.5, -0.3}},
        };
        const std::vector<int> h_atoms{0, 1, -1};  // shell 2 is a floating center!
        const BasisContext h_ctx(h_shells, h_atoms);
        const std::size_t h_nbf = h_ctx.nbf();
        std::vector<double> h_D(h_nbf * h_nbf);
        for (std::size_t p = 0; p < h_nbf; ++p) {
            for (std::size_t q = 0; q < h_nbf; ++q) {
                h_D[p * h_nbf + q] = ud(rng);
            }
        }
        Evaluator h_ev(h_ctx, Operator::coulomb, 1, 0.0);
        std::vector<double> g_ref(6, 0.0), g_got(6, 0.0);
        contract_2body_deriv1(h_ev, h_D.data(), g_ref.data(), cpu_ws, 1.0, 0.35, 0.0);
        gpu::contract_2body_deriv1(h_ev, h_D.data(), g_got.data(), gpu_ws, 1.0, 0.35, 0.0);
        for (std::size_t idx = 0; idx < 6; ++idx) {
            st.check(g_got[idx], g_ref[idx], 1e-11, 1e-11, "deriv1 high-L (h) + floating center");
        }
    }

    st.report("GPU contract_2body_deriv1 (s..h shells, RSH, sym/gen, floating)");
    if (st.failed > 0) ++g_failed;
}

void test_contract_2body_deriv2_gpu()
{
    using namespace libaoint;

    std::mt19937 rng(20261218);
    std::uniform_real_distribution<double> ud(-0.4, 0.4);
    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws;
    libaoint_test::Stats st;

    // 1. Multi-atom basis (`s..g` shells, `l = 0..4`, coincident same-atom shells -> 1..4-atom quartets)
    std::vector<Shell> shells;
    shells.push_back(Shell{{1.7, 0.5}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}});
    shells.push_back(Shell{{0.95, 0.3}, {{1, false, {0.7, 0.4}}}, {0.0, 0.0, 0.0}});
    shells.push_back(Shell{{0.85}, {{2, true, {1.0}}}, {1.15, -0.35, 0.25}});
    shells.push_back(Shell{{0.70}, {{3, false, {1.0}}}, {-0.55, 1.10, -0.45}});
    shells.push_back(Shell{{0.60}, {{4, true, {1.0}}}, {0.35, 0.75, 1.30}});
    const std::vector<int> atoms{0, 0, 1, 2, 3};
    const BasisContext ctx(shells, atoms);
    const std::size_t nbf = ctx.nbf();
    const int natoms = ctx.natoms();
    const std::size_t ncoord = 3u * static_cast<std::size_t>(natoms);

    std::vector<double> D_sym(nbf * nbf, 0.0);
    std::vector<double> D_gen(nbf * nbf, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            D_gen[p * nbf + q] = ud(rng);
        }
    }
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = p; q < nbf; ++q) {
            const double v = 0.5 * (D_gen[p * nbf + q] + D_gen[q * nbf + p]);
            D_sym[p * nbf + q] = v;
            D_sym[q * nbf + p] = v;
        }
    }

    for (int op_case = 0; op_case < 3; ++op_case) {
        Evaluator ev = [&]() {
            if (op_case == 0) return Evaluator(ctx, Operator::coulomb, 2, 0.0);
            if (op_case == 1) return Evaluator(ctx, Operator::erf_coulomb, 2, 1e-13, 0.5);
            return Evaluator(ctx, Operator::erfx_coulomb, 2, 0.0,
                             std::array<double, 3>{{0.45, 0.80, -0.25}});
        }();

        if (op_case == 1) {
            ev.set(CartesianShellNormalization::uniform);
            ev.set(SHGShellOrdering_Gaussian);
            ev.prescale_by(0.85);
            SchwarzBounds sb2(ctx, Operator::erf_coulomb, 2, 0.5,
                              CartesianShellNormalization::uniform,
                              SHGShellOrdering_Gaussian);
            ev.set_schwarz_bounds(&sb2);
        }

        const std::array<std::pair<double, double>, 3> jk_scales{{
            {1.0, 0.0},
            {0.0, 1.0},
            {1.0, 0.45},
        }};
        for (const auto& [js, ks] : jk_scales) {
            for (int sym_case = 0; sym_case < 2; ++sym_case) {
                const double* D = (sym_case == 0) ? D_sym.data() : D_gen.data();
                const double cut = (op_case == 1) ? 1e-11 : 0.0;

                std::vector<double> h_ref(ncoord * ncoord, -1.0);
                std::vector<double> h_got(ncoord * ncoord, -2.0);
                contract_2body_deriv2(ev, D, h_ref.data(), cpu_ws, js, ks, cut);
                gpu::contract_2body_deriv2(ev, D, h_got.data(), gpu_ws, js, ks, cut);

                for (std::size_t r = 0; r < ncoord; ++r) {
                    for (std::size_t c = 0; c < ncoord; ++c) {
                        st.check(h_got[r * ncoord + c], h_ref[r * ncoord + c],
                                 1e-10, 1e-10, "contract_2body_deriv2");
                        st.check(h_got[r * ncoord + c], h_got[c * ncoord + r],
                                 1e-13, 1e-13, "deriv2 Hessian symmetry");
                    }
                    if (cut == 0.0) {
                        double row_sum[3]{0.0, 0.0, 0.0};
                        for (int b = 0; b < natoms; ++b) {
                            for (int ax = 0; ax < 3; ++ax) {
                                row_sum[ax] +=
                                    h_got[r * ncoord + static_cast<std::size_t>(3 * b + ax)];
                            }
                        }
                        for (int ax = 0; ax < 3; ++ax) {
                            st.check(row_sum[ax], 0.0, 1e-11, 1e-11,
                                     "deriv2 translational invariance");
                        }
                    }
                }
            }
        }

        // Range-partitioned sum check (`contract_2body_deriv2_range`)
        if (op_case == 0) {
            const std::size_t np = ev.num_bra_pairs();
            const std::size_t c1 = np / 3u;
            const std::size_t c2 = (2u * np) / 3u;
            std::vector<double> h_full(ncoord * ncoord, 0.0);
            std::vector<double> h_p0(ncoord * ncoord, 0.0);
            std::vector<double> h_p1(ncoord * ncoord, 0.0);
            std::vector<double> h_p2(ncoord * ncoord, 0.0);
            gpu::contract_2body_deriv2(ev, D_gen.data(), h_full.data(), gpu_ws, 1.0, 0.4, 1e-11);
            gpu::contract_2body_deriv2_range(
                ev, 0u, c1, D_gen.data(), h_p0.data(), gpu_ws, 1.0, 0.4, 1e-11);
            gpu::contract_2body_deriv2_range(
                ev, c1, c2, D_gen.data(), h_p1.data(), gpu_ws, 1.0, 0.4, 1e-11);
            gpu::contract_2body_deriv2_range(
                ev, c2, np, D_gen.data(), h_p2.data(), gpu_ws, 1.0, 0.4, 1e-11);
            for (std::size_t idx = 0; idx < ncoord * ncoord; ++idx) {
                st.check(h_p0[idx] + h_p1[idx] + h_p2[idx], h_full[idx],
                         1e-10, 1e-10, "deriv2 range sum");
            }
        }
    }

    // 2. High-L `(gg|gg)` + floating center (`atom = -1`) + FallbackPolicy test
    {
        const std::vector<Shell> g_shells{
            Shell{{0.72}, {{4, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.58}, {{4, true, {1.0}}}, {0.5, -0.4, 0.7}},
            Shell{{0.90}, {{1, false, {1.0}}}, {-0.6, 0.5, -0.3}},
        };
        const std::vector<int> g_atoms{0, 1, -1};
        const BasisContext g_ctx(g_shells, g_atoms);
        const std::size_t g_nbf = g_ctx.nbf();
        std::vector<double> g_D(g_nbf * g_nbf);
        for (std::size_t p = 0; p < g_nbf; ++p) {
            for (std::size_t q = 0; q < g_nbf; ++q) {
                g_D[p * g_nbf + q] = ud(rng);
            }
        }
        Evaluator g_ev(g_ctx, Operator::coulomb, 2, 0.0);
        std::vector<double> h_ref(36, 0.0), h_got(36, 0.0);
        contract_2body_deriv2(g_ev, g_D.data(), h_ref.data(), cpu_ws, 1.0, 0.35, 0.0);
        gpu::contract_2body_deriv2(g_ev, g_D.data(), h_got.data(), gpu_ws, 1.0, 0.35, 0.0);
        for (std::size_t idx = 0; idx < 36; ++idx) {
            st.check(h_got[idx], h_ref[idx], 1e-10, 1e-10, "deriv2 high-L (g) + floating center");
        }

        Evaluator yuk_ev(g_ctx, Operator::yukawa, 2, 0.0, 0.5);
        std::vector<double> h_yuk_ref(36, 0.0), h_yuk_got(36, 0.0);
        contract_2body_deriv2(yuk_ev, g_D.data(), h_yuk_ref.data(), cpu_ws);
        gpu::contract_2body_deriv2(yuk_ev, g_D.data(), h_yuk_got.data(), gpu_ws);
        for (std::size_t idx = 0; idx < 36; ++idx) {
            st.check(h_yuk_got[idx], h_yuk_ref[idx], 1e-10, 1e-10, "deriv2 native GPU yukawa");
        }
    }

    st.report("GPU contract_2body_deriv2 (s..g shells, RSH, sym/gen, floating)");
    if (st.failed > 0) ++g_failed;
}

void test_one_body_matrix_gpu()
{
    using namespace libaoint;

    libaoint_test::Stats st;
    std::mt19937 rng(202612174u);

    // Build `s..i` (`l = 0..6`) orbital basis mixing contracted Cartesian & spherical shells.
    std::vector<Shell> shells_si{
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 3)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true,  2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 3, false, 2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true,  1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 5, true,  1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, true,  1)),
    };
    const BasisContext ctx_si(shells_si);

    // Distinct ket basis (`bra != ket`) and `s..h` (`l = 0..5`) basis for `Operator::opVop`.
    std::vector<Shell> ket_shells{
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, false, 2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, true,  1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, true,  1)),
    };
    const BasisContext ket_ctx(ket_shells);

    std::vector<Shell> shells_sh(shells_si.begin(), shells_si.begin() + 6);  // l = 0..5
    const BasisContext ctx_sh(shells_sh);

    Workspace cpu_ws;
    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);

    auto check_eval_full_and_subblock = [&](const Evaluator& ev, const char* label) {
        const std::size_t ncomp = ev.nshellsets();
        const std::size_t n_bra = ev.bra_basis().nbf();
        const std::size_t n_ket = ev.ket_basis().nbf();
        std::vector<double> ref(ncomp * n_bra * n_ket, -9.0);
        std::vector<double> got(ncomp * n_bra * n_ket, -8.0);
        ev.compute_matrix(ref.data(), cpu_ws);
        gpu::compute_matrix(ev, got.data(), gpu_ws);
        for (std::size_t k = 0; k < ref.size(); ++k) {
            st.check(got[k], ref[k], 1e-12, 1e-12, label);
        }

        if (ev.bra_basis().nshells() >= 6 && ev.ket_basis().nshells() >= 6) {
            const int b0 = 1, b1 = 6;
            const int k0 = 2, k1 = ev.ket_basis().nshells();
            const std::size_t sb = ev.bra_basis().shell_range_nbf(b0, b1);
            const std::size_t sk = ev.ket_basis().shell_range_nbf(k0, k1);
            std::vector<double> bref(ncomp * sb * sk, -7.0);
            std::vector<double> bgot(ncomp * sb * sk, -6.0);
            ev.compute_matrix_block(b0, b1, k0, k1, bref.data(), cpu_ws);
            gpu::compute_matrix_block(ev, b0, b1, k0, k1, bgot.data(), gpu_ws);
            for (std::size_t k = 0; k < bref.size(); ++k) {
                st.check(bgot[k], bref[k], 1e-12, 1e-12, label);
            }
        }
    };

    // 1. Overlap & Kinetic (`s..i`, Standard/Gaussian SHG, standard/uniform Cartesian, bra != ket)
    {
        Evaluator ev_s(ctx_si, Operator::overlap, 0, 0.0);
        check_eval_full_and_subblock(ev_s, "1e overlap (s..i)");

        Evaluator ev_t(ctx_si, Operator::kinetic, 0, 0.0);
        ev_t.set(SHGShellOrdering_Gaussian);
        ev_t.set(CartesianShellNormalization::uniform);
        ev_t.prescale_by(1.25);
        check_eval_full_and_subblock(ev_t, "1e kinetic (s..i, Gaussian SHG, uniform Cart)");

        Evaluator ev_rect(ctx_si, ket_ctx, Operator::kinetic, 0, 0.0);
        check_eval_full_and_subblock(ev_rect, "1e kinetic rectangular (bra != ket)");
    }

    // 2. Cartesian & Spherical Multipoles (`emultipole1..3`, `sphemultipole`, `ncomp` up to 25)
    {
        const std::array<double, 3> orig{{0.25, -0.45, 0.70}};
        Evaluator ev_m1(ctx_si, Operator::emultipole1, 0, 0.0, orig);
        Evaluator ev_m2(ctx_si, Operator::emultipole2, 0, 0.0, orig);
        Evaluator ev_m3(ctx_si, Operator::emultipole3, 0, 0.0, orig);
        Evaluator ev_sm(ctx_si, Operator::sphemultipole, 0, 0.0, orig);
        ev_m2.set(CartesianShellNormalization::uniform);
        ev_sm.set(SHGShellOrdering_Gaussian);
        ev_sm.prescale_by(0.85);
        check_eval_full_and_subblock(ev_m1, "1e emultipole1 (ncomp=4)");
        check_eval_full_and_subblock(ev_m2, "1e emultipole2 (ncomp=10, uniform Cart)");
        check_eval_full_and_subblock(ev_m3, "1e emultipole3 (ncomp=20)");
        check_eval_full_and_subblock(ev_sm, "1e sphemultipole (ncomp=25, Gaussian SHG)");
    }

    // 3. Nuclear-attraction family (mixed bare point + finite Gaussian charges, plus 2,000-charge QM/MM)
    {
        const GaussianCharges mixed_charges{
            {6.0,  shells_si[0].O,          0.0},
            {8.0,  shells_si[2].O,          4.5},
            {1.0,  {{0.35, -0.60, 0.90}},   0.0},
            {-0.5, {{-0.80, 0.45, -0.30}}, 12.0},
        };
        Evaluator ev_nuc(ctx_si, Operator::nuclear, 0, 0.0, mixed_charges);
        Evaluator ev_erf(ctx_si, Operator::erf_nuclear, 0, 0.0,
                         std::make_tuple(0.55, mixed_charges));
        Evaluator ev_erfc(ctx_si, Operator::erfc_nuclear, 0, 0.0,
                          std::make_tuple(0.45, mixed_charges));
        Evaluator ev_erfx(ctx_si, Operator::erfx_nuclear, 0, 0.0,
                          std::make_tuple(std::array<double, 3>{{0.65, 0.85, 0.25}}, mixed_charges));
        ev_erfc.set(CartesianShellNormalization::uniform);
        ev_erfx.set(SHGShellOrdering_Gaussian);
        ev_erfx.prescale_by(1.15);

        check_eval_full_and_subblock(ev_nuc,  "1e nuclear (point + Gaussian charges)");
        check_eval_full_and_subblock(ev_erf,  "1e erf_nuclear (point + Gaussian charges)");
        check_eval_full_and_subblock(ev_erfc, "1e erfc_nuclear (uniform Cart)");
        check_eval_full_and_subblock(ev_erfx, "1e erfx_nuclear (Gaussian SHG)");

        // 2,000-charge QM/MM external charge cloud (exercises Tier-2 multi-warp charge reduction)
        std::uniform_real_distribution<double> u_pos(-4.0, 4.0);
        std::uniform_real_distribution<double> u_q(-0.8, 0.8);
        PointCharges qmmm_charges(2000);
        for (std::size_t c = 0; c < qmmm_charges.size(); ++c) {
            qmmm_charges[c] = {u_q(rng), {{u_pos(rng), u_pos(rng), u_pos(rng)}}};
        }
        Evaluator ev_qmmm(ctx_si, Operator::nuclear, 0, 0.0, qmmm_charges);
        check_eval_full_and_subblock(ev_qmmm, "1e nuclear (2000-charge QM/MM cloud)");
    }

    // 4. Relativistic 4-component `opVop` (`l = 0..5`, skew-symmetric components 1..3)
    {
        const GaussianCharges op_charges{
            {7.0, shells_sh[0].O,        0.0},
            {3.5, shells_sh[3].O,        5.2},
            {1.2, {{0.4, -0.5, 0.75}},   0.0},
        };
        Evaluator ev_opv(ctx_sh, Operator::opVop, 0, 0.0, op_charges);
        ev_opv.set(SHGShellOrdering_Gaussian);
        ev_opv.set(CartesianShellNormalization::uniform);
        ev_opv.prescale_by(0.90);
        check_eval_full_and_subblock(ev_opv, "1e opVop (s..h, ncomp=4, point + Gaussian charges)");
    }

    st.report("GPU 1-body compute_matrix* (all 11 operators, s..i, GaussianCharges, QM/MM)");
    if (st.failed > 0) ++g_failed;
}

void test_overlap_3c_gpu()
{
    using namespace libaoint;

    libaoint_test::Stats st;
    std::mt19937 rng(202612175u);
    Workspace cpu_ws;
    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);

    auto verify_ovlp3c_block = [&](const ThreeCenterOverlapEngine& eng,
                                   const BasisContext& c1, int b1, int e1,
                                   const BasisContext& c2, int b2, int e2,
                                   const BasisContext& c3, int b3, int e3,
                                   double tol, const char* label) {
        const std::size_t nsets = eng.nderiv_sets();
        const std::size_t n1 = c1.shell_range_nbf(b1, e1);
        const std::size_t n2 = c2.shell_range_nbf(b2, e2);
        const std::size_t n3 = c3.shell_range_nbf(b3, e3);
        const std::size_t vol = n1 * n2 * n3;
        std::vector<double> got(nsets * vol, -9.0);
        if (c1.same_shells(c2) && c1.same_shells(c3)) {
            gpu::compute_overlap_3c_block(eng, c1, b1, e1, b2, e2, b3, e3, got.data(), gpu_ws);
        } else {
            gpu::compute_overlap_3c_block(
                eng, c1, b1, e1, c2, b2, e2, c3, b3, e3, got.data(), gpu_ws);
        }

        const auto& off1 = c1.shell2bf();
        const auto& off2 = c2.shell2bf();
        const auto& off3 = c3.shell2bf();
        const std::size_t base1 = off1[static_cast<std::size_t>(b1)];
        const std::size_t base2 = off2[static_cast<std::size_t>(b2)];
        const std::size_t base3 = off3[static_cast<std::size_t>(b3)];

        std::vector<double> tile;
        for (int i = b1; i < e1; ++i) {
            const std::size_t sz1 = c1.shell_size(i);
            const std::size_t r1 = off1[static_cast<std::size_t>(i)] - base1;
            for (int j = b2; j < e2; ++j) {
                const std::size_t sz2 = c2.shell_size(j);
                const std::size_t r2 = off2[static_cast<std::size_t>(j)] - base2;
                for (int k = b3; k < e3; ++k) {
                    const std::size_t sz3 = c3.shell_size(k);
                    const std::size_t r3 = off3[static_cast<std::size_t>(k)] - base3;
                    const std::size_t tsz = sz1 * sz2 * sz3;
                    tile.assign(nsets * tsz, 0.0);
                    eng.compute(c1, i, c2, j, c3, k, tile.data(), cpu_ws);
                    for (std::size_t s = 0; s < nsets; ++s) {
                        for (std::size_t a = 0; a < sz1; ++a) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                for (std::size_t c = 0; c < sz3; ++c) {
                                    const double ref_v = tile[((s * sz1 + a) * sz2 + b) * sz3 + c];
                                    const double got_v =
                                        got[s * vol + ((r1 + a) * n2 + (r2 + b)) * n3 + (r3 + c)];
                                    st.check(got_v, ref_v, tol, tol, label);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    // Build shells up to `l = 7` (`k` shell) for `d0`, `l <= 6` for `d1`, `l <= 5` for `d2`.
    std::vector<Shell> sh_d0{
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 0, false, 3)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 1, false, 2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 2, true,  2)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 4, false, 1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 5, true,  1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 6, true,  1)),
        libaoint_test::make_libaoint_shell(libaoint_test::random_shell(rng, 7, true,  1)),
    };
    const BasisContext ctx_d0(sh_d0);
    const BasisContext ctx_d1(std::vector<Shell>(sh_d0.begin(), sh_d0.begin() + 6));  // l <= 6
    const BasisContext ctx_d2(std::vector<Shell>(sh_d0.begin(), sh_d0.begin() + 5));  // l <= 5

    // 1. `d0` (`nderiv_sets = 1`, `l <= 7`), single-basis overlapping slice + 3 distinct bases
    {
        ThreeCenterOverlapEngine eng0(7, 0);
        eng0.set(SHGShellOrdering_Gaussian).set(CartesianShellNormalization::uniform).prescale_by(1.2);
        verify_ovlp3c_block(eng0, ctx_d0, 0, 6, ctx_d0, 1, 7, ctx_d0, 0, 7,
                            1e-12, "overlap_3c d0 single-basis (s..k)");
        verify_ovlp3c_block(eng0, ctx_d1, 0, 6, ctx_d2, 0, 5, ctx_d0, 0, 7,
                            1e-12, "overlap_3c d0 3-distinct-bases");

        ThreeCenterOverlapEngine eng_low(3, 0);
        std::vector<double> dummy(ctx_d0.nbf(), 0.0);
        expect_throws<lmax_exceeded>(
            [&] { gpu::compute_overlap_3c_block(eng_low, ctx_d0, 0, 7, 0, 1, 0, 1, dummy.data(), gpu_ws); },
            "compute_overlap_3c_block throws lmax_exceeded when shell l > eng.max_l()");
    }

    // 2. `d1` (`nderiv_sets = 9`, `l <= 6`)
    {
        ThreeCenterOverlapEngine eng1(6, 1);
        eng1.set(SHGShellOrdering_Gaussian).prescale_by(0.85);
        verify_ovlp3c_block(eng1, ctx_d1, 0, 6, ctx_d2, 0, 5, ctx_d1, 1, 6,
                            1e-12, "overlap_3c d1 (nsets=9, s..i)");
    }

    // 3. `d2` (`nderiv_sets = 45`, `l <= 5`)
    {
        ThreeCenterOverlapEngine eng2(5, 2);
        eng2.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(1.15);
        verify_ovlp3c_block(eng2, ctx_d2, 0, 5, ctx_d2, 1, 5, ctx_d2, 0, 5,
                            1e-11, "overlap_3c d2 (nsets=45, s..h)");
    }

    st.report("GPU compute_overlap_3c_block (d0 l<=7, d1 l<=6, d2 l<=5)");
    if (st.failed > 0) ++g_failed;
}

void cpu_ref_contract_1body_deriv(
    const libaoint::Evaluator& ev,
    const double* D,
    const int* charge_atoms,
    double* out_buf)
{
    using namespace libaoint;
    const BasisContext& basis = ev.bra_basis();
    const int natoms = basis.natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
    const int deriv = ev.deriv_order();
    const std::size_t out_len = (deriv == 1) ? ncoords : (ncoords * ncoords);
    std::fill_n(out_buf, out_len, 0.0);

    const Operator op = ev.oper();
    const std::size_t ncomp =
        (op == Operator::emultipole1 || op == Operator::opVop) ? 4u
      : (op == Operator::emultipole2) ? 10u
      : (op == Operator::emultipole3) ? 20u
      : (op == Operator::sphemultipole) ? 25u : 1u;

    double f = 0.0, e = 0.0, w = 0.0;
    const GaussianCharge* qc = nullptr;
    std::size_t nqc = 0;
    const bool has_qc = ev.try_get_nuclear_params(f, e, w, qc, nqc);

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_stride = nbf * nbf;
    const auto& sh2bf = basis.shell2bf();
    Workspace cws(8192);
    std::vector<double> tile(ev.ncompact_shellsets() * ev.max_shellset_size(), 0.0);

    for (int i = 0; i < basis.nshells(); ++i) {
        const std::size_t ni = basis.shell_size(i);
        const std::size_t bf_i = sh2bf[static_cast<std::size_t>(i)];
        const int ai = basis.shell_atom(i);
        for (int j = 0; j < basis.nshells(); ++j) {
            const std::size_t nj = basis.shell_size(j);
            const std::size_t bf_j = sh2bf[static_cast<std::size_t>(j)];
            const int aj = basis.shell_atom(j);
            const std::size_t blk_sz = ni * nj;
            ev.compute1_compact(i, j, tile.data(), cws);

            auto dot_deriv = [&](std::size_t d_idx) -> double {
                double sum = 0.0;
                for (std::size_t m = 0; m < ncomp; ++m) {
                    const double* dm = D + m * mat_stride;
                    const double* sm = tile.data() + (d_idx * ncomp + m) * blk_sz;
                    for (std::size_t a = 0; a < ni; ++a) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            sum += dm[(bf_i + a) * nbf + (bf_j + b)] * sm[a * nj + b];
                        }
                    }
                }
                return sum;
            };

            if (deriv == 1) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (ai >= 0) out_buf[3 * ai + ax] += dot_deriv(static_cast<std::size_t>(ax));
                    if (aj >= 0) out_buf[3 * aj + ax] += dot_deriv(static_cast<std::size_t>(3 + ax));
                }
                if (has_qc) {
                    for (std::size_t c = 0; c < nqc; ++c) {
                        const int ac = charge_atoms ? charge_atoms[c] : static_cast<int>(c);
                        if (ac < 0) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            out_buf[3 * ac + ax] += dot_deriv(6u + 3u * c + static_cast<std::size_t>(ax));
                        }
                    }
                }
            } else {
                const int sh_atoms[2] = {ai, aj};
                std::size_t s = 0;
                for (int c1 = 0; c1 < 6; ++c1) {
                    const int a1 = sh_atoms[c1 / 3];
                    const int ax1 = c1 % 3;
                    for (int c2 = c1; c2 < 6; ++c2, ++s) {
                        const int a2 = sh_atoms[c2 / 3];
                        const int ax2 = c2 % 3;
                        if (a1 < 0 || a2 < 0) continue;
                        const double v = dot_deriv(s);
                        const std::size_t i1 = static_cast<std::size_t>(3 * a1 + ax1);
                        const std::size_t i2 = static_cast<std::size_t>(3 * a2 + ax2);
                        out_buf[i1 * ncoords + i2] += v;
                        if (c1 != c2) out_buf[i2 * ncoords + i1] += v;
                    }
                }
                if (has_qc) {
                    for (std::size_t c = 0; c < nqc; ++c) {
                        const int ac = charge_atoms ? charge_atoms[c] : static_cast<int>(c);
                        const std::size_t base = 21u + 24u * c;
                        if (ac >= 0) {
                            for (int x = 0; x < 3; ++x) {
                                for (int y = 0; y < 3; ++y) {
                                    if (ai >= 0) {
                                        const double v = dot_deriv(base + static_cast<std::size_t>(3 * x + y));
                                        const std::size_t r = static_cast<std::size_t>(3 * ai + x);
                                        const std::size_t col = static_cast<std::size_t>(3 * ac + y);
                                        out_buf[r * ncoords + col] += v;
                                        out_buf[col * ncoords + r] += v;
                                    }
                                    if (aj >= 0) {
                                        const double v = dot_deriv(base + 9u + static_cast<std::size_t>(3 * x + y));
                                        const std::size_t r = static_cast<std::size_t>(3 * aj + x);
                                        const std::size_t col = static_cast<std::size_t>(3 * ac + y);
                                        out_buf[r * ncoords + col] += v;
                                        out_buf[col * ncoords + r] += v;
                                    }
                                }
                            }
                            std::size_t uv = 0;
                            for (int x = 0; x < 3; ++x) {
                                for (int y = x; y < 3; ++y, ++uv) {
                                    const double v = dot_deriv(base + 18u + uv);
                                    const std::size_t r = static_cast<std::size_t>(3 * ac + x);
                                    const std::size_t col = static_cast<std::size_t>(3 * ac + y);
                                    out_buf[r * ncoords + col] += v;
                                    if (x != y) out_buf[col * ncoords + r] += v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_phase7_2c_and_1body_deriv_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    std::mt19937_64 rng(2026121707ULL);
    std::uniform_real_distribution<double> udist(-0.4, 0.4);
    gpu::Workspace gpu_ws(0);
    Workspace cpu_ws(8192);

    // 1. 2-centre DF `compute2c_block` (`d0..d2`) & `contract_2c_deriv{1,2}`
    {
        const std::vector<Shell> aux_sh = {
            Shell({1.5, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
            Shell({1.1},       {{1, false, {1.0}}},      {{0.8, -0.3, 0.4}}),
            Shell({0.95},      {{2, true,  {1.0}}},      {{-0.2, -0.5, 0.6}}),
            Shell({0.85},      {{3, true,  {1.0}}},      {{-0.5, 0.7, -0.2}}),
            Shell({0.65},      {{5, true,  {1.0}}},      {{0.4, 0.5, 0.9}}),
        };
        const std::vector<int> aux_atoms{0, 1, 2, 2, 0};
        const int nsh_aux = static_cast<int>(aux_sh.size());
        const BasisContext aux_ctx(aux_sh, aux_atoms);
        const std::size_t naux = aux_ctx.nbf();
        const std::size_t ncoords = static_cast<std::size_t>(3 * aux_ctx.natoms());
        const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};

        std::vector<double> D_aux(naux * naux);
        for (double& v : D_aux) v = udist(rng);

        for (int deriv = 1; deriv <= 2; ++deriv) {
            Evaluator ev(aux_ctx, aux_ctx, Operator::erfx_coulomb, deriv, 0.0, erfx_p, BraKet::xs_xs);
            ev.set(SHGShellOrdering_Gaussian).prescale_by(1.1);
            const std::size_t nsets = ev.nshellsets();
            std::vector<double> got_blk(nsets * naux * naux, 0.0);
            gpu::compute2c_block(ev, 0, nsh_aux, 0, nsh_aux, got_blk.data(), gpu_ws);

            std::vector<double> tile(ev.max_buffer_size(), 0.0);
            const auto& sh2bf = aux_ctx.shell2bf();
            for (int p = 0; p < nsh_aux; ++p) {
                const std::size_t np = aux_ctx.shell_size(p);
                const std::size_t bfp = sh2bf[static_cast<std::size_t>(p)];
                for (int q = 0; q < nsh_aux; ++q) {
                    const std::size_t nq = aux_ctx.shell_size(q);
                    const std::size_t bfq = sh2bf[static_cast<std::size_t>(q)];
                    (void)ev.compute2c(p, q, tile.data(), cpu_ws);
                    for (std::size_t s = 0; s < nsets; ++s) {
                        for (std::size_t a = 0; a < np; ++a) {
                            for (std::size_t b = 0; b < nq; ++b) {
                                st.check(
                                    got_blk[s * naux * naux + (bfp + a) * naux + (bfq + b)],
                                    tile[s * np * nq + a * nq + b],
                                    1e-12, 1e-12, "compute2c_block d1/d2 vs CPU compute2c");
                            }
                        }
                    }
                }
            }

            if (deriv == 1) {
                std::vector<double> g_gpu(ncoords, 0.0), g_ref(ncoords, 0.0);
                gpu::contract_2c_deriv1(ev, D_aux.data(), g_gpu.data(), gpu_ws);
                for (int p = 0; p < nsh_aux; ++p) {
                    const int ap = aux_ctx.shell_atom(p);
                    const std::size_t np = aux_ctx.shell_size(p), bfp = sh2bf[static_cast<std::size_t>(p)];
                    for (int q = 0; q < nsh_aux; ++q) {
                        const int aq = aux_ctx.shell_atom(q);
                        const std::size_t nq = aux_ctx.shell_size(q), bfq = sh2bf[static_cast<std::size_t>(q)];
                        for (std::size_t a = 0; a < np; ++a) {
                            for (std::size_t b = 0; b < nq; ++b) {
                                const double w = D_aux[(bfp + a) * naux + (bfq + b)];
                                for (int ax = 0; ax < 3; ++ax) {
                                    g_ref[static_cast<std::size_t>(3 * ap + ax)] +=
                                        w * got_blk[static_cast<std::size_t>(ax) * naux * naux + (bfp + a) * naux + (bfq + b)];
                                    g_ref[static_cast<std::size_t>(3 * aq + ax)] +=
                                        w * got_blk[static_cast<std::size_t>(3 + ax) * naux * naux + (bfp + a) * naux + (bfq + b)];
                                }
                            }
                        }
                    }
                }
                for (std::size_t k = 0; k < ncoords; ++k) {
                    st.check(g_gpu[k], g_ref[k], 1e-11, 1e-11, "contract_2c_deriv1 vs tensor ref");
                }
            } else {
                std::vector<double> h_gpu(ncoords * ncoords, 0.0), h_ref(ncoords * ncoords, 0.0);
                gpu::contract_2c_deriv2(ev, D_aux.data(), h_gpu.data(), gpu_ws);
                for (int p = 0; p < nsh_aux; ++p) {
                    const int ap = aux_ctx.shell_atom(p);
                    const std::size_t np = aux_ctx.shell_size(p), bfp = sh2bf[static_cast<std::size_t>(p)];
                    for (int q = 0; q < nsh_aux; ++q) {
                        const int aq = aux_ctx.shell_atom(q);
                        const std::size_t nq = aux_ctx.shell_size(q), bfq = sh2bf[static_cast<std::size_t>(q)];
                        const int atoms_pq[2] = {ap, aq};
                        for (std::size_t a = 0; a < np; ++a) {
                            for (std::size_t b = 0; b < nq; ++b) {
                                const double w = D_aux[(bfp + a) * naux + (bfq + b)];
                                std::size_t s = 0;
                                for (int c1 = 0; c1 < 6; ++c1) {
                                    for (int c2 = c1; c2 < 6; ++c2, ++s) {
                                        const std::size_t i1 = static_cast<std::size_t>(3 * atoms_pq[c1 / 3] + (c1 % 3));
                                        const std::size_t i2 = static_cast<std::size_t>(3 * atoms_pq[c2 / 3] + (c2 % 3));
                                        const double val = w * got_blk[s * naux * naux + (bfp + a) * naux + (bfq + b)];
                                        h_ref[i1 * ncoords + i2] += val;
                                        if (c1 != c2) h_ref[i2 * ncoords + i1] += val;
                                    }
                                }
                            }
                        }
                    }
                }
                for (std::size_t k = 0; k < ncoords * ncoords; ++k) {
                    st.check(h_gpu[k], h_ref[k], 1e-10, 1e-10, "contract_2c_deriv2 vs tensor ref");
                }
            }
        }
    }

    // 2. 1-electron `contract_1body_deriv1` and `contract_1body_deriv2` across operators
    {
        const std::vector<Shell> obs_sh = {
            Shell({1.8, 0.5}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
            Shell({0.95},     {{1, false, {1.0}}},      {{0.7, -0.3, 0.4}}),
            Shell({0.75},     {{3, true,  {1.0}}},      {{-0.4, 0.6, -0.2}}),
        };
        const std::vector<int> obs_atoms{0, 1, 2};
        const BasisContext obs_ctx(obs_sh, obs_atoms);
        const std::size_t nbf = obs_ctx.nbf();
        const std::size_t ncoords = 9;
        const GaussianCharges qm_mm_charges{
            {6.0, {{0.0, 0.0, 0.0}}, 0.0},       // bare nuclear charge at atom 0 (coincident with s-shell 0!)
            {1.5, {{0.7, -0.3, 0.4}}, 3.2},      // finite Gaussian nuclear charge at atom 1
            {-0.4, {{2.1, -1.3, 0.8}}, 0.0},     // external QM/MM point charge (-1)
        };
        const int charge_atoms[3] = {0, 1, -1};
        const std::array<double, 3> mp_orig{{0.15, -0.25, 0.35}};

        std::vector<double> D_big(25 * nbf * nbf);
        for (double& v : D_big) v = udist(rng);

        const std::array<Operator, 6> ops{{
            Operator::overlap,
            Operator::kinetic,
            Operator::nuclear,
            Operator::erfx_nuclear,
            Operator::sphemultipole,
            Operator::opVop,
        }};

        for (int deriv = 1; deriv <= 2; ++deriv) {
            for (const Operator op : ops) {
                Evaluator ev(obs_ctx, op, deriv, 0.0);
                ev.set(SHGShellOrdering_Gaussian).prescale_by(0.95);
                const int* ca_ptr = nullptr;
                if (op == Operator::nuclear || op == Operator::opVop) {
                    ev.set_params(qm_mm_charges);
                    ca_ptr = charge_atoms;
                } else if (op == Operator::erfx_nuclear) {
                    ev.set_params(std::make_tuple(std::array<double, 3>{{0.5, 0.8, 0.3}}, qm_mm_charges));
                    ca_ptr = charge_atoms;
                } else if (op == Operator::sphemultipole) {
                    ev.set_params(mp_orig);
                }

                const std::size_t out_len = (deriv == 1) ? ncoords : (ncoords * ncoords);
                std::vector<double> got(out_len, 0.0), ref(out_len, 0.0);
                if (deriv == 1) {
                    gpu::contract_1body_deriv1(ev, D_big.data(), got.data(), gpu_ws, ca_ptr);
                } else {
                    gpu::contract_1body_deriv2(ev, D_big.data(), got.data(), gpu_ws, ca_ptr);
                }
                cpu_ref_contract_1body_deriv(ev, D_big.data(), ca_ptr, ref.data());
                for (std::size_t k = 0; k < out_len; ++k) {
                    const double tol = (deriv == 1) ? 1e-11 : 1e-10;
                    st.check(got[k], ref[k], tol, tol,
                             "contract_1body_deriv1/2 vs CPU compute1_compact");
                }
            }
        }
    }

    st.report("GPU Phase 7: 2c DF d1/d2 block & contraction + 1-electron d1/d2 contractions");
    if (st.failed > 0) ++g_failed;
}

void test_phase8_3c_df_contractions_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(16384);
    std::mt19937_64 rng(808);
    std::uniform_real_distribution<double> udist(-0.35, 0.35);

    // OBS shells on atoms {0, 0, 1, -1} (natoms = 2) and AUX shells on atoms {0, 1, 2}
    // (natoms = 3 > obs.natoms(), exercising unified `max(obs.natoms(), aux.natoms())`!)
    const std::vector<Shell> obs_sh = {
        Shell({1.9, 0.55}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.05},      {{1, false, {1.0}}},      {{0.0, 0.0, 0.0}}),
        Shell({0.85},      {{2, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.70},      {{4, false, {1.0}}},      {{-0.5, 0.6, -0.2}}),
    };
    const std::vector<int> obs_atoms{0, 0, 1, -1};
    const BasisContext obs_ctx(obs_sh, obs_atoms);

    const std::vector<Shell> aux_sh = {
        Shell({1.5, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({0.95},      {{3, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.72},      {{5, true,  {1.0}}},      {{-0.3, -0.5, 0.8}}),
    };
    const std::vector<int> aux_atoms{0, 1, 2};
    const BasisContext aux_ctx(aux_sh, aux_atoms);

    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t naux = aux_ctx.nbf();
    const int natoms = std::max(obs_ctx.natoms(), aux_ctx.natoms());
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);

    std::vector<double> D(nbf * nbf);
    std::vector<double> c_aux(naux);
    for (double& v : D) v = udist(rng);
    for (double& v : c_aux) v = udist(rng);
    const ShellBlockNorms dnorms = compute_shell_block_norms(obs_ctx, D.data());
    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};
    const SchwarzBounds sb(
        obs_ctx, aux_ctx, Operator::erfx_coulomb, 2, erfx_p,
        CartesianShellNormalization::uniform, SHGShellOrdering_Gaussian);

    for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
        const bool is_xs_xx = (bk == BraKet::xs_xx);
        const BasisContext& bra = is_xs_xx ? aux_ctx : obs_ctx;
        const BasisContext& ket = is_xs_xx ? obs_ctx : aux_ctx;

        // 1. d0: `contract_3c_to_aux` & `contract_3c_from_aux`
        {
            Evaluator ev0(bra, ket, Operator::erfx_coulomb, 0, 0.0, erfx_p, bk);
            ev0.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .set_schwarz_bounds(&sb)
               .prescale_by(1.12);

            std::vector<double> v_got(naux, 0.0), v_ref(naux, 0.0);
            std::vector<double> j_got(nbf * nbf, 0.0), j_ref(nbf * nbf, 0.0);
            gpu::contract_3c_to_aux(ev0, D.data(), v_got.data(), gpu_ws, 0.0, &dnorms);
            gpu::contract_3c_from_aux(ev0, c_aux.data(), j_got.data(), gpu_ws, 0.0);

            std::vector<double> blk(naux * nbf * nbf, 0.0);
            ev0.compute3c_block(
                0, bra.nshells(),
                0, is_xs_xx ? obs_ctx.nshells() : obs_ctx.nshells(),
                0, ket.nshells(),
                blk.data(), cpu_ws, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    for (std::size_t nu = 0; nu < nbf; ++nu) {
                        const double val = is_xs_xx
                            ? blk[(p * nbf + mu) * nbf + nu]
                            : blk[(mu * nbf + nu) * naux + p];
                        v_ref[p] += val * D[mu * nbf + nu];
                        j_ref[mu * nbf + nu] += c_aux[p] * val;
                    }
                }
            }
            for (std::size_t p = 0; p < naux; ++p) {
                st.check(v_got[p], v_ref[p], 1e-12, 1e-11, "contract_3c_to_aux vs CPU");
            }
            for (std::size_t k = 0; k < nbf * nbf; ++k) {
                st.check(j_got[k], j_ref[k], 1e-12, 1e-11, "contract_3c_from_aux vs CPU");
            }
        }

        // 2. d1 & d2: `contract_3c_deriv1` & `contract_3c_deriv2`
        for (int deriv = 1; deriv <= 2; ++deriv) {
            Evaluator evd(bra, ket, Operator::erfx_coulomb, deriv, 0.0, erfx_p, bk);
            evd.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .set_schwarz_bounds(&sb)
               .prescale_by(1.12);

            const std::size_t out_len = (deriv == 1) ? ncoords : (ncoords * ncoords);
            std::vector<double> got(out_len, 0.0), ref(out_len, 0.0);
            if (deriv == 1) {
                gpu::contract_3c_deriv1(
                    evd, c_aux.data(), D.data(), got.data(), gpu_ws, 0.0, &dnorms);
            } else {
                gpu::contract_3c_deriv2(
                    evd, c_aux.data(), D.data(), got.data(), gpu_ws, 0.0, &dnorms);
            }

            std::vector<double> tile(evd.max_buffer_size(), 0.0);
            const auto& aux_sh2bf = aux_ctx.shell2bf();
            const auto& obs_sh2bf = obs_ctx.shell2bf();
            const std::size_t nsets = evd.nshellsets();
            for (int p = 0; p < aux_ctx.nshells(); ++p) {
                const int ap = aux_ctx.shell_atom(p);
                const std::size_t sz_p = aux_ctx.shell_size(p);
                const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                for (int i = 0; i < obs_ctx.nshells(); ++i) {
                    const int ai = obs_ctx.shell_atom(i);
                    const std::size_t sz_i = obs_ctx.shell_size(i);
                    const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
                    for (int j = 0; j < obs_ctx.nshells(); ++j) {
                        const int aj = obs_ctx.shell_atom(j);
                        const std::size_t sz_j = obs_ctx.shell_size(j);
                        const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                        const bool ok = is_xs_xx
                            ? evd.compute3c(p, i, j, tile.data(), cpu_ws, 0.0)
                            : evd.compute3c(i, j, p, tile.data(), cpu_ws, 0.0);
                        if (!ok) continue;
                        const std::size_t blk_sz = sz_p * sz_i * sz_j;
                        double dot[45]{};
                        for (std::size_t a = 0; a < sz_p; ++a) {
                            for (std::size_t b = 0; b < sz_i; ++b) {
                                for (std::size_t c = 0; c < sz_j; ++c) {
                                    const double w =
                                        c_aux[bf_p + a] * D[(bf_i + b) * nbf + (bf_j + c)];
                                    const std::size_t elem = is_xs_xx
                                        ? ((a * sz_i + b) * sz_j + c)
                                        : ((b * sz_j + c) * sz_p + a);
                                    for (std::size_t s = 0; s < nsets; ++s) {
                                        dot[s] += w * tile[s * blk_sz + elem];
                                    }
                                }
                            }
                        }
                        const int slot_atoms[3] = {
                            is_xs_xx ? ap : ai,
                            is_xs_xx ? ai : aj,
                            is_xs_xx ? aj : ap,
                        };
                        if (deriv == 1) {
                            for (int slot = 0; slot < 3; ++slot) {
                                if (slot_atoms[slot] < 0) continue;
                                for (int ax = 0; ax < 3; ++ax) {
                                    ref[static_cast<std::size_t>(3 * slot_atoms[slot] + ax)] +=
                                        dot[3 * slot + ax];
                                }
                            }
                        } else {
                            int s = 0;
                            for (int c1 = 0; c1 < 9; ++c1) {
                                for (int c2 = c1; c2 < 9; ++c2, ++s) {
                                    if (slot_atoms[c1 / 3] < 0 || slot_atoms[c2 / 3] < 0) continue;
                                    const std::size_t i1 =
                                        static_cast<std::size_t>(3 * slot_atoms[c1 / 3] + (c1 % 3));
                                    const std::size_t i2 =
                                        static_cast<std::size_t>(3 * slot_atoms[c2 / 3] + (c2 % 3));
                                    ref[i1 * ncoords + i2] += dot[s];
                                    if (c1 != c2) ref[i2 * ncoords + i1] += dot[s];
                                }
                            }
                        }
                    }
                }
            }
            const double tol = (deriv == 1) ? 1e-11 : 1e-10;
            for (std::size_t k = 0; k < out_len; ++k) {
                st.check(got[k], ref[k], tol, tol, "contract_3c_deriv1/2 vs CPU compute3c");
            }
        }
    }

    // 3. Non-Coulomb (`cgtg`) FallbackPolicy test on 3c contractions
    {
        const ContractedGaussianGeminal gem{{0.8, 1.0}};
        Evaluator ev_nc0(aux_ctx, obs_ctx, Operator::cgtg, 0, 0.0, gem, BraKet::xs_xx);
        Evaluator ev_nc1(aux_ctx, obs_ctx, Operator::cgtg, 1, 0.0, gem, BraKet::xs_xx);
        std::vector<double> v_out(naux, 0.0), g_out(ncoords, 0.0);
        std::vector<double> v_ref(naux, 0.0), g_ref(ncoords, 0.0);
        gpu::contract_3c_to_aux(ev_nc0, D.data(), v_out.data(), gpu_ws);
        gpu::contract_3c_deriv1(ev_nc1, c_aux.data(), D.data(), g_out.data(), gpu_ws);

        gpu::Workspace fb_ws(0, gpu::FallbackPolicy::cpu_fallback);
        gpu::contract_3c_to_aux(ev_nc0, D.data(), v_ref.data(), fb_ws);
        gpu::contract_3c_deriv1(ev_nc1, c_aux.data(), D.data(), g_ref.data(), fb_ws);
        for (std::size_t p = 0; p < naux; ++p) {
            st.check(v_out[p], v_ref[p], 1e-12, 1e-12, "native 3c cgtg to_aux");
        }
        for (std::size_t x = 0; x < ncoords; ++x) {
            st.check(g_out[x], g_ref[x], 1e-12, 1e-12, "native 3c cgtg deriv1");
        }
    }

    st.report("GPU Phase 8: 3c DF direct RI-J (to_aux / from_aux) & d1/d2 contractions");
    if (st.failed > 0) ++g_failed;
}

void test_phase9_batch_fock_and_uhf_deriv_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    const std::vector<Shell> shells{
        Shell({1.7, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.7, -0.3, 0.4}}),
        Shell({0.85}, {{2, true, {1.0}}}, {{-0.5, 0.6, -0.2}}),
        Shell({0.65}, {{3, true, {1.0}}}, {{0.3, 0.8, -0.7}}),
    };
    const std::vector<int> sh_atoms{0, 1, 2, 1};
    const BasisContext ctx(shells, sh_atoms);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = nbf * nbf;
    const int natoms = ctx.natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
    const std::size_t nhess = ncoords * ncoords;

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws;
    cpu_ws.reserve(8192);

    // 1. Multi-density batch Fock (`ndens = 4` mixed symmetric/general/zero + `ndens = 18` chunked)
    {
        const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};
        Evaluator ev0(ctx, Operator::erfx_coulomb, 0, 0.0, erfx_p);
        ev0.prescale_by(1.15);

        constexpr std::size_t kNdens = 4;
        std::vector<double> D_batch(kNdens * mat_elems, 0.0);
        for (std::size_t p = 0; p < nbf; ++p) {
            for (std::size_t q = 0; q < nbf; ++q) {
                // m = 0: exact symmetric
                const double s0 = 0.16 * std::cos(0.7 * static_cast<double>(p + q + 1));
                D_batch[0 * mat_elems + p * nbf + q] = s0;
                // m = 1: non-symmetric response density
                D_batch[1 * mat_elems + p * nbf + q] =
                    0.13 * std::sin(0.9 * static_cast<double>(p + 1) -
                                    0.4 * static_cast<double>(q + 2));
                // m = 2: all-zero density
                D_batch[2 * mat_elems + p * nbf + q] = 0.0;
                // m = 3: exact symmetric
                const double s3 =
                    0.11 * std::sin(0.5 * static_cast<double>((p + 1) * (q + 1)));
                D_batch[3 * mat_elems + p * nbf + q] = s3;
            }
        }

        const ShellBlockNorms env =
            gpu::compute_batch_shell_block_norms(ctx, kNdens, D_batch.data());
        expect(env.nshells == ctx.nshells() && env.nbf == nbf,
               "compute_batch_shell_block_norms dimensions");

        std::vector<double> J_gpu(kNdens * mat_elems, -1.0);
        std::vector<double> K_gpu(kNdens * mat_elems, -1.0);
        gpu::contract_fock_batch(
            ev0, kNdens, D_batch.data(), J_gpu.data(), K_gpu.data(),
            gpu_ws, 0.0, &env);

        std::vector<double> J_only(kNdens * mat_elems, -1.0);
        std::vector<double> K_only(kNdens * mat_elems, -1.0);
        gpu::contract_fock_batch(
            ev0, kNdens, D_batch.data(), J_only.data(), nullptr, gpu_ws, 0.0);
        gpu::contract_fock_batch(
            ev0, kNdens, D_batch.data(), nullptr, K_only.data(), gpu_ws, 0.0);

        // Range additivity `[0, split) + [split, npairs)`
        const std::size_t npairs = ev0.num_bra_pairs();
        const std::size_t split = npairs / 2u;
        std::vector<double> J_r0(kNdens * mat_elems), K_r0(kNdens * mat_elems);
        std::vector<double> J_r1(kNdens * mat_elems), K_r1(kNdens * mat_elems);
        gpu::contract_fock_batch_range(
            ev0, 0u, split, kNdens, D_batch.data(),
            J_r0.data(), K_r0.data(), gpu_ws, 0.0, &env);
        gpu::contract_fock_batch_range(
            ev0, split, npairs, kNdens, D_batch.data(),
            J_r1.data(), K_r1.data(), gpu_ws, 0.0, &env);

        for (std::size_t m = 0; m < kNdens; ++m) {
            std::vector<double> J_ref(mat_elems, 0.0), K_ref(mat_elems, 0.0);
            contract_fock(
                ev0, D_batch.data() + m * mat_elems,
                J_ref.data(), K_ref.data(), cpu_ws, 0.0);
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                const std::size_t bidx = m * mat_elems + idx;
                st.check(J_gpu[bidx], J_ref[idx], 1e-12, 1e-12, "contract_fock_batch J vs CPU");
                st.check(K_gpu[bidx], K_ref[idx], 1e-12, 1e-12, "contract_fock_batch K vs CPU");
                st.check(J_only[bidx], J_ref[idx], 1e-12, 1e-12, "contract_fock_batch J-only");
                st.check(K_only[bidx], K_ref[idx], 1e-12, 1e-12, "contract_fock_batch K-only");
                st.check(J_r0[bidx] + J_r1[bidx], J_ref[idx], 1e-12, 1e-12,
                         "contract_fock_batch_range J additivity");
                st.check(K_r0[bidx] + K_r1[bidx], K_ref[idx], 1e-12, 1e-12,
                         "contract_fock_batch_range K additivity");
            }
        }

        // Chunk-crossing batch (`ndens = 18 > 16`) and `ndens = 0` no-op
        gpu::contract_fock_batch(ev0, 0u, nullptr, nullptr, nullptr, gpu_ws, 0.0);
        constexpr std::size_t kBigBatch = 18;
        std::vector<double> D_big(kBigBatch * mat_elems, 0.0);
        for (std::size_t m = 0; m < kBigBatch; ++m) {
            const double scale = 0.25 + 0.05 * static_cast<double>(m);
            const double* src = D_batch.data() + (m % 2u) * mat_elems;
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                D_big[m * mat_elems + idx] = scale * src[idx];
            }
        }
        std::vector<double> J_big(kBigBatch * mat_elems, 0.0);
        std::vector<double> K_big(kBigBatch * mat_elems, 0.0);
        gpu::contract_fock_batch(
            ev0, kBigBatch, D_big.data(), J_big.data(), K_big.data(), gpu_ws, 0.0);
        for (std::size_t m = 0; m < kBigBatch; ++m) {
            const double scale = 0.25 + 0.05 * static_cast<double>(m);
            const std::size_t base = (m % 2u) * mat_elems;
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                st.check(J_big[m * mat_elems + idx], scale * J_gpu[base + idx],
                         1e-12, 1e-12, "contract_fock_batch ndens=18 chunked J");
                st.check(K_big[m * mat_elems + idx], scale * K_gpu[base + idx],
                         1e-12, 1e-12, "contract_fock_batch ndens=18 chunked K");
            }
        }
    }

    // 2. Single-pass open-shell UHF `d1` and `d2` nuclear derivative contractions
    {
        std::vector<double> Da(mat_elems, 0.0), Db(mat_elems, 0.0), Dtot(mat_elems, 0.0);
        std::vector<double> Da_gen(mat_elems, 0.0), Db_gen(mat_elems, 0.0), Dtot_gen(mat_elems, 0.0);
        for (std::size_t p = 0; p < nbf; ++p) {
            for (std::size_t q = 0; q < nbf; ++q) {
                Da[p * nbf + q] = 0.14 * std::cos(0.6 * static_cast<double>(p + q + 1));
                Db[p * nbf + q] = 0.09 * std::sin(0.5 * static_cast<double>((p + 1) * (q + 1)));
                Dtot[p * nbf + q] = Da[p * nbf + q] + Db[p * nbf + q];

                Da_gen[p * nbf + q] =
                    0.12 * std::sin(0.8 * static_cast<double>(p + 1) - 0.3 * static_cast<double>(q + 2));
                Db_gen[p * nbf + q] =
                    0.10 * std::cos(0.5 * static_cast<double>(p + 2) + 0.7 * static_cast<double>(q + 1));
                Dtot_gen[p * nbf + q] = Da_gen[p * nbf + q] + Db_gen[p * nbf + q];
            }
        }

        const ShellBlockNorms dna = compute_shell_block_norms(ctx, Da.data());
        const ShellBlockNorms dnb = compute_shell_block_norms(ctx, Db.data());

        // 2a. UHF d1 (symmetric + general + closed-shell RHF limit + range additivity)
        {
            const std::array<double, 3> erfx_p{{0.50, 0.80, 0.25}};
            Evaluator ev1(ctx, Operator::erfx_coulomb, 1, 0.0, erfx_p);
            ev1.prescale_by(1.10);

            const double js = 1.15, ks = 0.85;
            std::vector<double> g_gpu(ncoords, 0.0);
            gpu::contract_2body_deriv1_uhf(
                ev1, Da.data(), Db.data(), g_gpu.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);

            std::vector<double> g_j(ncoords, 0.0), g_ka(ncoords, 0.0), g_kb(ncoords, 0.0);
            contract_2body_deriv1(ev1, Dtot.data(), g_j.data(), cpu_ws, js, 0.0, 0.0);
            contract_2body_deriv1(ev1, Da.data(), g_ka.data(), cpu_ws, 0.0, ks, 0.0);
            contract_2body_deriv1(ev1, Db.data(), g_kb.data(), cpu_ws, 0.0, ks, 0.0);

            const std::size_t npairs = ev1.num_bra_pairs();
            const std::size_t split = npairs / 2u;
            std::vector<double> g_r0(ncoords, 0.0), g_r1(ncoords, 0.0);
            gpu::contract_2body_deriv1_uhf_range(
                ev1, 0u, split, Da.data(), Db.data(), g_r0.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);
            gpu::contract_2body_deriv1_uhf_range(
                ev1, split, npairs, Da.data(), Db.data(), g_r1.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);

            double sum_axis[3]{0.0, 0.0, 0.0};
            for (std::size_t c = 0; c < ncoords; ++c) {
                const double ref = g_j[c] + g_ka[c] + g_kb[c];
                st.check(g_gpu[c], ref, 1e-11, 1e-11, "contract_2body_deriv1_uhf sym vs 3-pass CPU");
                st.check(g_r0[c] + g_r1[c], ref, 1e-11, 1e-11,
                         "contract_2body_deriv1_uhf_range additivity");
                sum_axis[c % 3u] += g_gpu[c];
            }
            for (int ax = 0; ax < 3; ++ax) {
                st.check(sum_axis[ax], 0.0, 1e-11, 1e-11, "UHF d1 translational invariance");
            }

            // General (non-symmetric) spin densities
            std::vector<double> g_gen_gpu(ncoords, 0.0);
            gpu::contract_2body_deriv1_uhf(
                ev1, Da_gen.data(), Db_gen.data(), g_gen_gpu.data(), gpu_ws, js, ks, 0.0);
            contract_2body_deriv1(ev1, Dtot_gen.data(), g_j.data(), cpu_ws, js, 0.0, 0.0);
            contract_2body_deriv1(ev1, Da_gen.data(), g_ka.data(), cpu_ws, 0.0, ks, 0.0);
            contract_2body_deriv1(ev1, Db_gen.data(), g_kb.data(), cpu_ws, 0.0, ks, 0.0);
            for (std::size_t c = 0; c < ncoords; ++c) {
                st.check(g_gen_gpu[c], g_j[c] + g_ka[c] + g_kb[c],
                         1e-11, 1e-11, "contract_2body_deriv1_uhf non-sym vs 3-pass CPU");
            }

            // Closed-shell RHF limit: `Da = Db = 0.5 * Dtot` (with aliased pointer)
            std::vector<double> D_half(mat_elems, 0.0);
            for (std::size_t p = 0; p < mat_elems; ++p) D_half[p] = 0.5 * Dtot[p];
            std::vector<double> g_uhf_rhf(ncoords, 0.0), g_rhf_ref(ncoords, 0.0);
            gpu::contract_2body_deriv1_uhf(
                ev1, D_half.data(), D_half.data(), g_uhf_rhf.data(), gpu_ws);
            contract_2body_deriv1(ev1, Dtot.data(), g_rhf_ref.data(), cpu_ws, 1.0, 0.5, 0.0);
            for (std::size_t c = 0; c < ncoords; ++c) {
                st.check(g_uhf_rhf[c], g_rhf_ref[c], 1e-11, 1e-11,
                         "contract_2body_deriv1_uhf closed-shell RHF limit");
            }
        }

        // 2b. UHF d2 (symmetric + general + closed-shell RHF limit + range additivity)
        {
            const std::array<double, 3> erfx_p{{0.50, 0.80, 0.25}};
            Evaluator ev2(ctx, Operator::erfx_coulomb, 2, 0.0, erfx_p);
            ev2.prescale_by(1.10);

            const double js = 1.15, ks = 0.85;
            std::vector<double> h_gpu(nhess, 0.0);
            gpu::contract_2body_deriv2_uhf(
                ev2, Da.data(), Db.data(), h_gpu.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);

            std::vector<double> h_j(nhess, 0.0), h_ka(nhess, 0.0), h_kb(nhess, 0.0);
            contract_2body_deriv2(ev2, Dtot.data(), h_j.data(), cpu_ws, js, 0.0, 0.0);
            contract_2body_deriv2(ev2, Da.data(), h_ka.data(), cpu_ws, 0.0, ks, 0.0);
            contract_2body_deriv2(ev2, Db.data(), h_kb.data(), cpu_ws, 0.0, ks, 0.0);

            const std::size_t npairs = ev2.num_bra_pairs();
            const std::size_t split = npairs / 2u;
            std::vector<double> h_r0(nhess, 0.0), h_r1(nhess, 0.0);
            gpu::contract_2body_deriv2_uhf_range(
                ev2, 0u, split, Da.data(), Db.data(), h_r0.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);
            gpu::contract_2body_deriv2_uhf_range(
                ev2, split, npairs, Da.data(), Db.data(), h_r1.data(), gpu_ws,
                js, ks, 0.0, &dna, &dnb);

            for (std::size_t idx = 0; idx < nhess; ++idx) {
                const double ref = h_j[idx] + h_ka[idx] + h_kb[idx];
                st.check(h_gpu[idx], ref, 1e-10, 1e-10,
                         "contract_2body_deriv2_uhf sym vs 3-pass CPU");
                st.check(h_r0[idx] + h_r1[idx], ref, 1e-10, 1e-10,
                         "contract_2body_deriv2_uhf_range additivity");
            }

            std::vector<double> h_gen_gpu(nhess, 0.0);
            gpu::contract_2body_deriv2_uhf(
                ev2, Da_gen.data(), Db_gen.data(), h_gen_gpu.data(), gpu_ws, js, ks, 0.0);
            contract_2body_deriv2(ev2, Dtot_gen.data(), h_j.data(), cpu_ws, js, 0.0, 0.0);
            contract_2body_deriv2(ev2, Da_gen.data(), h_ka.data(), cpu_ws, 0.0, ks, 0.0);
            contract_2body_deriv2(ev2, Db_gen.data(), h_kb.data(), cpu_ws, 0.0, ks, 0.0);
            for (std::size_t idx = 0; idx < nhess; ++idx) {
                st.check(h_gen_gpu[idx], h_j[idx] + h_ka[idx] + h_kb[idx],
                         1e-10, 1e-10, "contract_2body_deriv2_uhf non-sym vs 3-pass CPU");
            }
        }

        // 3. Non-Coulomb (`Operator::cgtg`) FallbackPolicy::error vs cpu_fallback
        {
            const ContractedGaussianGeminal gem{{0.75, 1.0}};
            Evaluator ev_nc0(ctx, Operator::cgtg, 0, 0.0, gem);
            Evaluator ev_nc1(ctx, Operator::cgtg, 1, 0.0, gem);
            Evaluator ev_nc2(ctx, Operator::cgtg, 2, 0.0, gem);

            std::vector<double> D2(2 * mat_elems, 0.0);
            std::copy(Da.begin(), Da.end(), D2.begin());
            std::copy(Db.begin(), Db.end(), D2.begin() + static_cast<std::ptrdiff_t>(mat_elems));
            std::vector<double> J2(2 * mat_elems, 0.0), K2(2 * mat_elems, 0.0);
            std::vector<double> g_fb(ncoords, 0.0), h_fb(nhess, 0.0);

            gpu::contract_fock_batch(ev_nc0, 2, D2.data(), J2.data(), K2.data(), gpu_ws);
            gpu::contract_2body_deriv1_uhf(ev_nc1, Da.data(), Db.data(), g_fb.data(), gpu_ws);
            gpu::contract_2body_deriv2_uhf(ev_nc2, Da.data(), Db.data(), h_fb.data(), gpu_ws);

            std::vector<double> g_j(ncoords), g_ka(ncoords), g_kb(ncoords);
            contract_2body_deriv1(ev_nc1, Dtot.data(), g_j.data(), cpu_ws, 1.0, 0.0, 0.0);
            contract_2body_deriv1(ev_nc1, Da.data(), g_ka.data(), cpu_ws, 0.0, 1.0, 0.0);
            contract_2body_deriv1(ev_nc1, Db.data(), g_kb.data(), cpu_ws, 0.0, 1.0, 0.0);
            for (std::size_t c = 0; c < ncoords; ++c) {
                st.check(g_fb[c], g_j[c] + g_ka[c] + g_kb[c], 1e-12, 1e-12,
                         "contract_2body_deriv1_uhf native GPU cgtg matches 3-pass CPU");
            }
        }
    }

    st.report("GPU Phase 9: multi-density batch 4c Fock & open-shell UHF d1/d2 contractions");
    if (st.failed > 0) ++g_failed;
}

void test_phase10_grid_potential_contractions_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    // Multi-center basis with shared atom 0, floating center -1, spherical + Cartesian up to l=4
    const std::vector<Shell> shells{
        Shell({1.8, 0.50}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),   // s on atom 0
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),   // p on atom 0 (shared!)
        Shell({0.85},      {{2, true,  {1.0}}},        {{0.7, -0.3, 0.4}}),  // d(pure) on atom 1
        Shell({0.72},      {{3, true,  {1.0}}},        {{-0.5, 0.6, -0.2}}), // f(pure) on floating -1
        Shell({0.64},      {{4, false, {1.0}}},        {{0.4, 0.8, -0.6}}),  // g(cart) on atom 2
    };
    const std::vector<int> sh_atoms{0, 0, 1, -1, 2};
    const BasisContext ctx(shells, sh_atoms);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = nbf * nbf;
    const int natoms = ctx.natoms();
    const std::size_t ncoords_atoms = static_cast<std::size_t>(3 * natoms);
    const std::size_t nhess_atoms = ncoords_atoms * ncoords_atoms;

    constexpr std::size_t kNGrids = 19;
    std::vector<std::array<double, 3>> grids(kNGrids);
    std::vector<double> weights(kNGrids);
    for (std::size_t g = 0; g < kNGrids; ++g) {
        const double t = 0.35 * static_cast<double>(g + 1);
        grids[g] = {{
            1.25 * std::cos(t) + 0.15,
            -1.10 * std::sin(0.8 * t) + 0.25,
            0.95 * std::cos(1.3 * t - 0.4) - 0.10,
        }};
        weights[g] = 0.45 * std::sin(1.1 * t + 0.2);
    }

    // General (non-symmetric) density matrix D
    std::vector<double> D(mat_elems, 0.0);
    for (std::size_t p = 0; p < nbf; ++p) {
        for (std::size_t q = 0; q < nbf; ++q) {
            D[p * nbf + q] =
                0.14 * std::sin(0.7 * static_cast<double>(p + 1) -
                                0.35 * static_cast<double>(q + 2));
        }
    }

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(16384);

    auto configure_eng = [](GridPotentialEngine& eng) {
        eng.set_erfx(0.55, 0.85, 0.30);
        eng.set(CartesianShellNormalization::uniform);
        eng.set(SHGShellOrdering_Gaussian);
        eng.prescale_by(1.15);
    };

    // 1. d0: `contract_grid_potential_to_grids` (ESP) & `contract_grid_potential_from_grids` (V_out)
    {
        GridPotentialEngine eng0(4, 0);
        configure_eng(eng0);

        std::vector<double> esp_gpu(kNGrids, -1.0);
        std::vector<double> V_gpu(mat_elems, -1.0);
        gpu::contract_grid_potential_to_grids(eng0, ctx, D.data(), grids, esp_gpu.data(), gpu_ws);
        gpu::contract_grid_potential_from_grids(
            eng0, ctx, grids, weights.data(), V_gpu.data(), gpu_ws);

        std::vector<double> esp_ref(kNGrids, 0.0);
        std::vector<double> V_ref(mat_elems, 0.0);
        const auto& sh2bf = ctx.shell2bf();
        std::vector<double> tile;
        for (int i = 0; i < ctx.nshells(); ++i) {
            const std::size_t ni = ctx.shell_size(i), bfi = sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j < ctx.nshells(); ++j) {
                const std::size_t nj = ctx.shell_size(j), bfj = sh2bf[static_cast<std::size_t>(j)];
                tile.assign(kNGrids * ni * nj, 0.0);
                eng0.compute(ctx, i, j, grids.data(), kNGrids, tile.data(), cpu_ws);
                for (std::size_t g = 0; g < kNGrids; ++g) {
                    const double wg = weights[g];
                    for (std::size_t a = 0; a < ni; ++a) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            const double v = tile[(g * ni + a) * nj + b];
                            const std::size_t mu = bfi + a, nu = bfj + b;
                            esp_ref[g] += D[mu * nbf + nu] * v;
                            V_ref[mu * nbf + nu] += wg * v;
                        }
                    }
                }
            }
        }
        for (std::size_t g = 0; g < kNGrids; ++g) {
            st.check(esp_gpu[g], esp_ref[g], 1e-12, 1e-12, "contract_grid_potential_to_grids d0");
        }
        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
            st.check(V_gpu[idx], V_ref[idx], 1e-12, 1e-12,
                     "contract_grid_potential_from_grids d0");
        }

        // Bilinear identity: sum_g weights[g] * esp[g] == Tr[D^T V]
        double e_from_esp = 0.0, e_from_v = 0.0;
        for (std::size_t g = 0; g < kNGrids; ++g) e_from_esp += weights[g] * esp_gpu[g];
        for (std::size_t idx = 0; idx < mat_elems; ++idx) e_from_v += D[idx] * V_gpu[idx];
        st.check(e_from_esp, e_from_v, 1e-12, 1e-12, "grid potential d0 bilinear duality");
    }

    // 2. d1: `contract_grid_potential_to_grids` (`[ngrids, 3]`) & `contract_grid_potential_deriv1`
    {
        GridPotentialEngine eng1(4, 1);
        configure_eng(eng1);

        std::vector<double> field_gpu(3 * kNGrids, 0.0);
        std::vector<double> ga_gpu(ncoords_atoms, 0.0);
        std::vector<double> gg_gpu(3 * kNGrids, 0.0);
        gpu::contract_grid_potential_to_grids(
            eng1, ctx, D.data(), grids, field_gpu.data(), gpu_ws);
        gpu::contract_grid_potential_deriv1(
            eng1, ctx, D.data(), grids, weights.data(),
            ga_gpu.data(), gg_gpu.data(), gpu_ws);

        std::vector<double> field_ref(3 * kNGrids, 0.0);
        std::vector<double> ga_ref(ncoords_atoms, 0.0);
        std::vector<double> gg_ref(3 * kNGrids, 0.0);
        const auto& sh2bf = ctx.shell2bf();
        std::vector<double> tile;
        for (int i = 0; i < ctx.nshells(); ++i) {
            const int ai = ctx.shell_atom(i);
            const std::size_t ni = ctx.shell_size(i), bfi = sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j < ctx.nshells(); ++j) {
                const int aj = ctx.shell_atom(j);
                const std::size_t nj = ctx.shell_size(j), bfj = sh2bf[static_cast<std::size_t>(j)];
                const std::size_t blk = ni * nj;
                tile.assign(9u * kNGrids * blk, 0.0);
                eng1.compute(ctx, i, j, grids.data(), kNGrids, tile.data(), cpu_ws);
                for (std::size_t g = 0; g < kNGrids; ++g) {
                    const double wg = weights[g];
                    for (std::size_t a = 0; a < ni; ++a) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            const double d_mn = D[(bfi + a) * nbf + (bfj + b)];
                            const std::size_t elem = a * nj + b;
                            for (int ax = 0; ax < 3; ++ax) {
                                const double dA = tile[((0 + ax) * kNGrids + g) * blk + elem];
                                const double dB = tile[((3 + ax) * kNGrids + g) * blk + elem];
                                const double dG = tile[((6 + ax) * kNGrids + g) * blk + elem];
                                field_ref[3 * g + static_cast<std::size_t>(ax)] += d_mn * dG;
                                gg_ref[3 * g + static_cast<std::size_t>(ax)] += wg * d_mn * dG;
                                if (ai >= 0) {
                                    ga_ref[static_cast<std::size_t>(3 * ai + ax)] += wg * d_mn * dA;
                                }
                                if (aj >= 0) {
                                    ga_ref[static_cast<std::size_t>(3 * aj + ax)] += wg * d_mn * dB;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (std::size_t k = 0; k < 3 * kNGrids; ++k) {
            st.check(field_gpu[k], field_ref[k], 1e-11, 1e-11,
                     "contract_grid_potential_to_grids d1");
            st.check(gg_gpu[k], gg_ref[k], 1e-11, 1e-11,
                     "contract_grid_potential_deriv1 grad_grids");
        }
        for (std::size_t k = 0; k < ncoords_atoms; ++k) {
            st.check(ga_gpu[k], ga_ref[k], 1e-11, 1e-11,
                     "contract_grid_potential_deriv1 grad_atoms");
        }
    }

    // 3. d2: `contract_grid_potential_to_grids` (`[ngrids, 6]`) & `contract_grid_potential_deriv2`
    {
        GridPotentialEngine eng2(4, 2);
        configure_eng(eng2);

        std::vector<double> efg_gpu(6 * kNGrids, 0.0);
        std::vector<double> ha_gpu(nhess_atoms, 0.0);
        std::vector<double> hg_gpu(6 * kNGrids, 0.0);
        std::vector<double> hag_gpu(ncoords_atoms * 3 * kNGrids, 0.0);
        gpu::contract_grid_potential_to_grids(
            eng2, ctx, D.data(), grids, efg_gpu.data(), gpu_ws);
        gpu::contract_grid_potential_deriv2(
            eng2, ctx, D.data(), grids, weights.data(),
            ha_gpu.data(), hg_gpu.data(), gpu_ws, hag_gpu.data());

        std::vector<double> efg_ref(6 * kNGrids, 0.0);
        std::vector<double> ha_ref(nhess_atoms, 0.0);
        std::vector<double> hg_ref(6 * kNGrids, 0.0);
        std::vector<double> hag_ref(ncoords_atoms * 3 * kNGrids, 0.0);
        const auto& sh2bf = ctx.shell2bf();
        std::vector<double> tile;
        for (int i = 0; i < ctx.nshells(); ++i) {
            const int ai = ctx.shell_atom(i);
            const std::size_t ni = ctx.shell_size(i), bfi = sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j < ctx.nshells(); ++j) {
                const int aj = ctx.shell_atom(j);
                const std::size_t nj = ctx.shell_size(j), bfj = sh2bf[static_cast<std::size_t>(j)];
                const std::size_t blk = ni * nj;
                tile.assign(45u * kNGrids * blk, 0.0);
                eng2.compute(ctx, i, j, grids.data(), kNGrids, tile.data(), cpu_ws);
                const int slot_atoms[2] = {ai, aj};
                for (std::size_t g = 0; g < kNGrids; ++g) {
                    const double wg = weights[g];
                    for (std::size_t a = 0; a < ni; ++a) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            const double d_mn = D[(bfi + a) * nbf + (bfj + b)];
                            const std::size_t elem = a * nj + b;
                            std::size_t s = 0;
                            int gg_uv = 0;
                            for (int c1 = 0; c1 < 9; ++c1) {
                                for (int c2 = c1; c2 < 9; ++c2, ++s) {
                                    const double val = tile[(s * kNGrids + g) * blk + elem];
                                    if (c1 >= 6 && c2 >= 6) {
                                        efg_ref[6 * g + static_cast<std::size_t>(gg_uv)] +=
                                            d_mn * val;
                                        hg_ref[6 * g + static_cast<std::size_t>(gg_uv)] +=
                                            wg * d_mn * val;
                                        ++gg_uv;
                                    } else if (c1 < 6 && c2 < 6) {
                                        const int a1 = slot_atoms[c1 / 3];
                                        const int a2 = slot_atoms[c2 / 3];
                                        if (a1 >= 0 && a2 >= 0) {
                                            const std::size_t r1 =
                                                static_cast<std::size_t>(3 * a1 + (c1 % 3));
                                            const std::size_t r2 =
                                                static_cast<std::size_t>(3 * a2 + (c2 % 3));
                                            ha_ref[r1 * ncoords_atoms + r2] += wg * d_mn * val;
                                            if (c1 != c2) {
                                                ha_ref[r2 * ncoords_atoms + r1] += wg * d_mn * val;
                                            }
                                        }
                                    } else {
                                        // c1 < 6, c2 >= 6
                                        const int a1 = slot_atoms[c1 / 3];
                                        if (a1 >= 0) {
                                            const std::size_t r1 =
                                                static_cast<std::size_t>(3 * a1 + (c1 % 3));
                                            const std::size_t cg =
                                                3u * g + static_cast<std::size_t>(c2 - 6);
                                            hag_ref[r1 * (3u * kNGrids) + cg] += wg * d_mn * val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for (std::size_t k = 0; k < 6 * kNGrids; ++k) {
            st.check(efg_gpu[k], efg_ref[k], 1e-10, 1e-10,
                     "contract_grid_potential_to_grids d2");
            st.check(hg_gpu[k], hg_ref[k], 1e-10, 1e-10,
                     "contract_grid_potential_deriv2 hess_grids_diag");
        }
        for (std::size_t k = 0; k < nhess_atoms; ++k) {
            st.check(ha_gpu[k], ha_ref[k], 1e-10, 1e-10,
                     "contract_grid_potential_deriv2 hess_atoms");
        }
        for (std::size_t k = 0; k < hag_gpu.size(); ++k) {
            st.check(hag_gpu[k], hag_ref[k], 1e-10, 1e-10,
                     "contract_grid_potential_deriv2 hess_atom_grid");
        }
    }

    st.report("GPU Phase 10: whole-basis int1e_grids direct contractions (d0..d2)");
    if (st.failed > 0) ++g_failed;
}

void test_phase11_overlap_3c_contractions_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    const std::vector<Shell> obs_shells{
        Shell({1.8, 0.50}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),   // s (atom 0)
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),   // p (atom 0, shared)
        Shell({0.86},      {{2, true,  {1.0}}},        {{0.7, -0.3, 0.4}}),  // d pure (atom 1)
        Shell({0.72},      {{3, true,  {1.0}}},        {{-0.5, 0.6, -0.2}}), // f pure (floating -1)
        Shell({0.63},      {{4, false, {1.0}}},        {{0.3, 0.5, 0.8}}),   // g cart (atom 2)
    };
    const std::vector<int> obs_atoms{0, 0, 1, -1, 2};
    const BasisContext obs_ctx(obs_shells, obs_atoms);

    const std::vector<Shell> aux_shells{
        Shell({2.1},  {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}),   // s (atom 0)
        Shell({0.95}, {{2, true,  {1.0}}}, {{0.7, -0.3, 0.4}}),  // d pure (atom 1)
        Shell({0.68}, {{5, true,  {1.0}}}, {{0.2, -0.4, 0.5}}),  // h pure (atom 3, l=5!)
    };
    const std::vector<int> aux_atoms{0, 1, 3};
    const BasisContext aux_ctx(aux_shells, aux_atoms);

    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t naux = aux_ctx.nbf();
    const int natoms = std::max(aux_ctx.natoms(), obs_ctx.natoms());
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);

    std::vector<double> D(nbf * nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            D[mu * nbf + nu] =
                0.22 * std::sin(0.37 * static_cast<double>(mu + 1) -
                                0.51 * static_cast<double>(nu + 2));
        }
    }
    std::vector<double> c_aux(naux, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
        c_aux[p] = 0.29 * std::cos(0.43 * static_cast<double>(p + 1));
    }

    const ShellBlockNorms dnorms = compute_shell_block_norms(obs_ctx, D.data());
    gpu::Workspace gws(0);
    Workspace cws(16384);

    // 1. d0: `to_aux`, `from_aux`, screening, single-basis overload, and adjoint duality
    {
        ThreeCenterOverlapEngine eng0(5, 0);
        eng0.set(CartesianShellNormalization::uniform);
        eng0.set(SHGShellOrdering_Gaussian);
        eng0.prescale_by(1.17);

        std::vector<double> s_gpu(naux, -1.0);
        std::vector<double> s_scr(naux, -1.0);
        std::vector<double> V_gpu(nbf * nbf, -1.0);
        gpu::contract_overlap_3c_to_aux(
            eng0, aux_ctx, obs_ctx, D.data(), s_gpu.data(), gws);
        gpu::contract_overlap_3c_to_aux(
            eng0, aux_ctx, obs_ctx, D.data(), s_scr.data(), gws, 1e-13, &dnorms);
        gpu::contract_overlap_3c_from_aux(
            eng0, aux_ctx, obs_ctx, c_aux.data(), V_gpu.data(), gws);

        std::vector<double> s_ref(naux, 0.0);
        std::vector<double> V_ref(nbf * nbf, 0.0);
        std::vector<double> tile;
        for (int p = 0; p < aux_ctx.nshells(); ++p) {
            const std::size_t np = aux_ctx.shell_size(p), bfp = aux_ctx.shell_bf_offset(p);
            for (int i = 0; i < obs_ctx.nshells(); ++i) {
                const std::size_t ni = obs_ctx.shell_size(i), bfi = obs_ctx.shell_bf_offset(i);
                for (int j = 0; j < obs_ctx.nshells(); ++j) {
                    const std::size_t nj = obs_ctx.shell_size(j), bfj = obs_ctx.shell_bf_offset(j);
                    tile.assign(np * ni * nj, 0.0);
                    eng0.compute(aux_ctx, p, obs_ctx, i, obs_ctx, j, tile.data(), cws);
                    for (std::size_t a = 0; a < np; ++a) {
                        for (std::size_t b = 0; b < ni; ++b) {
                            for (std::size_t c = 0; c < nj; ++c) {
                                const double val = tile[(a * ni + b) * nj + c];
                                s_ref[bfp + a] += val * D[(bfi + b) * nbf + (bfj + c)];
                                V_ref[(bfi + b) * nbf + (bfj + c)] += c_aux[bfp + a] * val;
                            }
                        }
                    }
                }
            }
        }

        for (std::size_t p = 0; p < naux; ++p) {
            st.check(s_gpu[p], s_ref[p], 1e-12, 1e-11, "contract_overlap_3c_to_aux d0");
            st.check(s_scr[p], s_ref[p], 1e-11, 1e-10, "contract_overlap_3c_to_aux screened");
        }
        for (std::size_t k = 0; k < nbf * nbf; ++k) {
            st.check(V_gpu[k], V_ref[k], 1e-12, 1e-11, "contract_overlap_3c_from_aux d0");
        }

        double lhs = 0.0, rhs = 0.0;
        for (std::size_t k = 0; k < nbf * nbf; ++k) lhs += D[k] * V_gpu[k];
        for (std::size_t p = 0; p < naux; ++p) rhs += c_aux[p] * s_gpu[p];
        st.check(lhs, rhs, 1e-12, 1e-11, "overlap_3c d0 adjoint duality");
    }

    // 2. d1: `contract_overlap_3c_deriv1`
    {
        ThreeCenterOverlapEngine eng1(5, 1);
        eng1.set(CartesianShellNormalization::uniform);
        eng1.set(SHGShellOrdering_Gaussian);
        eng1.prescale_by(1.13);

        std::vector<double> g_gpu(ncoords, -1.0);
        gpu::contract_overlap_3c_deriv1(
            eng1, aux_ctx, obs_ctx, c_aux.data(), D.data(), g_gpu.data(), gws, 1e-14, &dnorms);

        std::vector<double> g_ref(ncoords, 0.0);
        std::vector<double> tile;
        for (int p = 0; p < aux_ctx.nshells(); ++p) {
            const int ap = aux_ctx.shell_atom(p);
            const std::size_t np = aux_ctx.shell_size(p), bfp = aux_ctx.shell_bf_offset(p);
            for (int i = 0; i < obs_ctx.nshells(); ++i) {
                const int ai = obs_ctx.shell_atom(i);
                const std::size_t ni = obs_ctx.shell_size(i), bfi = obs_ctx.shell_bf_offset(i);
                for (int j = 0; j < obs_ctx.nshells(); ++j) {
                    const int aj = obs_ctx.shell_atom(j);
                    const std::size_t nj = obs_ctx.shell_size(j), bfj = obs_ctx.shell_bf_offset(j);
                    const std::size_t vol = np * ni * nj;
                    tile.assign(9u * vol, 0.0);
                    eng1.compute(aux_ctx, p, obs_ctx, i, obs_ctx, j, tile.data(), cws);
                    const int atoms3[3] = {ap, ai, aj};
                    for (std::size_t a = 0; a < np; ++a)
                        for (std::size_t b = 0; b < ni; ++b)
                            for (std::size_t c = 0; c < nj; ++c) {
                                const double w = c_aux[bfp + a] * D[(bfi + b) * nbf + (bfj + c)];
                                const std::size_t idx = (a * ni + b) * nj + c;
                                for (int slot = 0; slot < 3; ++slot) {
                                    if (atoms3[slot] < 0) continue;
                                    for (int ax = 0; ax < 3; ++ax) {
                                        g_ref[static_cast<std::size_t>(3 * atoms3[slot] + ax)] +=
                                            w * tile[static_cast<std::size_t>(3 * slot + ax) * vol + idx];
                                    }
                                }
                            }
                }
            }
        }
        for (std::size_t c = 0; c < ncoords; ++c) {
            st.check(g_gpu[c], g_ref[c], 1e-11, 1e-10, "contract_overlap_3c_deriv1");
        }
    }

    // 3. d2: `contract_overlap_3c_deriv2`
    {
        ThreeCenterOverlapEngine eng2(5, 2);
        eng2.set(CartesianShellNormalization::uniform);
        eng2.set(SHGShellOrdering_Gaussian);
        eng2.prescale_by(1.09);

        std::vector<double> h_gpu(ncoords * ncoords, -1.0);
        gpu::contract_overlap_3c_deriv2(
            eng2, aux_ctx, obs_ctx, c_aux.data(), D.data(), h_gpu.data(), gws, 1e-14, &dnorms);

        auto tri9 = [](int u, int v) -> std::size_t {
            if (u > v) std::swap(u, v);
            return static_cast<std::size_t>(u * 9 - (u * (u - 1)) / 2 + (v - u));
        };

        std::vector<double> h_ref(ncoords * ncoords, 0.0);
        std::vector<double> tile;
        for (int p = 0; p < aux_ctx.nshells(); ++p) {
            const int ap = aux_ctx.shell_atom(p);
            const std::size_t np = aux_ctx.shell_size(p), bfp = aux_ctx.shell_bf_offset(p);
            for (int i = 0; i < obs_ctx.nshells(); ++i) {
                const int ai = obs_ctx.shell_atom(i);
                const std::size_t ni = obs_ctx.shell_size(i), bfi = obs_ctx.shell_bf_offset(i);
                for (int j = 0; j < obs_ctx.nshells(); ++j) {
                    const int aj = obs_ctx.shell_atom(j);
                    const std::size_t nj = obs_ctx.shell_size(j), bfj = obs_ctx.shell_bf_offset(j);
                    const std::size_t vol = np * ni * nj;
                    tile.assign(45u * vol, 0.0);
                    eng2.compute(aux_ctx, p, obs_ctx, i, obs_ctx, j, tile.data(), cws);
                    const int atoms3[3] = {ap, ai, aj};
                    for (std::size_t a = 0; a < np; ++a)
                        for (std::size_t b = 0; b < ni; ++b)
                            for (std::size_t c = 0; c < nj; ++c) {
                                const double w = c_aux[bfp + a] * D[(bfi + b) * nbf + (bfj + c)];
                                const std::size_t idx = (a * ni + b) * nj + c;
                                for (int c1 = 0; c1 < 9; ++c1) {
                                    const int a1 = atoms3[c1 / 3];
                                    if (a1 < 0) continue;
                                    for (int c2 = 0; c2 < 9; ++c2) {
                                        const int a2 = atoms3[c2 / 3];
                                        if (a2 < 0) continue;
                                        h_ref[static_cast<std::size_t>(3 * a1 + (c1 % 3)) * ncoords +
                                              static_cast<std::size_t>(3 * a2 + (c2 % 3))] +=
                                            w * tile[tri9(c1, c2) * vol + idx];
                                    }
                                }
                            }
                }
            }
        }
        for (std::size_t k = 0; k < ncoords * ncoords; ++k) {
            st.check(h_gpu[k], h_ref[k], 1e-10, 1e-10, "contract_overlap_3c_deriv2");
        }
    }

    st.report("GPU Phase 11: whole-basis int3c1e direct contractions (d0..d2)");
    if (st.failed > 0) ++g_failed;
}

void test_phase12_3c_batch_and_half_transform_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(32768);

    // OBS shells up to l=4 (g) and AUX shells up to l=5 (h), mixed pure/Cartesian
    const std::vector<Shell> obs_sh = {
        Shell({1.9, 0.55}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.05},      {{1, false, {1.0}}},      {{0.0, 0.0, 0.0}}),
        Shell({0.85},      {{2, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.70},      {{4, false, {1.0}}},      {{-0.5, 0.6, -0.2}}),
    };
    const std::vector<int> obs_atoms{0, 0, 1, 2};
    const BasisContext obs_ctx(obs_sh, obs_atoms);

    const std::vector<Shell> aux_sh = {
        Shell({1.5, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.02},      {{2, false, {1.0}}},      {{0.35, 0.15, -0.25}}),
        Shell({0.95},      {{3, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.72},      {{5, true,  {1.0}}},      {{-0.3, -0.5, 0.8}}),
    };
    const std::vector<int> aux_atoms{0, 1, 1, 2};
    const BasisContext aux_ctx(aux_sh, aux_atoms);

    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t naux = aux_ctx.nbf();
    const std::size_t mat_elems = nbf * nbf;

    // 7 densities (> kMaxDf3cBatchSubSize = 4, crossing sub-batch boundary):
    //   d=0: symmetric, d=1: general non-symmetric, d=2: strictly upper-triangular (i < j),
    //   d=3: all-zero, d=4: symmetric, d=5: strictly lower-triangular (i > j), d=6: general
    constexpr std::size_t kNdens = 7;
    std::vector<double> D_batch(kNdens * mat_elems, 0.0);
    std::vector<double> c_aux_batch(kNdens * naux, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            D_batch[0 * mat_elems + mu * nbf + nu] =
                0.15 * std::cos(0.6 * static_cast<double>(mu + nu + 1));
            D_batch[1 * mat_elems + mu * nbf + nu] =
                0.13 * std::sin(0.8 * static_cast<double>(mu + 1) -
                                0.35 * static_cast<double>(nu + 2));
            if (mu < nu) {
                D_batch[2 * mat_elems + mu * nbf + nu] =
                    0.18 * std::cos(0.5 * static_cast<double>(mu + 2 * nu + 1));
            }
            D_batch[4 * mat_elems + mu * nbf + nu] =
                0.11 * std::sin(0.45 * static_cast<double>((mu + 1) * (nu + 1)));
            if (mu > nu) {
                D_batch[5 * mat_elems + mu * nbf + nu] =
                    0.16 * std::sin(0.7 * static_cast<double>(2 * mu + nu + 1));
            }
            D_batch[6 * mat_elems + mu * nbf + nu] =
                0.12 * std::cos(0.55 * static_cast<double>(mu + 2) -
                                0.65 * static_cast<double>(nu + 1));
        }
    }
    for (std::size_t v = 0; v < kNdens; ++v) {
        for (std::size_t p = 0; p < naux; ++p) {
            c_aux_batch[v * naux + p] =
                (v == 3) ? 0.0
                         : 0.19 * std::sin(0.75 * static_cast<double>(p + 1) +
                                           0.4 * static_cast<double>(v + 1));
        }
    }

    constexpr std::size_t kNmo = 6;
    std::vector<double> C_mo(nbf * kNmo, 0.0);
    for (std::size_t nu = 0; nu < nbf; ++nu) {
        for (std::size_t m = 0; m < kNmo; ++m) {
            // m = 2: localized MO nonzero only on last shell to exercise MO L1 screening
            if (m == 2 && nu < obs_ctx.shell_bf_offset(3)) {
                C_mo[nu * kNmo + m] = 0.0;
            } else {
                C_mo[nu * kNmo + m] =
                    0.22 * std::cos(0.5 * static_cast<double>(nu + 1) +
                                    0.8 * static_cast<double>(m + 1));
            }
        }
    }

    const ShellBlockNorms env_norms =
        gpu::compute_batch_shell_block_norms(obs_ctx, kNdens, D_batch.data());
    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};
    const SchwarzBounds sb(
        obs_ctx, aux_ctx, Operator::erfx_coulomb, 0, erfx_p,
        CartesianShellNormalization::uniform, SHGShellOrdering_Gaussian);

    // Positive-definite symmetric synthetic V_inv for RI-K exchange check
    std::vector<double> V_inv(naux * naux, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
        V_inv[p * naux + p] = 1.25 + 0.03 * static_cast<double>(p);
        for (std::size_t q = p + 1; q < naux; ++q) {
            const double val = 0.04 * std::cos(0.3 * static_cast<double>(p + q + 1));
            V_inv[p * naux + q] = val;
            V_inv[q * naux + p] = val;
        }
    }

    for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
        const bool is_xs_xx = (bk == BraKet::xs_xx);
        const BasisContext& bra = is_xs_xx ? aux_ctx : obs_ctx;
        const BasisContext& ket = is_xs_xx ? obs_ctx : aux_ctx;

        Evaluator ev0(bra, ket, Operator::erfx_coulomb, 0, 0.0, erfx_p, bk);
        ev0.set(CartesianShellNormalization::uniform)
           .set(SHGShellOrdering_Gaussian)
           .set_schwarz_bounds(&sb)
           .prescale_by(1.12);

        // Zero-count no-op checks
        gpu::contract_3c_to_aux_batch(ev0, 0u, nullptr, nullptr, gpu_ws, 0.0);
        gpu::contract_3c_from_aux_batch(ev0, 0u, nullptr, nullptr, gpu_ws, 0.0);
        gpu::contract_3c_half_transform(ev0, nullptr, 0u, nullptr, gpu_ws, 0.0);
        gpu::contract_3c_half_transform_aux_range(ev0, 2, 2, C_mo.data(), kNmo, nullptr, gpu_ws, 0.0);

        std::vector<double> v_batch_gpu(kNdens * naux, -1.0);
        std::vector<double> J_batch_gpu(kNdens * mat_elems, -1.0);
        std::vector<double> B_gpu(naux * nbf * kNmo, -1.0);
        gpu::contract_3c_to_aux_batch(
            ev0, kNdens, D_batch.data(), v_batch_gpu.data(), gpu_ws, 0.0, &env_norms);
        gpu::contract_3c_from_aux_batch(
            ev0, kNdens, c_aux_batch.data(), J_batch_gpu.data(), gpu_ws, 0.0);
        gpu::contract_3c_half_transform(
            ev0, C_mo.data(), kNmo, B_gpu.data(), gpu_ws, 0.0);

        // Aux-range concatenation `[0, 2) + [2, 4)` must equal full `B_gpu`
        const std::size_t naux_0 = aux_ctx.shell_range_nbf(0, 2);
        const std::size_t naux_1 = aux_ctx.shell_range_nbf(2, aux_ctx.nshells());
        std::vector<double> B_r0(naux_0 * nbf * kNmo, -1.0);
        std::vector<double> B_r1(naux_1 * nbf * kNmo, -1.0);
        gpu::contract_3c_half_transform_aux_range(
            ev0, 0, 2, C_mo.data(), kNmo, B_r0.data(), gpu_ws, 0.0);
        gpu::contract_3c_half_transform_aux_range(
            ev0, 2, aux_ctx.nshells(), C_mo.data(), kNmo, B_r1.data(), gpu_ws, 0.0);

        // CPU reference 3c tensor
        std::vector<double> blk(naux * nbf * nbf, 0.0);
        ev0.compute3c_block(
            0, bra.nshells(),
            0, obs_ctx.nshells(),
            0, ket.nshells(),
            blk.data(), cpu_ws, 0.0);

        std::vector<double> v_ref(kNdens * naux, 0.0);
        std::vector<double> J_ref(kNdens * mat_elems, 0.0);
        std::vector<double> B_ref(naux * nbf * kNmo, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                    const double eri3 = is_xs_xx
                        ? blk[(p * nbf + mu) * nbf + nu]
                        : blk[(mu * nbf + nu) * naux + p];
                    for (std::size_t d = 0; d < kNdens; ++d) {
                        v_ref[d * naux + p] += eri3 * D_batch[d * mat_elems + mu * nbf + nu];
                        J_ref[d * mat_elems + mu * nbf + nu] += c_aux_batch[d * naux + p] * eri3;
                    }
                    for (std::size_t m = 0; m < kNmo; ++m) {
                        B_ref[(p * nbf + mu) * kNmo + m] += eri3 * C_mo[nu * kNmo + m];
                    }
                }
            }
        }

        for (std::size_t k = 0; k < kNdens * naux; ++k) {
            st.check(v_batch_gpu[k], v_ref[k], 1e-12, 1e-11, "contract_3c_to_aux_batch vs CPU");
        }
        for (std::size_t k = 0; k < kNdens * mat_elems; ++k) {
            st.check(J_batch_gpu[k], J_ref[k], 1e-12, 1e-11, "contract_3c_from_aux_batch vs CPU");
        }
        for (std::size_t k = 0; k < naux * nbf * kNmo; ++k) {
            st.check(B_gpu[k], B_ref[k], 1e-12, 1e-11, "contract_3c_half_transform vs CPU");
        }
        for (std::size_t k = 0; k < B_r0.size(); ++k) {
            st.check(B_r0[k], B_gpu[k], 1e-14, 1e-14,
                     "contract_3c_half_transform_aux_range [0,2) slice");
        }
        for (std::size_t k = 0; k < B_r1.size(); ++k) {
            st.check(B_r1[k], B_gpu[B_r0.size() + k], 1e-14, 1e-14,
                     "contract_3c_half_transform_aux_range [2,end) slice");
        }

        // Bilinear batch duality per slot d: <c_d, v_d> == Tr[D_d^T J_d]
        for (std::size_t d = 0; d < kNdens; ++d) {
            double lhs = 0.0, rhs = 0.0;
            for (std::size_t p = 0; p < naux; ++p) {
                lhs += c_aux_batch[d * naux + p] * v_batch_gpu[d * naux + p];
            }
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                rhs += D_batch[d * mat_elems + idx] * J_batch_gpu[d * mat_elems + idx];
            }
            st.check(lhs, rhs, 1e-12, 1e-11, "3c batch bilinear duality");
        }

        // RI-K exchange assembly from B_gpu vs B_ref:
        //   K_{mu,nu} = sum_{P,Q,m} B_{P,mu,m} * V_inv_{P,Q} * B_{Q,nu,m}
        std::vector<double> K_gpu_rik(mat_elems, 0.0), K_ref_rik(mat_elems, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                const double vpq = V_inv[p * naux + q];
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    for (std::size_t nu = 0; nu < nbf; ++nu) {
                        double dot_g = 0.0, dot_r = 0.0;
                        for (std::size_t m = 0; m < kNmo; ++m) {
                            dot_g += B_gpu[(p * nbf + mu) * kNmo + m] *
                                     B_gpu[(q * nbf + nu) * kNmo + m];
                            dot_r += B_ref[(p * nbf + mu) * kNmo + m] *
                                     B_ref[(q * nbf + nu) * kNmo + m];
                        }
                        K_gpu_rik[mu * nbf + nu] += vpq * dot_g;
                        K_ref_rik[mu * nbf + nu] += vpq * dot_r;
                    }
                }
            }
        }
        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
            st.check(K_gpu_rik[idx], K_ref_rik[idx], 1e-12, 1e-11, "RI-K exchange from B_gpu");
        }
    }

    // Non-Coulomb (`Operator::cgtg`) FallbackPolicy::error vs cpu_fallback
    {
        const ContractedGaussianGeminal gem{{0.8, 1.0}};
        Evaluator ev_nc(aux_ctx, obs_ctx, Operator::cgtg, 0, 0.0, gem, BraKet::xs_xx);
        std::vector<double> v_fb(2 * naux, 0.0);
        std::vector<double> J_fb(2 * mat_elems, 0.0);
        std::vector<double> B_fb(naux * nbf * kNmo, 0.0);

        gpu::contract_3c_to_aux_batch(ev_nc, 2, D_batch.data(), v_fb.data(), gpu_ws);
        gpu::contract_3c_from_aux_batch(ev_nc, 2, c_aux_batch.data(), J_fb.data(), gpu_ws);
        gpu::contract_3c_half_transform(ev_nc, C_mo.data(), kNmo, B_fb.data(), gpu_ws);

        std::vector<double> v_single(naux, 0.0), J_single(mat_elems, 0.0);
        gpu::contract_3c_to_aux(ev_nc, D_batch.data() + mat_elems, v_single.data(), gpu_ws);
        gpu::contract_3c_from_aux(ev_nc, c_aux_batch.data() + naux, J_single.data(), gpu_ws);
        for (std::size_t p = 0; p < naux; ++p) {
            st.check(v_fb[naux + p], v_single[p], 1e-13, 1e-13,
                     "contract_3c_to_aux_batch native GPU cgtg matches single-density");
        }
        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
            st.check(J_fb[mat_elems + idx], J_single[idx], 1e-13, 1e-13,
                     "contract_3c_from_aux_batch native GPU cgtg matches single-vector");
        }
    }

    st.report("GPU Phase 12: 3c DF multi-density batch RI-J & MO half-transformation");
    if (st.failed > 0) ++g_failed;
}

void test_phase13_3c_mo_transform_and_ri_exchange_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(32768);

    // OBS shells up to l=4 (g) and AUX shells up to l=5 (h), mixed pure/Cartesian
    const std::vector<Shell> obs_sh = {
        Shell({1.9, 0.55}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.05},      {{1, false, {1.0}}},      {{0.0, 0.0, 0.0}}),
        Shell({0.85},      {{2, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.70},      {{4, false, {1.0}}},      {{-0.5, 0.6, -0.2}}),
    };
    const std::vector<int> obs_atoms{0, 0, 1, 2};
    const BasisContext obs_ctx(obs_sh, obs_atoms);

    const std::vector<Shell> aux_sh = {
        Shell({1.5, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.02},      {{2, false, {1.0}}},      {{0.35, 0.15, -0.25}}),
        Shell({0.95},      {{3, true,  {1.0}}},      {{0.7, -0.3, 0.4}}),
        Shell({0.72},      {{5, true,  {1.0}}},      {{-0.3, -0.5, 0.8}}),
    };
    const std::vector<int> aux_atoms{0, 1, 1, 2};
    const BasisContext aux_ctx(aux_sh, aux_atoms);

    const std::size_t nbf = obs_ctx.nbf();
    const std::size_t naux = aux_ctx.nbf();
    const std::size_t mat_elems = nbf * nbf;

    // Distinct occupied (`nocc = 5`) and virtual (`nvir = 19 > kDf3cMoTier2TileQ = 16`) MO spaces
    // including localized MOs to exercise bilinear MO-L1 screening, plus UHF beta (`nocc_b = 3`)
    constexpr std::size_t kNocc = 5;
    constexpr std::size_t kNvir = 19;
    constexpr std::size_t kNoccB = 3;
    std::vector<double> C_occ(nbf * kNocc, 0.0);
    std::vector<double> C_vir(nbf * kNvir, 0.0);
    std::vector<double> C_beta(nbf * kNoccB, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < kNocc; ++i) {
            if (i == 1 && mu >= obs_ctx.shell_bf_offset(1)) {
                C_occ[mu * kNocc + i] = 0.0;  // localized on shell 0
            } else {
                C_occ[mu * kNocc + i] =
                    0.21 * std::cos(0.45 * static_cast<double>(mu + 1) +
                                    0.7 * static_cast<double>(i + 1));
            }
        }
        for (std::size_t a = 0; a < kNvir; ++a) {
            if (a == 4 && mu < obs_ctx.shell_bf_offset(3)) {
                C_vir[mu * kNvir + a] = 0.0;  // localized on shell 3 (g-shell)
            } else {
                C_vir[mu * kNvir + a] =
                    0.17 * std::sin(0.55 * static_cast<double>(mu + 2) -
                                    0.35 * static_cast<double>(a + 1));
            }
        }
        for (std::size_t i = 0; i < kNoccB; ++i) {
            C_beta[mu * kNoccB + i] =
                0.19 * std::sin(0.65 * static_cast<double>(mu + 1) +
                                0.5 * static_cast<double>(i + 2));
        }
    }

    // Positive-definite symmetric auxiliary metric inverse M = V^{-1}
    std::vector<double> V_inv(naux * naux, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
        V_inv[p * naux + p] = 1.25 + 0.03 * static_cast<double>(p);
        for (std::size_t q = p + 1; q < naux; ++q) {
            const double val = 0.04 * std::cos(0.3 * static_cast<double>(p + q + 1));
            V_inv[p * naux + q] = val;
            V_inv[q * naux + p] = val;
        }
    }

    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};
    const SchwarzBounds sb(
        obs_ctx, aux_ctx, Operator::erfx_coulomb, 0, erfx_p,
        CartesianShellNormalization::uniform, SHGShellOrdering_Gaussian);

    for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
        const bool is_xs_xx = (bk == BraKet::xs_xx);
        const BasisContext& bra = is_xs_xx ? aux_ctx : obs_ctx;
        const BasisContext& ket = is_xs_xx ? obs_ctx : aux_ctx;

        Evaluator ev0(bra, ket, Operator::erfx_coulomb, 0, 0.0, erfx_p, bk);
        ev0.set(CartesianShellNormalization::uniform)
           .set(SHGShellOrdering_Gaussian)
           .set_schwarz_bounds(&sb)
           .prescale_by(1.12);

        // Zero-count no-op checks
        gpu::contract_3c_mo_transform(ev0, nullptr, 0u, C_vir.data(), kNvir, nullptr, gpu_ws, 0.0);
        gpu::contract_3c_mo_transform_aux_range(
            ev0, 2, 2, C_occ.data(), kNocc, C_vir.data(), kNvir, nullptr, gpu_ws, 0.0);
        std::vector<double> K_zero(mat_elems, 1.0);
        gpu::contract_3c_ri_exchange(ev0, V_inv.data(), nullptr, 0u, K_zero.data(), gpu_ws, 0.0);
        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
            st.check(K_zero[idx], 0.0, 0.0, 0.0, "contract_3c_ri_exchange nmo=0 zero-fills K_out");
        }
        gpu::contract_3c_ri_exchange_batch(
            ev0, V_inv.data(), 0u, nullptr, nullptr, nullptr, gpu_ws, 0.0);

        // 1. Rectangular `(P | i a)` + aliased symmetric `(P | i j)` (`C_occ == C_occ`)
        std::vector<double> B_ia_gpu(naux * kNocc * kNvir, -1.0);
        std::vector<double> B_ij_gpu(naux * kNocc * kNocc, -1.0);
        gpu::contract_3c_mo_transform(
            ev0, C_occ.data(), kNocc, C_vir.data(), kNvir, B_ia_gpu.data(), gpu_ws, 1e-14);
        gpu::contract_3c_mo_transform(
            ev0, C_occ.data(), kNocc, C_occ.data(), kNocc, B_ij_gpu.data(), gpu_ws, 1e-14);

        // Aux-range slice concatenation `[0, 2) + [2, 4)`
        const std::size_t naux_0 = aux_ctx.shell_range_nbf(0, 2);
        const std::size_t naux_1 = aux_ctx.shell_range_nbf(2, aux_ctx.nshells());
        std::vector<double> B_ia_r0(naux_0 * kNocc * kNvir, -1.0);
        std::vector<double> B_ia_r1(naux_1 * kNocc * kNvir, -1.0);
        gpu::contract_3c_mo_transform_aux_range(
            ev0, 0, 2, C_occ.data(), kNocc, C_vir.data(), kNvir, B_ia_r0.data(), gpu_ws, 1e-14);
        gpu::contract_3c_mo_transform_aux_range(
            ev0, 2, aux_ctx.nshells(), C_occ.data(), kNocc, C_vir.data(), kNvir,
            B_ia_r1.data(), gpu_ws, 1e-14);

        // 2. Direct bounded-VRAM RI-K exchange (single-set RHF + 3-set UHF/empty batch)
        std::vector<double> K_rhf_gpu(mat_elems, -1.0);
        gpu::contract_3c_ri_exchange(
            ev0, V_inv.data(), C_occ.data(), kNocc, K_rhf_gpu.data(), gpu_ws, 1e-14);

        const double* c_sets[3] = {C_occ.data(), nullptr, C_beta.data()};
        const std::size_t nmo_sets[3] = {kNocc, 0u, kNoccB};
        std::vector<double> K_batch_gpu(3u * mat_elems, -1.0);
        gpu::contract_3c_ri_exchange_batch(
            ev0, V_inv.data(), 3u, c_sets, nmo_sets, K_batch_gpu.data(), gpu_ws, 1e-14);

        // CPU reference from raw 3c block
        std::vector<double> blk(naux * nbf * nbf, 0.0);
        ev0.compute3c_block(
            0, bra.nshells(), 0, obs_ctx.nshells(), 0, ket.nshells(),
            blk.data(), cpu_ws, 0.0);

        std::vector<double> B_half_occ(naux * nbf * kNocc, 0.0);
        std::vector<double> B_half_beta(naux * nbf * kNoccB, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                    const double eri3 = is_xs_xx
                        ? blk[(p * nbf + mu) * nbf + nu]
                        : blk[(mu * nbf + nu) * naux + p];
                    for (std::size_t i = 0; i < kNocc; ++i) {
                        B_half_occ[(p * nbf + mu) * kNocc + i] += eri3 * C_occ[nu * kNocc + i];
                    }
                    for (std::size_t i = 0; i < kNoccB; ++i) {
                        B_half_beta[(p * nbf + mu) * kNoccB + i] += eri3 * C_beta[nu * kNoccB + i];
                    }
                }
            }
        }

        std::vector<double> B_ia_ref(naux * kNocc * kNvir, 0.0);
        std::vector<double> B_ij_ref(naux * kNocc * kNocc, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                for (std::size_t i = 0; i < kNocc; ++i) {
                    const double b_pmi = B_half_occ[(p * nbf + mu) * kNocc + i];
                    for (std::size_t a = 0; a < kNvir; ++a) {
                        B_ia_ref[(p * kNocc + i) * kNvir + a] += b_pmi * C_vir[mu * kNvir + a];
                    }
                    for (std::size_t j = 0; j < kNocc; ++j) {
                        B_ij_ref[(p * kNocc + i) * kNocc + j] += b_pmi * C_occ[mu * kNocc + j];
                    }
                }
            }
        }

        auto build_rik_ref = [&](const std::vector<double>& B_half, std::size_t nm) {
            std::vector<double> K(mat_elems, 0.0);
            for (std::size_t p = 0; p < naux; ++p) {
                for (std::size_t q = 0; q < naux; ++q) {
                    const double vpq = V_inv[p * naux + q];
                    for (std::size_t mu = 0; mu < nbf; ++mu) {
                        for (std::size_t nu = 0; nu < nbf; ++nu) {
                            double dot = 0.0;
                            for (std::size_t m = 0; m < nm; ++m) {
                                dot += B_half[(p * nbf + mu) * nm + m] *
                                       B_half[(q * nbf + nu) * nm + m];
                            }
                            K[mu * nbf + nu] += vpq * dot;
                        }
                    }
                }
            }
            return K;
        };
        const std::vector<double> K_occ_ref = build_rik_ref(B_half_occ, kNocc);
        const std::vector<double> K_beta_ref = build_rik_ref(B_half_beta, kNoccB);

        for (std::size_t k = 0; k < B_ia_ref.size(); ++k) {
            st.check(B_ia_gpu[k], B_ia_ref[k], 1e-12, 1e-11, "contract_3c_mo_transform (P|ia)");
        }
        for (std::size_t k = 0; k < B_ij_ref.size(); ++k) {
            st.check(B_ij_gpu[k], B_ij_ref[k], 1e-12, 1e-11,
                     "contract_3c_mo_transform aliased (P|ij)");
        }
        for (std::size_t k = 0; k < B_ia_r0.size(); ++k) {
            st.check(B_ia_r0[k], B_ia_gpu[k], 1e-14, 1e-14,
                     "contract_3c_mo_transform_aux_range [0,2)");
        }
        for (std::size_t k = 0; k < B_ia_r1.size(); ++k) {
            st.check(B_ia_r1[k], B_ia_gpu[B_ia_r0.size() + k], 1e-14, 1e-14,
                     "contract_3c_mo_transform_aux_range [2,end)");
        }
        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
            st.check(K_rhf_gpu[idx], K_occ_ref[idx], 1e-12, 1e-11,
                     "contract_3c_ri_exchange vs CPU");
            st.check(K_batch_gpu[0 * mat_elems + idx], K_occ_ref[idx], 1e-12, 1e-11,
                     "contract_3c_ri_exchange_batch alpha");
            st.check(K_batch_gpu[1 * mat_elems + idx], 0.0, 0.0, 0.0,
                     "contract_3c_ri_exchange_batch empty set");
            st.check(K_batch_gpu[2 * mat_elems + idx], K_beta_ref[idx], 1e-12, 1e-11,
                     "contract_3c_ri_exchange_batch beta");
        }

        // Exact trace identity: Tr[D_occ * K_rhf] == sum_{P,Q,i,j} B_ij[P,i,j] * V_inv[P,Q] * B_ij[Q,i,j]
        double tr_dk = 0.0;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double d_mn = 0.0;
                for (std::size_t i = 0; i < kNocc; ++i) {
                    d_mn += C_occ[mu * kNocc + i] * C_occ[nu * kNocc + i];
                }
                tr_dk += d_mn * K_rhf_gpu[mu * nbf + nu];
            }
        }
        double mo_ex_energy = 0.0;
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                double dot_ij = 0.0;
                for (std::size_t ij = 0; ij < kNocc * kNocc; ++ij) {
                    dot_ij += B_ij_gpu[p * kNocc * kNocc + ij] * B_ij_gpu[q * kNocc * kNocc + ij];
                }
                mo_ex_energy += V_inv[p * naux + q] * dot_ij;
            }
        }
        st.check(tr_dk, mo_ex_energy, 1e-12, 1e-11, "RI-K trace identity vs MO (P|ij) tensor");
    }

    // Non-Coulomb (`Operator::cgtg`) FallbackPolicy::error vs cpu_fallback
    {
        const ContractedGaussianGeminal gem{{0.8, 1.0}};
        Evaluator ev_nc(aux_ctx, obs_ctx, Operator::cgtg, 0, 0.0, gem, BraKet::xs_xx);
        std::vector<double> B_fb(naux * kNocc * kNvir, 0.0);
        std::vector<double> K_fb(mat_elems, 0.0);

        gpu::contract_3c_mo_transform(
            ev_nc, C_occ.data(), kNocc, C_occ.data(), kNocc, B_fb.data(), gpu_ws);
        gpu::contract_3c_ri_exchange(
            ev_nc, V_inv.data(), C_occ.data(), kNocc, K_fb.data(), gpu_ws);

        double tr_dk_fb = 0.0;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double d_mn = 0.0;
                for (std::size_t i = 0; i < kNocc; ++i) {
                    d_mn += C_occ[mu * kNocc + i] * C_occ[nu * kNocc + i];
                }
                tr_dk_fb += d_mn * K_fb[mu * nbf + nu];
            }
        }
        double mo_ex_fb = 0.0;
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                double dot_ij = 0.0;
                for (std::size_t ij = 0; ij < kNocc * kNocc; ++ij) {
                    dot_ij += B_fb[p * kNocc * kNocc + ij] * B_fb[q * kNocc * kNocc + ij];
                }
                mo_ex_fb += V_inv[p * naux + q] * dot_ij;
            }
        }
        st.check(tr_dk_fb, mo_ex_fb, 1e-12, 1e-11,
                 "CPU fallback RI-K trace matches CPU fallback (P|ij)");
    }

    st.report("GPU Phase 13: 3c DF 1-pass 2-index MO transform & bounded-VRAM direct RI-K");
    if (st.failed > 0) ++g_failed;
}

void cpu_ref_1body_deriv1_matrices(
    const libaoint::Evaluator& ev,
    const int* charge_atoms,
    double* out_buf)
{
    using namespace libaoint;
    const BasisContext& basis = ev.bra_basis();
    const int natoms = basis.natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    const Operator op = ev.oper();
    const std::size_t ncomp =
        (op == Operator::emultipole1 || op == Operator::opVop) ? 4u
      : (op == Operator::emultipole2) ? 10u
      : (op == Operator::emultipole3) ? 20u
      : (op == Operator::sphemultipole) ? 25u : 1u;
    const std::size_t nbf = basis.nbf();
    const std::size_t plane_elems = nbf * nbf;
    std::fill_n(out_buf, ncoords * ncomp * plane_elems, 0.0);

    double f = 0.0, e = 0.0, w = 0.0;
    const GaussianCharge* qc = nullptr;
    std::size_t nqc = 0;
    const bool has_qc = ev.try_get_nuclear_params(f, e, w, qc, nqc);

    const auto& sh2bf = basis.shell2bf();
    Workspace cws(16384);
    std::vector<double> tile(ev.ncompact_shellsets() * ev.max_shellset_size(), 0.0);

    for (int i = 0; i < basis.nshells(); ++i) {
        const std::size_t ni = basis.shell_size(i);
        const std::size_t bfi = sh2bf[static_cast<std::size_t>(i)];
        const int ai = basis.shell_atom(i);
        for (int j = 0; j < basis.nshells(); ++j) {
            const std::size_t nj = basis.shell_size(j);
            const std::size_t bfj = sh2bf[static_cast<std::size_t>(j)];
            const int aj = basis.shell_atom(j);
            const std::size_t blk_sz = ni * nj;
            ev.compute1_compact(i, j, tile.data(), cws);

            auto add_deriv = [&](int atom, int ax, std::size_t d_idx) {
                if (atom < 0 || atom >= natoms) return;
                const auto x = static_cast<std::size_t>(3 * atom + ax);
                for (std::size_t m = 0; m < ncomp; ++m) {
                    double* dst = out_buf + (x * ncomp + m) * plane_elems;
                    const double* src = tile.data() + (d_idx * ncomp + m) * blk_sz;
                    for (std::size_t a = 0; a < ni; ++a) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            dst[(bfi + a) * nbf + (bfj + b)] += src[a * nj + b];
                        }
                    }
                }
            };

            for (int ax = 0; ax < 3; ++ax) {
                add_deriv(ai, ax, static_cast<std::size_t>(ax));
                add_deriv(aj, ax, static_cast<std::size_t>(3 + ax));
            }
            if (has_qc) {
                for (std::size_t c = 0; c < nqc; ++c) {
                    const int ac = charge_atoms ? charge_atoms[c] : static_cast<int>(c);
                    for (int ax = 0; ax < 3; ++ax) {
                        add_deriv(ac, ax, 6u + 3u * c + static_cast<std::size_t>(ax));
                    }
                }
            }
        }
    }
}

void test_phase14_cphf_deriv1_matrices_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    // Shared-atom shells (atom 0 has s + p), floating center (-1), up to l = 4 / l = 5
    const std::vector<Shell> shells_l4{
        Shell({1.7, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),    // s on atom 0
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),    // p on atom 0 (shared!)
        Shell({0.88},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}), // d(pure) on atom 1
        Shell({0.74},      {{3, true,  {1.0}}},        {{-0.55, 0.65, -0.25}}),// f(pure) on floating -1
        Shell({0.62},      {{4, false, {1.0}}},        {{0.45, 0.80, -0.55}}), // g(cart) on atom 2
    };
    const std::vector<int> atoms_l4{0, 0, 1, -1, 2};
    const BasisContext ctx_l4(shells_l4, atoms_l4);

    std::vector<Shell> shells_l5 = shells_l4;
    shells_l5.emplace_back(
        Shell({0.58}, {{5, true, {1.0}}}, {{-0.35, -0.70, 0.60}}));  // h(pure) on atom 1
    std::vector<int> atoms_l5 = atoms_l4;
    atoms_l5.push_back(1);
    const BasisContext ctx_l5(shells_l5, atoms_l5);

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(32768);

    // 1. 1-body d1 skeleton matrices across operator families + slice concatenation + gradient identity
    {
        const GaussianCharges q_charges{
            GaussianCharge{4.0,  {{0.0, 0.0, 0.0}},       0.0},
            GaussianCharge{2.5,  {{0.75, -0.35, 0.40}},   3.2},   // finite Gaussian nucleus on atom 1
            GaussianCharge{1.8,  {{0.45, 0.80, -0.55}},   0.0},
            GaussianCharge{-0.7, {{1.30, -0.95, 0.85}},   0.0},   // external MM point charge (-1)
        };
        const std::array<int, 4> charge_atoms{{0, 1, 2, -1}};

        auto verify_1body = [&](const Evaluator& ev, const int* ca, std::size_t ncomp, const char* tag) {
            const BasisContext& b = ev.bra_basis();
            const std::size_t ncoords = static_cast<std::size_t>(3 * b.natoms());
            const std::size_t nbf = b.nbf();
            const std::size_t per_c = ncomp * nbf * nbf;
            const std::size_t tot = ncoords * per_c;

            std::vector<double> got(tot, -7.0);
            std::vector<double> ref(tot, 0.0);
            gpu::compute_1body_deriv1_matrices(ev, got.data(), gpu_ws, ca);
            cpu_ref_1body_deriv1_matrices(ev, ca, ref.data());
            for (std::size_t idx = 0; idx < tot; ++idx) {
                st.check(got[idx], ref[idx], 1e-12, 1e-11, tag);
            }

            // Non-trivial 3-way coordinate-slice partitioning `[0, 2)`, `[2, 5)`, `[5, ncoords)`
            const std::size_t s1 = std::min<std::size_t>(2u, ncoords);
            const std::size_t s2 = std::min<std::size_t>(5u, ncoords);
            std::vector<double> cat(tot, -3.0);
            gpu::compute_1body_deriv1_matrices_coord_range(ev, 0u, s1, cat.data(), gpu_ws, ca);
            gpu::compute_1body_deriv1_matrices_coord_range(
                ev, s1, s2, cat.data() + s1 * per_c, gpu_ws, ca);
            gpu::compute_1body_deriv1_matrices_coord_range(
                ev, s2, ncoords, cat.data() + s2 * per_c, gpu_ws, ca);
            for (std::size_t idx = 0; idx < tot; ++idx) {
                st.check(cat[idx], ref[idx], 1e-12, 1e-11, "1body d1 coord_range concatenation");
            }

            // Bilinear consistency with `gpu::contract_1body_deriv1` on non-symmetric D
            std::vector<double> D_gen(per_c, 0.0);
            for (std::size_t idx = 0; idx < per_c; ++idx) {
                D_gen[idx] = 0.13 * std::sin(0.41 * static_cast<double>(idx + 1));
            }
            std::vector<double> g_direct(ncoords, 0.0);
            gpu::contract_1body_deriv1(ev, D_gen.data(), g_direct.data(), gpu_ws, ca);
            for (std::size_t x = 0; x < ncoords; ++x) {
                double dot = 0.0;
                const double* ox = got.data() + x * per_c;
                for (std::size_t idx = 0; idx < per_c; ++idx) {
                    dot += D_gen[idx] * ox[idx];
                }
                st.check(dot, g_direct[x], 1e-12, 1e-11, "1body d1 <D, O^(x)> == contract_1body_deriv1");
            }
        };

        {
            Evaluator ev(ctx_l5, Operator::overlap, 1);
            ev.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(1.15);
            verify_1body(ev, nullptr, 1u, "compute_1body_deriv1_matrices overlap (l<=5)");
        }
        {
            Evaluator ev(ctx_l5, Operator::kinetic, 1);
            ev.set(SHGShellOrdering_Gaussian).prescale_by(0.90);
            verify_1body(ev, nullptr, 1u, "compute_1body_deriv1_matrices kinetic (l<=5)");
        }
        {
            Evaluator ev(ctx_l5, Operator::nuclear, 1, 0.0, q_charges);
            ev.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(1.08);
            verify_1body(ev, charge_atoms.data(), 1u, "compute_1body_deriv1_matrices nuclear QM/MM (l<=5)");
        }
        {
            Evaluator ev_erfx(ctx_l5, Operator::erfx_nuclear, 1);
            ev_erfx.set_params(std::make_tuple(std::array<double, 3>{{0.55, 0.85, 0.30}}, q_charges));
            ev_erfx.prescale_by(1.12);
            verify_1body(ev_erfx, charge_atoms.data(), 1u,
                         "compute_1body_deriv1_matrices erfx_nuclear QM/MM (l<=5)");
        }
        {
            const std::array<double, 3> orig{{0.25, -0.15, 0.35}};
            Evaluator ev_mp2(ctx_l5, Operator::emultipole2, 1, 0.0, orig);
            ev_mp2.set(CartesianShellNormalization::uniform);
            verify_1body(ev_mp2, nullptr, 10u, "compute_1body_deriv1_matrices emultipole2 (l<=5)");

            Evaluator ev_sph(ctx_l5, Operator::sphemultipole, 1, 0.0, orig);
            ev_sph.set(SHGShellOrdering_Gaussian).prescale_by(0.85);
            verify_1body(ev_sph, nullptr, 25u, "compute_1body_deriv1_matrices sphemultipole (l<=5)");
        }
        {
            Evaluator ev_opv(ctx_l4, Operator::opVop, 1, 0.0, q_charges);
            ev_opv.set(CartesianShellNormalization::uniform).set(SHGShellOrdering_Gaussian).prescale_by(0.95);
            verify_1body(ev_opv, charge_atoms.data(), 4u,
                         "compute_1body_deriv1_matrices opVop QM/MM (l<=4)");
        }
    }

    // 2. 4-center 2-body d1 skeleton Fock (`contract_fock_deriv1*`)
    {
        // Pure nuclear-atom basis (no floating centers) for exact translational invariance,
        // plus `ctx_l5` (with floating center -1 and shared atom 0) for general verification!
        const std::vector<int> atoms_all_nuc{0, 0, 1, 2, 2, 1};
        const BasisContext ctx_nuc(shells_l5, atoms_all_nuc);

        auto verify_4c_fock_d1 = [&](const BasisContext& b, bool check_trans_inv, const char* tag) {
            const std::size_t nbf = b.nbf();
            const std::size_t mat_elems = nbf * nbf;
            const std::size_t ncoords = static_cast<std::size_t>(3 * b.natoms());
            const std::size_t out_elems = ncoords * mat_elems;

            std::vector<double> D_sym(mat_elems, 0.0);
            std::vector<double> D_gen(mat_elems, 0.0);
            for (std::size_t p = 0; p < nbf; ++p) {
                for (std::size_t q = 0; q < nbf; ++q) {
                    D_sym[p * nbf + q] = 0.12 * std::cos(0.45 * static_cast<double>(p + q + 1));
                    D_gen[p * nbf + q] =
                        0.11 * std::sin(0.65 * static_cast<double>(p + 1) -
                                        0.30 * static_cast<double>(q + 2));
                }
            }

            const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};
            Evaluator ev1(b, Operator::erfx_coulomb, 1, 0.0, erfx_p);
            ev1.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .prescale_by(1.10);

            for (int mode = 0; mode < 2; ++mode) {
                const double* D = (mode == 0) ? D_sym.data() : D_gen.data();
                const ShellBlockNorms dn = compute_shell_block_norms(b, D);

                std::vector<double> J_d(out_elems, -5.0);
                std::vector<double> K_d(out_elems, -5.0);
                gpu::contract_fock_deriv1(ev1, D, J_d.data(), K_d.data(), gpu_ws, 0.0, &dn);

                // J-only and K-only + coord_range `[2, 7)`
                const std::size_t c0 = std::min<std::size_t>(2u, ncoords);
                const std::size_t c1 = std::min<std::size_t>(7u, ncoords);
                std::vector<double> J_sub((c1 - c0) * mat_elems, -1.0);
                std::vector<double> K_sub((c1 - c0) * mat_elems, -1.0);
                gpu::contract_fock_deriv1_coord_range(
                    ev1, c0, c1, D, J_sub.data(), nullptr, gpu_ws, 0.0, &dn);
                gpu::contract_fock_deriv1_coord_range(
                    ev1, c0, c1, D, nullptr, K_sub.data(), gpu_ws, 0.0, &dn);
                for (std::size_t idx = 0; idx < (c1 - c0) * mat_elems; ++idx) {
                    st.check(J_sub[idx], J_d[c0 * mat_elems + idx], 1e-12, 1e-11,
                             "contract_fock_deriv1_coord_range J-only matches full");
                    st.check(K_sub[idx], K_d[c0 * mat_elems + idx], 1e-12, 1e-11,
                             "contract_fock_deriv1_coord_range K-only matches full");
                }

                // Exact gradient contraction identity against CPU `contract_2body_deriv1`
                const double js = 1.25, ks = 0.75;
                std::vector<double> g_cpu(ncoords, 0.0);
                contract_2body_deriv1(ev1, D, g_cpu.data(), cpu_ws, js, ks, 0.0);
                for (std::size_t x = 0; x < ncoords; ++x) {
                    double tr = 0.0;
                    const double* Jx = J_d.data() + x * mat_elems;
                    const double* Kx = K_d.data() + x * mat_elems;
                    for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                        tr += 0.5 * D[idx] * (js * Jx[idx] - ks * Kx[idx]);
                    }
                    st.check(tr, g_cpu[x], 1e-11, 1e-10, tag);
                }

                if (check_trans_inv) {
                    for (int ax = 0; ax < 3; ++ax) {
                        for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                            double sj = 0.0, sk = 0.0;
                            for (int a = 0; a < b.natoms(); ++a) {
                                const auto x = static_cast<std::size_t>(3 * a + ax);
                                sj += J_d[x * mat_elems + idx];
                                sk += K_d[x * mat_elems + idx];
                            }
                            st.check(sj, 0.0, 1e-11, 1e-11, "J_deriv translational invariance");
                            st.check(sk, 0.0, 1e-11, 1e-11, "K_deriv translational invariance");
                        }
                    }
                }
            }
        };

        verify_4c_fock_d1(ctx_l5, /*check_trans_inv=*/false,
                          "contract_fock_deriv1 (l<=5, floating -1 & shared atom)");
        verify_4c_fock_d1(ctx_nuc, /*check_trans_inv=*/true,
                          "contract_fock_deriv1 (l<=5, all-nuclear translational invariance)");

        // Non-Coulomb operator (`cgtg`) FallbackPolicy verification
        const ContractedGaussianGeminal cgtg_p{{1.1, 0.4}, {0.7, -0.2}};
        Evaluator ev_nc(ctx_l4, Operator::cgtg, 1, 0.0, cgtg_p);
        const std::size_t nbf4 = ctx_l4.nbf();
        const std::size_t nc4 = static_cast<std::size_t>(3 * ctx_l4.natoms());
        std::vector<double> D4(nbf4 * nbf4, 0.0);
        for (std::size_t idx = 0; idx < D4.size(); ++idx) {
            D4[idx] = 0.10 * std::sin(0.5 * static_cast<double>(idx + 1));
        }
        std::vector<double> J_fb(nc4 * nbf4 * nbf4, 0.0);
        std::vector<double> K_fb(nc4 * nbf4 * nbf4, 0.0);

        gpu::contract_fock_deriv1(ev_nc, D4.data(), J_fb.data(), K_fb.data(), gpu_ws, 0.0);
        std::vector<double> g_nc(nc4, 0.0);
        contract_2body_deriv1(ev_nc, D4.data(), g_nc.data(), cpu_ws, 1.15, 0.85, 0.0);
        for (std::size_t x = 0; x < nc4; ++x) {
            double tr = 0.0;
            for (std::size_t idx = 0; idx < nbf4 * nbf4; ++idx) {
                tr += 0.5 * D4[idx] *
                      (1.15 * J_fb[x * nbf4 * nbf4 + idx] - 0.85 * K_fb[x * nbf4 * nbf4 + idx]);
            }
            st.check(tr, g_nc[x], 1e-11, 1e-11,
                     "contract_fock_deriv1 native GPU cgtg matches contract_2body_deriv1");
        }
    }

    st.report("GPU Phase 14: CPHF/CPKS 1-body & 4c Fock 1st-derivative skeleton matrices");
    if (st.failed > 0) ++g_failed;
}

void test_phase15_df_cphf_deriv1_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    // Orbital basis up to l_obs = 5 (`h` shell), with shared atom 0 and floating center -1
    const std::vector<Shell> obs_shells{
        Shell({1.6, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // p on atom 0 (shared!)
        Shell({0.88},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1
        Shell({0.74},      {{3, true,  {1.0}}},        {{-0.55, 0.65, -0.25}}), // f(pure) on floating -1
        Shell({0.62},      {{4, false, {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(cart) on atom 2
        Shell({0.56},      {{5, true,  {1.0}}},        {{-0.35, -0.70, 0.60}}), // h(pure) on atom 1
    };
    const std::vector<int> obs_atoms_mixed{0, 0, 1, -1, 2, 1};
    const std::vector<int> obs_atoms_nuc{0, 0, 1, 2, 2, 1};
    const BasisContext obs_mixed(obs_shells, obs_atoms_mixed);
    const BasisContext obs_nuc(obs_shells, obs_atoms_nuc);

    // Auxiliary fitting basis up to l_aux = 6 (`i` shell), with shared atom 1 and floating center -1
    const std::vector<Shell> aux_shells{
        Shell({1.5, 0.42}, {{0, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.05},      {{1, false, {1.0}}},        {{0.75, -0.35, 0.40}}),  // p on atom 1
        Shell({0.84},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1 (shared!)
        Shell({0.72},      {{3, false, {1.0}}},        {{-0.40, 0.50, -0.30}}), // f(cart) on floating -1
        Shell({0.64},      {{4, true,  {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(pure) on atom 2
        Shell({0.58},      {{5, true,  {1.0}}},        {{0.0, 0.0, 0.0}}),      // h(pure) on atom 0
        Shell({0.52},      {{6, true,  {1.0}}},        {{0.45, 0.80, -0.55}}),  // i(pure, l=6) on atom 2
    };
    const std::vector<int> aux_atoms_mixed{0, 1, 1, -1, 2, 0, 2};
    const std::vector<int> aux_atoms_nuc{0, 1, 1, 2, 2, 0, 2};
    const BasisContext aux_mixed(aux_shells, aux_atoms_mixed);
    const BasisContext aux_nuc(aux_shells, aux_atoms_nuc);

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(65536);

    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};

    // 1. Direct CPU element-by-element verification (`l_aux <= 6, l_obs <= 5`,
    //    shared atoms, floating center -1, xs_xx & xx_xs, symmetric & general D,
    //    3-way coord_range slice concatenation, and bilinear identities)
    {
        const std::size_t nbf = obs_mixed.nbf();
        const std::size_t naux = aux_mixed.nbf();
        const int natoms = std::max(obs_mixed.natoms(), aux_mixed.natoms());
        const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
        const std::size_t mat_elems = nbf * nbf;

        std::vector<double> c_aux(naux, 0.0);
        std::vector<double> b_aux(naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            c_aux[p] = 0.17 * std::sin(0.55 * static_cast<double>(p + 1));
            b_aux[p] = 0.14 * std::cos(0.40 * static_cast<double>(p + 2));
        }
        std::vector<double> D_gen(mat_elems, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                D_gen[mu * nbf + nu] =
                    0.12 * std::sin(0.65 * static_cast<double>(mu + 1) -
                                    0.30 * static_cast<double>(nu + 2));
            }
        }
        const ShellBlockNorms dn_gen = compute_shell_block_norms(obs_mixed, D_gen.data());

        // 1a. 2c `contract_2c_deriv1_to_aux*` vs CPU `compute2c`
        Evaluator ev2c(aux_mixed, Operator::erfx_coulomb, 1, 0.0, erfx_p, BraKet::xs_xs);
        ev2c.set(CartesianShellNormalization::uniform)
            .set(SHGShellOrdering_Gaussian)
            .prescale_by(1.12);

        std::vector<double> w_gpu(ncoords * naux, -9.0);
        gpu::contract_2c_deriv1_to_aux(ev2c, c_aux.data(), w_gpu.data(), gpu_ws, 0.0);

        std::vector<double> w_ref(ncoords * naux, 0.0);
        {
            const int nsh = aux_mixed.nshells();
            const auto& sh2bf = aux_mixed.shell2bf();
            std::vector<double> tile(ev2c.max_buffer_size(), 0.0);
            for (int p = 0; p < nsh; ++p) {
                const int ap = aux_mixed.shell_atom(p);
                const std::size_t sz_p = aux_mixed.shell_size(p);
                const std::size_t bf_p = sh2bf[static_cast<std::size_t>(p)];
                for (int q = 0; q < nsh; ++q) {
                    const int aq = aux_mixed.shell_atom(q);
                    if (ap == aq) continue;
                    if (!ev2c.compute2c(p, q, tile.data(), cpu_ws, 0.0)) continue;
                    const std::size_t sz_q = aux_mixed.shell_size(q);
                    const std::size_t bf_q = sh2bf[static_cast<std::size_t>(q)];
                    const std::size_t blk_sz = sz_p * sz_q;
                    const int atoms_pq[2] = {ap, aq};
                    for (int s = 0; s < 2; ++s) {
                        if (atoms_pq[s] < 0) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto x = static_cast<std::size_t>(3 * atoms_pq[s] + ax);
                            const double* blk =
                                tile.data() + static_cast<std::size_t>(3 * s + ax) * blk_sz;
                            for (std::size_t a = 0; a < sz_p; ++a) {
                                for (std::size_t b = 0; b < sz_q; ++b) {
                                    w_ref[x * naux + bf_p + a] +=
                                        blk[a * sz_q + b] * c_aux[bf_q + b];
                                }
                            }
                        }
                    }
                }
            }
        }
        for (std::size_t idx = 0; idx < ncoords * naux; ++idx) {
            st.check(w_gpu[idx], w_ref[idx], 1e-12, 1e-11,
                     "contract_2c_deriv1_to_aux vs CPU compute2c (l_aux<=6)");
        }

        // Auto-Schwarz screening with `l_aux = 6` (`cutoff = 1e-12`)
        std::vector<double> w_scr(ncoords * naux, -4.0);
        gpu::contract_2c_deriv1_to_aux(ev2c, c_aux.data(), w_scr.data(), gpu_ws, 1e-12);
        for (std::size_t idx = 0; idx < ncoords * naux; ++idx) {
            st.check(w_scr[idx], w_ref[idx], 1e-11, 1e-11,
                     "contract_2c_deriv1_to_aux auto d1 Schwarz screening (l_aux=6)");
        }

        // 3-way `coord_range` concatenation `[0, 2)`, `[2, 6)`, `[6, ncoords)`
        std::vector<double> w_cat(ncoords * naux, -3.0);
        gpu::contract_2c_deriv1_to_aux_coord_range(
            ev2c, 0u, 2u, c_aux.data(), w_cat.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv1_to_aux_coord_range(
            ev2c, 2u, 6u, c_aux.data(), w_cat.data() + 2u * naux, gpu_ws, 0.0);
        gpu::contract_2c_deriv1_to_aux_coord_range(
            ev2c, 6u, ncoords, c_aux.data(), w_cat.data() + 6u * naux, gpu_ws, 0.0);
        for (std::size_t idx = 0; idx < ncoords * naux; ++idx) {
            st.check(w_cat[idx], w_gpu[idx], 1e-14, 1e-14,
                     "contract_2c_deriv1_to_aux_coord_range 3-way slice concatenation");
        }

        // Bilinear consistency with `gpu::contract_2c_deriv1` (`D_aux = b * c^T`)
        std::vector<double> D_aux_bc(naux * naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                D_aux_bc[p * naux + q] = b_aux[p] * c_aux[q];
            }
        }
        std::vector<double> g2c(ncoords, 0.0);
        gpu::contract_2c_deriv1(ev2c, D_aux_bc.data(), g2c.data(), gpu_ws, 0.0);
        for (std::size_t x = 0; x < ncoords; ++x) {
            double dot = 0.0;
            for (std::size_t p = 0; p < naux; ++p) {
                dot += b_aux[p] * w_gpu[x * naux + p];
            }
            st.check(dot, g2c[x], 1e-12, 1e-11,
                     "b^T * contract_2c_deriv1_to_aux(c) == contract_2c_deriv1(b * c^T)");
        }

        // 1b. 3c `contract_3c_deriv1_to_aux*` & `contract_3c_deriv1_from_aux*` across `xs_xx` & `xx_xs`
        for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
            const bool is_xs = (bk == BraKet::xs_xx);
            Evaluator ev3c(
                is_xs ? aux_mixed : obs_mixed,
                is_xs ? obs_mixed : aux_mixed,
                Operator::erfx_coulomb, 1, 0.0, erfx_p, bk);
            ev3c.set(CartesianShellNormalization::uniform)
                .set(SHGShellOrdering_Gaussian)
                .prescale_by(1.12);

            std::vector<double> v_gpu(ncoords * naux, -5.0);
            std::vector<double> J3_gpu(ncoords * mat_elems, -5.0);
            gpu::contract_3c_deriv1_to_aux(
                ev3c, D_gen.data(), v_gpu.data(), gpu_ws, 0.0, &dn_gen);
            gpu::contract_3c_deriv1_from_aux(
                ev3c, c_aux.data(), J3_gpu.data(), gpu_ws, 0.0);

            std::vector<double> v_ref(ncoords * naux, 0.0);
            std::vector<double> J3_ref(ncoords * mat_elems, 0.0);
            {
                const int nsh_aux = aux_mixed.nshells();
                const int nsh_obs = obs_mixed.nshells();
                const auto& aux_sh2bf = aux_mixed.shell2bf();
                const auto& obs_sh2bf = obs_mixed.shell2bf();
                std::vector<double> tile(ev3c.max_buffer_size(), 0.0);
                for (int p = 0; p < nsh_aux; ++p) {
                    const int ap = aux_mixed.shell_atom(p);
                    const std::size_t sz_p = aux_mixed.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    for (int i = 0; i < nsh_obs; ++i) {
                        const int ai = obs_mixed.shell_atom(i);
                        const std::size_t sz_i = obs_mixed.shell_size(i);
                        const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
                        for (int j = 0; j < nsh_obs; ++j) {
                            const int aj = obs_mixed.shell_atom(j);
                            if (ap == ai && ai == aj) continue;
                            const bool ok = is_xs
                                ? ev3c.compute3c(p, i, j, tile.data(), cpu_ws, 0.0)
                                : ev3c.compute3c(i, j, p, tile.data(), cpu_ws, 0.0);
                            if (!ok) continue;
                            const std::size_t sz_j = obs_mixed.shell_size(j);
                            const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                            const std::size_t blk_sz = sz_p * sz_i * sz_j;
                            const int slot_atoms[3] = {
                                is_xs ? ap : ai,
                                is_xs ? ai : aj,
                                is_xs ? aj : ap,
                            };
                            for (int s = 0; s < 3; ++s) {
                                if (slot_atoms[s] < 0) continue;
                                for (int ax = 0; ax < 3; ++ax) {
                                    const auto x = static_cast<std::size_t>(3 * slot_atoms[s] + ax);
                                    const double* blk =
                                        tile.data() + static_cast<std::size_t>(3 * s + ax) * blk_sz;
                                    for (std::size_t a = 0; a < sz_p; ++a) {
                                        const double ca = c_aux[bf_p + a];
                                        for (std::size_t b = 0; b < sz_i; ++b) {
                                            const std::size_t mu = bf_i + b;
                                            for (std::size_t c = 0; c < sz_j; ++c) {
                                                const std::size_t nu = bf_j + c;
                                                const std::size_t elem = is_xs
                                                    ? ((a * sz_i + b) * sz_j + c)
                                                    : ((b * sz_j + c) * sz_p + a);
                                                const double val = blk[elem];
                                                v_ref[x * naux + bf_p + a] +=
                                                    val * D_gen[mu * nbf + nu];
                                                J3_ref[(x * nbf + mu) * nbf + nu] += ca * val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (std::size_t idx = 0; idx < ncoords * naux; ++idx) {
                st.check(v_gpu[idx], v_ref[idx], 1e-12, 1e-11,
                         "contract_3c_deriv1_to_aux vs CPU compute3c (l_aux<=6, l_obs<=5)");
            }
            for (std::size_t idx = 0; idx < ncoords * mat_elems; ++idx) {
                st.check(J3_gpu[idx], J3_ref[idx], 1e-12, 1e-11,
                         "contract_3c_deriv1_from_aux vs CPU compute3c (l_aux<=6, l_obs<=5)");
            }

            // Exact plane-by-plane symmetry `J^(x),3c_{mu,nu} == J^(x),3c_{nu,mu}`
            for (std::size_t x = 0; x < ncoords; ++x) {
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    for (std::size_t nu = mu + 1; nu < nbf; ++nu) {
                        st.check(J3_gpu[(x * nbf + mu) * nbf + nu],
                                 J3_gpu[(x * nbf + nu) * nbf + mu],
                                 1e-14, 1e-14,
                                 "contract_3c_deriv1_from_aux plane symmetry");
                    }
                }
            }

            // `coord_range` `[2, 7)` slice consistency
            std::vector<double> v_sub(5u * naux, -2.0);
            std::vector<double> J3_sub(5u * mat_elems, -2.0);
            gpu::contract_3c_deriv1_to_aux_coord_range(
                ev3c, 2u, 7u, D_gen.data(), v_sub.data(), gpu_ws, 0.0, &dn_gen);
            gpu::contract_3c_deriv1_from_aux_coord_range(
                ev3c, 2u, 7u, c_aux.data(), J3_sub.data(), gpu_ws, 0.0);
            for (std::size_t idx = 0; idx < 5u * naux; ++idx) {
                st.check(v_sub[idx], v_gpu[2u * naux + idx], 1e-13, 1e-12,
                         "contract_3c_deriv1_to_aux_coord_range [2,7)");
            }
            for (std::size_t idx = 0; idx < 5u * mat_elems; ++idx) {
                st.check(J3_sub[idx], J3_gpu[2u * mat_elems + idx], 1e-13, 1e-12,
                         "contract_3c_deriv1_from_aux_coord_range [2,7)");
            }

            // Dual bilinear identity: `c^T v^(x) == Tr[D^T J^(x),3c] == contract_3c_deriv1(c, D)[x]`
            std::vector<double> g3c(ncoords, 0.0);
            gpu::contract_3c_deriv1(ev3c, c_aux.data(), D_gen.data(), g3c.data(), gpu_ws, 0.0, &dn_gen);
            for (std::size_t x = 0; x < ncoords; ++x) {
                double cv = 0.0;
                for (std::size_t p = 0; p < naux; ++p) {
                    cv += c_aux[p] * v_gpu[x * naux + p];
                }
                double dj = 0.0;
                for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                    dj += D_gen[idx] * J3_gpu[x * mat_elems + idx];
                }
                st.check(cv, g3c[x], 1e-12, 1e-11,
                         "c^T * contract_3c_deriv1_to_aux == contract_3c_deriv1");
                st.check(dj, g3c[x], 1e-12, 1e-11,
                         "Tr[D^T * contract_3c_deriv1_from_aux] == contract_3c_deriv1");
            }
        }
    }

    // 2. Complete O(N^3) RI-J CPHF/CPKS skeleton derivative matrix `J^{RI,(x)}`
    //    on all-nuclear basis: energy gradient identity & translational invariance!
    {
        const std::size_t nbf = obs_nuc.nbf();
        const std::size_t naux = aux_nuc.nbf();
        const int natoms = std::max(obs_nuc.natoms(), aux_nuc.natoms());
        const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
        const std::size_t mat_elems = nbf * nbf;

        std::vector<double> D_sym(mat_elems, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                D_sym[mu * nbf + nu] = 0.13 * std::cos(0.45 * static_cast<double>(mu + nu + 1));
            }
        }

        Evaluator ev2c_0(aux_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_1(aux_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev3c_0(aux_nuc, obs_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_1(aux_nuc, obs_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xx);

        // Compute SPD metric V = (P | Q) and Cholesky factor L (V = L L^T)
        std::vector<double> V(naux * naux, 0.0);
        gpu::compute_matrix(ev2c_0, V.data(), gpu_ws);
        std::vector<double> L(naux * naux, 0.0);
        for (std::size_t i = 0; i < naux; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = V[i * naux + j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= L[i * naux + k] * L[j * naux + k];
                }
                if (i == j) {
                    L[i * naux + i] = std::sqrt(std::max(1e-14, sum));
                } else {
                    L[i * naux + j] = sum / L[j * naux + j];
                }
            }
        }
        auto solve_metric = [&](const double* rhs, double* sol) {
            std::vector<double> y(naux, 0.0);
            for (std::size_t i = 0; i < naux; ++i) {
                double s = rhs[i];
                for (std::size_t k = 0; k < i; ++k) s -= L[i * naux + k] * y[k];
                y[i] = s / L[i * naux + i];
            }
            for (std::size_t ii = 0; ii < naux; ++ii) {
                const std::size_t i = naux - 1u - ii;
                double s = y[i];
                for (std::size_t k = i + 1u; k < naux; ++k) s -= L[k * naux + i] * sol[k];
                sol[i] = s / L[i * naux + i];
            }
        };

        std::vector<double> v0(naux, 0.0);
        std::vector<double> c0(naux, 0.0);
        gpu::contract_3c_to_aux(ev3c_0, D_sym.data(), v0.data(), gpu_ws, 0.0);
        solve_metric(v0.data(), c0.data());

        // Phase 15 contractions: `v^(x)`, `w^(x)`, `J^(x),3c`
        std::vector<double> v_d1(ncoords * naux, 0.0);
        std::vector<double> w_d1(ncoords * naux, 0.0);
        std::vector<double> J_ri_d1(ncoords * mat_elems, 0.0);
        gpu::contract_3c_deriv1_to_aux(ev3c_1, D_sym.data(), v_d1.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv1_to_aux(ev2c_1, c0.data(), w_d1.data(), gpu_ws, 0.0);
        gpu::contract_3c_deriv1_from_aux(ev3c_1, c0.data(), J_ri_d1.data(), gpu_ws, 0.0);

        // `d^(x) = V^{-1} (v^(x) - w^(x))` + Phase 12 `contract_3c_from_aux_batch`
        std::vector<double> d_d1(ncoords * naux, 0.0);
        std::vector<double> rhs(naux, 0.0);
        for (std::size_t x = 0; x < ncoords; ++x) {
            for (std::size_t p = 0; p < naux; ++p) {
                rhs[p] = v_d1[x * naux + p] - w_d1[x * naux + p];
            }
            solve_metric(rhs.data(), d_d1.data() + x * naux);
        }
        std::vector<double> J_aux_d1(ncoords * mat_elems, 0.0);
        gpu::contract_3c_from_aux_batch(
            ev3c_0, ncoords, d_d1.data(), J_aux_d1.data(), gpu_ws, 0.0);
        for (std::size_t idx = 0; idx < ncoords * mat_elems; ++idx) {
            J_ri_d1[idx] += J_aux_d1[idx];
        }

        // Analytical RI-J energy gradient reference: `g_3c - 0.5 * g_2c(c0 * c0^T)`
        std::vector<double> D_aux_cc(naux * naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                D_aux_cc[p * naux + q] = c0[p] * c0[q];
            }
        }
        std::vector<double> g3c(ncoords, 0.0);
        std::vector<double> g2c(ncoords, 0.0);
        gpu::contract_3c_deriv1(ev3c_1, c0.data(), D_sym.data(), g3c.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv1(ev2c_1, D_aux_cc.data(), g2c.data(), gpu_ws, 0.0);

        for (std::size_t x = 0; x < ncoords; ++x) {
            double e_grad = 0.0;
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                e_grad += 0.5 * D_sym[idx] * J_ri_d1[x * mat_elems + idx];
            }
            st.check(e_grad, g3c[x] - 0.5 * g2c[x], 1e-11, 1e-10,
                     "0.5 * Tr[D * J^{RI,(x)}] == analytical RI-J energy gradient");
        }

        // Exact translational invariance of every `(mu, nu)` entry of `J^{RI,(x)}`
        for (int ax = 0; ax < 3; ++ax) {
            for (std::size_t idx = 0; idx < mat_elems; ++idx) {
                double sum_a = 0.0;
                for (int a = 0; a < natoms; ++a) {
                    sum_a += J_ri_d1[static_cast<std::size_t>(3 * a + ax) * mat_elems + idx];
                }
                st.check(sum_a, 0.0, 1e-11, 1e-11,
                         "J^{RI,(x)} exact element-wise translational invariance");
            }
        }
    }

    // 3. Non-Coulomb (`Operator::cgtg`) FallbackPolicy verification
    {
        const std::vector<Shell> sh_obs_s{obs_shells[0], obs_shells[2]};
        const std::vector<int> at_obs_s{0, 1};
        const BasisContext b_obs(sh_obs_s, at_obs_s);

        const std::vector<Shell> sh_aux_s{aux_shells[0], aux_shells[2]};
        const std::vector<int> at_aux_s{0, 1};
        const BasisContext b_aux(sh_aux_s, at_aux_s);

        const ContractedGaussianGeminal cgtg_p{{1.1, 0.4}, {0.7, -0.2}};
        Evaluator ev2c_nc(b_aux, Operator::cgtg, 1, 0.0, cgtg_p, BraKet::xs_xs);
        Evaluator ev3c_nc(b_aux, b_obs, Operator::cgtg, 1, 0.0, cgtg_p, BraKet::xs_xx);

        const std::size_t nbf = b_obs.nbf();
        const std::size_t naux = b_aux.nbf();
        const std::size_t nc = 6u;
        std::vector<double> c_v(naux, 0.25);
        std::vector<double> D_m(nbf * nbf, 0.15);
        std::vector<double> w_fb(nc * naux, 0.0);
        std::vector<double> v_fb(nc * naux, 0.0);
        std::vector<double> J_fb(nc * nbf * nbf, 0.0);

        gpu::contract_2c_deriv1_to_aux(ev2c_nc, c_v.data(), w_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_deriv1_to_aux(ev3c_nc, D_m.data(), v_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_deriv1_from_aux(ev3c_nc, c_v.data(), J_fb.data(), gpu_ws, 0.0);

        for (std::size_t x = 0; x < nc; ++x) {
            double cv = 0.0, dj = 0.0;
            for (std::size_t p = 0; p < naux; ++p) cv += c_v[p] * v_fb[x * naux + p];
            for (std::size_t idx = 0; idx < nbf * nbf; ++idx) dj += D_m[idx] * J_fb[x * nbf * nbf + idx];
            st.check(cv, dj, 1e-13, 1e-12,
                     "Phase 15 CPU fallback bilinear identity c^T v^(x) == Tr[D^T J^(x),3c]");
        }
        for (int ax = 0; ax < 3; ++ax) {
            for (std::size_t p = 0; p < naux; ++p) {
                st.check(w_fb[static_cast<std::size_t>(ax) * naux + p] +
                         w_fb[static_cast<std::size_t>(3 + ax) * naux + p],
                         0.0, 1e-13, 1e-13,
                         "contract_2c_deriv1_to_aux CPU fallback translational invariance");
            }
        }
    }

    st.report("GPU Phase 15: RI-CPHF/CPKS 2c & 3c DF 1st-derivative skeleton contractions");
    if (st.failed > 0) ++g_failed;
}

void test_phase16_3c_mo_deriv_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    // `d2`-compatible orbital (`l_obs <= 4`) and auxiliary (`l_aux <= 5`) shells,
    // extended by `h` (`l_obs = 5`) and `i` (`l_aux = 6`) for `d1`!
    const std::vector<Shell> obs_sh_d2{
        Shell({1.6, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // p on atom 0 (shared!)
        Shell({0.88},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1
        Shell({0.74},      {{3, true,  {1.0}}},        {{-0.55, 0.65, -0.25}}), // f(pure) on floating -1
        Shell({0.62},      {{4, false, {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(cart) on atom 2
    };
    std::vector<Shell> obs_sh_d1 = obs_sh_d2;
    obs_sh_d1.emplace_back(
        Shell({0.56}, {{5, true, {1.0}}}, {{-0.35, -0.70, 0.60}}));            // h(pure) on atom 1

    const BasisContext obs_d2_mix(obs_sh_d2, std::vector<int>{0, 0, 1, -1, 2});
    const BasisContext obs_d1_mix(obs_sh_d1, std::vector<int>{0, 0, 1, -1, 2, 1});
    const BasisContext obs_d2_nuc(obs_sh_d2, std::vector<int>{0, 0, 1, 2, 2});

    const std::vector<Shell> aux_sh_d2{
        Shell({1.5, 0.42}, {{0, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.05},      {{1, false, {1.0}}},        {{0.75, -0.35, 0.40}}),  // p on atom 1
        Shell({0.84},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1 (shared!)
        Shell({0.72},      {{3, false, {1.0}}},        {{-0.40, 0.50, -0.30}}), // f(cart) on floating -1
        Shell({0.64},      {{4, true,  {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(pure) on atom 2
        Shell({0.58},      {{5, true,  {1.0}}},        {{0.0, 0.0, 0.0}}),      // h(pure) on atom 0
    };
    std::vector<Shell> aux_sh_d1 = aux_sh_d2;
    aux_sh_d1.emplace_back(
        Shell({0.52}, {{6, true, {1.0}}}, {{0.45, 0.80, -0.55}}));             // i(pure, l=6) on atom 2

    const BasisContext aux_d2_mix(aux_sh_d2, std::vector<int>{0, 1, 1, -1, 2, 0});
    const BasisContext aux_d1_mix(aux_sh_d1, std::vector<int>{0, 1, 1, -1, 2, 0, 2});
    const BasisContext aux_d2_nuc(aux_sh_d2, std::vector<int>{0, 1, 1, 2, 2, 0});

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws(65536);
    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};

    // 1. `d1` MO contractions & `d1` 2-index MO transformation (`l_aux <= 6, l_obs <= 5`)
    {
        const std::size_t nbf = obs_d1_mix.nbf();
        const std::size_t naux = aux_d1_mix.nbf();
        const std::size_t ncoords = 9u;
        const std::size_t nocc = 4u;
        const std::size_t nvir = 7u;
        const std::size_t mo_pair = nocc * nvir;

        std::vector<double> C_occ(nbf * nocc, 0.0);
        std::vector<double> C_vir(nbf * nvir, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t i = 0; i < nocc; ++i) {
                C_occ[mu * nocc + i] =
                    0.19 * std::cos(0.50 * static_cast<double>(mu + 1) + 0.65 * static_cast<double>(i + 1));
            }
            for (std::size_t a = 0; a < nvir; ++a) {
                C_vir[mu * nvir + a] =
                    0.16 * std::sin(0.60 * static_cast<double>(mu + 2) - 0.35 * static_cast<double>(a + 1));
            }
        }

        // General non-separable 3c MO 2-PDM `Gamma_ia` (`[naux, nocc, nvir]`)
        std::vector<double> Gamma_ia(naux * mo_pair, 0.0);
        for (std::size_t idx = 0; idx < Gamma_ia.size(); ++idx) {
            Gamma_ia[idx] = 0.14 * std::sin(0.37 * static_cast<double>(idx + 1));
        }

        // Also build rank-1 `Gamma_r1[P, i, a] = c_P * M_{i, a}` for exact reduction to `contract_3c_deriv1`
        std::vector<double> c_vec(naux, 0.0);
        std::vector<double> M_ia(mo_pair, 0.0);
        for (std::size_t p = 0; p < naux; ++p) c_vec[p] = 0.21 * std::cos(0.45 * static_cast<double>(p + 1));
        for (std::size_t idx = 0; idx < mo_pair; ++idx) M_ia[idx] = 0.18 * std::sin(0.55 * static_cast<double>(idx + 2));
        std::vector<double> Gamma_r1(naux * mo_pair, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t idx = 0; idx < mo_pair; ++idx) {
                Gamma_r1[p * mo_pair + idx] = c_vec[p] * M_ia[idx];
            }
        }
        std::vector<double> D_ao_r1(nbf * nbf, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double s = 0.0;
                for (std::size_t i = 0; i < nocc; ++i) {
                    for (std::size_t a = 0; a < nvir; ++a) {
                        s += C_occ[mu * nocc + i] * M_ia[i * nvir + a] * C_vir[nu * nvir + a];
                    }
                }
                D_ao_r1[mu * nbf + nu] = s;
            }
        }

        for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
            const bool is_xs = (bk == BraKet::xs_xx);
            Evaluator ev1(
                is_xs ? aux_d1_mix : obs_d1_mix,
                is_xs ? obs_d1_mix : aux_d1_mix,
                Operator::erfx_coulomb, 1, 0.0, erfx_p, bk);
            ev1.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .prescale_by(1.12);

            std::vector<double> B_d1(ncoords * naux * mo_pair, -7.0);
            std::vector<double> g_mo(ncoords, -7.0);
            gpu::contract_3c_mo_transform_deriv1(
                ev1, C_occ.data(), nocc, C_vir.data(), nvir, B_d1.data(), gpu_ws, 0.0);
            gpu::contract_3c_mo_deriv1(
                ev1, C_occ.data(), nocc, C_vir.data(), nvir, Gamma_ia.data(), g_mo.data(), gpu_ws, 0.0);

            // Exact duality: `<Gamma_ia, B^{(x)}> == g_mo[x]`
            for (std::size_t x = 0; x < ncoords; ++x) {
                double dot = 0.0;
                const double* Bx = B_d1.data() + x * naux * mo_pair;
                for (std::size_t idx = 0; idx < naux * mo_pair; ++idx) {
                    dot += Gamma_ia[idx] * Bx[idx];
                }
                st.check(g_mo[x], dot, 1e-11, 1e-10,
                         "contract_3c_mo_deriv1 == <Gamma_mo, contract_3c_mo_transform_deriv1>");
            }

            // 3-way `aux_range` additivity `[0, 2) + [2, 5) + [5, 7)` & `coord_range` `[2, 7)`
            if (is_xs) {
                const std::size_t off2 = aux_d1_mix.shell_bf_offset(2);
                const std::size_t off5 = aux_d1_mix.shell_bf_offset(5);
                std::vector<double> g0(ncoords, 0.0), g1(ncoords, 0.0), g2(ncoords, 0.0);
                gpu::contract_3c_mo_deriv1_aux_range(
                    ev1, 0, 2, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_ia.data(), g0.data(), gpu_ws, 0.0);
                gpu::contract_3c_mo_deriv1_aux_range(
                    ev1, 2, 5, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_ia.data() + off2 * mo_pair, g1.data(), gpu_ws, 0.0);
                gpu::contract_3c_mo_deriv1_aux_range(
                    ev1, 5, 7, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_ia.data() + off5 * mo_pair, g2.data(), gpu_ws, 0.0);
                for (std::size_t x = 0; x < ncoords; ++x) {
                    st.check(g0[x] + g1[x] + g2[x], g_mo[x], 1e-12, 1e-11,
                             "contract_3c_mo_deriv1_aux_range 3-way additivity");
                }

                std::vector<double> B_sub(5u * naux * mo_pair, -3.0);
                gpu::contract_3c_mo_transform_deriv1_coord_range(
                    ev1, 2u, 7u, C_occ.data(), nocc, C_vir.data(), nvir, B_sub.data(), gpu_ws, 0.0);
                for (std::size_t idx = 0; idx < B_sub.size(); ++idx) {
                    st.check(B_sub[idx], B_d1[2u * naux * mo_pair + idx], 1e-13, 1e-12,
                             "contract_3c_mo_transform_deriv1_coord_range [2,7)");
                }

                // Auto `d1` Schwarz screening (`cutoff = 1e-12`)
                std::vector<double> g_scr(ncoords, 0.0);
                gpu::contract_3c_mo_deriv1(
                    ev1, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_ia.data(), g_scr.data(), gpu_ws, 1e-12);
                for (std::size_t x = 0; x < ncoords; ++x) {
                    st.check(g_scr[x], g_mo[x], 1e-11, 1e-11,
                             "contract_3c_mo_deriv1 auto d1 Schwarz screening");
                }

                // Rank-1 reduction to Phase 8 `gpu::contract_3c_deriv1`
                std::vector<double> g_r1_mo(ncoords, 0.0);
                std::vector<double> g_r1_ao(ncoords, 0.0);
                gpu::contract_3c_mo_deriv1(
                    ev1, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_r1.data(), g_r1_mo.data(), gpu_ws, 0.0);
                gpu::contract_3c_deriv1(
                    ev1, c_vec.data(), D_ao_r1.data(), g_r1_ao.data(), gpu_ws, 0.0);
                for (std::size_t x = 0; x < ncoords; ++x) {
                    st.check(g_r1_mo[x], g_r1_ao[x], 1e-12, 1e-11,
                             "contract_3c_mo_deriv1 rank-1 matches contract_3c_deriv1");
                }
            }
        }
    }

    // 2. `d2` MO Hessian contraction (`l_aux <= 5, l_obs <= 4`) + Complete Analytical RI-K
    //    Nuclear Gradient & Fixed-Orbital Analytical RI-K Nuclear Hessian!
    {
        const std::size_t nbf = obs_d2_mix.nbf();
        const std::size_t naux = aux_d2_mix.nbf();
        const std::size_t ncoords = 9u;
        const std::size_t nhess = ncoords * ncoords;
        const std::size_t nocc = 3u;
        const std::size_t nvir = 5u;
        const std::size_t mo_pair = nocc * nvir;

        std::vector<double> C_occ(nbf * nocc, 0.0);
        std::vector<double> C_vir(nbf * nvir, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t i = 0; i < nocc; ++i) {
                C_occ[mu * nocc + i] =
                    0.20 * std::cos(0.55 * static_cast<double>(mu + 1) + 0.60 * static_cast<double>(i + 1));
            }
            for (std::size_t a = 0; a < nvir; ++a) {
                C_vir[mu * nvir + a] =
                    0.17 * std::sin(0.65 * static_cast<double>(mu + 2) - 0.30 * static_cast<double>(a + 1));
            }
        }

        std::vector<double> c_vec(naux, 0.0);
        std::vector<double> M_ia(mo_pair, 0.0);
        for (std::size_t p = 0; p < naux; ++p) c_vec[p] = 0.22 * std::sin(0.50 * static_cast<double>(p + 1));
        for (std::size_t idx = 0; idx < mo_pair; ++idx) M_ia[idx] = 0.19 * std::cos(0.45 * static_cast<double>(idx + 1));

        std::vector<double> Gamma_r1(naux * mo_pair, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t idx = 0; idx < mo_pair; ++idx) {
                Gamma_r1[p * mo_pair + idx] = c_vec[p] * M_ia[idx];
            }
        }
        std::vector<double> D_ao_r1(nbf * nbf, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double s = 0.0;
                for (std::size_t i = 0; i < nocc; ++i) {
                    for (std::size_t a = 0; a < nvir; ++a) {
                        s += C_occ[mu * nocc + i] * M_ia[i * nvir + a] * C_vir[nu * nvir + a];
                    }
                }
                D_ao_r1[mu * nbf + nu] = s;
            }
        }

        for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
            const bool is_xs = (bk == BraKet::xs_xx);
            Evaluator ev2(
                is_xs ? aux_d2_mix : obs_d2_mix,
                is_xs ? obs_d2_mix : aux_d2_mix,
                Operator::erfx_coulomb, 2, 0.0, erfx_p, bk);
            ev2.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .prescale_by(1.08);

            std::vector<double> h_mo(nhess, -5.0);
            std::vector<double> h_ao(nhess, 0.0);
            gpu::contract_3c_mo_deriv2(
                ev2, C_occ.data(), nocc, C_vir.data(), nvir, Gamma_r1.data(), h_mo.data(), gpu_ws, 0.0);
            gpu::contract_3c_deriv2(
                ev2, c_vec.data(), D_ao_r1.data(), h_ao.data(), gpu_ws, 0.0);
            for (std::size_t idx = 0; idx < nhess; ++idx) {
                st.check(h_mo[idx], h_ao[idx], 1e-11, 1e-10,
                         "contract_3c_mo_deriv2 rank-1 matches contract_3c_deriv2 (l_aux<=5, l_obs<=4)");
            }

            if (is_xs) {
                const std::size_t off3 = aux_d2_mix.shell_bf_offset(3);
                std::vector<double> h0(nhess, 0.0), h1(nhess, 0.0);
                gpu::contract_3c_mo_deriv2_aux_range(
                    ev2, 0, 3, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_r1.data(), h0.data(), gpu_ws, 0.0);
                gpu::contract_3c_mo_deriv2_aux_range(
                    ev2, 3, 6, C_occ.data(), nocc, C_vir.data(), nvir,
                    Gamma_r1.data() + off3 * mo_pair, h1.data(), gpu_ws, 0.0);
                for (std::size_t idx = 0; idx < nhess; ++idx) {
                    st.check(h0[idx] + h1[idx], h_mo[idx], 1e-12, 1e-11,
                             "contract_3c_mo_deriv2_aux_range 2-way additivity");
                }
            }
        }

        // Complete Analytical RI-K Gradient & Fixed-Orbital Analytical RI-K Hessian
        // Translational Invariance on All-Nuclear Basis (`obs_d2_nuc`, `aux_d2_nuc`)
        Evaluator ev2c_0(aux_d2_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_1(aux_d2_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_2(aux_d2_nuc, Operator::coulomb, 2, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev3c_0(aux_d2_nuc, obs_d2_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_1(aux_d2_nuc, obs_d2_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_2(aux_d2_nuc, obs_d2_nuc, Operator::coulomb, 2, 0.0, default_parameters{}, BraKet::xs_xx);

        std::vector<double> V(naux * naux, 0.0);
        gpu::compute_matrix(ev2c_0, V.data(), gpu_ws);
        std::vector<double> L(naux * naux, 0.0);
        for (std::size_t i = 0; i < naux; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = V[i * naux + j];
                for (std::size_t k = 0; k < j; ++k) sum -= L[i * naux + k] * L[j * naux + k];
                L[i * naux + j] = (i == j) ? std::sqrt(std::max(1e-14, sum)) : (sum / L[j * naux + j]);
            }
        }
        auto solve_V = [&](const double* rhs, double* sol) {
            std::vector<double> y(naux, 0.0);
            for (std::size_t i = 0; i < naux; ++i) {
                double s = rhs[i];
                for (std::size_t k = 0; k < i; ++k) s -= L[i * naux + k] * y[k];
                y[i] = s / L[i * naux + i];
            }
            for (std::size_t ii = 0; ii < naux; ++ii) {
                const std::size_t i = naux - 1u - ii;
                double s = y[i];
                for (std::size_t k = i + 1u; k < naux; ++k) s -= L[k * naux + i] * sol[k];
                sol[i] = s / L[i * naux + i];
            }
        };

        const std::size_t oo = nocc * nocc;
        std::vector<double> B_oo(naux * oo, 0.0);
        gpu::contract_3c_mo_transform(
            ev3c_0, C_occ.data(), nocc, C_occ.data(), nocc, B_oo.data(), gpu_ws, 0.0);

        std::vector<double> Gamma_oo(naux * oo, 0.0);
        for (std::size_t ij = 0; ij < oo; ++ij) {
            std::vector<double> col(naux, 0.0), sol(naux, 0.0);
            for (std::size_t p = 0; p < naux; ++p) col[p] = B_oo[p * oo + ij];
            solve_V(col.data(), sol.data());
            for (std::size_t p = 0; p < naux; ++p) Gamma_oo[p * oo + ij] = sol[p];
        }

        std::vector<double> D_aux_K(naux * naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                double s = 0.0;
                for (std::size_t ij = 0; ij < oo; ++ij) {
                    s += Gamma_oo[p * oo + ij] * Gamma_oo[q * oo + ij];
                }
                D_aux_K[p * naux + q] = s;
            }
        }

        // Analytical RI-K nuclear gradient (`C_bra == C_ket == C_occ` aliasing!)
        std::vector<double> g3_k(ncoords, 0.0), g2_k(ncoords, 0.0), g_rik(ncoords, 0.0);
        gpu::contract_3c_mo_deriv1(
            ev3c_1, C_occ.data(), nocc, C_occ.data(), nocc, Gamma_oo.data(), g3_k.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv1(ev2c_1, D_aux_K.data(), g2_k.data(), gpu_ws, 0.0);
        for (std::size_t x = 0; x < ncoords; ++x) g_rik[x] = -g3_k[x] + 0.5 * g2_k[x];
        for (int ax = 0; ax < 3; ++ax) {
            st.check(g_rik[0 + ax] + g_rik[3 + ax] + g_rik[6 + ax], 0.0, 1e-11, 1e-11,
                     "Analytical RI-K nuclear gradient translational invariance");
        }

        // Fixed-orbital Analytical RI-K nuclear Hessian (`H = -H3c + 0.5*H2c - R^T V^{-1} R`)
        std::vector<double> h3_k(nhess, 0.0), h2_k(nhess, 0.0);
        gpu::contract_3c_mo_deriv2(
            ev3c_2, C_occ.data(), nocc, C_occ.data(), nocc, Gamma_oo.data(), h3_k.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv2(ev2c_2, D_aux_K.data(), h2_k.data(), gpu_ws, 0.0);

        std::vector<double> B_oo_d1(ncoords * naux * oo, 0.0);
        gpu::contract_3c_mo_transform_deriv1(
            ev3c_1, C_occ.data(), nocc, C_occ.data(), nocc, B_oo_d1.data(), gpu_ws, 0.0);

        std::vector<double> R_d1 = B_oo_d1;
        for (std::size_t ij = 0; ij < oo; ++ij) {
            std::vector<double> g_col(naux, 0.0), w_d1(ncoords * naux, 0.0);
            for (std::size_t p = 0; p < naux; ++p) g_col[p] = Gamma_oo[p * oo + ij];
            gpu::contract_2c_deriv1_to_aux(ev2c_1, g_col.data(), w_d1.data(), gpu_ws, 0.0);
            for (std::size_t x = 0; x < ncoords; ++x) {
                for (std::size_t p = 0; p < naux; ++p) {
                    R_d1[(x * naux + p) * oo + ij] -= w_d1[x * naux + p];
                }
            }
        }
        std::vector<double> Vinv_R(ncoords * naux * oo, 0.0);
        for (std::size_t x = 0; x < ncoords; ++x) {
            for (std::size_t ij = 0; ij < oo; ++ij) {
                std::vector<double> col(naux, 0.0), sol(naux, 0.0);
                for (std::size_t p = 0; p < naux; ++p) col[p] = R_d1[(x * naux + p) * oo + ij];
                solve_V(col.data(), sol.data());
                for (std::size_t p = 0; p < naux; ++p) Vinv_R[(x * naux + p) * oo + ij] = sol[p];
            }
        }
        std::vector<double> h_rik(nhess, 0.0);
        for (std::size_t x = 0; x < ncoords; ++x) {
            for (std::size_t y = 0; y < ncoords; ++y) {
                double cross = 0.0;
                for (std::size_t idx = 0; idx < naux * oo; ++idx) {
                    cross += R_d1[x * naux * oo + idx] * Vinv_R[y * naux * oo + idx];
                }
                h_rik[x * ncoords + y] = -h3_k[x * ncoords + y] + 0.5 * h2_k[x * ncoords + y] - cross;
            }
        }
        for (std::size_t y = 0; y < ncoords; ++y) {
            for (int ax = 0; ax < 3; ++ax) {
                st.check(h_rik[(0 + ax) * ncoords + y] +
                         h_rik[(3 + ax) * ncoords + y] +
                         h_rik[(6 + ax) * ncoords + y],
                         0.0, 1e-10, 1e-10,
                         "Analytical fixed-orbital RI-K Hessian translational invariance");
            }
        }
    }

    // 3. Non-Coulomb (`Operator::cgtg`) FallbackPolicy verification
    {
        const BasisContext b_obs(std::vector<Shell>{obs_sh_d2[0], obs_sh_d2[2]}, std::vector<int>{0, 1});
        const BasisContext b_aux(std::vector<Shell>{aux_sh_d2[0], aux_sh_d2[2]}, std::vector<int>{0, 1});
        const ContractedGaussianGeminal cgtg_p{{1.0, 0.5}, {0.6, -0.2}};
        Evaluator ev1_nc(b_aux, b_obs, Operator::cgtg, 1, 0.0, cgtg_p, BraKet::xs_xx);
        Evaluator ev2_nc(b_aux, b_obs, Operator::cgtg, 2, 0.0, cgtg_p, BraKet::xs_xx);

        const std::size_t nbf = b_obs.nbf();
        const std::size_t naux = b_aux.nbf();
        const std::size_t nc = 6u;
        std::vector<double> C_b(nbf * 2u, 0.25);
        std::vector<double> C_k(nbf * 3u, 0.20);
        std::vector<double> G_m(naux * 6u, 0.15);
        std::vector<double> g_fb(nc, 0.0);
        std::vector<double> h_fb(nc * nc, 0.0);
        std::vector<double> B_fb(nc * naux * 6u, 0.0);

        gpu::contract_3c_mo_deriv1(ev1_nc, C_b.data(), 2u, C_k.data(), 3u, G_m.data(), g_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_mo_deriv2(ev2_nc, C_b.data(), 2u, C_k.data(), 3u, G_m.data(), h_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_mo_transform_deriv1(ev1_nc, C_b.data(), 2u, C_k.data(), 3u, B_fb.data(), gpu_ws, 0.0);

        for (std::size_t x = 0; x < nc; ++x) {
            double dot = 0.0;
            for (std::size_t idx = 0; idx < naux * 6u; ++idx) dot += G_m[idx] * B_fb[x * naux * 6u + idx];
            st.check(g_fb[x], dot, 1e-13, 1e-12,
                     "Phase 16 CPU fallback <Gamma, B^{(x)}> == g_mo[x]");
        }
        for (int ax = 0; ax < 3; ++ax) {
            st.check(h_fb[static_cast<std::size_t>(ax) * nc + 0] +
                     h_fb[static_cast<std::size_t>(3 + ax) * nc + 0],
                     0.0, 1e-13, 1e-12,
                     "contract_3c_mo_deriv2 CPU fallback translational invariance");
        }
    }

    st.report("GPU Phase 16: 3c DF MO-space d1/d2 contractions & d1 2-index MO transformation");
    if (st.failed > 0) ++g_failed;
}

void test_phase17_rik_response_and_deriv1_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    // Orbital basis up to l_obs = 5 (`h` shell), shared atom 0 + floating center -1
    const std::vector<Shell> obs_shells{
        Shell({1.6, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // p on atom 0 (shared!)
        Shell({0.88},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1
        Shell({0.74},      {{3, true,  {1.0}}},        {{-0.55, 0.65, -0.25}}), // f(pure) on floating -1
        Shell({0.62},      {{4, false, {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(cart) on atom 2
        Shell({0.56},      {{5, true,  {1.0}}},        {{-0.35, -0.70, 0.60}}), // h(pure) on atom 1
    };
    const BasisContext obs_mixed(obs_shells, std::vector<int>{0, 0, 1, -1, 2, 1});
    const BasisContext obs_nuc(obs_shells, std::vector<int>{0, 0, 1, 2, 2, 1});

    // Auxiliary basis up to l_aux = 6 (`i` shell), shared atom 1 & 2 + floating center -1
    const std::vector<Shell> aux_shells{
        Shell({1.5, 0.42}, {{0, false, {0.60, 0.50}}}, {{0.0, 0.0, 0.0}}),     // s on atom 0
        Shell({1.05},      {{1, false, {1.0}}},        {{0.75, -0.35, 0.40}}),  // p on atom 1
        Shell({0.84},      {{2, true,  {1.0}}},        {{0.75, -0.35, 0.40}}),  // d(pure) on atom 1 (shared!)
        Shell({0.72},      {{3, false, {1.0}}},        {{-0.40, 0.50, -0.30}}), // f(cart) on floating -1
        Shell({0.64},      {{4, true,  {1.0}}},        {{0.45, 0.80, -0.55}}),  // g(pure) on atom 2
        Shell({0.58},      {{5, true,  {1.0}}},        {{0.0, 0.0, 0.0}}),      // h(pure) on atom 0
        Shell({0.52},      {{6, true,  {1.0}}},        {{0.45, 0.80, -0.55}}),  // i(pure, l=6) on atom 2
    };
    const BasisContext aux_mixed(aux_shells, std::vector<int>{0, 1, 1, -1, 2, 0, 2});
    const BasisContext aux_nuc(aux_shells, std::vector<int>{0, 1, 1, 2, 2, 0, 2});

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    const std::array<double, 3> erfx_p{{0.55, 0.85, 0.30}};

    // 1. Asymmetric / Transition-Density Batch RI-K (`d0`) & 3c `d1` Half-Transform
    {
        const std::size_t nbf = obs_mixed.nbf();
        const std::size_t naux = aux_mixed.nbf();
        const std::size_t nbf2 = nbf * nbf;
        const std::size_t ncoords = 9u;
        const std::size_t nmo = 4u;
        const std::size_t nvecs = 3u;

        std::vector<double> C_left(nbf * nmo, 0.0);
        std::vector<double> C_right_batch(nvecs * nbf * nmo, 0.0);
        std::vector<double> M_gen(naux * naux, 0.0);
        std::vector<double> M_sym(naux * naux, 0.0);
        for (std::size_t i = 0; i < C_left.size(); ++i) {
            C_left[i] = 0.21 * std::cos(0.47 * static_cast<double>(i + 1));
        }
        for (std::size_t i = 0; i < C_right_batch.size(); ++i) {
            C_right_batch[i] = 0.18 * std::sin(0.37 * static_cast<double>(i + 2));
        }
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                M_sym[p * naux + q] = (p == q ? 1.15 : 0.0) +
                    0.05 * std::cos(0.31 * static_cast<double>(p + q + 1));
                M_gen[p * naux + q] = (p == q ? 1.10 : 0.0) +
                    0.04 * std::sin(0.43 * static_cast<double>(p + 1) -
                                    0.29 * static_cast<double>(q + 2));
            }
        }

        for (const BraKet bk : {BraKet::xs_xx, BraKet::xx_xs}) {
            const bool is_xs = (bk == BraKet::xs_xx);
            Evaluator ev0(
                is_xs ? aux_mixed : obs_mixed,
                is_xs ? obs_mixed : aux_mixed,
                Operator::erfx_coulomb, 0, 0.0, erfx_p, bk);
            ev0.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .prescale_by(1.11);

            Evaluator ev1(
                is_xs ? aux_mixed : obs_mixed,
                is_xs ? obs_mixed : aux_mixed,
                Operator::erfx_coulomb, 1, 0.0, erfx_p, bk);
            ev1.set(CartesianShellNormalization::uniform)
               .set(SHGShellOrdering_Gaussian)
               .prescale_by(1.09);

            // Aliased `C_left == C_right` must match `contract_3c_ri_exchange`
            std::vector<double> K_ali(nbf2, -3.0);
            std::vector<double> K_sym_ref(nbf2, -5.0);
            gpu::contract_3c_ri_exchange_asymmetric(
                ev0, M_sym.data(), C_left.data(), C_left.data(), nmo, K_ali.data(), gpu_ws, 0.0);
            gpu::contract_3c_ri_exchange(
                ev0, M_sym.data(), C_left.data(), nmo, K_sym_ref.data(), gpu_ws, 0.0);
            for (std::size_t idx = 0; idx < nbf2; ++idx) {
                st.check(K_ali[idx], K_sym_ref[idx], 1e-13, 1e-12,
                         "contract_3c_ri_exchange_asymmetric aliased matches symmetric RI-K");
            }

            // General non-symmetric batch with general non-symmetric `M_gen`
            std::vector<double> K_batch(nvecs * nbf2, -7.0);
            gpu::contract_3c_ri_exchange_asymmetric_batch(
                ev0, M_gen.data(), C_left.data(), nmo, nvecs,
                C_right_batch.data(), K_batch.data(), gpu_ws, 0.0);

            std::vector<double> B_left(naux * nbf * nmo, 0.0);
            gpu::contract_3c_half_transform(ev0, C_left.data(), nmo, B_left.data(), gpu_ws, 0.0);
            for (std::size_t b = 0; b < nvecs; ++b) {
                std::vector<double> B_rb(naux * nbf * nmo, 0.0);
                gpu::contract_3c_half_transform(
                    ev0, C_right_batch.data() + b * nbf * nmo, nmo, B_rb.data(), gpu_ws, 0.0);
                std::vector<double> K_ref_b(nbf2, 0.0);
                for (std::size_t p = 0; p < naux; ++p) {
                    for (std::size_t q = 0; q < naux; ++q) {
                        const double mpq = M_gen[p * naux + q];
                        for (std::size_t mu = 0; mu < nbf; ++mu) {
                            for (std::size_t nu = 0; nu < nbf; ++nu) {
                                double dot = 0.0;
                                for (std::size_t m = 0; m < nmo; ++m) {
                                    dot += B_left[(p * nbf + mu) * nmo + m] *
                                           B_rb[(q * nbf + nu) * nmo + m];
                                }
                                K_ref_b[mu * nbf + nu] += mpq * dot;
                            }
                        }
                    }
                }
                for (std::size_t idx = 0; idx < nbf2; ++idx) {
                    st.check(K_batch[b * nbf2 + idx], K_ref_b[idx], 1e-12, 1e-11,
                             "contract_3c_ri_exchange_asymmetric_batch vs half_transform ref");
                }
            }

            // 3c `d1` half-transform consistency with Phase 16 `contract_3c_mo_transform_deriv1`
            // and 2-way `coord_range` concatenation
            const std::size_t hd_plane = naux * nbf * nmo;
            std::vector<double> B_hd(ncoords * hd_plane, -9.0);
            std::vector<double> B_hd_sub(5u * hd_plane, -4.0);
            gpu::contract_3c_half_transform_deriv1(
                ev1, C_right_batch.data(), nmo, B_hd.data(), gpu_ws, 0.0);
            gpu::contract_3c_half_transform_deriv1_coord_range(
                ev1, 2u, 7u, C_right_batch.data(), nmo, B_hd_sub.data(), gpu_ws, 0.0);
            for (std::size_t idx = 0; idx < 5u * hd_plane; ++idx) {
                st.check(B_hd_sub[idx], B_hd[2u * hd_plane + idx], 1e-13, 1e-12,
                         "contract_3c_half_transform_deriv1_coord_range [2,7)");
            }

            std::vector<double> B_mo_d1(ncoords * naux * nmo * nmo, 0.0);
            gpu::contract_3c_mo_transform_deriv1(
                ev1, C_left.data(), nmo, C_right_batch.data(), nmo, B_mo_d1.data(), gpu_ws, 0.0);
            for (std::size_t x = 0; x < ncoords; ++x) {
                for (std::size_t p = 0; p < naux; ++p) {
                    for (std::size_t pm = 0; pm < nmo; ++pm) {
                        for (std::size_t qm = 0; qm < nmo; ++qm) {
                            double dot = 0.0;
                            for (std::size_t mu = 0; mu < nbf; ++mu) {
                                dot += C_left[mu * nmo + pm] *
                                       B_hd[((x * naux + p) * nbf + mu) * nmo + qm];
                            }
                            st.check(dot,
                                     B_mo_d1[((x * naux + p) * nmo + pm) * nmo + qm],
                                     1e-12, 1e-11,
                                     "C_left^T * B_half_deriv == contract_3c_mo_transform_deriv1");
                        }
                    }
                }
            }
        }
    }

    // 2. Direct Bounded-VRAM RI-K 1st Nuclear Derivative Skeleton AO Matrices (`K^{RI,(x)}`):
    //    3c-only (`ev_2c_d1 == nullptr`), full 3c+2c (`&ev2c_1`), analytical RI-K energy
    //    gradient identity, and exact element-wise translational invariance!
    {
        const std::size_t nbf = obs_nuc.nbf();
        const std::size_t naux = aux_nuc.nbf();
        const std::size_t nbf2 = nbf * nbf;
        const std::size_t ncoords = 9u;
        const std::size_t nocc = 3u;

        std::vector<double> C_occ(nbf * nocc, 0.0);
        for (std::size_t i = 0; i < C_occ.size(); ++i) {
            C_occ[i] = 0.22 * std::cos(0.43 * static_cast<double>(i + 1));
        }
        std::vector<double> D_occ(nbf2, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double s = 0.0;
                for (std::size_t m = 0; m < nocc; ++m) {
                    s += C_occ[mu * nocc + m] * C_occ[nu * nocc + m];
                }
                D_occ[mu * nbf + nu] = s;
            }
        }

        Evaluator ev2c_0(aux_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_1(aux_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev3c_0(aux_nuc, obs_nuc, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_1(aux_nuc, obs_nuc, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xx);

        // Invert 2c metric `V = (P | Q)` via Cholesky
        std::vector<double> V(naux * naux, 0.0);
        gpu::compute_matrix(ev2c_0, V.data(), gpu_ws);
        std::vector<double> L(naux * naux, 0.0);
        for (std::size_t i = 0; i < naux; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = V[i * naux + j];
                for (std::size_t k = 0; k < j; ++k) sum -= L[i * naux + k] * L[j * naux + k];
                L[i * naux + j] = (i == j) ? std::sqrt(std::max(1e-14, sum)) : (sum / L[j * naux + j]);
            }
        }
        std::vector<double> V_inv(naux * naux, 0.0);
        for (std::size_t col = 0; col < naux; ++col) {
            std::vector<double> y(naux, 0.0);
            for (std::size_t i = 0; i < naux; ++i) {
                double s = (i == col) ? 1.0 : 0.0;
                for (std::size_t k = 0; k < i; ++k) s -= L[i * naux + k] * y[k];
                y[i] = s / L[i * naux + i];
            }
            for (std::size_t ii = 0; ii < naux; ++ii) {
                const std::size_t i = naux - 1u - ii;
                double s = y[i];
                for (std::size_t k = i + 1u; k < naux; ++k) {
                    s -= L[k * naux + i] * V_inv[k * naux + col];
                }
                V_inv[i * naux + col] = s / L[i * naux + i];
            }
        }

        std::vector<double> K_d1_full(ncoords * nbf2, -5.0);
        std::vector<double> K_d1_sub(4u * nbf2, -3.0);
        std::vector<double> K_d1_3c_only(ncoords * nbf2, -5.0);
        gpu::contract_3c_ri_exchange_deriv1(
            ev3c_0, ev3c_1, &ev2c_1, V_inv.data(), C_occ.data(), nocc, K_d1_full.data(), gpu_ws, 0.0);
        gpu::contract_3c_ri_exchange_deriv1_coord_range(
            ev3c_0, ev3c_1, &ev2c_1, 3u, 7u, V_inv.data(), C_occ.data(), nocc, K_d1_sub.data(), gpu_ws, 0.0);
        gpu::contract_3c_ri_exchange_deriv1(
            ev3c_0, ev3c_1, nullptr, V_inv.data(), C_occ.data(), nocc, K_d1_3c_only.data(), gpu_ws, 0.0);

        for (std::size_t idx = 0; idx < 4u * nbf2; ++idx) {
            st.check(K_d1_sub[idx], K_d1_full[3u * nbf2 + idx], 1e-13, 1e-12,
                     "contract_3c_ri_exchange_deriv1_coord_range [3,7)");
        }

        // Analytical RI-K energy gradient identity: `-0.5 * Tr[D_occ * K^{RI,(x)}] == g_K^{RI}[x]`
        std::vector<double> B_ij(naux * nocc * nocc, 0.0);
        gpu::contract_3c_mo_transform(
            ev3c_0, C_occ.data(), nocc, C_occ.data(), nocc, B_ij.data(), gpu_ws, 0.0);
        std::vector<double> Gamma_rik(naux * nocc * nocc, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t ij = 0; ij < nocc * nocc; ++ij) {
                double s = 0.0;
                for (std::size_t q = 0; q < naux; ++q) {
                    s -= V_inv[p * naux + q] * B_ij[q * nocc * nocc + ij];
                }
                Gamma_rik[p * nocc * nocc + ij] = s;
            }
        }
        std::vector<double> M_2c(naux * naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            for (std::size_t q = 0; q < naux; ++q) {
                double s = 0.0;
                for (std::size_t ij = 0; ij < nocc * nocc; ++ij) {
                    s += Gamma_rik[p * nocc * nocc + ij] * Gamma_rik[q * nocc * nocc + ij];
                }
                M_2c[p * naux + q] = 0.5 * s;
            }
        }
        std::vector<double> g_3c(ncoords, 0.0), g_2c(ncoords, 0.0);
        gpu::contract_3c_mo_deriv1(
            ev3c_1, C_occ.data(), nocc, C_occ.data(), nocc, Gamma_rik.data(), g_3c.data(), gpu_ws, 0.0);
        gpu::contract_2c_deriv1(ev2c_1, M_2c.data(), g_2c.data(), gpu_ws, 0.0);

        for (std::size_t x = 0; x < ncoords; ++x) {
            double tr_3c = 0.0, tr_full = 0.0;
            for (std::size_t idx = 0; idx < nbf2; ++idx) {
                tr_3c -= 0.5 * D_occ[idx] * K_d1_3c_only[x * nbf2 + idx];
                tr_full -= 0.5 * D_occ[idx] * K_d1_full[x * nbf2 + idx];
            }
            st.check(tr_3c, g_3c[x], 1e-11, 1e-10,
                     "-0.5 * Tr[D * K^{RI,(x),3c}] == contract_3c_mo_deriv1");
            st.check(tr_full, g_3c[x] + g_2c[x], 1e-11, 1e-10,
                     "-0.5 * Tr[D * K^{RI,(x)}] == full analytical RI-K energy gradient");
        }

        // Exact element-wise translational invariance `sum_A K^{RI,(3A+ax)}_{mu,nu} == 0`
        for (int ax = 0; ax < 3; ++ax) {
            for (std::size_t idx = 0; idx < nbf2; ++idx) {
                const double sum_a =
                    K_d1_full[static_cast<std::size_t>(0 + ax) * nbf2 + idx] +
                    K_d1_full[static_cast<std::size_t>(3 + ax) * nbf2 + idx] +
                    K_d1_full[static_cast<std::size_t>(6 + ax) * nbf2 + idx];
                st.check(sum_a, 0.0, 1e-11, 1e-11,
                         "K^{RI,(x)} exact element-wise translational invariance");
            }
        }
    }

    // 3. Non-Coulomb (`Operator::cgtg`) FallbackPolicy::error vs cpu_fallback
    {
        const BasisContext b_obs(
            std::vector<Shell>{obs_shells[0], obs_shells[2]}, std::vector<int>{0, 1});
        const BasisContext b_aux(
            std::vector<Shell>{aux_shells[0], aux_shells[2]}, std::vector<int>{0, 1});
        const ContractedGaussianGeminal gem{{0.85, 1.0}};
        Evaluator ev3_0(b_aux, b_obs, Operator::cgtg, 0, 0.0, gem, BraKet::xs_xx);
        Evaluator ev3_1(b_aux, b_obs, Operator::cgtg, 1, 0.0, gem, BraKet::xs_xx);
        Evaluator ev2_1(b_aux, Operator::cgtg, 1, 0.0, gem, BraKet::xs_xs);

        const std::size_t nbf = b_obs.nbf();
        const std::size_t naux = b_aux.nbf();
        const std::size_t nc = 6u;
        std::vector<double> M(naux * naux, 0.0);
        for (std::size_t p = 0; p < naux; ++p) M[p * naux + p] = 1.0;
        std::vector<double> C_l(nbf * 2u, 0.25);
        std::vector<double> C_r(nbf * 2u, 0.18);
        std::vector<double> K_fb(nbf * nbf, 0.0);
        std::vector<double> Bhd_fb(nc * naux * nbf * 2u, 0.0);
        std::vector<double> Kd1_fb(nc * nbf * nbf, 0.0);

        gpu::contract_3c_ri_exchange_asymmetric(
            ev3_0, M.data(), C_l.data(), C_r.data(), 2u, K_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_half_transform_deriv1(
            ev3_1, C_l.data(), 2u, Bhd_fb.data(), gpu_ws, 0.0);
        gpu::contract_3c_ri_exchange_deriv1(
            ev3_0, ev3_1, &ev2_1, M.data(), C_l.data(), 2u, Kd1_fb.data(), gpu_ws, 0.0);

        for (int ax = 0; ax < 3; ++ax) {
            st.check(Kd1_fb[static_cast<std::size_t>(ax) * nbf * nbf] +
                     Kd1_fb[static_cast<std::size_t>(3 + ax) * nbf * nbf],
                     0.0, 1e-13, 1e-12,
                     "contract_3c_ri_exchange_deriv1 CPU fallback translational invariance");
        }
    }

    st.report("GPU Phase 17: asymmetric batch RI-K, 3c d1 half-transform & direct RI-K d1 matrices");
    if (st.failed > 0) ++g_failed;
}

void test_phase18_4c_block_and_mo_transform_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    const std::vector<Shell> sh_d0{
        Shell({1.6, 0.45}, {{0, false, {0.65, 0.45}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.1, 0.35}, {{1, false, {0.60, 0.50}}}, {{0.65, -0.30, 0.35}}),
        Shell({0.88},      {{2, true,  {1.0}}},        {{-0.45, 0.55, -0.25}}),
        Shell({0.70},      {{4, true,  {1.0}}},        {{0.30, -0.50, 0.65}}),
        Shell({0.58},      {{6, true,  {1.0}}},        {{-0.35, -0.45, -0.55}}),
    };
    const BasisContext ctx_d0(sh_d0, std::vector<int>{0, 1, 2, 0, 1});

    const std::vector<Shell> sh_d1{
        sh_d0[0], sh_d0[1], sh_d0[2], sh_d0[3],
        Shell({0.62}, {{5, true, {1.0}}}, {{-0.35, -0.45, -0.55}}),
    };
    const BasisContext ctx_d1(sh_d1, std::vector<int>{0, 1, 2, 0, 1});

    const std::vector<Shell> sh_d2{sh_d0[0], sh_d0[1], sh_d0[2], sh_d0[3]};
    const BasisContext ctx_d2(sh_d2, std::vector<int>{0, 1, 2, 0});

    const std::vector<Shell> sh_ket_dual{
        Shell({1.3},  {{0, false, {1.0}}}, {{0.20, 0.15, -0.10}}),
        Shell({0.92}, {{2, false, {1.0}}}, {{-0.30, 0.45, 0.25}}),
        Shell({0.76}, {{3, true,  {1.0}}}, {{0.50, -0.25, -0.40}}),
    };
    const BasisContext ctx_ket_dual(sh_ket_dual, std::vector<int>{0, 1, 2});

    Workspace cpu_ws;
    gpu::Workspace gpu_ws(0);

    auto ref_4c_block = [&](const Evaluator& ev,
                            int s1_b, int s1_e, int s2_b, int s2_e,
                            int s3_b, int s3_e, int s4_b, int s4_e,
                            double cut, std::vector<double>& out_ref) {
        const BasisContext& b_ctx = ev.bra_basis();
        const BasisContext& k_ctx = ev.ket_basis();
        const std::size_t n1 = b_ctx.shell_range_nbf(s1_b, s1_e);
        const std::size_t n2 = b_ctx.shell_range_nbf(s2_b, s2_e);
        const std::size_t n3 = k_ctx.shell_range_nbf(s3_b, s3_e);
        const std::size_t n4 = k_ctx.shell_range_nbf(s4_b, s4_e);
        const std::size_t nsets = ev.nshellsets();
        const std::size_t vol = n1 * n2 * n3 * n4;
        out_ref.assign(nsets * vol, 0.0);

        const auto& b_off = b_ctx.shell2bf();
        const auto& k_off = k_ctx.shell2bf();
        const std::size_t bf1 = b_off[static_cast<std::size_t>(s1_b)];
        const std::size_t bf2 = b_off[static_cast<std::size_t>(s2_b)];
        const std::size_t bf3 = k_off[static_cast<std::size_t>(s3_b)];
        const std::size_t bf4 = k_off[static_cast<std::size_t>(s4_b)];
        std::vector<double> tile(ev.max_buffer_size(), 0.0);

        for (int i1 = s1_b; i1 < s1_e; ++i1) {
            const std::size_t sz1 = b_ctx.shell_size(i1);
            const std::size_t r1 = b_off[static_cast<std::size_t>(i1)] - bf1;
            for (int i2 = s2_b; i2 < s2_e; ++i2) {
                const std::size_t sz2 = b_ctx.shell_size(i2);
                const std::size_t r2 = b_off[static_cast<std::size_t>(i2)] - bf2;
                for (int i3 = s3_b; i3 < s3_e; ++i3) {
                    const std::size_t sz3 = k_ctx.shell_size(i3);
                    const std::size_t r3 = k_off[static_cast<std::size_t>(i3)] - bf3;
                    for (int i4 = s4_b; i4 < s4_e; ++i4) {
                        if (!ev.compute2(i1, i2, i3, i4, tile.data(), cpu_ws, cut)) continue;
                        const std::size_t sz4 = k_ctx.shell_size(i4);
                        const std::size_t r4 = k_off[static_cast<std::size_t>(i4)] - bf4;
                        const std::size_t bsz = sz1 * sz2 * sz3 * sz4;
                        for (std::size_t set = 0; set < nsets; ++set) {
                            double* dst = out_ref.data() + set * vol;
                            const double* src = tile.data() + set * bsz;
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    for (std::size_t c = 0; c < sz3; ++c) {
                                        std::copy_n(
                                            src + ((a * sz2 + b) * sz3 + c) * sz4,
                                            sz4,
                                            dst + (((r1 + a) * n2 + (r2 + b)) * n3 + (r3 + c)) * n4 + r4);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    // 1. `compute4c_block` (`d0` l<=6, `d1` l<=5, `d2` l<=4, dual-basis, Schwarz)
    {
        const std::array<double, 3> erfx_p{{0.60, 0.35, 0.65}};
        Evaluator ev0(ctx_d0, Operator::erfx_coulomb, 0, 0.0, erfx_p);
        ev0.set(CartesianShellNormalization::uniform);
        ev0.set(SHGShellOrdering_Gaussian);
        ev0.prescale_by(0.85);
        SchwarzBounds sb0(
            ctx_d0, Operator::erfx_coulomb, 0, erfx_p,
            CartesianShellNormalization::uniform, SHGShellOrdering_Gaussian);
        ev0.set_schwarz_bounds(&sb0);

        std::vector<double> ref0, got0;
        ref_4c_block(ev0, 0, 5, 1, 5, 0, 4, 1, 5, 1e-8, ref0);
        got0.assign(ref0.size(), -9.0);
        gpu::compute4c_block(ev0, 0, 5, 1, 5, 0, 4, 1, 5, got0.data(), gpu_ws, 1e-8);
        for (std::size_t i = 0; i < ref0.size(); ++i) {
            st.check(got0[i], ref0[i], 1e-13, 1e-12, "compute4c_block d0 (l<=6, Schwarz)");
        }

        Evaluator ev1(ctx_d1, Operator::erf_coulomb, 1, 0.0, 0.55);
        SchwarzBounds sb1(ctx_d1, Operator::erf_coulomb, 1, 0.55);
        ev1.set_schwarz_bounds(&sb1);
        std::vector<double> ref1, got1;
        ref_4c_block(ev1, 1, 5, 0, 4, 0, 5, 1, 4, 1e-9, ref1);
        got1.assign(ref1.size(), -9.0);
        gpu::compute4c_block(ev1, 1, 5, 0, 4, 0, 5, 1, 4, got1.data(), gpu_ws, 1e-9);
        for (std::size_t i = 0; i < ref1.size(); ++i) {
            st.check(got1[i], ref1[i], 1e-13, 1e-12, "compute4c_block d1 (l<=5, 12 sets)");
        }

        Evaluator ev2(ctx_d2, Operator::erfc_coulomb, 2, 0.0, 0.50);
        SchwarzBounds sb2(ctx_d2, Operator::erfc_coulomb, 2, 0.50);
        ev2.set_schwarz_bounds(&sb2);
        std::vector<double> ref2, got2;
        ref_4c_block(ev2, 0, 4, 0, 4, 1, 4, 0, 3, 1e-9, ref2);
        got2.assign(ref2.size(), -9.0);
        gpu::compute4c_block(ev2, 0, 4, 0, 4, 1, 4, 0, 3, got2.data(), gpu_ws, 1e-9);
        for (std::size_t i = 0; i < ref2.size(); ++i) {
            st.check(got2[i], ref2[i], 1e-12, 1e-11, "compute4c_block d2 (l<=4, 78 sets)");
        }

        Evaluator ev_dual(ctx_d2, ctx_ket_dual, Operator::coulomb, 1, 0.0);
        std::vector<double> ref_du, got_du;
        ref_4c_block(ev_dual, 0, 4, 1, 4, 0, 3, 0, 3, 0.0, ref_du);
        got_du.assign(ref_du.size(), -9.0);
        gpu::compute4c_block(ev_dual, 0, 4, 1, 4, 0, 3, 0, 3, got_du.data(), gpu_ws, 0.0);
        for (std::size_t i = 0; i < ref_du.size(); ++i) {
            st.check(got_du[i], ref_du[i], 1e-13, 1e-12, "compute4c_block dual-basis d1");
        }
    }

    // 2. `contract_4c_half_transform*` & `contract_4c_mo_transform*` (MP2 & Fock energy)
    {
        const std::size_t nbf = ctx_d2.nbf();
        const std::size_t n1 = 3u, n2 = 4u, n3 = 2u, n4 = 5u;
        std::vector<double> C1(nbf * n1), C2(nbf * n2), C3(nbf * n3), C4(nbf * n4);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t p = 0; p < n1; ++p) C1[mu * n1 + p] = 0.22 * std::sin(0.6 * double(mu + 1) + 0.4 * double(p + 1));
            for (std::size_t q = 0; q < n2; ++q) C2[mu * n2 + q] = 0.20 * std::cos(0.5 * double(mu + 2) - 0.3 * double(q + 1));
            for (std::size_t r = 0; r < n3; ++r) C3[mu * n3 + r] = 0.24 * std::sin(0.7 * double(mu + 1) - 0.5 * double(r + 2));
            for (std::size_t s = 0; s < n4; ++s) C4[mu * n4 + s] = 0.19 * std::cos(0.4 * double(mu + 3) + 0.6 * double(s + 1));
        }

        const std::array<double, 3> erfx_p{{0.55, 0.40, 0.60}};
        Evaluator ev(ctx_d2, Operator::erfx_coulomb, 0, 0.0, erfx_p);
        ev.prescale_by(0.90);

        std::vector<double> ao_4c(nbf * nbf * nbf * nbf, 0.0);
        gpu::compute4c_block(ev, 0, 4, 0, 4, 0, 4, 0, 4, ao_4c.data(), gpu_ws, 0.0);

        std::vector<double> half_gpu(nbf * nbf * n3 * n4, -1.0);
        gpu::contract_4c_half_transform(ev, C3.data(), n3, C4.data(), n4, half_gpu.data(), gpu_ws, 0.0);

        // 3-way `bra_shell_range` concatenation
        std::vector<double> half_cat(nbf * nbf * n3 * n4, -2.0);
        const std::size_t n_a = ctx_d2.shell_range_nbf(0, 1);
        const std::size_t n_b = ctx_d2.shell_range_nbf(1, 3);
        gpu::contract_4c_half_transform_bra_shell_range(
            ev, 0, 1, C3.data(), n3, C4.data(), n4, half_cat.data(), gpu_ws, 0.0);
        gpu::contract_4c_half_transform_bra_shell_range(
            ev, 1, 3, C3.data(), n3, C4.data(), n4, half_cat.data() + n_a * nbf * n3 * n4, gpu_ws, 0.0);
        gpu::contract_4c_half_transform_bra_shell_range(
            ev, 3, 4, C3.data(), n3, C4.data(), n4, half_cat.data() + (n_a + n_b) * nbf * n3 * n4, gpu_ws, 0.0);
        for (std::size_t i = 0; i < half_gpu.size(); ++i) {
            st.check(half_cat[i], half_gpu[i], 1e-14, 1e-13, "contract_4c_half_transform_bra_shell_range concat");
        }

        // Reference half-transform & full MO transform from `ao_4c`
        std::vector<double> half_ref(nbf * nbf * n3 * n4, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                for (std::size_t kap = 0; kap < nbf; ++kap) {
                    for (std::size_t lam = 0; lam < nbf; ++lam) {
                        const double g = ao_4c[((mu * nbf + nu) * nbf + kap) * nbf + lam];
                        for (std::size_t r = 0; r < n3; ++r) {
                            const double gcr = g * C3[kap * n3 + r];
                            for (std::size_t s = 0; s < n4; ++s) {
                                half_ref[((mu * nbf + nu) * n3 + r) * n4 + s] += gcr * C4[lam * n4 + s];
                            }
                        }
                    }
                }
            }
        }
        for (std::size_t i = 0; i < half_gpu.size(); ++i) {
            st.check(half_gpu[i], half_ref[i], 1e-13, 1e-12, "contract_4c_half_transform vs AO reference");
        }

        std::vector<double> mo_gpu(n1 * n2 * n3 * n4, -1.0);
        gpu::contract_4c_mo_transform(
            ev, C1.data(), n1, C2.data(), n2, C3.data(), n3, C4.data(), n4, mo_gpu.data(), gpu_ws, 0.0);

        std::vector<double> mo_cat(n1 * n2 * n3 * n4, -2.0);
        const std::size_t s234 = n2 * n3 * n4;
        gpu::contract_4c_mo_transform_bra_mo_range(
            ev, 0u, 1u, C1.data(), n1, C2.data(), n2, C3.data(), n3, C4.data(), n4, mo_cat.data(), gpu_ws, 0.0);
        gpu::contract_4c_mo_transform_bra_mo_range(
            ev, 1u, 3u, C1.data(), n1, C2.data(), n2, C3.data(), n3, C4.data(), n4, mo_cat.data() + s234, gpu_ws, 0.0);
        for (std::size_t i = 0; i < mo_gpu.size(); ++i) {
            st.check(mo_cat[i], mo_gpu[i], 1e-14, 1e-13, "contract_4c_mo_transform_bra_mo_range concat");
        }

        std::vector<double> mo_ref(n1 * n2 * n3 * n4, 0.0);
        for (std::size_t p = 0; p < n1; ++p) {
            for (std::size_t q = 0; q < n2; ++q) {
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    const double cp = C1[mu * n1 + p];
                    for (std::size_t nu = 0; nu < nbf; ++nu) {
                        const double cpq = cp * C2[nu * n2 + q];
                        const double* hr = half_ref.data() + (mu * nbf + nu) * n3 * n4;
                        double* mr = mo_ref.data() + (p * n2 + q) * n3 * n4;
                        for (std::size_t rs = 0; rs < n3 * n4; ++rs) mr[rs] += cpq * hr[rs];
                    }
                }
            }
        }
        for (std::size_t i = 0; i < mo_gpu.size(); ++i) {
            st.check(mo_gpu[i], mo_ref[i], 1e-13, 1e-12, "contract_4c_mo_transform vs reference");
        }

        // Aliased active-space `(C1 == C2 == C3 == C4)` 2e energy == `0.5 * Tr[D * (J - 0.5*K)]`
        std::vector<double> eri_oo(n1 * n1 * n1 * n1, 0.0);
        gpu::contract_4c_mo_transform(
            ev, C1.data(), n1, C1.data(), n1, C1.data(), n1, C1.data(), n1, eri_oo.data(), gpu_ws, 0.0);
        double e_mo = 0.0;
        for (std::size_t i = 0; i < n1; ++i) {
            for (std::size_t j = 0; j < n1; ++j) {
                const double iijj = eri_oo[((i * n1 + i) * n1 + j) * n1 + j];
                const double ijji = eri_oo[((i * n1 + j) * n1 + j) * n1 + i];
                e_mo += 2.0 * iijj - ijji;
            }
        }
        std::vector<double> D_occ(nbf * nbf, 0.0), J_ao(nbf * nbf, 0.0), K_ao(nbf * nbf, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double s = 0.0;
                for (std::size_t i = 0; i < n1; ++i) s += 2.0 * C1[mu * n1 + i] * C1[nu * n1 + i];
                D_occ[mu * nbf + nu] = s;
            }
        }
        gpu::contract_fock(ev, D_occ.data(), J_ao.data(), K_ao.data(), gpu_ws, 0.0);
        double e_fock = 0.0;
        for (std::size_t idx = 0; idx < nbf * nbf; ++idx) {
            e_fock += 0.5 * D_occ[idx] * (J_ao[idx] - 0.5 * K_ao[idx]);
        }
        st.check(e_mo, e_fock, 1e-12, 1e-12, "4c MO active-space 2e energy == 0.5*Tr[D*(J-0.5*K)]");
    }

    // 3. Non-Coulomb (`Operator::cgtg`) FallbackPolicy verification
    {
        const BasisContext b_sm(std::vector<Shell>{sh_d0[0], sh_d0[1]}, std::vector<int>{0, 1});
        const ContractedGaussianGeminal cgtg_p{{1.0, 0.5}, {0.6, -0.2}};
        Evaluator ev_nc(b_sm, Operator::cgtg, 0, 0.0, cgtg_p, BraKet::xx_xx);
        const std::size_t nbf = b_sm.nbf();
        std::vector<double> C_sm(nbf * 2u, 0.30);
        std::vector<double> blk_fb(nbf * nbf * nbf * nbf, 0.0);
        std::vector<double> half_fb(nbf * nbf * 4u, 0.0);
        std::vector<double> mo_fb(16u, 0.0);

        gpu::compute4c_block(ev_nc, 0, 2, 0, 2, 0, 2, 0, 2, blk_fb.data(), gpu_ws, 0.0);
        gpu::contract_4c_half_transform(ev_nc, C_sm.data(), 2u, C_sm.data(), 2u, half_fb.data(), gpu_ws, 0.0);
        gpu::contract_4c_mo_transform(
            ev_nc, C_sm.data(), 2u, C_sm.data(), 2u, C_sm.data(), 2u, C_sm.data(), 2u, mo_fb.data(), gpu_ws, 0.0);
        double ref_0000 = 0.0;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                ref_0000 += C_sm[mu * 2u] * C_sm[nu * 2u] * half_fb[(mu * nbf + nu) * 4u];
            }
        }
        st.check(mo_fb[0], ref_0000, 1e-13, 1e-12, "Phase 18 cgtg native GPU consistency");
    }

    st.report("GPU Phase 18: 4c block evaluation (d0..d2) & O(N^5) non-RI 4c AO->MO transformation");
    if (st.failed > 0) ++g_failed;
}

void test_complete_coverage_operators_blocks_schwarz_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;

    const std::vector<Shell> obs_shells{
        Shell({1.6, 0.45}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}}),
        Shell({1.1, 0.35}, {{1, false, {0.65, 0.45}}}, {{0.7, -0.3, 0.4}}),
        Shell({0.85}, {{2, true, {1.0}}}, {{-0.4, 0.6, -0.2}}),
    };
    const std::vector<int> obs_atoms{0, 1, 2};
    const BasisContext obs_ctx(obs_shells, obs_atoms);
    const std::size_t nbf = obs_ctx.nbf();
    const int nsh = obs_ctx.nshells();

    const std::vector<Shell> aux_shells{
        Shell({1.4}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}),
        Shell({0.95}, {{2, true, {1.0}}}, {{0.5, -0.2, 0.3}}),
    };
    const BasisContext aux_ctx(aux_shells, std::vector<int>{0, 1});
    const std::size_t naux = aux_ctx.nbf();
    const int naux_sh = aux_ctx.nshells();

    gpu::Workspace gpu_ws(0, gpu::FallbackPolicy::error);
    Workspace cpu_ws;

    // 1. All 7 general two-body operators natively on GPU under FallbackPolicy::error
    const ContractedGaussianGeminal gem_pos{{1.2, 0.55}, {0.45, 0.30}};
    const ContractedGaussianGeminal gem_mix{{1.2, 0.55}, {0.45, -0.30}};
    auto make_gen_ev = [&](int idx, const BasisContext& b1, const BasisContext& b2, BraKet bk, int d) {
        switch (idx) {
        case 0: return Evaluator(b1, b2, Operator::delta, d, 0.0, default_parameters{}, bk);
        case 1: return Evaluator(b1, b2, Operator::cgtg, d, 0.0, gem_mix, bk);
        case 2: return Evaluator(b1, b2, Operator::cgtg_x_coulomb, d, 0.0, gem_pos, bk);
        case 3: return Evaluator(b1, b2, Operator::delcgtg2, d, 0.0, gem_mix, bk);
        case 4: return Evaluator(b1, b2, Operator::r12, d, 0.0, default_parameters{}, bk);
        case 5: return Evaluator(b1, b2, Operator::stg, d, 0.0, 0.75, bk);
        default: return Evaluator(b1, b2, Operator::stg_x_coulomb, d, 0.0, 0.65, bk);
        }
    };

    std::vector<double> D1(nbf * nbf, 0.0), D2(nbf * nbf, 0.0), D_batch(2 * nbf * nbf, 0.0);
    for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
            D1[i * nbf + j] = 0.08 * static_cast<double>((i + 1) + (j + 1));
            D2[i * nbf + j] = 0.05 * static_cast<double>(2 * (i + 1) - (j + 1));
            D_batch[i * nbf + j] = D1[i * nbf + j];
            D_batch[nbf * nbf + i * nbf + j] = D2[i * nbf + j];
        }
    }

    for (int op_i = 0; op_i < 7; ++op_i) {
        Evaluator ev2c = make_gen_ev(op_i, aux_ctx, aux_ctx, BraKet::xs_xs, 0);
        std::vector<double> m_gpu(naux * naux, 0.0), m_cpu(naux * naux, 0.0);
        gpu::compute2c_block(ev2c, 0, naux_sh, 0, naux_sh, m_gpu.data(), gpu_ws, 0.0);
        ev2c.compute_matrix(m_cpu.data(), cpu_ws);
        for (std::size_t k = 0; k < m_gpu.size(); ++k) {
            st.check(m_gpu[k], m_cpu[k], 1e-12, 1e-12, "general 2c d0 op_" + std::to_string(op_i));
        }

        Evaluator ev4c = make_gen_ev(op_i, obs_ctx, obs_ctx, BraKet::xx_xx, 0);
        std::vector<double> J_gpu(nbf * nbf, 0.0), K_gpu(nbf * nbf, 0.0);
        std::vector<double> J_cpu(nbf * nbf, 0.0), K_cpu(nbf * nbf, 0.0);
        gpu::contract_fock(ev4c, D1.data(), J_gpu.data(), K_gpu.data(), gpu_ws, 0.0);
        contract_fock(ev4c, D1.data(), J_cpu.data(), K_cpu.data(), cpu_ws, 0.0);
        for (std::size_t k = 0; k < nbf * nbf; ++k) {
            st.check(J_gpu[k], J_cpu[k], 1e-12, 1e-12, "general 4c J op_" + std::to_string(op_i));
            st.check(K_gpu[k], K_cpu[k], 1e-12, 1e-12, "general 4c K op_" + std::to_string(op_i));
        }
    }

    // 2. `compute1e_block` & `compute1e_compact_block` (`d0..d2`, zero-charge center + opVop d2)
    {
        const PointCharges charges{
            {4.0, {{0.0, 0.0, 0.0}}},
            {0.0, {{0.35, -0.15, 0.20}}},
            {2.5, {{0.7, -0.3, 0.4}}},
        };
        for (Operator op : {Operator::overlap, Operator::kinetic, Operator::emultipole2,
                            Operator::sphemultipole, Operator::nuclear, Operator::opVop}) {
            for (int d = 0; d <= 2; ++d) {
                Evaluator ev1 = (op == Operator::nuclear || op == Operator::opVop)
                                    ? Evaluator(obs_ctx, op, d, 0.0, charges)
                                    : Evaluator(obs_ctx, op, d, 0.0);
                const std::size_t sub_bra = obs_ctx.shell_range_nbf(0, 2);
                const std::size_t sub_ket = obs_ctx.shell_range_nbf(1, 3);
                const std::size_t nfull = ev1.nshellsets();
                const std::size_t ncomp = ev1.ncompact_shellsets();

                std::vector<double> got_full(nfull * sub_bra * sub_ket, -1.0);
                std::vector<double> got_comp(ncomp * sub_bra * sub_ket, -2.0);
                gpu::compute1e_block(ev1, 0, 2, 1, 3, got_full.data(), gpu_ws);
                gpu::compute1e_compact_block(ev1, 0, 2, 1, 3, got_comp.data(), gpu_ws);

                std::vector<double> sh_buf(ev1.max_buffer_size(), 0.0);
                std::size_t r_off = 0;
                for (int si = 0; si < 2; ++si) {
                    const std::size_t ni = obs_ctx.shell_size(si);
                    std::size_t c_off = 0;
                    for (int sj = 1; sj < 3; ++sj) {
                        const std::size_t nj = obs_ctx.shell_size(sj);
                        ev1.compute1(si, sj, sh_buf.data(), cpu_ws);
                        for (std::size_t set = 0; set < nfull; ++set) {
                            for (std::size_t a = 0; a < ni; ++a) {
                                for (std::size_t b = 0; b < nj; ++b) {
                                    st.check(
                                        got_full[(set * sub_bra + (r_off + a)) * sub_ket + (c_off + b)],
                                        sh_buf[(set * ni + a) * nj + b],
                                        1e-12, 1e-12, "compute1e_block vs compute1");
                                }
                            }
                        }
                        ev1.compute1_compact(si, sj, sh_buf.data(), cpu_ws);
                        for (std::size_t set = 0; set < ncomp; ++set) {
                            for (std::size_t a = 0; a < ni; ++a) {
                                for (std::size_t b = 0; b < nj; ++b) {
                                    st.check(
                                        got_comp[(set * sub_bra + (r_off + a)) * sub_ket + (c_off + b)],
                                        sh_buf[(set * ni + a) * nj + b],
                                        1e-12, 1e-12, "compute1e_compact_block vs compute1_compact");
                                }
                            }
                        }
                        c_off += nj;
                    }
                    r_off += ni;
                }
            }
        }
    }

    // 3. `contract_fock_deriv1_batch` & `contract_fock_deriv1_batch_coord_range`
    for (int k = 0; k < 2; ++k) {
        Evaluator ev_d1 = (k == 0)
                              ? Evaluator(obs_ctx, Operator::coulomb, 1, 0.0)
                              : Evaluator(obs_ctx, Operator::stg_x_coulomb, 1, 0.0, 0.65);
        const std::size_t nc = 3u * static_cast<std::size_t>(obs_ctx.natoms());
        const std::size_t slice = nc * nbf * nbf;
        std::vector<double> Jb(2 * slice, 0.0), Kb(2 * slice, 0.0);
        gpu::contract_fock_deriv1_batch(
            ev_d1, 2u, D_batch.data(), Jb.data(), Kb.data(), gpu_ws, 0.0);

        std::vector<double> J1(slice, 0.0), K1(slice, 0.0), J2(slice, 0.0), K2(slice, 0.0);
        gpu::contract_fock_deriv1(ev_d1, D1.data(), J1.data(), K1.data(), gpu_ws, 0.0);
        gpu::contract_fock_deriv1(ev_d1, D2.data(), J2.data(), K2.data(), gpu_ws, 0.0);
        for (std::size_t i = 0; i < slice; ++i) {
            st.check(Jb[i], J1[i], 1e-12, 1e-12, "contract_fock_deriv1_batch J[0]");
            st.check(Kb[i], K1[i], 1e-12, 1e-12, "contract_fock_deriv1_batch K[0]");
            st.check(Jb[slice + i], J2[i], 1e-12, 1e-12, "contract_fock_deriv1_batch J[1]");
            st.check(Kb[slice + i], K2[i], 1e-12, 1e-12, "contract_fock_deriv1_batch K[1]");
        }

        const std::size_t sub_c = 4u;
        std::vector<double> Jsub(2 * sub_c * nbf * nbf, 0.0), Ksub(2 * sub_c * nbf * nbf, 0.0);
        gpu::contract_fock_deriv1_batch_coord_range(
            ev_d1, 2u, 2u + sub_c, 2u, D_batch.data(), Jsub.data(), Ksub.data(), gpu_ws, 0.0);
        for (std::size_t d = 0; d < 2u; ++d) {
            for (std::size_t idx = 0; idx < sub_c * nbf * nbf; ++idx) {
                st.check(Jsub[d * sub_c * nbf * nbf + idx],
                         Jb[d * slice + 2u * nbf * nbf + idx],
                         1e-13, 1e-13, "contract_fock_deriv1_batch_coord_range J");
                st.check(Ksub[d * sub_c * nbf * nbf + idx],
                         Kb[d * slice + 2u * nbf * nbf + idx],
                         1e-13, 1e-13, "contract_fock_deriv1_batch_coord_range K");
            }
        }
    }

    // 4. `compute_pair_schwarz_norms` & `compute_aux_schwarz_norms`
    {
        const std::size_t npairs =
            static_cast<std::size_t>(nsh) * (static_cast<std::size_t>(nsh) + 1u) / 2u;
        SchwarzBounds sb_yuk(obs_ctx, aux_ctx, Operator::stg_x_coulomb, 0, 0.65);
        Evaluator ev4_yuk(obs_ctx, Operator::stg_x_coulomb, 0, 0.0, 0.65);
        Evaluator ev3_yuk(aux_ctx, obs_ctx, Operator::stg_x_coulomb, 0, 0.0, 0.65, BraKet::xs_xx);
        std::vector<double> pnorms(npairs, 0.0), anorms(static_cast<std::size_t>(naux_sh), 0.0);
        gpu::compute_pair_schwarz_norms(ev4_yuk, pnorms.data(), gpu_ws);
        gpu::compute_aux_schwarz_norms(ev3_yuk, anorms.data(), gpu_ws);
        std::size_t tri = 0;
        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j <= i; ++j, ++tri) {
                st.check(pnorms[tri], sb_yuk.schwarz_norm(i, j), 1e-13, 1e-12,
                         "compute_pair_schwarz_norms vs SchwarzBounds");
            }
        }
        for (int p = 0; p < naux_sh; ++p) {
            st.check(anorms[static_cast<std::size_t>(p)], sb_yuk.aux_schwarz_norm(p), 1e-13, 1e-12,
                     "compute_aux_schwarz_norms vs SchwarzBounds");
        }

        Evaluator ev_r12(obs_ctx, Operator::r12, 0, 0.0);
        Evaluator ev_mix(obs_ctx, Operator::cgtg, 0, 0.0, gem_mix);
        expect_throws<std::invalid_argument>(
            [&] { gpu::compute_pair_schwarz_norms(ev_r12, pnorms.data(), gpu_ws); },
            "compute_pair_schwarz_norms rejects indefinite r12");
        expect_throws<std::invalid_argument>(
            [&] { gpu::compute_pair_schwarz_norms(ev_mix, pnorms.data(), gpu_ws); },
            "compute_pair_schwarz_norms rejects mixed-sign cgtg");
    }

    st.report("GPU Complete Coverage: 22 operators, 1e d0..d2 blocks, batch Fock deriv1 & GPU Schwarz");
    if (st.failed > 0) ++g_failed;
}

void test_options_v2_unified_contractions_gpu()
{
    using namespace libaoint;

    const Shell s0({1.5, 0.4}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}});
    const Shell p1({0.9}, {{1, false, {1.0}}}, {{0.7, -0.3, 0.4}});
    const BasisContext obs(std::vector<Shell>{s0, p1}, std::vector<int>{0, 1});
    const BasisContext aux(std::vector<Shell>{s0, p1}, std::vector<int>{0, 1});
    const std::size_t nbf = obs.nbf();
    const std::size_t naux = aux.nbf();
    const std::size_t nc = 3u * static_cast<std::size_t>(obs.natoms());

    gpu::Workspace gws;
    libaoint_test::Stats st;

    std::vector<double> D2(2 * nbf * nbf, 0.0);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
        D2[i] = 0.1 * static_cast<double>((i % 5) + 1);
        D2[nbf * nbf + i] = 0.07 * static_cast<double>((i % 3) + 1);
    }

    Evaluator ev4_0(obs, Operator::coulomb, 0, 0.0);
    Evaluator ev4_1(obs, Operator::coulomb, 1, 0.0);
    Evaluator ev4_2(obs, Operator::coulomb, 2, 0.0);
    Evaluator ev3_0(aux, obs, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);

    std::vector<double> J_ex(2 * nbf * nbf, 0.0), K_ex(2 * nbf * nbf, 0.0);
    std::vector<double> J_ref(2 * nbf * nbf, 0.0), K_ref(2 * nbf * nbf, 0.0);
    gpu::FockOptions fopts;
    fopts.ndens = 2u;
    fopts.cutoff = 0.0;
    gpu::contract_fock_ex(ev4_0, D2.data(), J_ex.data(), K_ex.data(), gws, fopts);
    gpu::contract_fock_batch(ev4_0, 2u, D2.data(), J_ref.data(), K_ref.data(), gws, 0.0);
    for (std::size_t i = 0; i < J_ex.size(); ++i) {
        st.check(J_ex[i], J_ref[i], 1e-13, 1e-13, "contract_fock_ex batch J");
        st.check(K_ex[i], K_ref[i], 1e-13, 1e-13, "contract_fock_ex batch K");
    }

    gpu::EnergyDerivOptions dopts;
    dopts.j_scale = 1.0;
    dopts.k_scale = 0.5;
    dopts.cutoff = 0.0;
    std::vector<double> g_ex(nc, 0.0), g_ref(nc, 0.0);
    gpu::contract_2body_deriv(ev4_1, D2.data(), g_ex.data(), gws, dopts);
    gpu::contract_2body_deriv1(ev4_1, D2.data(), g_ref.data(), gws, 1.0, 0.5, 0.0);
    for (std::size_t i = 0; i < nc; ++i) {
        st.check(g_ex[i], g_ref[i], 1e-13, 1e-13, "contract_2body_deriv d1");
    }

    std::vector<double> h_ex(nc * nc, 0.0), h_ref(nc * nc, 0.0);
    gpu::contract_2body_deriv_uhf(ev4_2, D2.data(), D2.data() + nbf * nbf, h_ex.data(), gws);
    gpu::contract_2body_deriv2_uhf(
        ev4_2, D2.data(), D2.data() + nbf * nbf, h_ref.data(), gws, 1.0, 1.0, -1.0);
    for (std::size_t i = 0; i < nc * nc; ++i) {
        st.check(h_ex[i], h_ref[i], 1e-12, 1e-12, "contract_2body_deriv_uhf d2");
    }

    gpu::DfAuxOptions aopts;
    aopts.nvecs = 2u;
    aopts.cutoff = 0.0;
    std::vector<double> v_ex(2 * naux, 0.0), v_ref(2 * naux, 0.0);
    gpu::contract_3c_to_aux_ex(ev3_0, D2.data(), v_ex.data(), gws, aopts);
    gpu::contract_3c_to_aux_batch(ev3_0, 2u, D2.data(), v_ref.data(), gws, 0.0);
    for (std::size_t i = 0; i < 2 * naux; ++i) {
        st.check(v_ex[i], v_ref[i], 1e-13, 1e-13, "contract_3c_to_aux_ex");
    }

    std::vector<double> j3_ex(2 * nbf * nbf, 0.0), j3_ref(2 * nbf * nbf, 0.0);
    gpu::contract_3c_from_aux_ex(ev3_0, v_ex.data(), j3_ex.data(), gws, aopts);
    gpu::contract_3c_from_aux_batch(ev3_0, 2u, v_ex.data(), j3_ref.data(), gws, 0.0);
    for (std::size_t i = 0; i < j3_ex.size(); ++i) {
        st.check(j3_ex[i], j3_ref[i], 1e-13, 1e-13, "contract_3c_from_aux_ex");
    }

    std::vector<double> minv(naux * naux, 0.0), cmo(nbf * 2, 0.15);
    for (std::size_t p = 0; p < naux; ++p) minv[p * naux + p] = 1.0;
    std::vector<double> k_ex(nbf * nbf, 0.0), k_ref(nbf * nbf, 0.0);
    gpu::contract_3c_ri_exchange_ex(ev3_0, minv.data(), cmo.data(), nullptr, 2u, k_ex.data(), gws);
    gpu::contract_3c_ri_exchange(ev3_0, minv.data(), cmo.data(), 2u, k_ref.data(), gws);
    for (std::size_t i = 0; i < k_ex.size(); ++i) {
        st.check(k_ex[i], k_ref[i], 1e-13, 1e-13, "contract_3c_ri_exchange_ex");
    }

    st.report("GPU Options v2 Unified Contractions");
    if (st.failed > 0) ++g_failed;
}

void test_step1_audit_bugfix_regressions_gpu()
{
    using namespace libaoint;

    gpu::Workspace gws;
    libaoint_test::Stats st;

    // 1. General 4c half-transform (`Operator::yukawa`) with small C_ket2
    //    (all shell column L1 norms < 1.0, regressing the `std::size_t` truncation bug).
    {
        const Shell s0({1.4, 0.35}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}});
        const Shell p1({0.8}, {{1, false, {1.0}}}, {{0.9, -0.4, 0.5}});
        const BasisContext obs(std::vector<Shell>{s0, p1}, std::vector<int>{0, 1});
        const std::size_t nbf = obs.nbf();
        const std::size_t n1 = 2u, n2 = 2u;

        std::vector<double> C1(nbf * n1, 0.0), C2(nbf * n2, 0.0);
        for (std::size_t r = 0; r < nbf; ++r) {
            for (std::size_t c = 0; c < n1; ++c) {
                C1[r * n1 + c] = 0.05 * static_cast<double>((r + 1) * (c + 1));
            }
            for (std::size_t c = 0; c < n2; ++c) {
                // Keep per-shell L1 norm strictly < 0.3 < 1.0
                C2[r * n2 + c] = 0.02 * static_cast<double>(r + 2 * c + 1);
            }
        }

        Evaluator ev_yuk(obs, Operator::stg_x_coulomb, 0, 0.0, 0.75);
        std::vector<double> half_gpu(nbf * nbf * n1 * n2, 0.0);
        gpu::contract_4c_half_transform(
            ev_yuk, C1.data(), n1, C2.data(), n2, half_gpu.data(), gws, 1e-12);

        // Build exact reference from full 4c block
        std::vector<double> eri(nbf * nbf * nbf * nbf, 0.0);
        gpu::compute4c_block(
            ev_yuk, 0, obs.nshells(), 0, obs.nshells(),
            0, obs.nshells(), 0, obs.nshells(), eri.data(), gws, 0.0);
        std::vector<double> half_ref(nbf * nbf * n1 * n2, 0.0);
        double max_abs_ref = 0.0;
        for (std::size_t a = 0; a < nbf; ++a) {
            for (std::size_t b = 0; b < nbf; ++b) {
                for (std::size_t p = 0; p < n1; ++p) {
                    for (std::size_t q = 0; q < n2; ++q) {
                        double acc = 0.0;
                        for (std::size_t c = 0; c < nbf; ++c) {
                            const double c1 = C1[c * n1 + p];
                            for (std::size_t d = 0; d < nbf; ++d) {
                                acc += eri[((a * nbf + b) * nbf + c) * nbf + d] * c1 * C2[d * n2 + q];
                            }
                        }
                        half_ref[((a * nbf + b) * n1 + p) * n2 + q] = acc;
                        max_abs_ref = std::max(max_abs_ref, std::abs(acc));
                    }
                }
            }
        }
        st.check(max_abs_ref > 1e-5 ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                 "general 4c half_transform small-C2 reference is non-zero");
        for (std::size_t idx = 0; idx < half_gpu.size(); ++idx) {
            st.check(half_gpu[idx], half_ref[idx], 1e-12, 1e-11,
                     "general 4c half_transform small-C2 (<1.0 L1 norm)");
        }
    }

    // 2. NaN and overlap validation in `contract_fock_deriv1` and `contract_1body_deriv1`
    {
        const Shell s0({1.2}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        const Shell p1({0.7}, {{1, false, {1.0}}}, {{1.0, 0.2, -0.3}});
        const BasisContext obs(std::vector<Shell>{s0, p1}, std::vector<int>{0, 1});
        const std::size_t nbf = obs.nbf();
        const std::size_t nc = 3u * static_cast<std::size_t>(obs.natoms());
        std::vector<double> D_nan(nbf * nbf, 0.1);
        D_nan[2] = std::numeric_limits<double>::quiet_NaN();

        Evaluator ev4_d1(obs, Operator::coulomb, 1, 0.0);
        std::vector<double> Jd(nc * nbf * nbf, 0.0), Kd(nc * nbf * nbf, 0.0);
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_fock_deriv1(ev4_d1, D_nan.data(), Jd.data(), Kd.data(), gws); },
            "contract_fock_deriv1 rejects NaN density");

        Evaluator ev1_d1(obs, Operator::overlap, 1, 0.0);
        std::vector<double> g_sentinel(nc, 42.5);
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_1body_deriv1(ev1_d1, D_nan.data(), g_sentinel.data(), gws); },
            "contract_1body_deriv1 rejects NaN density");
        for (std::size_t i = 0; i < nc; ++i) {
            st.check(g_sentinel[i], 42.5, 0.0, 0.0,
                     "contract_1body_deriv1 preserves out_buf on NaN validation error");
        }

        std::vector<double> overlap_buf(std::max(nbf * nbf, nc), 0.1);
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_1body_deriv1(ev1_d1, overlap_buf.data(), overlap_buf.data(), gws); },
            "contract_1body_deriv1 rejects overlapping D and grad_out");
    }

    // 3. General 2c `deriv1` & `deriv2` with large |D_aux| and strict cutoff
    //    (verifies screening weights by |D_aux|, never dropping pairs on unweighted `ln`).
    {
        const Shell s0({1.2}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        const Shell s1({1.1}, {{0, false, {1.0}}}, {{10.0, 0.0, 0.0}});
        const BasisContext aux(std::vector<Shell>{s0, s1}, std::vector<int>{0, 1});
        const std::size_t naux = aux.nbf();
        const std::size_t nc = 3u * static_cast<std::size_t>(aux.natoms());
        std::vector<double> D_aux(naux * naux, 1.0e8);

        Evaluator ev2_d1(aux, Operator::stg_x_coulomb, 1, 0.0, 2.2, BraKet::xs_xs);
        Evaluator ev2_d2(aux, Operator::stg_x_coulomb, 2, 0.0, 2.2, BraKet::xs_xs);

        std::vector<double> g_ref(nc, 0.0), g_scr(nc, 0.0);
        gpu::contract_2c_deriv1(ev2_d1, D_aux.data(), g_ref.data(), gws, 0.0);
        gpu::contract_2c_deriv1(ev2_d1, D_aux.data(), g_scr.data(), gws, 1e-8);
        st.check(std::abs(g_ref[0]) > 1e-5 ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                 "general 2c deriv1 large-D_aux signal > 1e-5");
        for (std::size_t i = 0; i < nc; ++i) {
            st.check(g_scr[i], g_ref[i], 1e-12, 1e-11,
                     "general 2c deriv1 large-D_aux screening preserves pair");
        }

        std::vector<double> h_ref(nc * nc, 0.0), h_scr(nc * nc, 0.0);
        gpu::contract_2c_deriv2(ev2_d2, D_aux.data(), h_ref.data(), gws, 0.0);
        gpu::contract_2c_deriv2(ev2_d2, D_aux.data(), h_scr.data(), gws, 1e-8);
        for (std::size_t i = 0; i < nc * nc; ++i) {
            st.check(h_scr[i], h_ref[i], 1e-11, 1e-10,
                     "general 2c deriv2 large-D_aux screening preserves pair");
        }
    }

    st.report("GPU Step 1 Audit Bugfix Regressions");
    if (st.failed > 0) ++g_failed;
}

void test_fock_ctop_chunked_etilde_and_wigner_so3_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gws(0);
    Workspace cws;

    // 1. Workspace e_tilde cache limit accessor & persistence across release()
    expect(gws.e_tilde_cache_limit_bytes() == gpu::Workspace::default_e_tilde_cache_limit_bytes,
           "default Workspace::e_tilde_cache_limit_bytes == 256 MiB");
    gws.set_e_tilde_cache_limit_bytes(0u);
    expect(gws.e_tilde_cache_limit_bytes() == 0u, "set e_tilde limit to 0");
    gws.release();
    expect(gws.e_tilde_cache_limit_bytes() == 0u, "e_tilde limit preserved across release()");
    gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);

    // 2. Dual C_top 4-center Fock MD (L = 5..12, s/p/d/f/g, mixed pure & Cartesian,
    //    contracted pairs, J+K / J-only / K-only, symmetric & non-symmetric D, batch, RSH)
    //    verified under BOTH persistent cache AND chunked overflow mode (`limit = 0` & tiny limit).
    {
        const std::vector<Shell> shells{
            Shell{{4.2, 1.1}, {{0, true, {0.4, 0.7}}}, {0.0, 0.0, 0.0}},
            Shell{{2.3, 0.6}, {{2, true, {0.5, 0.6}}}, {1.1, -0.4, 0.3}},
            Shell{{1.7, 0.55}, {{2, false, {0.45, 0.65}}}, {-0.8, 0.9, -0.5}},
            Shell{{1.3, 0.42}, {{3, true, {0.5, 0.6}}}, {0.3, 1.4, 0.8}},
            Shell{{1.1, 0.38}, {{3, false, {0.6, 0.5}}}, {-1.2, -0.7, 0.9}},
            Shell{{0.95, 0.35}, {{4, true, {0.55, 0.55}}}, {0.6, -1.1, -0.7}},
        };
        const std::vector<int> atoms{0, 1, 2, 3, 4, 5};
        const BasisContext ctx(shells, atoms);
        const std::size_t nbf = ctx.nbf();
        const std::size_t n2 = nbf * nbf;

        std::vector<double> D_sym(n2), D_gen(n2), D_batch(2 * n2);
        for (std::size_t i = 0; i < nbf; ++i) {
            for (std::size_t j = 0; j < nbf; ++j) {
                const double sym_v = 0.04 / (1.0 + 0.3 * std::abs(static_cast<double>(i) - static_cast<double>(j)));
                const double gen_v = sym_v + 0.015 * std::sin(0.21 * static_cast<double>(i) - 0.13 * static_cast<double>(j));
                D_sym[i * nbf + j] = sym_v;
                D_gen[i * nbf + j] = gen_v;
                D_batch[i * nbf + j] = sym_v;
                D_batch[n2 + i * nbf + j] = gen_v;
            }
        }

        const std::pair<Operator, double> ops[2] = {
            {Operator::coulomb, 0.0},
            {Operator::erfc_coulomb, 0.35},
        };
        for (const auto& [op, omega] : ops) {
            Evaluator ev(ctx, op, 0, 0.0, omega);
            std::vector<double> J_cpu(n2), K_cpu(n2), Jg_cpu(n2), Kg_cpu(n2);
            contract_fock(ev, D_sym.data(), J_cpu.data(), K_cpu.data(), cws, 0.0);
            contract_fock(ev, D_gen.data(), Jg_cpu.data(), Kg_cpu.data(), cws, 0.0);

            const std::size_t limits[3] = {
                gpu::Workspace::default_e_tilde_cache_limit_bytes,
                0u,       // force chunked low-order E_tilde streaming on all MD buckets
                1024u,    // tiny non-zero cap forcing cache overflow -> chunked streaming
            };
            for (std::size_t lim : limits) {
                gws.set_e_tilde_cache_limit_bytes(lim);
                std::vector<double> J_gpu(n2), K_gpu(n2);
                gpu::contract_fock(ev, D_sym.data(), J_gpu.data(), K_gpu.data(), gws, 0.0);
                for (std::size_t idx = 0; idx < n2; ++idx) {
                    st.check(J_gpu[idx], J_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top sym J");
                    st.check(K_gpu[idx], K_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top sym K");
                }

                // Batch (sym + non-sym)
                std::vector<double> Jb_gpu(2 * n2), Kb_gpu(2 * n2);
                gpu::contract_fock_batch(ev, 2u, D_batch.data(), Jb_gpu.data(), Kb_gpu.data(), gws, 0.0);
                for (std::size_t idx = 0; idx < n2; ++idx) {
                    st.check(Jb_gpu[idx], J_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top batch[0] J");
                    st.check(Kb_gpu[idx], K_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top batch[0] K");
                    st.check(Jb_gpu[n2 + idx], Jg_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top batch[1] J");
                    st.check(Kb_gpu[n2 + idx], Kg_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top batch[1] K");
                }

                // J-only and K-only
                std::fill(J_gpu.begin(), J_gpu.end(), 0.0);
                std::fill(K_gpu.begin(), K_gpu.end(), 0.0);
                gpu::contract_fock(ev, D_gen.data(), J_gpu.data(), nullptr, gws, 0.0);
                gpu::contract_fock(ev, D_gen.data(), nullptr, K_gpu.data(), gws, 0.0);
                for (std::size_t idx = 0; idx < n2; ++idx) {
                    st.check(J_gpu[idx], Jg_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top J-only");
                    st.check(K_gpu[idx], Kg_cpu[idx], 1e-12, 1e-11, "Fock dual-C_top K-only");
                }
            }
        }
        gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);
    }

    // 2b. Chunked mode with a shell pair whose E_tilde coefficients alone exceed the window
    //     (13 x 13 primitive pairs of a Cartesian g shell): its quartets run on the Tier-2 kernel
    //     in between MD launches whose E_tilde windows are still in use.
    {
        std::vector<double> alpha, coeff;
        for (int p = 0; p < 13; ++p) {
            alpha.push_back(3.0 * std::pow(0.85, p));
            coeff.push_back(0.3 / (1.0 + 0.2 * p));
        }
        const std::vector<Shell> shells{
            Shell{{4.2, 1.1}, {{0, true, {0.4, 0.7}}}, {0.0, 0.0, 0.0}},
            Shell{{2.3, 0.6}, {{1, true, {0.5, 0.6}}}, {1.1, -0.4, 0.3}},
            Shell{{1.7}, {{1, true, {1.0}}}, {-0.8, 0.9, -0.5}},
            Shell{{alpha.begin(), alpha.end()},
                  {{4, false, {coeff.begin(), coeff.end()}}},
                  {0.6, -1.1, -0.7}},
            Shell{{0.4}, {{4, false, {1.0}}}, {-0.5, 0.4, 0.9}},
        };
        const BasisContext ctx(shells, std::vector<int>{0, 1, 2, 3, 4});
        const std::size_t nbf = ctx.nbf();
        const std::size_t n2 = nbf * nbf;
        const std::size_t nsp = 7;  // only s and p blocks of D, so that no (gg|gg) is needed
        std::vector<double> D(n2, 0.0);
        for (std::size_t i = 0; i < nsp; ++i) {
            for (std::size_t j = 0; j < nsp; ++j) {
                D[i * nbf + j] =
                    0.05 * std::cos(0.17 * static_cast<double>(i + j)) + (i == j ? 0.3 : 0.0);
            }
        }

        const SchwarzBounds sb(ctx, Operator::coulomb);
        Evaluator ev(ctx, Operator::coulomb, 0, 0.0);
        ev.set_schwarz_bounds(&sb);
        std::vector<double> J_cpu(n2), J_gpu(n2);
        contract_fock(ev, D.data(), J_cpu.data(), nullptr, cws, 1e-14);
        gws.set_e_tilde_cache_limit_bytes(0u);
        gpu::contract_fock(ev, D.data(), J_gpu.data(), nullptr, gws, 1e-14);
        gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);
        for (std::size_t idx = 0; idx < n2; ++idx) {
            st.check(J_gpu[idx], J_cpu[idx], 1e-12, 1e-11, "Fock chunked E_tilde, oversized pair");
        }
    }

    // 3. High-L PH-CYL Direct Rys with Pinchon-Hoggan SO(3) Wigner-D rotation:
    //    all-pure g/h/i (l = 4, 5, 6) + low-L s/p mixing, BOTH Standard and Gaussian/MOLDEN
    //    SHG orderings, non-coplanar 3D + concentric centers, in both `contract_fock` and
    //    `compute4c_block`, plus mixed pure+Cartesian fallback check.
    {
        const std::vector<Shell> shells_pure{
            Shell{{1.4}, {{0, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{1.2}, {{1, true, {1.0}}}, {0.9, -0.5, 0.6}},
            Shell{{1.1}, {{4, true, {1.0}}}, {-0.7, 0.8, 0.4}},
            Shell{{0.95}, {{5, true, {1.0}}}, {0.4, 1.1, -0.9}},
            Shell{{0.85}, {{6, true, {1.0}}}, {-0.5, -0.8, 1.2}},
            Shell{{0.75}, {{6, true, {1.0}}}, {-0.5, -0.8, 1.2}},  // concentric with shell 4
        };
        const std::vector<int> atoms{0, 1, 2, 3, 4, 4};
        const BasisContext ctx(shells_pure, atoms);
        const std::size_t nbf = ctx.nbf();
        const std::size_t n2 = nbf * nbf;

        std::vector<double> D(n2);
        for (std::size_t i = 0; i < nbf; ++i) {
            for (std::size_t j = 0; j < nbf; ++j) {
                D[i * nbf + j] = 0.02 * std::cos(0.17 * static_cast<double>(i) + 0.11 * static_cast<double>(j));
            }
        }

        const SHGShellOrdering orderings[2] = {
            SHGShellOrdering_Standard,
            SHGShellOrdering_Gaussian,
        };
        for (SHGShellOrdering ord : orderings) {
            Evaluator ev(ctx, Operator::coulomb, 0, 0.0);
            ev.set(ord);
            Evaluator ev_erfx(ctx, Operator::erfx_coulomb, 0, 0.0,
                              std::array<double, 3>{0.4, 0.7, 0.25});
            ev_erfx.set(ord);

            // 3a. 4-center Fock (exercises s/p/g/h/i including (hh|hh), (hi|hi), (ii|ii), concentric)
            std::vector<double> J_cpu(n2), K_cpu(n2), J_gpu(n2), K_gpu(n2);
            contract_fock(ev, D.data(), J_cpu.data(), K_cpu.data(), cws, 0.0);
            gpu::contract_fock(ev, D.data(), J_gpu.data(), K_gpu.data(), gws, 0.0);
            for (std::size_t idx = 0; idx < n2; ++idx) {
                st.check(J_gpu[idx], J_cpu[idx], 1e-12, 1e-11, "PH-CYL Wigner-D Fock J");
                st.check(K_gpu[idx], K_cpu[idx], 1e-12, 1e-11, "PH-CYL Wigner-D Fock K");
            }

            // 3b. 4-center block evaluation for (p,g|h,i), (s,h|i,i), and (i,i|i,i) with RSH
            const int slices[3][8] = {
                {1, 3, 2, 4, 3, 5, 4, 6},
                {0, 2, 3, 4, 4, 6, 4, 6},
                {4, 5, 4, 5, 4, 5, 4, 5},
            };
            for (int s = 0; s < 3; ++s) {
                const int b1 = slices[s][0], e1 = slices[s][1];
                const int b2 = slices[s][2], e2 = slices[s][3];
                const int b3 = slices[s][4], e3 = slices[s][5];
                const int b4 = slices[s][6], e4 = slices[s][7];
                auto span_bf = [&](int b, int e) {
                    return (e == ctx.nshells() ? ctx.nbf() : ctx.shell2bf()[static_cast<std::size_t>(e)]) -
                           ctx.shell2bf()[static_cast<std::size_t>(b)];
                };
                const std::size_t n1 = span_bf(b1, e1);
                const std::size_t n2s = span_bf(b2, e2);
                const std::size_t n3 = span_bf(b3, e3);
                const std::size_t n4 = span_bf(b4, e4);
                const std::size_t tot = n1 * n2s * n3 * n4;
                std::vector<double> ref(tot, 0.0), got(tot, 0.0);
                const Evaluator& use_ev = (s == 1) ? ev_erfx : ev;
                std::vector<double> qbuf(use_ev.max_buffer_size(), 0.0);
                const auto& s2bf = ctx.shell2bf();
                const std::size_t o1 = s2bf[static_cast<std::size_t>(b1)];
                const std::size_t o2 = s2bf[static_cast<std::size_t>(b2)];
                const std::size_t o3 = s2bf[static_cast<std::size_t>(b3)];
                const std::size_t o4 = s2bf[static_cast<std::size_t>(b4)];
                for (int i1 = b1; i1 < e1; ++i1) {
                    const std::size_t r1 = s2bf[static_cast<std::size_t>(i1)] - o1;
                    const std::size_t d1 = ctx.shell_size(i1);
                    for (int i2 = b2; i2 < e2; ++i2) {
                        const std::size_t r2 = s2bf[static_cast<std::size_t>(i2)] - o2;
                        const std::size_t d2 = ctx.shell_size(i2);
                        for (int i3 = b3; i3 < e3; ++i3) {
                            const std::size_t r3 = s2bf[static_cast<std::size_t>(i3)] - o3;
                            const std::size_t d3 = ctx.shell_size(i3);
                            for (int i4 = b4; i4 < e4; ++i4) {
                                const std::size_t r4 = s2bf[static_cast<std::size_t>(i4)] - o4;
                                const std::size_t d4 = ctx.shell_size(i4);
                                if (!use_ev.compute2(i1, i2, i3, i4, qbuf.data(), cws, 0.0)) continue;
                                for (std::size_t a = 0; a < d1; ++a)
                                    for (std::size_t b = 0; b < d2; ++b)
                                        for (std::size_t c = 0; c < d3; ++c)
                                            for (std::size_t d = 0; d < d4; ++d)
                                                ref[(((r1 + a) * n2s + (r2 + b)) * n3 + (r3 + c)) * n4 + (r4 + d)] =
                                                    qbuf[((a * d2 + b) * d3 + c) * d4 + d];
                            }
                        }
                    }
                }
                gpu::compute4c_block(use_ev, b1, e1, b2, e2, b3, e3, b4, e4, got.data(), gws, 0.0);
                for (std::size_t idx = 0; idx < tot; ++idx) {
                    st.check(got[idx], ref[idx], 1e-12, 1e-11, "PH-CYL Wigner-D compute4c_block");
                }
            }
        }

        // 3c. Mixed pure + Cartesian high-L quartet verifies Cartesian fallback path remains intact
        const std::vector<Shell> shells_mixed{
            Shell{{1.05}, {{5, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.90}, {{5, false, {1.0}}}, {1.0, 0.5, -0.4}},
        };
        const std::vector<int> atoms_mix{0, 1};
        const BasisContext ctx_mix(shells_mixed, atoms_mix);
        Evaluator ev_mix(ctx_mix, Operator::coulomb, 0, 0.0);
        const std::size_t nm = ctx_mix.nbf();
        std::vector<double> Dm(nm * nm), Jm_cpu(nm * nm), Km_cpu(nm * nm), Jm_gpu(nm * nm), Km_gpu(nm * nm);
        for (std::size_t i = 0; i < nm * nm; ++i) Dm[i] = 0.01 * std::sin(0.31 * static_cast<double>(i + 1));
        contract_fock(ev_mix, Dm.data(), Jm_cpu.data(), Km_cpu.data(), cws, 0.0);
        gpu::contract_fock(ev_mix, Dm.data(), Jm_gpu.data(), Km_gpu.data(), gws, 0.0);
        for (std::size_t idx = 0; idx < nm * nm; ++idx) {
            st.check(Jm_gpu[idx], Jm_cpu[idx], 1e-12, 1e-11, "PH-CYL mixed pure+Cart Fock J");
            st.check(Km_gpu[idx], Km_cpu[idx], 1e-12, 1e-11, "PH-CYL mixed pure+Cart Fock K");
        }
    }

    st.report("GPU Fock Dual-C_top, Chunked E_tilde, & PH-CYL Wigner-D");
    if (st.failed > 0) ++g_failed;
}

void test_fock_deriv1_vjp_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gws(0, gpu::FallbackPolicy::error);

    // 1. Multi-tier RSH (`coulomb` & `erfx_coulomb`) covering Tier-1 (`s/p`),
    //    AO-Hermite (`s/p/d/f/g`), Tier-2 Rys (`e_tilde` disabled + `l = 5` `h` shell),
    //    floating shells (`atom == -1`), symmetric & non-symmetric `D`, multi-density
    //    batching, `J`-only / `K`-only, DSchwarz-`d1` screening (including large `v`),
    //    and exact adjoint identity against `contract_2body_deriv1`.
    {
        const std::vector<Shell> shells{
            Shell{{2.8, 0.75}, {{0, false, {0.55, 0.60}}}, {0.0, 0.0, 0.0}},
            Shell{{1.4, 0.45}, {{1, false, {0.50, 0.65}}}, {0.8, -0.4, 0.5}},
            Shell{{1.1}, {{2, true, {1.0}}}, {-0.7, 0.9, -0.3}},
            Shell{{0.95}, {{3, false, {1.0}}}, {0.4, 1.2, -0.8}},
            Shell{{0.85}, {{4, true, {1.0}}}, {-1.0, -0.6, 0.7}},
            Shell{{0.80}, {{5, true, {1.0}}}, {0.6, -0.9, -0.5}},
            Shell{{1.2}, {{1, true, {1.0}}}, {0.2, 0.3, 1.1}},  // floating center (-1)
        };
        const std::vector<int> atoms{0, 1, 2, 0, 1, 2, -1};
        const BasisContext ctx(shells, atoms);
        const std::size_t nbf = ctx.nbf();
        const std::size_t mat = nbf * nbf;
        const std::size_t nc = 3u * static_cast<std::size_t>(ctx.natoms());

        std::vector<double> D_sym(mat), D_gen(mat);
        for (std::size_t r = 0; r < nbf; ++r) {
            for (std::size_t c = 0; c < nbf; ++c) {
                const double sv =
                    0.05 * std::cos(0.19 * static_cast<double>(r + c)) /
                    (1.0 + 0.15 * std::abs(static_cast<double>(r) - static_cast<double>(c)));
                D_sym[r * nbf + c] = sv;
                D_gen[r * nbf + c] =
                    sv + 0.02 * std::sin(0.23 * static_cast<double>(r) - 0.17 * static_cast<double>(c));
            }
        }

        std::vector<double> v0(nc), v1(nc);
        for (std::size_t x = 0; x < nc; ++x) {
            v0[x] = 0.35 * std::sin(0.7 * static_cast<double>(x + 1));
            v1[x] = -0.25 * std::cos(1.1 * static_cast<double>(x + 2));
        }

        std::vector<double> D_batch(3 * mat, 0.0);
        std::copy(D_sym.begin(), D_sym.end(), D_batch.begin());
        std::copy(D_gen.begin(), D_gen.end(), D_batch.begin() + static_cast<std::ptrdiff_t>(mat));
        std::copy(D_sym.begin(), D_sym.end(), D_batch.begin() + static_cast<std::ptrdiff_t>(2 * mat));

        std::vector<double> v_batch(3 * nc, 0.0);  // slice 2 has v == 0 -> exact zero output
        std::copy(v0.begin(), v0.end(), v_batch.begin());
        std::copy(v1.begin(), v1.end(), v_batch.begin() + static_cast<std::ptrdiff_t>(nc));

        Evaluator ev_erfx(
            ctx, Operator::erfx_coulomb, 1, 0.0, std::array<double, 3>{0.42, 0.75, 0.30});
        SchwarzBounds sb_erfx(
            ctx, Operator::erfx_coulomb, 1, std::array<double, 3>{0.42, 0.75, 0.30});
        ev_erfx.set_schwarz_bounds(&sb_erfx);

        // Reference via explicit contraction of `contract_fock_deriv1_batch`
        std::vector<double> J_full(2 * nc * mat, 0.0), K_full(2 * nc * mat, 0.0);
        gpu::contract_fock_deriv1_batch(
            ev_erfx, 2u, D_batch.data(), J_full.data(), K_full.data(), gws, 0.0);

        auto build_ref = [&](std::size_t dm, const std::vector<double>& v,
                             std::vector<double>& J_ref, std::vector<double>& K_ref) {
            J_ref.assign(mat, 0.0);
            K_ref.assign(mat, 0.0);
            for (std::size_t x = 0; x < nc; ++x) {
                const double vx = v[x];
                const double* Jx = J_full.data() + (dm * nc + x) * mat;
                const double* Kx = K_full.data() + (dm * nc + x) * mat;
                for (std::size_t m = 0; m < mat; ++m) {
                    J_ref[m] += vx * Jx[m];
                    K_ref[m] += vx * Kx[m];
                }
            }
        };
        std::vector<double> J_ref0, K_ref0, J_ref1, K_ref1;
        build_ref(0u, v0, J_ref0, K_ref0);
        build_ref(1u, v1, J_ref1, K_ref1);

        // Verify under both cached `E_tilde` (AO-Hermite) and `limit = 0` (Tier-2 Rys)
        for (std::size_t lim : {gpu::Workspace::default_e_tilde_cache_limit_bytes, std::size_t(0)}) {
            gws.set_e_tilde_cache_limit_bytes(lim);

            std::vector<double> J_got(mat, -9.0), K_got(mat, -9.0);
            gpu::contract_fock_deriv1_vjp(
                ev_erfx, D_sym.data(), v0.data(), J_got.data(), K_got.data(), gws, 0.0);
            for (std::size_t m = 0; m < mat; ++m) {
                st.check(J_got[m], J_ref0[m], 1e-12, 1e-11, "VJP RSH sym J");
                st.check(K_got[m], K_ref0[m], 1e-12, 1e-11, "VJP RSH sym K");
            }

            // Batch (3 densities: sym, non-sym, zero-v)
            std::vector<double> Jb_got(3 * mat, -5.0), Kb_got(3 * mat, -5.0);
            gpu::contract_fock_deriv1_vjp_batch(
                ev_erfx, 3u, D_batch.data(), v_batch.data(), Jb_got.data(), Kb_got.data(), gws, 0.0);
            for (std::size_t m = 0; m < mat; ++m) {
                st.check(Jb_got[m], J_ref0[m], 1e-12, 1e-11, "VJP batch[0] sym J");
                st.check(Kb_got[m], K_ref0[m], 1e-12, 1e-11, "VJP batch[0] sym K");
                st.check(Jb_got[mat + m], J_ref1[m], 1e-12, 1e-11, "VJP batch[1] non-sym J");
                st.check(Kb_got[mat + m], K_ref1[m], 1e-12, 1e-11, "VJP batch[1] non-sym K");
                st.check(Jb_got[2 * mat + m], 0.0, 1e-15, 0.0, "VJP batch[2] zero-v J");
                st.check(Kb_got[2 * mat + m], 0.0, 1e-15, 0.0, "VJP batch[2] zero-v K");
            }

            // J-only and K-only on non-symmetric D
            std::vector<double> J_only(mat, -3.0), K_only(mat, -3.0);
            gpu::contract_fock_deriv1_vjp(
                ev_erfx, D_gen.data(), v1.data(), J_only.data(), nullptr, gws, 0.0);
            gpu::contract_fock_deriv1_vjp(
                ev_erfx, D_gen.data(), v1.data(), nullptr, K_only.data(), gws, 0.0);
            for (std::size_t m = 0; m < mat; ++m) {
                st.check(J_only[m], J_ref1[m], 1e-12, 1e-11, "VJP J-only non-sym");
                st.check(K_only[m], K_ref1[m], 1e-12, 1e-11, "VJP K-only non-sym");
            }
        }
        gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);

        // Screening test with large-magnitude `v_coords` (`1e5`) + `cutoff = 1e-10`
        std::vector<double> v_huge(nc);
        for (std::size_t x = 0; x < nc; ++x) v_huge[x] = 1.0e5 * v0[x];
        std::vector<double> J_scr(mat, 0.0), K_scr(mat, 0.0);
        const ShellBlockNorms dn_sym = compute_shell_block_norms(ctx, D_sym.data());
        gpu::contract_fock_deriv1_vjp(
            ev_erfx, D_sym.data(), v_huge.data(), J_scr.data(), K_scr.data(), gws, 1e-10, &dn_sym);
        for (std::size_t m = 0; m < mat; ++m) {
            st.check(J_scr[m], 1.0e5 * J_ref0[m], 1e-8, 1e-10, "VJP large-v DSchwarz-d1 J");
            st.check(K_scr[m], 1.0e5 * K_ref0[m], 1e-8, 1e-10, "VJP large-v DSchwarz-d1 K");
        }

        // Exact adjoint identity: `v . grad_2e(D_sym) == 0.5 * Tr[D_sym * (j_s * J_vjp - k_s * K_vjp)]`
        std::vector<double> grad_2e(nc, 0.0);
        const double j_s = 1.2, k_s = 0.65;
        gpu::contract_2body_deriv1(ev_erfx, D_sym.data(), grad_2e.data(), gws, j_s, k_s, 0.0);
        double lhs_v_dot_g = 0.0;
        for (std::size_t x = 0; x < nc; ++x) lhs_v_dot_g += v0[x] * grad_2e[x];
        double rhs_tr = 0.0;
        for (std::size_t m = 0; m < mat; ++m) {
            rhs_tr += 0.5 * D_sym[m] * (j_s * J_ref0[m] - k_s * K_ref0[m]);
        }
        st.check(rhs_tr, lhs_v_dot_g, 1e-12, 1e-12, "VJP adjoint identity vs contract_2body_deriv1");
    }

    // 2. General non-RSH two-body operators (`stg_x_coulomb`, `cgtg`, `delta`, `r12`) +
    //    translational invariance (no floating centers) + edge/error contracts
    {
        const std::vector<Shell> sh{
            Shell{{1.7, 0.45}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}},
            Shell{{1.1}, {{1, false, {1.0}}}, {0.9, -0.3, 0.4}},
            Shell{{0.85}, {{2, true, {1.0}}}, {-0.5, 0.7, -0.2}},
        };
        const BasisContext ctx(sh, std::vector<int>{0, 1, 2});
        const std::size_t nbf = ctx.nbf();
        const std::size_t mat = nbf * nbf;
        const std::size_t nc = 3u * static_cast<std::size_t>(ctx.natoms());

        std::vector<double> D_batch(2 * mat, 0.0), v_batch(2 * nc, 0.0);
        for (std::size_t r = 0; r < nbf; ++r) {
            for (std::size_t c = 0; c < nbf; ++c) {
                D_batch[r * nbf + c] = 0.07 * static_cast<double>(r + c + 1);
                D_batch[mat + r * nbf + c] = 0.04 * static_cast<double>(2 * r + 1) - 0.03 * static_cast<double>(c);
            }
        }
        for (std::size_t x = 0; x < nc; ++x) {
            v_batch[x] = 0.3 * std::cos(0.9 * static_cast<double>(x + 1));
            v_batch[nc + x] = -0.2 * std::sin(1.3 * static_cast<double>(x + 1));
        }

        const ContractedGaussianGeminal gem{{1.1, 0.45}, {0.5, -0.25}};
        const Evaluator evs[4] = {
            Evaluator(ctx, Operator::stg_x_coulomb, 1, 0.0, 0.70),
            Evaluator(ctx, Operator::cgtg, 1, 0.0, gem),
            Evaluator(ctx, Operator::delta, 1, 0.0),
            Evaluator(ctx, Operator::r12, 1, 0.0),
        };
        for (int oi = 0; oi < 4; ++oi) {
            std::vector<double> Jf(2 * nc * mat, 0.0), Kf(2 * nc * mat, 0.0);
            gpu::contract_fock_deriv1_batch(
                evs[oi], 2u, D_batch.data(), Jf.data(), Kf.data(), gws, 0.0);

            std::vector<double> Jv(2 * mat, -1.0), Kv(2 * mat, -1.0);
            gpu::contract_fock_deriv1_vjp_batch(
                evs[oi], 2u, D_batch.data(), v_batch.data(), Jv.data(), Kv.data(), gws, 0.0);

            for (std::size_t dm = 0; dm < 2u; ++dm) {
                for (std::size_t m = 0; m < mat; ++m) {
                    double jr = 0.0, kr = 0.0;
                    for (std::size_t x = 0; x < nc; ++x) {
                        const double vx = v_batch[dm * nc + x];
                        jr += vx * Jf[(dm * nc + x) * mat + m];
                        kr += vx * Kf[(dm * nc + x) * mat + m];
                    }
                    st.check(Jv[dm * mat + m], jr, 1e-12, 1e-11, "VJP general op J");
                    st.check(Kv[dm * mat + m], kr, 1e-12, 1e-11, "VJP general op K");
                }
            }
        }

        // Rigid translation `v_A = (0.4, -0.7, 0.25)` on all atoms -> exact zero VJP
        std::vector<double> v_trans(nc);
        for (int a = 0; a < ctx.natoms(); ++a) {
            v_trans[static_cast<std::size_t>(3 * a + 0)] = 0.4;
            v_trans[static_cast<std::size_t>(3 * a + 1)] = -0.7;
            v_trans[static_cast<std::size_t>(3 * a + 2)] = 0.25;
        }
        Evaluator ev_coul(ctx, Operator::coulomb, 1, 0.0);
        std::vector<double> J_tr(mat, 1.0), K_tr(mat, 1.0);
        gpu::contract_fock_deriv1_vjp(
            ev_coul, D_batch.data(), v_trans.data(), J_tr.data(), K_tr.data(), gws, 0.0);
        for (std::size_t m = 0; m < mat; ++m) {
            st.check(J_tr[m], 0.0, 1e-13, 0.0, "VJP rigid translation invariance J == 0");
            st.check(K_tr[m], 0.0, 1e-13, 0.0, "VJP rigid translation invariance K == 0");
        }

        // Edge case: `natoms == 0` (all floating shells) zero-initializes output cleanly
        const BasisContext ctx_float(sh, std::vector<int>{-1, -1, -1});
        Evaluator ev_float(ctx_float, Operator::coulomb, 1, 0.0);
        std::vector<double> J_fl(mat, 99.0), K_fl(mat, 99.0);
        gpu::contract_fock_deriv1_vjp(
            ev_float, D_batch.data(), nullptr, J_fl.data(), K_fl.data(), gws, 0.0);
        for (std::size_t m = 0; m < mat; ++m) {
            st.check(J_fl[m], 0.0, 0.0, 0.0, "VJP natoms==0 zero-initializes J");
            st.check(K_fl[m], 0.0, 0.0, 0.0, "VJP natoms==0 zero-initializes K");
        }

        // Error contract checks
        Evaluator ev_d0(ctx, Operator::coulomb, 0, 0.0);
        expect_throws<std::logic_error>(
            [&] {
                gpu::contract_fock_deriv1_vjp(
                    ev_d0, D_batch.data(), v_batch.data(), J_tr.data(), K_tr.data(), gws);
            },
            "VJP rejects deriv_order != 1");
        expect_throws<std::invalid_argument>(
            [&] {
                gpu::contract_fock_deriv1_vjp(
                    ev_coul, D_batch.data(), v_batch.data(), nullptr, nullptr, gws);
            },
            "VJP rejects both J_vjp_out and K_vjp_out == nullptr");
        expect_throws<std::invalid_argument>(
            [&] {
                gpu::contract_fock_deriv1_vjp(
                    ev_coul, D_batch.data(), nullptr, J_tr.data(), K_tr.data(), gws);
            },
            "VJP rejects nullptr v_coords when natoms > 0");
        std::vector<double> v_nan = v_trans;
        v_nan[1] = std::numeric_limits<double>::quiet_NaN();
        expect_throws<std::invalid_argument>(
            [&] {
                gpu::contract_fock_deriv1_vjp(
                    ev_coul, D_batch.data(), v_nan.data(), J_tr.data(), K_tr.data(), gws);
            },
            "VJP rejects NaN v_coords");
    }

    st.report("GPU Directional 1st Nuclear Derivative Fock Contraction (VJP)");
    if (st.failed > 0) ++g_failed;
}

void test_security_audit_remediations_gpu()
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gws(0, gpu::FallbackPolicy::error);
    Workspace cws(16384);

    auto ref_4c_block = [&](const Evaluator& ev,
                            int s1_b, int s1_e, int s2_b, int s2_e,
                            int s3_b, int s3_e, int s4_b, int s4_e,
                            std::vector<double>& out_ref) {
        const BasisContext& b_ctx = ev.bra_basis();
        const BasisContext& k_ctx = ev.ket_basis();
        const auto& b_off = b_ctx.shell2bf();
        const auto& k_off = k_ctx.shell2bf();
        const std::size_t bf1 = b_off[static_cast<std::size_t>(s1_b)];
        const std::size_t bf2 = b_off[static_cast<std::size_t>(s2_b)];
        const std::size_t bf3 = k_off[static_cast<std::size_t>(s3_b)];
        const std::size_t bf4 = k_off[static_cast<std::size_t>(s4_b)];
        const std::size_t n1 = b_ctx.shell_range_nbf(s1_b, s1_e);
        const std::size_t n2 = b_ctx.shell_range_nbf(s2_b, s2_e);
        const std::size_t n3 = k_ctx.shell_range_nbf(s3_b, s3_e);
        const std::size_t n4 = k_ctx.shell_range_nbf(s4_b, s4_e);
        const std::size_t nsets = ev.nshellsets();
        const std::size_t vol = n1 * n2 * n3 * n4;
        out_ref.assign(nsets * vol, 0.0);
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i1 = s1_b; i1 < s1_e; ++i1) {
            const std::size_t sz1 = b_ctx.shell_size(i1);
            const std::size_t r1 = b_off[static_cast<std::size_t>(i1)] - bf1;
            for (int i2 = s2_b; i2 < s2_e; ++i2) {
                const std::size_t sz2 = b_ctx.shell_size(i2);
                const std::size_t r2 = b_off[static_cast<std::size_t>(i2)] - bf2;
                for (int i3 = s3_b; i3 < s3_e; ++i3) {
                    const std::size_t sz3 = k_ctx.shell_size(i3);
                    const std::size_t r3 = k_off[static_cast<std::size_t>(i3)] - bf3;
                    for (int i4 = s4_b; i4 < s4_e; ++i4) {
                        if (!ev.compute2(i1, i2, i3, i4, tile.data(), cws, 0.0)) continue;
                        const std::size_t sz4 = k_ctx.shell_size(i4);
                        const std::size_t r4 = k_off[static_cast<std::size_t>(i4)] - bf4;
                        const std::size_t bsz = sz1 * sz2 * sz3 * sz4;
                        for (std::size_t set = 0; set < nsets; ++set) {
                            double* dst = out_ref.data() + set * vol;
                            const double* src = tile.data() + set * bsz;
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    for (std::size_t c = 0; c < sz3; ++c) {
                                        std::copy_n(
                                            src + ((a * sz2 + b) * sz3 + c) * sz4,
                                            sz4,
                                            dst + (((r1 + a) * n2 + (r2 + b)) * n3 + (r3 + c)) * n4 + r4);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    // 1. [C-1] 4c d2 `(gg|gg)` block evaluation (prod_ext = 1715 > old smem cap 1365)
    {
        const std::vector<Shell> sh{
            Shell{{1.25}, {{4, true, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.95}, {{4, true, {1.0}}}, {0.8, -0.4, 0.3}},
        };
        const BasisContext ctx(sh, std::vector<int>{0, 1});
        Evaluator ev(ctx, Operator::coulomb, 2, 0.0);
        const std::size_t ncomp = ev.nshellsets() * 9u * 9u * 9u * 9u;
        std::vector<double> gpu_out(ncomp, 0.0), cpu_out;
        gpu::compute4c_block(ev, 0, 1, 1, 2, 0, 1, 1, 2, gpu_out.data(), gws, 0.0);
        ref_4c_block(ev, 0, 1, 1, 2, 0, 1, 1, 2, cpu_out);
        for (std::size_t k = 0; k < ncomp; ++k) {
            st.check(gpu_out[k], cpu_out[k], 1e-10, 1e-10, "[C-1] 4c d2 (gg|gg) vs CPU");
        }
    }

    // 2. [C-2] 4c d0 with nprim_pairs = 17 * 17 = 289 >= 256 (must not truncate uint8_t / hang)
    {
        std::vector<double> alphas(17), coeffs(17);
        for (int k = 0; k < 17; ++k) {
            alphas[static_cast<std::size_t>(k)] = 0.25 + 0.35 * static_cast<double>(k);
            coeffs[static_cast<std::size_t>(k)] = 0.08 / (1.0 + 0.1 * static_cast<double>(k));
        }
        const std::vector<Shell> sh{
            Shell{alphas, {{1, false, coeffs}}, {0.0, 0.0, 0.0}},
            Shell{alphas, {{2, false, coeffs}}, {0.7, -0.3, 0.5}},
        };
        const BasisContext ctx(sh, std::vector<int>{0, 1});
        Evaluator ev(ctx, Operator::coulomb, 0, 0.0);
        const std::size_t nbf = ctx.nbf();
        const std::size_t total = nbf * nbf * nbf * nbf;
        std::vector<double> gpu_out(total, 0.0), cpu_out;
        gpu::compute4c_block(ev, 0, 2, 0, 2, 0, 2, 0, 2, gpu_out.data(), gws, 0.0);
        ref_4c_block(ev, 0, 2, 0, 2, 0, 2, 0, 2, cpu_out);
        for (std::size_t k = 0; k < total; ++k) {
            st.check(gpu_out[k], cpu_out[k], 1e-11, 1e-11, "[C-2] 4c d0 17-prim (289 pairs) vs CPU");
        }
    }

    // 3. [H-6] 4c d0 mid-cached Cartesian `(p,s|f,f)` & `(p,s|g,f)` (ket dim 100 / 150 > 96)
    {
        const std::vector<Shell> sh{
            Shell{{1.3}, {{1, false, {1.0}}}, {0.0, 0.0, 0.0}},   // 0: p (3)
            Shell{{1.1}, {{0, false, {1.0}}}, {0.5, 0.2, -0.3}},  // 1: s (1)
            Shell{{0.9}, {{3, false, {1.0}}}, {-0.4, 0.6, 0.1}},  // 2: f (10)
            Shell{{0.8}, {{4, false, {1.0}}}, {0.3, -0.5, 0.7}},  // 3: g (15)
        };
        const BasisContext ctx(sh, std::vector<int>{0, 1, 2, 3});
        Evaluator ev(ctx, Operator::coulomb, 0, 0.0);
        {
            std::vector<double> gpu_out(3u * 1u * 10u * 10u, 0.0), cpu_out;
            gpu::compute4c_block(ev, 0, 1, 1, 2, 2, 3, 2, 3, gpu_out.data(), gws, 0.0);
            ref_4c_block(ev, 0, 1, 1, 2, 2, 3, 2, 3, cpu_out);
            for (std::size_t k = 0; k < gpu_out.size(); ++k) {
                st.check(gpu_out[k], cpu_out[k], 1e-11, 1e-11, "[H-6] 4c d0 (p,s|f,f) all 100 cols");
            }
        }
        {
            std::vector<double> gpu_out(3u * 1u * 15u * 10u, 0.0), cpu_out;
            gpu::compute4c_block(ev, 0, 1, 1, 2, 3, 4, 2, 3, gpu_out.data(), gws, 0.0);
            ref_4c_block(ev, 0, 1, 1, 2, 3, 4, 2, 3, cpu_out);
            for (std::size_t k = 0; k < gpu_out.size(); ++k) {
                st.check(gpu_out[k], cpu_out[k], 1e-11, 1e-11, "[H-6] 4c d0 (p,s|g,f) all 150 cols");
            }
        }
    }

    // 4. [H-1] & [M-4] GPU grid potential overflow guard & grids/out overlap rejection
    {
        const Shell s0{{1.4}, {{0, false, {1.0}}}, {0.0, 0.0, 0.0}};
        const BasisContext ctx(std::vector<Shell>{s0}, std::vector<int>{0});
        GridPotentialEngine gpe(0, 0);
        const std::size_t huge_ng = std::numeric_limits<std::size_t>::max() / 4u;
        const std::array<double, 3> pt{{0.2, -0.3, 0.4}};
        const double D1 = 1.0;
        double out1 = 0.0;
        expect_throws<std::overflow_error>(
            [&] { gpu::compute_grid_potential(gpe, s0, s0, &pt, huge_ng, &out1, gws); },
            "[H-1] compute_grid_potential rejects overflowing ngrids before reading grids");
        expect_throws<std::overflow_error>(
            [&] {
                gpu::contract_grid_potential_to_grids(gpe, ctx, &D1, &pt, huge_ng, &out1, gws);
            },
            "[H-1] contract_grid_potential_to_grids rejects overflowing ngrids before reading grids");

        std::array<double, 3> overlap_buf{{0.2, -0.3, 0.4}};
        expect_throws<std::invalid_argument>(
            [&] {
                gpu::compute_grid_potential(
                    gpe, s0, s0, &overlap_buf, 1u, overlap_buf.data(), gws);
            },
            "[M-4] compute_grid_potential rejects overlapping grids and out buffers");
    }

    // 5. [H-3] & [H-5] contract_2c_deriv1/2 & contract_3c_deriv1 validation
    {
        const std::vector<Shell> sh2{
            Shell{{1.4}, {{0, false, {1.0}}}, {0.0, 0.0, 0.0}},
            Shell{{0.9}, {{1, false, {1.0}}}, {0.7, -0.2, 0.3}},
        };
        const BasisContext ctx2(sh2, std::vector<int>{0, 1});
        const BasisContext ctx1(std::vector<Shell>{sh2[0]}, std::vector<int>{0});
        const double D_small[1] = {1.0};
        const ShellBlockNorms bad_norms = compute_shell_block_norms(ctx1, D_small);

        const std::size_t nbf2 = ctx2.nbf();
        std::vector<double> D2(nbf2 * nbf2, 0.25);
        std::vector<double> grad(6u, 7.0);
        std::vector<double> hess(36u, 7.0);
        Evaluator ev2c1(ctx2, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c2(ctx2, Operator::coulomb, 2, 0.0, default_parameters{}, BraKet::xs_xs);

        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_2c_deriv1(ev2c1, D2.data(), grad.data(), gws, 0.0, &bad_norms); },
            "[H-3] contract_2c_deriv1 rejects undersized ShellBlockNorms");
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_2c_deriv2(ev2c2, D2.data(), hess.data(), gws, 0.0, &bad_norms); },
            "[H-3] contract_2c_deriv2 rejects undersized ShellBlockNorms");

        std::vector<double> alias_buf(36u, 0.5);
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_2c_deriv1(ev2c1, alias_buf.data(), alias_buf.data(), gws, 0.0); },
            "[H-3] contract_2c_deriv1 rejects aliased D_aux/grad_out");
        st.check(alias_buf[0], 0.5, 0.0, 0.0, "[H-3] aliased D_aux not clobbered before throw");

        std::vector<double> D_nan = D2;
        D_nan[0] = std::numeric_limits<double>::quiet_NaN();
        const ShellBlockNorms good_norms = compute_shell_block_norms(ctx2, D2.data());
        expect_throws<std::invalid_argument>(
            [&] { gpu::contract_2c_deriv1(ev2c1, D_nan.data(), grad.data(), gws, 0.0, &good_norms); },
            "[H-3] contract_2c_deriv1 rejects NaN D_aux even with valid dnorms");
        st.check(grad[0], 7.0, 0.0, 0.0, "[H-3] grad_out not clobbered on NaN D_aux");

        Evaluator ev3c1(ctx2, ctx2, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xx);
        std::vector<double> c_aux(nbf2, 0.5);
        expect_throws<std::invalid_argument>(
            [&] {
                gpu::contract_3c_deriv1(
                    ev3c1, c_aux.data(), D_nan.data(), grad.data(), gws, 0.0, &good_norms);
            },
            "[H-5] contract_3c_deriv1 rejects NaN D even when valid dnorms is provided");
    }

    // 6. [M-4] Workspace cache invalidation across changed SchwarzBounds / operator on reused Workspace
    {
        const std::vector<Shell> sh{
            Shell{{1.6, 0.5}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}},
            Shell{{1.0}, {{1, false, {1.0}}}, {0.8, -0.4, 0.3}},
            Shell{{0.75}, {{2, true, {1.0}}}, {-0.5, 0.6, -0.2}},
        };
        const BasisContext ctx(sh, std::vector<int>{0, 1, 2});
        const std::size_t nbf = ctx.nbf();
        std::vector<double> D(nbf * nbf, 0.0);
        for (std::size_t i = 0; i < nbf; ++i) {
            for (std::size_t j = 0; j < nbf; ++j) {
                D[i * nbf + j] = 0.1 * std::cos(0.5 * static_cast<double>(i + j + 1));
            }
        }
        std::vector<double> J1(nbf * nbf, 0.0), K1(nbf * nbf, 0.0);
        {
            SchwarzBounds sb1(ctx, Operator::erfc_coulomb, 0, 2.5);
            Evaluator ev1(ctx, Operator::erfc_coulomb, 0, 0.0, 2.5);
            ev1.set_schwarz_bounds(&sb1);
            gpu::contract_fock(ev1, D.data(), J1.data(), K1.data(), gws, 1e-12);
        }
        // Reuse same Workspace with Coulomb (much larger integrals than erfc(2.5))
        SchwarzBounds sb2(ctx, Operator::coulomb, 0);
        Evaluator ev2(ctx, Operator::coulomb, 0, 0.0);
        ev2.set_schwarz_bounds(&sb2);
        std::vector<double> J2(nbf * nbf, 0.0), K2(nbf * nbf, 0.0);
        std::vector<double> J_ref(nbf * nbf, 0.0), K_ref(nbf * nbf, 0.0);
        gpu::contract_fock(ev2, D.data(), J2.data(), K2.data(), gws, 1e-12);
        contract_fock(ev2, D.data(), J_ref.data(), K_ref.data(), cws, 0.0);
        for (std::size_t k = 0; k < nbf * nbf; ++k) {
            st.check(J2[k], J_ref[k], 1e-11, 1e-11, "[M-4] Workspace reused across SchwarzBounds J");
            st.check(K2[k], K_ref[k], 1e-11, 1e-11, "[M-4] Workspace reused across SchwarzBounds K");
        }
    }

    st.report("GPU Security Audit Remediations ([C-1],[C-2],[H-1],[H-3],[H-5],[H-6],[M-4])");
    if (st.failed > 0) ++g_failed;
}

}  // namespace

int main()
{
    libaoint::initialize();

    if (!libaoint::gpu::is_available()) {
        std::printf("SKIP: no usable CUDA GPU device available at runtime\n");
        libaoint::finalize();
        return 77;
    }

    test_workspace_and_fallback_policy();
    test_grid_potential_gpu();
    test_fock_contraction_gpu();
    test_df_2c_and_3c_gpu();
    test_contract_2body_deriv1_gpu();
    test_contract_2body_deriv2_gpu();
    test_one_body_matrix_gpu();
    test_overlap_3c_gpu();
    test_phase7_2c_and_1body_deriv_gpu();
    test_phase8_3c_df_contractions_gpu();
    test_phase9_batch_fock_and_uhf_deriv_gpu();
    test_phase10_grid_potential_contractions_gpu();
    test_phase11_overlap_3c_contractions_gpu();
    test_phase12_3c_batch_and_half_transform_gpu();
    test_phase13_3c_mo_transform_and_ri_exchange_gpu();
    test_phase14_cphf_deriv1_matrices_gpu();
    test_phase15_df_cphf_deriv1_gpu();
    test_phase16_3c_mo_deriv_gpu();
    test_phase17_rik_response_and_deriv1_gpu();
    test_phase18_4c_block_and_mo_transform_gpu();
    test_complete_coverage_operators_blocks_schwarz_gpu();
    test_options_v2_unified_contractions_gpu();
    test_step1_audit_bugfix_regressions_gpu();
    test_fock_ctop_chunked_etilde_and_wigner_so3_gpu();
    test_fock_deriv1_vjp_gpu();
    test_security_audit_remediations_gpu();

    libaoint::finalize();
    return g_failed == 0 ? 0 : 1;
}
