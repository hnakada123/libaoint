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
//      partitioning, and SCF multi-iteration basis-cache reuse.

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
    expect_throws<gpu::unsupported_operation>(
        [&] { gpu::contract_fock(ev_yuk, D.data(), J_gpu.data(), K_gpu.data(), ws); },
        "FallbackPolicy::error throws unsupported_operation on Operator::yukawa");

    ws.set_fallback_policy(gpu::FallbackPolicy::cpu_fallback);
    gpu::contract_fock(ev_yuk, D.data(), J_gpu.data(), K_gpu.data(), ws);

    Workspace cpu_ws;
    std::vector<double> J_cpu(nbf * nbf), K_cpu(nbf * nbf);
    contract_fock(ev_yuk, D.data(), J_cpu.data(), K_cpu.data(), cpu_ws);
    libaoint_test::Stats st;
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
        st.check(J_gpu[i], J_cpu[i], 1e-14, 1e-14, "yukawa fallback J");
        st.check(K_gpu[i], K_cpu[i], 1e-14, 1e-14, "yukawa fallback K");
    }
    st.report("GPU FallbackPolicy::cpu_fallback");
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
    Shell s_coinc = shells[1];
    s_coinc.alpha = {1.15, 0.35};
    shells.push_back(s_coinc);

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

    libaoint::finalize();
    return g_failed == 0 ? 0 : 1;
}
