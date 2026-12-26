// SPDX-License-Identifier: Apache-2.0
//
// End-to-end zero-copy CUDA device-pointer (`*_device`) verification on real
// `cudaMalloc` VRAM buffers and caller-owned non-blocking `cudaStream_t`
// across both the C++17 (`<libaoint/gpu/device_api.h>`) and C99
// (`<libaoint/gpu/c_api.h>`) ABIs:
//   1. `contract_grid_potential_{to_grids,from_grids,deriv1,deriv2}_device`
//      (including multi-chunk `ngrids > 4096` cross-Hessian `d_hess_atom_grid_out`,
//       Coulomb & range-separated `erfx`, symmetric & non-symmetric `d_D`).
//   2. `contract_1body_deriv{1,2}_device` and
//      `compute_1body_deriv1_matrices[_coord_range]_device` across `overlap`,
//      `kinetic`, `emultipole2`, `sphemultipole`, `erfx_nuclear` (with external
//      `< 0` `charge_atoms`), and `opVop`.
//   3. `contract_fock_deriv1_vjp[_batch]_device` across `coulomb`,
//      `erfx_coulomb` (both AO-Hermite `E_tilde` and Tier-2 Rys `limit = 0`),
//      and general non-RSH `stg_x_coulomb` / `cgtg`, symmetric & non-symmetric
//      `d_D_batch`, with both `dnorms == nullptr` (pure device-resident norm &
//      symmetry detection) and precomputed `ShellBlockNorms`.
//   4. `compute_matrix_device` and `compute1e_block_device` (`d0..d2`, partial
//      shell ranges, single and dual basis).
//   5. `compute{2c,3c,4c}_block_device`, `contract_fock[_batch]_device`,
//      `contract_2body_deriv{1,2}_device`, `contract_4c_{half,mo}_transform_device`,
//      the eight `contract_3c_*_device` functions, and
//      `compute_{pair,aux}_schwarz_norms_device` across `coulomb`, `erfx_coulomb`,
//      `stg_x_coulomb`, and an indefinite `cgtg`, including the use of `cutoff`
//      and `dnorms`.
//   6. All functions of 4. and 5. through the C99 ABI.

#include "test_common.hpp"

#include <cuda_runtime_api.h>

#include <libaoint.hpp>
#include <libaoint/gpu.hpp>
#include <libaoint/gpu/c_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

int g_failed = 0;

void cuda_check(cudaError_t err, const char* msg)
{
    if (err != cudaSuccess) {
        std::printf("CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(err));
        throw std::runtime_error(msg);
    }
}

template <typename T>
class DevBuf {
public:
    explicit DevBuf(std::size_t n, cudaStream_t stream, T fill_val = T{})
        : n_(n), stream_(stream)
    {
        if (n_ > 0) {
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_), n_ * sizeof(T)), "cudaMalloc");
            std::vector<T> init(n_, fill_val);
            upload(init);
        }
    }

    ~DevBuf()
    {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h)
    {
        if (n_ > 0) {
            cuda_check(
                cudaMemcpyAsync(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice, stream_),
                "cudaMemcpyAsync H2D");
        }
    }

    void fill_sentinel(T val)
    {
        if (n_ > 0) {
            std::vector<T> tmp(n_, val);
            upload(tmp);
        }
    }

    std::vector<T> download() const
    {
        std::vector<T> h(n_);
        if (n_ > 0) {
            cuda_check(
                cudaMemcpyAsync(h.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost, stream_),
                "cudaMemcpyAsync D2H");
            cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
        }
        return h;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }

private:
    std::size_t n_ = 0;
    cudaStream_t stream_ = nullptr;
    T* ptr_ = nullptr;
};

void test_grid_potential_device_zero_copy(cudaStream_t stream)
{
    using namespace libaoint;
    libaoint_test::Stats st;

    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);

    const std::vector<Shell> shells{
        Shell{{2.2, 0.55}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}},
        Shell{{1.3, 0.40}, {{1, false, {0.55, 0.60}}}, {0.85, -0.35, 0.45}},
        Shell{{0.95}, {{2, true, {1.0}}}, {-0.60, 0.75, -0.25}},
        Shell{{0.80}, {{3, true, {1.0}}}, {0.35, -0.80, 0.65}},
    };
    const std::vector<int> atoms{0, 1, 2, 0};
    const BasisContext ctx(shells, atoms);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat = nbf * nbf;
    const std::size_t nc = 3u * static_cast<std::size_t>(ctx.natoms());

    // Use ngrids = 4300 > 4096 (`kGridChunkSize`) to test multi-chunk streaming & cross-Hessian!
    const std::size_t ngrids = 4300u;
    std::vector<std::array<double, 3>> grids(ngrids);
    std::vector<double> grids_flat(3u * ngrids);
    std::vector<double> weights(ngrids);
    for (std::size_t g = 0; g < ngrids; ++g) {
        const double t = 0.01 * static_cast<double>(g + 1u);
        grids[g] = {{1.4 * std::cos(t) + 0.17, 1.3 * std::sin(1.3 * t) - 0.11, 0.9 * std::sin(0.7 * t) + 0.23}};
        grids_flat[3u * g + 0u] = grids[g][0];
        grids_flat[3u * g + 1u] = grids[g][1];
        grids_flat[3u * g + 2u] = grids[g][2];
        weights[g] = 0.02 * std::cos(0.5 * t);
    }

    std::vector<double> D_gen(mat);
    for (std::size_t r = 0; r < nbf; ++r) {
        for (std::size_t c = 0; c < nbf; ++c) {
            D_gen[r * nbf + c] =
                0.04 * std::cos(0.3 * static_cast<double>(r) + 0.2 * static_cast<double>(c)) +
                0.015 * std::sin(0.4 * static_cast<double>(r) - 0.25 * static_cast<double>(c));
        }
    }

    DevBuf<double> d_D(mat, stream);
    DevBuf<double> d_grids(3u * ngrids, stream);
    DevBuf<double> d_weights(ngrids, stream);
    d_D.upload(D_gen);
    d_grids.upload(grids_flat);
    d_weights.upload(weights);

    // 1. `to_grids_device` across deriv_order 0, 1, 2 with RSH `erfx` + prescale
    const std::size_t mult[3] = {1u, 3u, 6u};
    for (int deriv = 0; deriv <= 2; ++deriv) {
        GridPotentialEngine eng(3, deriv);
        eng.set_erfx(0.45, 0.80, 0.25);
        eng.prescale_by(1.15);

        std::vector<double> ref(mult[deriv] * ngrids, 0.0);
        gpu::contract_grid_potential_to_grids(
            eng, ctx, D_gen.data(), grids.data(), ngrids, ref.data(), gws);

        DevBuf<double> d_out(mult[deriv] * ngrids, stream, -777.0);
        gpu::contract_grid_potential_to_grids_device(
            eng, ctx, d_D.data(), d_grids.data(), ngrids, d_out.data(), gws);
        const std::vector<double> got = d_out.download();
        for (std::size_t i = 0; i < ref.size(); ++i) {
            st.check(got[i], ref[i], 1e-12, 1e-11, "grid to_grids_device d" + std::to_string(deriv));
        }
    }

    // 2. `from_grids_device` (d0)
    {
        GridPotentialEngine eng0(3, 0);
        eng0.set_erfx(0.45, 0.80, 0.25);
        std::vector<double> V_ref(mat, 0.0);
        gpu::contract_grid_potential_from_grids(
            eng0, ctx, grids.data(), weights.data(), ngrids, V_ref.data(), gws);

        DevBuf<double> d_V(mat, stream, -777.0);
        gpu::contract_grid_potential_from_grids_device(
            eng0, ctx, d_grids.data(), d_weights.data(), ngrids, d_V.data(), gws);
        const std::vector<double> V_got = d_V.download();
        for (std::size_t i = 0; i < mat; ++i) {
            st.check(V_got[i], V_ref[i], 1e-12, 1e-11, "grid from_grids_device");
        }
    }

    // 3. `deriv1_device` (both outputs, atoms-only, grids-only)
    {
        GridPotentialEngine eng1(3, 1);
        eng1.set_erfx(0.45, 0.80, 0.25);
        std::vector<double> ga_ref(nc, 0.0), gg_ref(3u * ngrids, 0.0);
        gpu::contract_grid_potential_deriv1(
            eng1, ctx, D_gen.data(), grids.data(), weights.data(), ngrids,
            ga_ref.data(), gg_ref.data(), gws);

        DevBuf<double> d_ga(nc, stream, -777.0);
        DevBuf<double> d_gg(3u * ngrids, stream, -777.0);
        gpu::contract_grid_potential_deriv1_device(
            eng1, ctx, d_D.data(), d_grids.data(), d_weights.data(), ngrids,
            d_ga.data(), d_gg.data(), gws);
        const std::vector<double> ga_got = d_ga.download();
        const std::vector<double> gg_got = d_gg.download();
        for (std::size_t i = 0; i < nc; ++i) {
            st.check(ga_got[i], ga_ref[i], 1e-12, 1e-11, "grid deriv1_device atoms");
        }
        for (std::size_t i = 0; i < 3u * ngrids; ++i) {
            st.check(gg_got[i], gg_ref[i], 1e-12, 1e-11, "grid deriv1_device grids");
        }
    }

    // 4. `deriv2_device` (all 3 outputs including multi-chunk `d_hess_atom_grid_out`)
    {
        GridPotentialEngine eng2(3, 2);
        eng2.set_erfx(0.45, 0.80, 0.25);
        std::vector<double> ha_ref(nc * nc, 0.0);
        std::vector<double> hg_ref(6u * ngrids, 0.0);
        std::vector<double> hx_ref(nc * 3u * ngrids, 0.0);
        gpu::contract_grid_potential_deriv2(
            eng2, ctx, D_gen.data(), grids.data(), weights.data(), ngrids,
            ha_ref.data(), hg_ref.data(), gws, hx_ref.data());

        DevBuf<double> d_ha(nc * nc, stream, -777.0);
        DevBuf<double> d_hg(6u * ngrids, stream, -777.0);
        DevBuf<double> d_hx(nc * 3u * ngrids, stream, -777.0);
        gpu::contract_grid_potential_deriv2_device(
            eng2, ctx, d_D.data(), d_grids.data(), d_weights.data(), ngrids,
            d_ha.data(), d_hg.data(), gws, d_hx.data());
        const std::vector<double> ha_got = d_ha.download();
        const std::vector<double> hg_got = d_hg.download();
        const std::vector<double> hx_got = d_hx.download();
        for (std::size_t i = 0; i < ha_ref.size(); ++i) {
            st.check(ha_got[i], ha_ref[i], 1e-11, 1e-10, "grid deriv2_device hess_atoms");
        }
        for (std::size_t i = 0; i < hg_ref.size(); ++i) {
            st.check(hg_got[i], hg_ref[i], 1e-11, 1e-10, "grid deriv2_device hess_grids_diag");
        }
        for (std::size_t i = 0; i < hx_ref.size(); ++i) {
            st.check(hx_got[i], hx_ref[i], 1e-11, 1e-10, "grid deriv2_device multi-chunk cross hess");
        }
    }

    // 5. C99 `libaoint_gpu_contract_grid_potential_*_device` on custom CUDA stream
    {
        libaoint_gpu_workspace_t* c_ws =
            libaoint_gpu_workspace_create_with_stream(0, stream, LIBAOINT_GPU_FALLBACK_ERROR);
        const double a0[1] = {1.5}, cf0[1] = {1.0}, o0[3] = {0.0, 0.0, 0.0};
        const double a1[1] = {0.9}, cf1[1] = {1.0}, o1[3] = {0.8, -0.3, 0.4};
        libaoint_shell_t* s0 = libaoint_shell_create(0, 0, 1, a0, cf0, o0, 1);
        libaoint_shell_t* s1 = libaoint_shell_create(2, 1, 1, a1, cf1, o1, 1);
        const libaoint_shell_t* sh_arr[2] = {s0, s1};
        const int c_atoms[2] = {0, 1};
        libaoint_basis_t* c_bas = libaoint_basis_create_from_shells(2, sh_arr, c_atoms);
        const std::size_t cnbf = libaoint_basis_nbf(c_bas);
        const std::size_t cmat = cnbf * cnbf;
        const std::size_t cnc = 6u;
        const std::size_t cng = 8u;

        std::vector<double> cD(cmat, 0.12);
        DevBuf<double> dc_D(cmat, stream);
        dc_D.upload(cD);

        libaoint_grid_engine_t* ge0 = libaoint_grid_engine_create(2, 0);
        libaoint_grid_engine_t* ge1 = libaoint_grid_engine_create(2, 1);
        libaoint_grid_engine_t* ge2 = libaoint_grid_engine_create(2, 2);

        std::vector<double> h_to(cng, 0.0), h_V(cmat, 0.0);
        std::vector<double> h_ga(cnc, 0.0), h_gg(3u * cng, 0.0);
        std::vector<double> h_ha(cnc * cnc, 0.0), h_hg(6u * cng, 0.0), h_hx(cnc * 3u * cng, 0.0);
        libaoint_gpu_contract_grid_potential_to_grids(
            ge0, c_bas, cD.data(), cng, grids_flat.data(), h_to.data(), c_ws);
        libaoint_gpu_contract_grid_potential_from_grids(
            ge0, c_bas, cng, grids_flat.data(), weights.data(), h_V.data(), c_ws);
        libaoint_gpu_contract_grid_potential_deriv1(
            ge1, c_bas, cD.data(), cng, grids_flat.data(), weights.data(),
            h_ga.data(), h_gg.data(), c_ws);
        libaoint_gpu_contract_grid_potential_deriv2(
            ge2, c_bas, cD.data(), cng, grids_flat.data(), weights.data(),
            h_ha.data(), h_hg.data(), h_hx.data(), c_ws);

        DevBuf<double> d_to(cng, stream, -99.0), d_V(cmat, stream, -99.0);
        DevBuf<double> d_ga(cnc, stream, -99.0), d_gg(3u * cng, stream, -99.0);
        DevBuf<double> d_ha(cnc * cnc, stream, -99.0), d_hg(6u * cng, stream, -99.0);
        DevBuf<double> d_hx(cnc * 3u * cng, stream, -99.0);

        const int rc0 = libaoint_gpu_contract_grid_potential_to_grids_device(
            ge0, c_bas, dc_D.data(), cng, d_grids.data(), d_to.data(), c_ws);
        const int rc1 = libaoint_gpu_contract_grid_potential_from_grids_device(
            ge0, c_bas, cng, d_grids.data(), d_weights.data(), d_V.data(), c_ws);
        const int rc2 = libaoint_gpu_contract_grid_potential_deriv1_device(
            ge1, c_bas, dc_D.data(), cng, d_grids.data(), d_weights.data(),
            d_ga.data(), d_gg.data(), c_ws);
        const int rc3 = libaoint_gpu_contract_grid_potential_deriv2_device(
            ge2, c_bas, dc_D.data(), cng, d_grids.data(), d_weights.data(),
            d_ha.data(), d_hg.data(), d_hx.data(), c_ws);
        st.check(static_cast<double>(rc0 | rc1 | rc2 | rc3), 0.0, 0.0, 0.0,
                 "C99 grid *_device return LIBAOINT_OK");

        const auto g_to = d_to.download();
        const auto g_V = d_V.download();
        const auto g_ga = d_ga.download();
        const auto g_hx = d_hx.download();
        for (std::size_t i = 0; i < cng; ++i) st.check(g_to[i], h_to[i], 1e-13, 1e-12, "C99 grid to_grids_device");
        for (std::size_t i = 0; i < cmat; ++i) st.check(g_V[i], h_V[i], 1e-13, 1e-12, "C99 grid from_grids_device");
        for (std::size_t i = 0; i < cnc; ++i) st.check(g_ga[i], h_ga[i], 1e-13, 1e-12, "C99 grid deriv1_device");
        for (std::size_t i = 0; i < h_hx.size(); ++i) st.check(g_hx[i], h_hx[i], 1e-12, 1e-11, "C99 grid deriv2_device");

        libaoint_grid_engine_destroy(ge2);
        libaoint_grid_engine_destroy(ge1);
        libaoint_grid_engine_destroy(ge0);
        libaoint_basis_destroy(c_bas);
        libaoint_shell_destroy(s1);
        libaoint_shell_destroy(s0);
        libaoint_gpu_workspace_destroy(c_ws);
    }

    st.report("Zero-Copy Device API: GridPotentialEngine (d0..d2 + C99)");
    if (st.failed > 0) ++g_failed;
}

void test_one_body_deriv_device_zero_copy(cudaStream_t stream)
{
    using namespace libaoint;
    libaoint_test::Stats st;

    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);

    const std::vector<Shell> shells{
        Shell{{1.9, 0.50}, {{0, false, {0.6, 0.5}}}, {0.0, 0.0, 0.0}},
        Shell{{1.2, 0.35}, {{1, false, {0.5, 0.6}}}, {0.8, -0.35, 0.4}},
        Shell{{0.90}, {{2, true, {1.0}}}, {-0.55, 0.7, -0.25}},
        Shell{{0.80}, {{3, true, {1.0}}}, {0.3, 0.9, -0.6}},
    };
    const BasisContext ctx(shells, std::vector<int>{0, 1, 2, 1});
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat = nbf * nbf;
    const std::size_t nc = 3u * static_cast<std::size_t>(ctx.natoms());

    // 3 QM charges + 1 external QM/MM Gaussian charge (`charge_atoms[3] = -1`)
    const GaussianCharges gcharges{
        {6.0, {{0.0, 0.0, 0.0}}, 0.0},
        {4.0, {{0.8, -0.35, 0.4}}, 2.2},
        {3.0, {{-0.55, 0.7, -0.25}}, 0.0},
        {-0.75, {{2.1, 1.3, -1.0}}, 1.5},
    };
    const int charge_atoms[4] = {0, 1, 2, -1};
    const std::array<double, 3> erfx_p{{0.50, 0.85, 0.25}};
    const std::array<double, 3> mp_orig{{0.15, -0.25, 0.35}};

    const Operator ops[6] = {
        Operator::overlap,
        Operator::kinetic,
        Operator::emultipole2,
        Operator::sphemultipole,
        Operator::erfx_nuclear,
        Operator::opVop,
    };

    auto make_ev = [&](Operator op, int deriv) {
        if (op == Operator::erfx_nuclear) {
            return Evaluator(ctx, op, deriv, 0.0, std::make_tuple(erfx_p, gcharges));
        }
        if (op == Operator::opVop) {
            return Evaluator(ctx, op, deriv, 0.0, gcharges);
        }
        if (op == Operator::emultipole2 || op == Operator::sphemultipole) {
            return Evaluator(ctx, op, deriv, 0.0, mp_orig);
        }
        return Evaluator(ctx, op, deriv, 0.0);
    };

    for (Operator op : ops) {
        const bool is_chg = (op == Operator::erfx_nuclear || op == Operator::opVop);
        const int* ca_ptr = is_chg ? charge_atoms : nullptr;

        Evaluator ev1 = make_ev(op, 1);
        Evaluator ev2 = make_ev(op, 2);
        Evaluator ev0 = make_ev(op, 0);
        const std::size_t ncomp = ev0.nshellsets();

        std::vector<double> D_comp(ncomp * mat);
        for (std::size_t i = 0; i < D_comp.size(); ++i) {
            D_comp[i] = 0.05 * std::sin(0.31 * static_cast<double>(i + 1u));
        }
        DevBuf<double> d_D(ncomp * mat, stream);
        d_D.upload(D_comp);

        // 1. `contract_1body_deriv1_device`
        std::vector<double> g_ref(nc, 0.0);
        gpu::contract_1body_deriv1(ev1, D_comp.data(), g_ref.data(), gws, ca_ptr);
        DevBuf<double> d_g(nc, stream, -777.0);
        gpu::contract_1body_deriv1_device(ev1, d_D.data(), d_g.data(), gws, ca_ptr);
        const std::vector<double> g_got = d_g.download();
        for (std::size_t i = 0; i < nc; ++i) {
            st.check(g_got[i], g_ref[i], 1e-13, 1e-12, "1body_deriv1_device");
        }

        // 2. `contract_1body_deriv2_device`
        std::vector<double> h_ref(nc * nc, 0.0);
        gpu::contract_1body_deriv2(ev2, D_comp.data(), h_ref.data(), gws, ca_ptr);
        DevBuf<double> d_h(nc * nc, stream, -777.0);
        gpu::contract_1body_deriv2_device(ev2, d_D.data(), d_h.data(), gws, ca_ptr);
        const std::vector<double> h_got = d_h.download();
        for (std::size_t i = 0; i < nc * nc; ++i) {
            st.check(h_got[i], h_ref[i], 1e-12, 1e-11, "1body_deriv2_device");
        }

        // 3. `compute_1body_deriv1_matrices_device` & `_coord_range_device`
        std::vector<double> m_ref(nc * ncomp * mat, 0.0);
        gpu::compute_1body_deriv1_matrices(ev1, m_ref.data(), gws, ca_ptr);
        DevBuf<double> d_m(nc * ncomp * mat, stream, -777.0);
        gpu::compute_1body_deriv1_matrices_device(ev1, d_m.data(), gws, ca_ptr);
        const std::vector<double> m_got = d_m.download();
        for (std::size_t i = 0; i < m_ref.size(); ++i) {
            st.check(m_got[i], m_ref[i], 1e-13, 1e-12, "compute_1body_deriv1_matrices_device");
        }

        const std::size_t c0 = 2u, c1 = 7u, sub_nc = c1 - c0;
        DevBuf<double> d_msub(sub_nc * ncomp * mat, stream, -777.0);
        gpu::compute_1body_deriv1_matrices_coord_range_device(
            ev1, c0, c1, d_msub.data(), gws, ca_ptr);
        const std::vector<double> msub_got = d_msub.download();
        for (std::size_t i = 0; i < msub_got.size(); ++i) {
            st.check(msub_got[i], m_ref[c0 * ncomp * mat + i], 1e-13, 1e-12,
                     "compute_1body_deriv1_matrices_coord_range_device");
        }
    }

    // 4. C99 `libaoint_gpu_contract_1body_deriv{1,2}_device` &
    //    `libaoint_gpu_compute_1body_deriv1_matrices[_coord_range]_device`
    {
        libaoint_gpu_workspace_t* c_ws =
            libaoint_gpu_workspace_create_with_stream(0, stream, LIBAOINT_GPU_FALLBACK_ERROR);
        const double a0[1] = {1.4}, cf0[1] = {1.0}, o0[3] = {0.0, 0.0, 0.0};
        const double a1[1] = {0.85}, cf1[1] = {1.0}, o1[3] = {0.9, -0.3, 0.4};
        libaoint_shell_t* s0 = libaoint_shell_create(0, 0, 1, a0, cf0, o0, 1);
        libaoint_shell_t* s1 = libaoint_shell_create(1, 0, 1, a1, cf1, o1, 1);
        const libaoint_shell_t* sh_arr[2] = {s0, s1};
        const int c_atoms[2] = {0, 1};
        libaoint_basis_t* c_bas = libaoint_basis_create_from_shells(2, sh_arr, c_atoms);
        const std::size_t cnbf = libaoint_basis_nbf(c_bas);
        const std::size_t cmat = cnbf * cnbf;
        const std::size_t cnc = 6u;

        const double q_ch[3] = {5.0, 3.0, -0.8};
        const double q_xyz[9] = {0.0, 0.0, 0.0, 0.9, -0.3, 0.4, 2.0, 1.0, -0.5};
        const double q_z[3] = {0.0, 1.8, 1.2};
        const int q_map[3] = {0, 1, -1};

        libaoint_evaluator_t* ev1 = libaoint_evaluator_create(
            c_bas, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_X_X, 1, 0.0);
        libaoint_evaluator_t* ev2 = libaoint_evaluator_create(
            c_bas, NULL, LIBAOINT_OP_NUCLEAR, LIBAOINT_BRAKET_X_X, 2, 0.0);
        libaoint_evaluator_set_gaussian_charges(ev1, 3u, q_ch, q_xyz, q_z);
        libaoint_evaluator_set_gaussian_charges(ev2, 3u, q_ch, q_xyz, q_z);

        std::vector<double> cD(cmat);
        for (std::size_t i = 0; i < cmat; ++i) cD[i] = 0.07 * static_cast<double>(i + 1u);
        DevBuf<double> dc_D(cmat, stream);
        dc_D.upload(cD);

        std::vector<double> hg(cnc, 0.0), hh(cnc * cnc, 0.0), hm(cnc * cmat, 0.0);
        libaoint_gpu_contract_1body_deriv1(ev1, cD.data(), hg.data(), c_ws, 3u, q_map);
        libaoint_gpu_contract_1body_deriv2(ev2, cD.data(), hh.data(), c_ws, 3u, q_map);
        libaoint_gpu_compute_1body_deriv1_matrices(ev1, hm.data(), c_ws, 3u, q_map);

        DevBuf<double> dg(cnc, stream, -99.0), dh(cnc * cnc, stream, -99.0);
        DevBuf<double> dm(cnc * cmat, stream, -99.0), dms(3u * cmat, stream, -99.0);
        const int rc0 = libaoint_gpu_contract_1body_deriv1_device(ev1, dc_D.data(), dg.data(), c_ws, 3u, q_map);
        const int rc1 = libaoint_gpu_contract_1body_deriv2_device(ev2, dc_D.data(), dh.data(), c_ws, 3u, q_map);
        const int rc2 = libaoint_gpu_compute_1body_deriv1_matrices_device(ev1, dm.data(), c_ws, 3u, q_map);
        const int rc3 = libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device(
            ev1, 1u, 4u, dms.data(), c_ws, 3u, q_map);
        st.check(static_cast<double>(rc0 | rc1 | rc2 | rc3), 0.0, 0.0, 0.0,
                 "C99 1body *_device return LIBAOINT_OK");

        const auto gg = dg.download();
        const auto gh = dh.download();
        const auto gm = dm.download();
        const auto gms = dms.download();
        for (std::size_t i = 0; i < cnc; ++i) st.check(gg[i], hg[i], 1e-13, 1e-12, "C99 1body deriv1_device");
        for (std::size_t i = 0; i < cnc * cnc; ++i) st.check(gh[i], hh[i], 1e-12, 1e-11, "C99 1body deriv2_device");
        for (std::size_t i = 0; i < hm.size(); ++i) st.check(gm[i], hm[i], 1e-13, 1e-12, "C99 1body matrices_device");
        for (std::size_t i = 0; i < gms.size(); ++i) {
            st.check(gms[i], hm[1u * cmat + i], 1e-13, 1e-12, "C99 1body matrices_coord_range_device");
        }

        libaoint_evaluator_destroy(ev2);
        libaoint_evaluator_destroy(ev1);
        libaoint_basis_destroy(c_bas);
        libaoint_shell_destroy(s1);
        libaoint_shell_destroy(s0);
        libaoint_gpu_workspace_destroy(c_ws);
    }

    st.report("Zero-Copy Device API: 1-Body Derivative Contractions & Matrices (C++17 & C99)");
    if (st.failed > 0) ++g_failed;
}

void test_fock_deriv1_vjp_device_zero_copy(cudaStream_t stream)
{
    using namespace libaoint;
    libaoint_test::Stats st;

    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);

    const std::vector<Shell> shells{
        Shell{{2.5, 0.65}, {{0, false, {0.55, 0.60}}}, {0.0, 0.0, 0.0}},
        Shell{{1.3, 0.40}, {{1, false, {0.50, 0.65}}}, {0.85, -0.35, 0.45}},
        Shell{{1.0}, {{2, true, {1.0}}}, {-0.65, 0.80, -0.30}},
        Shell{{0.90}, {{3, true, {1.0}}}, {0.35, -0.95, 0.70}},
        Shell{{1.1}, {{1, true, {1.0}}}, {0.20, 0.40, 1.05}},  // floating center (-1)
    };
    const BasisContext ctx(shells, std::vector<int>{0, 1, 2, 1, -1});
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat = nbf * nbf;
    const std::size_t nc = 3u * static_cast<std::size_t>(ctx.natoms());

    std::vector<double> D_batch(2 * mat), v_batch(2 * nc);
    for (std::size_t r = 0; r < nbf; ++r) {
        for (std::size_t c = 0; c < nbf; ++c) {
            const double sv = 0.06 * std::cos(0.25 * static_cast<double>(r + c));
            D_batch[r * nbf + c] = sv;
            D_batch[mat + r * nbf + c] =
                sv + 0.025 * std::sin(0.31 * static_cast<double>(r) - 0.19 * static_cast<double>(c));
        }
    }
    for (std::size_t x = 0; x < nc; ++x) {
        v_batch[x] = 0.40 * std::sin(0.8 * static_cast<double>(x + 1u));
        v_batch[nc + x] = -0.35 * std::cos(1.2 * static_cast<double>(x + 2u));
    }

    DevBuf<double> d_D_batch(2 * mat, stream);
    DevBuf<double> d_v_batch(2 * nc, stream);
    d_D_batch.upload(D_batch);
    d_v_batch.upload(v_batch);

    const ContractedGaussianGeminal gem{{1.15, 0.50}, {0.45, -0.20}};
    Evaluator ev_erfx(ctx, Operator::erfx_coulomb, 1, 1e-12, std::array<double, 3>{0.45, 0.80, 0.25});
    SchwarzBounds sb_erfx(ctx, Operator::erfx_coulomb, 1, std::array<double, 3>{0.45, 0.80, 0.25});
    ev_erfx.set_schwarz_bounds(&sb_erfx);

    Evaluator ev_yuk(ctx, Operator::stg_x_coulomb, 1, 1e-12, 0.65);
    SchwarzBounds sb_yuk(ctx, Operator::stg_x_coulomb, 1, 0.65);
    ev_yuk.set_schwarz_bounds(&sb_yuk);

    Evaluator ev_cgtg(ctx, Operator::cgtg, 1, 0.0, gem);

    const Evaluator* ev_list[3] = {&ev_erfx, &ev_yuk, &ev_cgtg};
    for (int ei = 0; ei < 3; ++ei) {
        const Evaluator& ev = *ev_list[ei];
        std::vector<double> J_ref(2 * mat, 0.0), K_ref(2 * mat, 0.0);
        gpu::contract_fock_deriv1_vjp_batch(
            ev, 2u, D_batch.data(), v_batch.data(), J_ref.data(), K_ref.data(), gws, 0.0);

        for (std::size_t lim : {gpu::Workspace::default_e_tilde_cache_limit_bytes, std::size_t(0)}) {
            if (ei > 0 && lim == 0u) continue;
            gws.set_e_tilde_cache_limit_bytes(lim);

            // Single-density `*_device` with `dnorms == nullptr` (pure device-resident screening)
            DevBuf<double> d_J1(mat, stream, -777.0), d_K1(mat, stream, -777.0);
            gpu::contract_fock_deriv1_vjp_device(
                ev, d_D_batch.data(), d_v_batch.data(), d_J1.data(), d_K1.data(), gws, 1e-12, nullptr);
            const auto J1 = d_J1.download();
            const auto K1 = d_K1.download();
            for (std::size_t m = 0; m < mat; ++m) {
                st.check(J1[m], J_ref[m], 1e-11, 1e-10, "VJP_device single J (dnorms==nullptr)");
                st.check(K1[m], K_ref[m], 1e-11, 1e-10, "VJP_device single K (dnorms==nullptr)");
            }

            // Batch `*_device` with `dnorms_envelope == nullptr`
            DevBuf<double> d_Jb(2 * mat, stream, -777.0), d_Kb(2 * mat, stream, -777.0);
            gpu::contract_fock_deriv1_vjp_batch_device(
                ev, 2u, d_D_batch.data(), d_v_batch.data(), d_Jb.data(), d_Kb.data(), gws, 1e-12, nullptr);
            const auto Jb = d_Jb.download();
            const auto Kb = d_Kb.download();
            for (std::size_t m = 0; m < 2 * mat; ++m) {
                st.check(Jb[m], J_ref[m], 1e-11, 1e-10, "VJP_batch_device J (dnorms==nullptr)");
                st.check(Kb[m], K_ref[m], 1e-11, 1e-10, "VJP_batch_device K (dnorms==nullptr)");
            }
        }
        gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);
    }

    // C99 `libaoint_gpu_contract_fock_deriv1_vjp[_batch]_device`
    {
        libaoint_gpu_workspace_t* c_ws =
            libaoint_gpu_workspace_create_with_stream(0, stream, LIBAOINT_GPU_FALLBACK_ERROR);
        const double a0[1] = {1.5}, cf0[1] = {1.0}, o0[3] = {0.0, 0.0, 0.0};
        const double a1[1] = {0.9}, cf1[1] = {1.0}, o1[3] = {0.8, -0.35, 0.45};
        libaoint_shell_t* s0 = libaoint_shell_create(0, 0, 1, a0, cf0, o0, 1);
        libaoint_shell_t* s1 = libaoint_shell_create(2, 1, 1, a1, cf1, o1, 1);
        const libaoint_shell_t* sh_arr[2] = {s0, s1};
        const int c_atoms[2] = {0, 1};
        libaoint_basis_t* c_bas = libaoint_basis_create_from_shells(2, sh_arr, c_atoms);
        const std::size_t cnbf = libaoint_basis_nbf(c_bas);
        const std::size_t cmat = cnbf * cnbf;
        const std::size_t cnc = 6u;

        std::vector<double> cD(2 * cmat), cv(2 * cnc);
        for (std::size_t i = 0; i < 2 * cmat; ++i) cD[i] = 0.05 * std::cos(0.4 * static_cast<double>(i + 1u));
        for (std::size_t i = 0; i < 2 * cnc; ++i) cv[i] = 0.3 * std::sin(0.9 * static_cast<double>(i + 1u));
        DevBuf<double> dc_D(2 * cmat, stream), dc_v(2 * cnc, stream);
        dc_D.upload(cD);
        dc_v.upload(cv);

        libaoint_evaluator_t* cev = libaoint_evaluator_create(
            c_bas, NULL, LIBAOINT_OP_COULOMB, LIBAOINT_BRAKET_XX_XX, 1, 0.0);
        std::vector<double> hJb(2 * cmat, 0.0), hKb(2 * cmat, 0.0);
        libaoint_gpu_contract_fock_deriv1_vjp_batch(
            cev, 2u, cD.data(), cv.data(), hJb.data(), hKb.data(), c_ws, 0.0, NULL);

        DevBuf<double> dJ1(cmat, stream, -99.0), dK1(cmat, stream, -99.0);
        DevBuf<double> dJb(2 * cmat, stream, -99.0), dKb(2 * cmat, stream, -99.0);
        const int rc0 = libaoint_gpu_contract_fock_deriv1_vjp_device(
            cev, dc_D.data(), dc_v.data(), dJ1.data(), dK1.data(), c_ws, 0.0, NULL);
        const int rc1 = libaoint_gpu_contract_fock_deriv1_vjp_batch_device(
            cev, 2u, dc_D.data(), dc_v.data(), dJb.data(), dKb.data(), c_ws, 0.0, NULL);
        st.check(static_cast<double>(rc0 | rc1), 0.0, 0.0, 0.0,
                 "C99 VJP *_device return LIBAOINT_OK");

        const auto gJ1 = dJ1.download();
        const auto gK1 = dK1.download();
        const auto gJb = dJb.download();
        const auto gKb = dKb.download();
        for (std::size_t i = 0; i < cmat; ++i) {
            st.check(gJ1[i], hJb[i], 1e-12, 1e-11, "C99 VJP_device single J");
            st.check(gK1[i], hKb[i], 1e-12, 1e-11, "C99 VJP_device single K");
        }
        for (std::size_t i = 0; i < 2 * cmat; ++i) {
            st.check(gJb[i], hJb[i], 1e-12, 1e-11, "C99 VJP_batch_device J");
            st.check(gKb[i], hKb[i], 1e-12, 1e-11, "C99 VJP_batch_device K");
        }

        libaoint_evaluator_destroy(cev);
        libaoint_basis_destroy(c_bas);
        libaoint_shell_destroy(s1);
        libaoint_shell_destroy(s0);
        libaoint_gpu_workspace_destroy(c_ws);
    }

    st.report("Zero-Copy Device API: Directional Fock VJP (C++17 & C99)");
    if (st.failed > 0) ++g_failed;
}

// ---------------------------------------------------------------------------
// Block evaluation, two-body contractions, and density fitting.  Every function
// has the parameter list of the host-array function without the suffix `_device`,
// so one call expression serves both.
// ---------------------------------------------------------------------------

constexpr std::size_t kNdens = 3;  // densities, auxiliary vectors, and right-hand MO sets
// Columns of the four MO matrices.  The 3-centre half transform computes the norms of
// device-resident MO coefficients itself only for 8 or more columns (or `nbf >= 48`).
constexpr std::array<std::size_t, 4> kNmo{{9, 2, 4, 1}};

// Orbital shells `s..f`; the distant `s` shell gives the screening pairs to skip.
const std::vector<libaoint_test::ShellSpec> kObsShells{
    {0, false, {2.5, 0.65}, {0.55, 0.60}, {{0.0, 0.0, 0.0}}},
    {1, false, {1.3, 0.40}, {0.50, 0.65}, {{0.85, -0.35, 0.45}}},
    {2, true, {1.0}, {1.0}, {{-0.65, 0.80, -0.30}}},
    {3, true, {0.90}, {1.0}, {{0.35, -0.95, 0.70}}},
    {0, false, {1.1}, {1.0}, {{7.5, 0.4, -0.3}}},
};
const std::vector<int> kObsAtoms{0, 1, 2, 1, 3};

const std::vector<libaoint_test::ShellSpec> kAuxShells{
    {0, true, {1.7}, {1.0}, {{0.0, 0.0, 0.0}}},
    {1, true, {0.9}, {1.0}, {{0.85, -0.35, 0.45}}},
    {2, true, {1.2}, {1.0}, {{-0.65, 0.80, -0.30}}},
    {3, true, {0.8}, {1.0}, {{0.0, 0.0, 0.0}}},
    {1, false, {0.6, 0.25}, {0.7, 0.4}, {{-0.65, 0.80, -0.30}}},
    {0, true, {0.5}, {1.0}, {{7.5, 0.4, -0.3}}},
};
const std::vector<int> kAuxAtoms{0, 1, 2, 0, 2, 3};

// `s1_begin, s1_end, ..., s4_end` of the 4-centre blocks.  Any two of the eight arguments
// differ in at least one of the sets, so that exchanged arguments change the result.
constexpr std::array<std::array<int, 8>, 2> kRanges4c{{
    {{1, 4, 0, 2, 3, 5, 2, 3}},
    {{2, 4, 1, 5, 0, 2, 2, 5}},
}};

libaoint::BasisContext make_basis(
    const std::vector<libaoint_test::ShellSpec>& specs,
    const std::vector<int>& atoms)
{
    std::vector<libaoint::Shell> shells;
    for (const auto& s : specs) shells.push_back(libaoint_test::make_libaoint_shell(s));
    return libaoint::BasisContext(shells, atoms);
}

// Arguments that differ between the calls of one comparison.  `Norms` is the
// `dnorms` type of the tested API (C++ or C99).
template <typename Norms>
struct CallArgs {
    const double* D = nullptr;         // [kNdens, nbf, nbf], not symmetric
    std::array<const double*, 4> C{};  // [nbf, kNmo[i]]
    const double* C_right = nullptr;   // [kNdens, nbf, kNmo[0]]
    const double* c_aux = nullptr;     // [kNdens, naux]
    const double* metric = nullptr;    // [naux, naux], not symmetric
    double cutoff = 0.0;
    const Norms* dnorms = nullptr;
};

// Arguments that must make the function skip all integrals (output 0) in `DeviceCheck::compare`.
enum class Screening {
    none,              // not checked
    cutoff,            // a `cutoff` above all bounds
    cutoff_and_norms,  // the same, and the `dnorms` of a zero density with a small `cutoff`
};

// Compares `*_device` functions with host-array functions of the same parameter list.
template <typename Norms>
class DeviceCheck {
public:
    // `zero_norms` are the norms of a zero density matrix.
    DeviceCheck(
        std::size_t nbf, std::size_t naux, const Norms* zero_norms, cudaStream_t stream)
        : stream_(stream),
          zero_norms_(zero_norms),
          host_in_(input_size(nbf, naux)),
          device_in_(host_in_.size(), stream)
    {
        std::mt19937 rng(20261226u);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        for (double& v : host_in_) v = uniform(rng);
        device_in_.upload(host_in_);
        host_args_ = slice_inputs(host_in_.data(), nbf, naux);
        device_args_ = slice_inputs(device_in_.data(), nbf, naux);
    }

    // `call(fn, args, out)` calls `fn`, which is `host_fn` with host arrays for the
    // unscreened reference and `device_fn` with device arrays for the tested results.
    template <typename Fn, typename Call>
    void compare(
        const std::string& label,
        std::size_t n_out,
        Fn* host_fn,
        Fn* device_fn,
        Screening screening,
        const Call& call)
    {
        std::vector<double> ref(n_out, 0.0);
        run(label, host_fn, host_args_, ref.data(), call);
        const bool nonzero =
            std::any_of(ref.begin(), ref.end(), [](double v) { return std::abs(v) > 1e-6; });
        st_.check(nonzero ? 1.0 : 0.0, 1.0, 0.0, 0.0, label + ": reference is not zero");

        CallArgs<Norms> args = device_args_;
        for (double cutoff : {0.0, 1e-12}) {
            args.cutoff = cutoff;
            check_device_call(label, device_fn, args, ref, call);
        }
        if (screening == Screening::none) return;

        const std::vector<double> zero(n_out, 0.0);
        args.cutoff = 1e12;
        check_device_call(label + " (cutoff above all bounds)", device_fn, args, zero, call);
        if (screening == Screening::cutoff_and_norms) {
            args.cutoff = 1e-12;
            args.dnorms = zero_norms_;
            check_device_call(label + " (norms of a zero density)", device_fn, args, zero, call);
        }
    }

    void report(const char* name)
    {
        const std::vector<double> inputs = device_in_.download();
        st_.check(inputs == host_in_ ? 1.0 : 0.0, 1.0, 0.0, 0.0, "device inputs are unchanged");
        st_.report(name);
        if (st_.failed > 0) ++g_failed;
    }

private:
    static std::size_t input_size(std::size_t nbf, std::size_t naux)
    {
        std::size_t nmo_total = 0;
        for (std::size_t n : kNmo) nmo_total += n;
        return kNdens * nbf * nbf + nmo_total * nbf + kNdens * nbf * kNmo[0] + kNdens * naux +
               naux * naux;
    }

    static CallArgs<Norms> slice_inputs(const double* p, std::size_t nbf, std::size_t naux)
    {
        CallArgs<Norms> args;
        args.D = p;
        p += kNdens * nbf * nbf;
        for (std::size_t i = 0; i < kNmo.size(); ++i) {
            args.C[i] = p;
            p += nbf * kNmo[i];
        }
        args.C_right = p;
        p += kNdens * nbf * kNmo[0];
        args.c_aux = p;
        p += kNdens * naux;
        args.metric = p;
        return args;
    }

    // C99 functions return a status, C++ functions throw.
    template <typename Fn, typename Call>
    void run(
        const std::string& label,
        Fn* fn,
        const CallArgs<Norms>& args,
        double* out,
        const Call& call)
    {
        if constexpr (std::is_void_v<decltype(call(fn, args, out))>) {
            call(fn, args, out);
        } else {
            const int rc = call(fn, args, out);
            st_.check(static_cast<double>(rc), static_cast<double>(LIBAOINT_OK), 0.0, 0.0,
                      label + ": returns LIBAOINT_OK");
        }
    }

    template <typename Fn, typename Call>
    void check_device_call(
        const std::string& label,
        Fn* device_fn,
        const CallArgs<Norms>& args,
        const std::vector<double>& expected,
        const Call& call)
    {
        DevBuf<double> d_out(expected.size(), stream_, -777.0);
        run(label, device_fn, args, d_out.data(), call);
        const std::vector<double> got = d_out.download();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            st_.check(got[i], expected[i], 1e-11, 1e-10, label);
        }
    }

    cudaStream_t stream_ = nullptr;
    const Norms* zero_norms_ = nullptr;
    std::vector<double> host_in_;
    DevBuf<double> device_in_;
    CallArgs<Norms> host_args_;
    CallArgs<Norms> device_args_;
    libaoint_test::Stats st_;
};

void test_one_body_blocks_device_zero_copy(cudaStream_t stream)
{
    using namespace libaoint;

    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);
    const BasisContext obs = make_basis(kObsShells, kObsAtoms);
    const BasisContext aux = make_basis(kAuxShells, kAuxAtoms);
    DeviceCheck<ShellBlockNorms> chk(obs.nbf(), aux.nbf(), nullptr, stream);

    const GaussianCharges charges{
        {6.0, {{0.0, 0.0, 0.0}}, 0.0},
        {4.0, {{0.8, -0.35, 0.4}}, 2.2},
        {-0.75, {{2.1, 1.3, -1.0}}, 1.5},
    };
    const std::array<double, 3> erfx_p{{0.50, 0.85, 0.25}};
    const std::array<double, 3> origin{{0.15, -0.25, 0.35}};

    const std::pair<Operator, const char*> ops[] = {
        {Operator::overlap, "overlap"},
        {Operator::kinetic, "kinetic"},
        {Operator::emultipole2, "emultipole2"},
        {Operator::erfx_nuclear, "erfx_nuclear"},
        {Operator::opVop, "opVop"},
    };
    for (const auto& [op, op_name] : ops) {
        for (int deriv = 0; deriv <= 2; ++deriv) {
            for (const BasisContext* ket : {&obs, &aux}) {
                Evaluator ev(obs, *ket, op, deriv, 0.0);
                if (op == Operator::erfx_nuclear) ev.set_params(std::make_tuple(erfx_p, charges));
                if (op == Operator::opVop) ev.set_params(charges);
                if (op == Operator::emultipole2) ev.set_params(origin);
                ev.prescale_by(1.15);
                const std::string tag = std::string(op_name) + " d" + std::to_string(deriv) +
                                        (ket == &obs ? "" : " dual") + " ";
                const std::size_t nsets = ev.nshellsets();

                chk.compare(
                    tag + "compute1e_block_device",
                    nsets * obs.shell_range_nbf(1, 4) * ket->shell_range_nbf(0, 3),
                    gpu::compute1e_block, gpu::compute1e_block_device, Screening::none,
                    [&](auto fn, const auto&, double* out) { fn(ev, 1, 4, 0, 3, out, gws); });
                if (deriv == 0) {
                    chk.compare(
                        tag + "compute_matrix_device", nsets * obs.nbf() * ket->nbf(),
                        gpu::compute_matrix, gpu::compute_matrix_device, Screening::none,
                        [&](auto fn, const auto&, double* out) { fn(ev, out, gws); });
                }
            }
        }
    }

    chk.report("Zero-Copy Device API: 1-Body Matrices & Blocks (d0..d2)");
}

template <typename Params>
void check_two_body_operator(
    DeviceCheck<libaoint::ShellBlockNorms>& chk,
    const libaoint::BasisContext& obs,
    const libaoint::BasisContext& aux,
    libaoint::Operator op,
    const Params& params,
    const std::string& op_name,
    libaoint::gpu::Workspace& gws)
{
    using namespace libaoint;

    const std::size_t nbf = obs.nbf(), naux = aux.nbf();
    const std::size_t mat = nbf * nbf;
    const std::size_t nc = 3u * static_cast<std::size_t>(obs.natoms());

    const bool definite = SchwarzBounds::supports_operator(op, params);
    // Several functions do not screen the operators outside the Coulomb family
    const bool coulomb_family = (op == Operator::coulomb || op == Operator::erfx_coulomb);
    const Screening screening = coulomb_family ? Screening::cutoff : Screening::none;
    const Screening density_screening =
        coulomb_family ? Screening::cutoff_and_norms : Screening::none;

    for (int deriv = 0; deriv <= 2; ++deriv) {
        Evaluator ev4(obs, op, deriv, 0.0, params);
        Evaluator ev2(aux, op, deriv, 0.0, params, BraKet::xs_xs);
        Evaluator ev_aux_bra(aux, obs, op, deriv, 0.0, params, BraKet::xs_xx);
        Evaluator ev_aux_ket(obs, aux, op, deriv, 0.0, params, BraKet::xx_xs);
        std::optional<SchwarzBounds> bounds;
        if (definite) bounds.emplace(obs, aux, op, deriv, params);
        for (Evaluator* ev : {&ev4, &ev2, &ev_aux_bra, &ev_aux_ket}) {
            ev->prescale_by(1.15);
            if (definite) ev->set_schwarz_bounds(&*bounds);
        }
        const std::string tag = op_name + " d" + std::to_string(deriv) + " ";

        chk.compare(
            tag + "compute2c_block_device",
            ev2.nshellsets() * aux.shell_range_nbf(1, 4) * aux.shell_range_nbf(0, 5),
            gpu::compute2c_block, gpu::compute2c_block_device, screening,
            [&](auto fn, const auto& a, double* out) { fn(ev2, 1, 4, 0, 5, out, gws, a.cutoff); });
        const std::size_t size_3c = ev_aux_bra.nshellsets() * aux.shell_range_nbf(2, 5) *
                                    obs.shell_range_nbf(0, 3) * obs.shell_range_nbf(1, 4);
        chk.compare(
            tag + "compute3c_block_device xs_xx", size_3c,
            gpu::compute3c_block, gpu::compute3c_block_device, screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev_aux_bra, 2, 5, 0, 3, 1, 4, out, gws, a.cutoff);
            });
        chk.compare(
            tag + "compute3c_block_device xx_xs", size_3c,
            gpu::compute3c_block, gpu::compute3c_block_device, screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev_aux_ket, 0, 3, 1, 4, 2, 5, out, gws, a.cutoff);
            });
        for (const auto& r : kRanges4c) {
            chk.compare(
                tag + "compute4c_block_device",
                ev4.nshellsets() * obs.shell_range_nbf(r[0], r[1]) *
                    obs.shell_range_nbf(r[2], r[3]) * obs.shell_range_nbf(r[4], r[5]) *
                    obs.shell_range_nbf(r[6], r[7]),
                gpu::compute4c_block, gpu::compute4c_block_device, screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(ev4, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], out, gws, a.cutoff);
                });
        }

        if (deriv == 1) {
            chk.compare(
                tag + "contract_2body_deriv1_device", nc,
                gpu::contract_2body_deriv1, gpu::contract_2body_deriv1_device, density_screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(ev4, a.D, out, gws, 0.9, -0.4, a.cutoff, a.dnorms);
                });
        }
        if (deriv == 2) {
            chk.compare(
                tag + "contract_2body_deriv2_device", nc * nc,
                gpu::contract_2body_deriv2, gpu::contract_2body_deriv2_device, density_screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(ev4, a.D, out, gws, 0.9, -0.4, a.cutoff, a.dnorms);
                });
        }
        if (deriv != 0) continue;

        const Evaluator ev2_dual(obs, aux, op, 0, 0.0, params, BraKet::xs_xs);
        chk.compare(
            tag + "compute_matrix_device xs_xs", nbf * naux,
            gpu::compute_matrix, gpu::compute_matrix_device, Screening::none,
            [&](auto fn, const auto&, double* out) { fn(ev2_dual, out, gws); });
        if (definite) {
            const std::size_t nsh = static_cast<std::size_t>(obs.nshells());
            chk.compare(
                tag + "compute_pair_schwarz_norms_device", nsh * (nsh + 1u) / 2u,
                gpu::compute_pair_schwarz_norms, gpu::compute_pair_schwarz_norms_device,
                Screening::none, [&](auto fn, const auto&, double* out) { fn(ev4, out, gws); });
            for (const Evaluator* ev : {&ev2, &ev_aux_bra, &ev_aux_ket}) {
                chk.compare(
                    tag + "compute_aux_schwarz_norms_device",
                    static_cast<std::size_t>(aux.nshells()),
                    gpu::compute_aux_schwarz_norms, gpu::compute_aux_schwarz_norms_device,
                    Screening::none, [&](auto fn, const auto&, double* out) { fn(*ev, out, gws); });
            }
        }

        // 4-centre contractions
        chk.compare(
            tag + "contract_fock_device J + K", 2u * mat,
            gpu::contract_fock, gpu::contract_fock_device, density_screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev4, a.D, out, out + mat, gws, a.cutoff, a.dnorms);
            });
        chk.compare(
            tag + "contract_fock_device J", mat,
            gpu::contract_fock, gpu::contract_fock_device, density_screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev4, a.D, out, nullptr, gws, a.cutoff, a.dnorms);
            });
        chk.compare(
            tag + "contract_fock_device K", mat,
            gpu::contract_fock, gpu::contract_fock_device, density_screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev4, a.D, nullptr, out, gws, a.cutoff, a.dnorms);
            });
        chk.compare(
            tag + "contract_fock_batch_device", 2u * kNdens * mat,
            gpu::contract_fock_batch, gpu::contract_fock_batch_device, density_screening,
            [&](auto fn, const auto& a, double* out) {
                fn(ev4, kNdens, a.D, out, out + kNdens * mat, gws, a.cutoff, a.dnorms);
            });
        chk.compare(
            tag + "contract_4c_half_transform_device", mat * kNmo[0] * kNmo[1],
            gpu::contract_4c_half_transform, gpu::contract_4c_half_transform_device,
            Screening::none, [&](auto fn, const auto& a, double* out) {
                fn(ev4, a.C[0], kNmo[0], a.C[1], kNmo[1], out, gws, a.cutoff);
            });
        chk.compare(
            tag + "contract_4c_mo_transform_device", kNmo[0] * kNmo[1] * kNmo[2] * kNmo[3],
            gpu::contract_4c_mo_transform, gpu::contract_4c_mo_transform_device,
            Screening::none, [&](auto fn, const auto& a, double* out) {
                fn(ev4, a.C[0], kNmo[0], a.C[1], kNmo[1], a.C[2], kNmo[2], a.C[3], kNmo[3], out,
                   gws, a.cutoff);
            });

        // 3-centre contractions
        for (const Evaluator* ev3 : {&ev_aux_bra, &ev_aux_ket}) {
            const std::string tag3 = tag + (ev3 == &ev_aux_bra ? "xs_xx " : "xx_xs ");
            chk.compare(
                tag3 + "contract_3c_to_aux_device", naux,
                gpu::contract_3c_to_aux, gpu::contract_3c_to_aux_device, density_screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.D, out, gws, a.cutoff, a.dnorms);
                });
            chk.compare(
                tag3 + "contract_3c_to_aux_batch_device", kNdens * naux,
                gpu::contract_3c_to_aux_batch, gpu::contract_3c_to_aux_batch_device,
                density_screening, [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, kNdens, a.D, out, gws, a.cutoff, a.dnorms);
                });
            chk.compare(
                tag3 + "contract_3c_from_aux_device", mat,
                gpu::contract_3c_from_aux, gpu::contract_3c_from_aux_device, screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.c_aux, out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_from_aux_batch_device", kNdens * mat,
                gpu::contract_3c_from_aux_batch, gpu::contract_3c_from_aux_batch_device, screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, kNdens, a.c_aux, out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_half_transform_device", naux * nbf * kNmo[0],
                gpu::contract_3c_half_transform, gpu::contract_3c_half_transform_device, screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.C[0], kNmo[0], out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_half_transform_device (2 MOs)", naux * nbf * kNmo[1],
                gpu::contract_3c_half_transform, gpu::contract_3c_half_transform_device,
                Screening::none, [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.C[1], kNmo[1], out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_mo_transform_device", naux * kNmo[0] * kNmo[1],
                gpu::contract_3c_mo_transform, gpu::contract_3c_mo_transform_device,
                Screening::none, [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.C[0], kNmo[0], a.C[1], kNmo[1], out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_ri_exchange_device", mat,
                gpu::contract_3c_ri_exchange, gpu::contract_3c_ri_exchange_device, screening,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.metric, a.C[0], kNmo[0], out, gws, a.cutoff);
                });
            chk.compare(
                tag3 + "contract_3c_ri_exchange_asymmetric_batch_device", kNdens * mat,
                gpu::contract_3c_ri_exchange_asymmetric_batch,
                gpu::contract_3c_ri_exchange_asymmetric_batch_device, Screening::none,
                [&](auto fn, const auto& a, double* out) {
                    fn(*ev3, a.metric, a.C[0], kNmo[0], kNdens, a.C_right, out, gws, a.cutoff);
                });
        }
    }
}

void test_two_body_device_zero_copy(cudaStream_t stream)
{
    using namespace libaoint;

    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);
    const BasisContext obs = make_basis(kObsShells, kObsAtoms);
    const BasisContext aux = make_basis(kAuxShells, kAuxAtoms);
    const std::vector<double> zero(obs.nbf() * obs.nbf(), 0.0);
    const ShellBlockNorms zero_norms = compute_shell_block_norms(obs, zero.data());
    DeviceCheck<ShellBlockNorms> chk(obs.nbf(), aux.nbf(), &zero_norms, stream);

    const std::array<double, 3> erfx_p{{0.45, 0.80, 0.25}};
    const ContractedGaussianGeminal gem{{1.15, 0.50}, {0.45, -0.20}};
    check_two_body_operator(
        chk, obs, aux, Operator::coulomb, default_parameters{}, "coulomb", gws);
    check_two_body_operator(chk, obs, aux, Operator::erfx_coulomb, erfx_p, "erfx_coulomb", gws);
    check_two_body_operator(chk, obs, aux, Operator::stg_x_coulomb, 0.65, "stg_x_coulomb", gws);
    check_two_body_operator(chk, obs, aux, Operator::cgtg, gem, "cgtg", gws);

    chk.report("Zero-Copy Device API: 2-Body Blocks, Fock, Density Fitting & MO Transforms");
}

// Owning handle of the C99 API.
template <typename T, void (*Destroy)(T*)>
struct CHandleDeleter {
    void operator()(T* p) const noexcept { Destroy(p); }
};
template <typename T, void (*Destroy)(T*)>
using CHandle = std::unique_ptr<T, CHandleDeleter<T, Destroy>>;

using CShell = CHandle<libaoint_shell_t, libaoint_shell_destroy>;
using CBasis = CHandle<libaoint_basis_t, libaoint_basis_destroy>;
using CSchwarz = CHandle<libaoint_schwarz_t, libaoint_schwarz_destroy>;
using CEvaluator = CHandle<libaoint_evaluator_t, libaoint_evaluator_destroy>;
using CNorms = CHandle<libaoint_shell_block_norms_t, libaoint_gpu_shell_block_norms_destroy>;
using CWorkspace = CHandle<libaoint_gpu_workspace_t, libaoint_gpu_workspace_destroy>;

CBasis make_c_basis(
    const std::vector<libaoint_test::ShellSpec>& specs,
    const std::vector<int>& atoms)
{
    std::vector<CShell> shells;
    std::vector<const libaoint_shell_t*> handles;
    for (const auto& s : specs) {
        shells.emplace_back(libaoint_shell_create(
            s.l, s.pure ? 1 : 0, s.alpha.size(), s.alpha.data(), s.coeff.data(), s.O.data(), 1));
        handles.push_back(shells.back().get());
    }
    return CBasis(libaoint_basis_create_from_shells(handles.size(), handles.data(), atoms.data()));
}

void test_blocks_and_two_body_c_api_device_zero_copy(cudaStream_t stream)
{
    const CWorkspace c_ws(
        libaoint_gpu_workspace_create_with_stream(0, stream, LIBAOINT_GPU_FALLBACK_ERROR));
    libaoint_gpu_workspace_t* ws = c_ws.get();
    const CBasis obs = make_c_basis(kObsShells, kObsAtoms);
    const CBasis aux = make_c_basis(kAuxShells, kAuxAtoms);
    const std::size_t nbf = libaoint_basis_nbf(obs.get()), naux = libaoint_basis_nbf(aux.get());
    const std::size_t mat = nbf * nbf;
    const std::size_t nc = 3u * static_cast<std::size_t>(libaoint_basis_natoms(obs.get()));
    const std::size_t nsh = static_cast<std::size_t>(libaoint_basis_nshells(obs.get()));
    const std::size_t naux_sh = static_cast<std::size_t>(libaoint_basis_nshells(aux.get()));
    const auto range_nbf = [](const CBasis& basis, int begin, int end) {
        std::size_t n = 0;
        libaoint_basis_shell_range_nbf(basis.get(), begin, end, &n);
        return n;
    };

    const std::vector<double> zero(mat, 0.0);
    const CNorms zero_norms(libaoint_gpu_shell_block_norms_create(obs.get(), zero.data()));
    DeviceCheck<libaoint_shell_block_norms_t> chk(nbf, naux, zero_norms.get(), stream);

    const CSchwarz bounds(libaoint_schwarz_create_erfx(
        obs.get(), aux.get(), 2, 0.45, 0.80, 0.25, LIBAOINT_CART_NORM_STANDARD));
    const auto make_ev = [&](const CBasis& bra, const CBasis& ket, int braket, int deriv) {
        CEvaluator ev(libaoint_evaluator_create(
            bra.get(), ket.get(), LIBAOINT_OP_ERFX_COULOMB, braket, deriv, 0.0));
        libaoint_evaluator_set_erfx(ev.get(), 0.45, 0.80, 0.25);
        libaoint_evaluator_set_schwarz_bounds(ev.get(), bounds.get());
        return ev;
    };
    const CEvaluator ev1(libaoint_evaluator_create(
        obs.get(), aux.get(), LIBAOINT_OP_EMULTIPOLE1, LIBAOINT_BRAKET_X_X, 0, 0.0));
    const CEvaluator ev2 = make_ev(aux, aux, LIBAOINT_BRAKET_XS_XS, 0);
    const CEvaluator ev3 = make_ev(aux, obs, LIBAOINT_BRAKET_XS_XX, 0);
    const CEvaluator ev4 = make_ev(obs, obs, LIBAOINT_BRAKET_XX_XX, 0);
    const CEvaluator ev4_d1 = make_ev(obs, obs, LIBAOINT_BRAKET_XX_XX, 1);
    const CEvaluator ev4_d2 = make_ev(obs, obs, LIBAOINT_BRAKET_XX_XX, 2);

    // 1. Matrices, blocks, and Schwarz norms
    chk.compare(
        "C99 compute_matrix_device", 4u * nbf * naux,
        libaoint_gpu_evaluator_compute_matrix, libaoint_gpu_evaluator_compute_matrix_device,
        Screening::none,
        [&](auto fn, const auto&, double* out) { return fn(ev1.get(), out, ws); });
    chk.compare(
        "C99 compute1e_block_device", 4u * range_nbf(obs, 1, 4) * range_nbf(aux, 0, 5),
        libaoint_gpu_evaluator_compute1e_block, libaoint_gpu_evaluator_compute1e_block_device,
        Screening::none,
        [&](auto fn, const auto&, double* out) { return fn(ev1.get(), 1, 4, 0, 5, out, ws); });
    chk.compare(
        "C99 compute2c_block_device", range_nbf(aux, 1, 4) * range_nbf(aux, 0, 5),
        libaoint_gpu_evaluator_compute2c_block, libaoint_gpu_evaluator_compute2c_block_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev2.get(), 1, 4, 0, 5, out, ws, a.cutoff);
        });
    chk.compare(
        "C99 compute3c_block_device",
        range_nbf(aux, 2, 5) * range_nbf(obs, 0, 3) * range_nbf(obs, 1, 4),
        libaoint_gpu_evaluator_compute3c_block, libaoint_gpu_evaluator_compute3c_block_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), 2, 5, 0, 3, 1, 4, out, ws, a.cutoff);
        });
    for (const auto& r : kRanges4c) {
        chk.compare(
            "C99 compute4c_block_device",
            range_nbf(obs, r[0], r[1]) * range_nbf(obs, r[2], r[3]) *
                range_nbf(obs, r[4], r[5]) * range_nbf(obs, r[6], r[7]),
            libaoint_gpu_evaluator_compute4c_block, libaoint_gpu_evaluator_compute4c_block_device,
            Screening::cutoff, [&](auto fn, const auto& a, double* out) {
                return fn(
                    ev4.get(), r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                    out, ws, a.cutoff);
            });
    }
    chk.compare(
        "C99 compute_pair_schwarz_norms_device", nsh * (nsh + 1u) / 2u,
        libaoint_gpu_compute_pair_schwarz_norms, libaoint_gpu_compute_pair_schwarz_norms_device,
        Screening::none,
        [&](auto fn, const auto&, double* out) { return fn(ev4.get(), out, ws); });
    chk.compare(
        "C99 compute_aux_schwarz_norms_device", naux_sh,
        libaoint_gpu_compute_aux_schwarz_norms, libaoint_gpu_compute_aux_schwarz_norms_device,
        Screening::none,
        [&](auto fn, const auto&, double* out) { return fn(ev3.get(), out, ws); });

    // 2. 4-centre contractions
    chk.compare(
        "C99 contract_fock_device", 2u * mat,
        libaoint_gpu_contract_fock, libaoint_gpu_contract_fock_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(ev4.get(), a.D, out, out + mat, ws, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_fock_batch_device", 2u * kNdens * mat,
        libaoint_gpu_contract_fock_batch, libaoint_gpu_contract_fock_batch_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(
                ev4.get(), kNdens, a.D, out, out + kNdens * mat, ws, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_2body_deriv1_device", nc,
        libaoint_gpu_contract_2body_deriv1, libaoint_gpu_contract_2body_deriv1_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(ev4_d1.get(), a.D, out, ws, 0.9, -0.4, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_2body_deriv2_device", nc * nc,
        libaoint_gpu_contract_2body_deriv2, libaoint_gpu_contract_2body_deriv2_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(ev4_d2.get(), a.D, out, ws, 0.9, -0.4, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_4c_half_transform_device", mat * kNmo[0] * kNmo[1],
        libaoint_gpu_contract_4c_half_transform, libaoint_gpu_contract_4c_half_transform_device,
        Screening::none, [&](auto fn, const auto& a, double* out) {
            return fn(ev4.get(), a.C[0], kNmo[0], a.C[1], kNmo[1], out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_4c_mo_transform_device", kNmo[0] * kNmo[1] * kNmo[2] * kNmo[3],
        libaoint_gpu_contract_4c_mo_transform, libaoint_gpu_contract_4c_mo_transform_device,
        Screening::none, [&](auto fn, const auto& a, double* out) {
            return fn(
                ev4.get(), a.C[0], kNmo[0], a.C[1], kNmo[1], a.C[2], kNmo[2], a.C[3], kNmo[3],
                out, ws, a.cutoff);
        });

    // 3. 3-centre contractions
    chk.compare(
        "C99 contract_3c_to_aux_device", naux,
        libaoint_gpu_contract_3c_to_aux, libaoint_gpu_contract_3c_to_aux_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), a.D, out, ws, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_3c_to_aux_batch_device", kNdens * naux,
        libaoint_gpu_contract_3c_to_aux_batch, libaoint_gpu_contract_3c_to_aux_batch_device,
        Screening::cutoff_and_norms, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), kNdens, a.D, out, ws, a.cutoff, a.dnorms);
        });
    chk.compare(
        "C99 contract_3c_from_aux_device", mat,
        libaoint_gpu_contract_3c_from_aux, libaoint_gpu_contract_3c_from_aux_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), a.c_aux, out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_3c_from_aux_batch_device", kNdens * mat,
        libaoint_gpu_contract_3c_from_aux_batch, libaoint_gpu_contract_3c_from_aux_batch_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), kNdens, a.c_aux, out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_3c_half_transform_device", naux * nbf * kNmo[0],
        libaoint_gpu_contract_3c_half_transform, libaoint_gpu_contract_3c_half_transform_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), a.C[0], kNmo[0], out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_3c_mo_transform_device", naux * kNmo[0] * kNmo[1],
        libaoint_gpu_contract_3c_mo_transform, libaoint_gpu_contract_3c_mo_transform_device,
        Screening::none, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), a.C[0], kNmo[0], a.C[1], kNmo[1], out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_3c_ri_exchange_device", mat,
        libaoint_gpu_contract_3c_ri_exchange, libaoint_gpu_contract_3c_ri_exchange_device,
        Screening::cutoff, [&](auto fn, const auto& a, double* out) {
            return fn(ev3.get(), a.metric, a.C[0], kNmo[0], out, ws, a.cutoff);
        });
    chk.compare(
        "C99 contract_3c_ri_exchange_asymmetric_batch_device", kNdens * mat,
        libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch,
        libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device, Screening::none,
        [&](auto fn, const auto& a, double* out) {
            return fn(
                ev3.get(), a.metric, a.C[0], kNmo[0], kNdens, a.C_right, out, ws, a.cutoff);
        });

    chk.report("Zero-Copy Device API: Matrices, Blocks & 2-Body Functions (C99)");
}

void test_security_nan_propagation_device(cudaStream_t stream)
{
    using namespace libaoint;
    libaoint_test::Stats st;
    gpu::Workspace gws = gpu::Workspace::from_cuda_stream(0, stream, gpu::FallbackPolicy::error);

    const std::vector<Shell> sh{
        Shell{{1.5}, {{0, false, {1.0}}}, {0.0, 0.0, 0.0}},
        Shell{{0.9}, {{1, false, {1.0}}}, {0.7, -0.3, 0.4}},
    };
    const BasisContext ctx(sh, std::vector<int>{0, 1});
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat = nbf * nbf;

    std::vector<double> D_nan(mat, 0.0);
    D_nan[0] = std::numeric_limits<double>::quiet_NaN();
    DevBuf<double> d_D(mat, stream);
    d_D.upload(D_nan);

    // [H-5] 4c contract_fock_device must propagate NaN through device L1 screening
    {
        Evaluator ev(ctx, Operator::coulomb, 0, 1e-12);
        DevBuf<double> d_J(mat, stream, 0.0), d_K(mat, stream, 0.0);
        gpu::contract_fock_device(ev, d_D.data(), d_J.data(), d_K.data(), gws, 1e-10, nullptr);
        const auto h_J = d_J.download();
        const auto h_K = d_K.download();
        bool j_has_nan = false, k_has_nan = false;
        for (double v : h_J) {
            if (std::isnan(v)) j_has_nan = true;
        }
        for (double v : h_K) {
            if (std::isnan(v)) k_has_nan = true;
        }
        st.check(j_has_nan ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                 "[H-5] contract_fock_device propagates NaN in J under screening");
        st.check(k_has_nan ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                 "[H-5] contract_fock_device propagates NaN in K under screening");
    }

    // [H-5] 3c contract_3c_to_aux_device must propagate NaN through device L1 screening
    {
        Evaluator ev3(ctx, ctx, Operator::coulomb, 0, 1e-12, default_parameters{}, BraKet::xs_xx);
        DevBuf<double> d_v(nbf, stream, 0.0);
        gpu::contract_3c_to_aux_device(ev3, d_D.data(), d_v.data(), gws, 1e-10, nullptr);
        const auto h_v = d_v.download();
        bool v_has_nan = false;
        for (double v : h_v) {
            if (std::isnan(v)) v_has_nan = true;
        }
        st.check(v_has_nan ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                 "[H-5] contract_3c_to_aux_device propagates NaN under screening");
    }

    // [H-5] The gradient and Hessian kernels must not skip the quartets with a NaN weight.
    // Shells s, p, and d with and without the `E_tilde` cache reach all of these kernels.
    for (std::size_t limit : {gpu::Workspace::default_e_tilde_cache_limit_bytes, std::size_t{0}}) {
        gws.set_e_tilde_cache_limit_bytes(limit);
        for (int l : {0, 1, 2}) {
            const BasisContext ctx_l(
                std::vector<Shell>{
                    Shell{{1.5}, {{l, l > 1, {1.0}}}, {0.0, 0.0, 0.0}},
                    Shell{{0.9}, {{l, l > 1, {1.0}}}, {0.7, -0.3, 0.4}},
                },
                std::vector<int>{0, 1});
            std::vector<double> D_l(ctx_l.nbf() * ctx_l.nbf(), 0.1);
            D_l[0] = std::numeric_limits<double>::quiet_NaN();
            DevBuf<double> d_D_l(D_l.size(), stream);
            d_D_l.upload(D_l);
            for (int deriv : {1, 2}) {
                Evaluator ev(ctx_l, Operator::coulomb, deriv, 0.0);
                DevBuf<double> d_out(deriv == 1 ? 6u : 36u, stream, 0.0);
                const auto contract = (deriv == 1) ? gpu::contract_2body_deriv1_device
                                                   : gpu::contract_2body_deriv2_device;
                contract(ev, d_D_l.data(), d_out.data(), gws, 1.0, 0.5, 1e-10, nullptr);
                const auto got = d_out.download();
                const bool all_nan =
                    std::all_of(got.begin(), got.end(), [](double v) { return std::isnan(v); });
                st.check(all_nan ? 1.0 : 0.0, 1.0, 0.0, 0.0,
                         "[H-5] contract_2body_deriv" + std::to_string(deriv) +
                             "_device propagates NaN, l = " + std::to_string(l) +
                             (limit == 0 ? " without E_tilde" : ""));
            }
        }
    }
    gws.set_e_tilde_cache_limit_bytes(gpu::Workspace::default_e_tilde_cache_limit_bytes);

    st.report("Zero-Copy Device API: Security NaN-Propagation Regressions ([H-5])");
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

    cudaStream_t stream = nullptr;
    cuda_check(cudaSetDevice(0), "cudaSetDevice(0)");
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    try {
        test_grid_potential_device_zero_copy(stream);
        test_one_body_deriv_device_zero_copy(stream);
        test_fock_deriv1_vjp_device_zero_copy(stream);
        test_one_body_blocks_device_zero_copy(stream);
        test_two_body_device_zero_copy(stream);
        test_blocks_and_two_body_c_api_device_zero_copy(stream);
        test_security_nan_propagation_device(stream);
    } catch (const std::exception& e) {
        std::printf("test_gpu_device: FAILED with an exception: %s\n", e.what());
        cudaStreamDestroy(stream);
        libaoint::finalize();
        return 1;
    }

    cuda_check(cudaStreamSynchronize(stream), "final cudaStreamSynchronize");
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    libaoint::finalize();

    if (g_failed == 0) {
        std::printf("test_gpu_device: ALL PASSED\n");
        return 0;
    }
    std::printf("test_gpu_device: %d FAILED\n", g_failed);
    return 1;
}
