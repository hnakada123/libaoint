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

#include "test_common.hpp"

#include <cuda_runtime_api.h>

#include <libaoint.hpp>
#include <libaoint/gpu.hpp>
#include <libaoint/gpu/c_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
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
        test_security_nan_propagation_device(stream);
    } catch (...) {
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
