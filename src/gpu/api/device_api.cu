// SPDX-License-Identifier: Apache-2.0
//
// Zero-copy device-resident pointer API (`libaoint::gpu::*_device`) across all
// 22 one- and two-body `libaoint::Operator`s, GPU Cauchy-Schwarz diagonal
// self-bounds, and 1-electron / grid potential contractions.

#include "libaoint/gpu/device_api.h"

#include "core/driver_common.hpp"
#include "df/df_drivers.hpp"
#include "eri4c/eri4c_drivers.hpp"
#include "general_2body/schwarz_drivers.hpp"
#include "grid/grid_drivers.hpp"
#include "one_body/one_body_drivers.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace libaoint::gpu {

// ---------------------------------------------------------------------------
// 1. Device-resident whole-matrix & shell-slice block evaluation
// ---------------------------------------------------------------------------

void compute_matrix_device(
    const Evaluator& ev,
    double* d_out,
    Workspace& ws)
{
    const char* const kCaller = "libaoint::gpu::compute_matrix_device";
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    const BraKet bk = ev.braket();
    if (bk != BraKet::x_x && bk != BraKet::xs_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::x_x or BraKet::xs_xs");
    }
    const std::size_t total_elems = detail::checked_mul_size(
        ev.nshellsets(),
        detail::checked_mul_size(ev.bra_basis().nbf(), ev.ket_basis().nbf(), kCaller),
        kCaller);
    if (total_elems > 0 && d_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null d_out buffer");
    }

    if (bk == BraKet::x_x) {
        detail::compute_one_body_block_gpu(
            ev,
            0, ev.bra_basis().nshells(),
            0, ev.ket_basis().nshells(),
            d_out,
            /*compact_only=*/false,
            /*out_is_device=*/true,
            ws,
            kCaller);
        return;
    }

    detail::rys_or_general_compute2c_block_gpu(
        ev,
        0, ev.bra_basis().nshells(),
        0, ev.ket_basis().nshells(),
        d_out,
        /*out_is_device=*/true,
        ws,
        /*cutoff=*/-1.0);
}

void compute1e_block_device(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    Workspace& ws)
{
    detail::compute_one_body_block_gpu(
        ev,
        bra_sh_begin, bra_sh_end,
        ket_sh_begin, ket_sh_end,
        d_out,
        /*compact_only=*/false,
        /*out_is_device=*/true,
        ws,
        "libaoint::gpu::compute1e_block_device");
}

void compute2c_block_device(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute2c_block_gpu(
        ev,
        bra_sh_begin, bra_sh_end,
        ket_sh_begin, ket_sh_end,
        d_out,
        /*out_is_device=*/true,
        ws,
        cutoff);
}

void compute3c_block_device(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* d_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute3c_block_gpu(
        ev,
        s1_begin, s1_end,
        s2_begin, s2_end,
        s3_begin, s3_end,
        d_out,
        /*out_is_device=*/true,
        ws,
        cutoff);
}

void compute4c_block_device(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* d_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute4c_block_gpu(
        ev,
        s1_begin, s1_end,
        s2_begin, s2_end,
        s3_begin, s3_end,
        s4_begin, s4_end,
        d_out,
        /*out_is_device=*/true,
        ws,
        cutoff);
}

// ---------------------------------------------------------------------------
// 2. Device-resident 4-centre Fock & nuclear derivative contractions
// ---------------------------------------------------------------------------

void contract_fock_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_J_out,
    double* d_K_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    detail::rys_or_general_contract_fock_batch_range_gpu(
        ev,
        0u, npairs,
        /*ndens=*/1u,
        d_D, d_J_out, d_K_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_device");
}

void contract_fock_batch_device(
    const Evaluator& ev,
    std::size_t ndens,
    const double* d_D_batch,
    double* d_J_batch_out,
    double* d_K_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    detail::rys_or_general_contract_fock_batch_range_gpu(
        ev,
        0u, npairs,
        ndens,
        d_D_batch, d_J_batch_out, d_K_batch_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_batch_device");
}

void contract_2body_deriv1_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    detail::rys_or_general_contract_2body_deriv1_uhf_range_gpu(
        ev,
        0u, npairs,
        d_D, /*Db_or_d_Db=*/nullptr,
        d_grad_out,
        /*io_is_device=*/true,
        ws, j_scale, k_scale, cutoff,
        dnorms, /*dnorms_beta=*/nullptr,
        "libaoint::gpu::contract_2body_deriv1_device");
}

void contract_2body_deriv2_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    detail::rys_or_general_contract_2body_deriv2_uhf_range_gpu(
        ev,
        0u, npairs,
        d_D, /*Db_or_d_Db=*/nullptr,
        d_hess_out,
        /*io_is_device=*/true,
        ws, j_scale, k_scale, cutoff,
        dnorms, /*dnorms_beta=*/nullptr,
        "libaoint::gpu::contract_2body_deriv2_device");
}

void contract_fock_deriv1_vjp_device(
    const Evaluator& ev,
    const double* d_D,
    const double* d_v_coords,
    double* d_J_vjp_out,
    double* d_K_vjp_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        /*ndens=*/1u,
        d_D, d_v_coords,
        d_J_vjp_out, d_K_vjp_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_deriv1_vjp_device");
}

void contract_fock_deriv1_vjp_batch_device(
    const Evaluator& ev,
    std::size_t ndens,
    const double* d_D_batch,
    const double* d_v_coords_batch,
    double* d_J_vjp_batch_out,
    double* d_K_vjp_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        ndens,
        d_D_batch, d_v_coords_batch,
        d_J_vjp_batch_out, d_K_vjp_batch_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_deriv1_vjp_batch_device");
}

// ---------------------------------------------------------------------------
// 3. Device-resident 3-centre DF contractions, MO transforms & RI-K
// ---------------------------------------------------------------------------

void contract_3c_to_aux_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_v_aux_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev,
        /*ndens=*/1u,
        d_D, d_v_aux_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms,
        "libaoint::gpu::contract_3c_to_aux_device");
}

void contract_3c_to_aux_batch_device(
    const Evaluator& ev,
    std::size_t ndens,
    const double* d_D_batch,
    double* d_v_aux_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev,
        ndens,
        d_D_batch, d_v_aux_batch_out,
        /*io_is_device=*/true,
        ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_3c_to_aux_batch_device");
}

void contract_3c_from_aux_device(
    const Evaluator& ev,
    const double* d_c_aux,
    double* d_J_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev,
        /*nvecs=*/1u,
        d_c_aux, d_J_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_from_aux_device");
}

void contract_3c_from_aux_batch_device(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* d_c_aux_batch,
    double* d_J_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev,
        nvecs,
        d_c_aux_batch, d_J_batch_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_from_aux_batch_device");
}

void contract_3c_half_transform_device(
    const Evaluator& ev,
    const double* d_C_mo,
    std::size_t nmo,
    double* d_B_out,
    Workspace& ws,
    double cutoff)
{
    const int naux_sh = detail::aux_nshells_for_3c(ev);
    detail::rys_or_general_contract_3c_half_transform_aux_range_gpu(
        ev,
        0, naux_sh,
        d_C_mo, nmo,
        d_B_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_half_transform_device");
}

void contract_3c_mo_transform_device(
    const Evaluator& ev,
    const double* d_C_bra_mo,
    std::size_t nmo_bra,
    const double* d_C_ket_mo,
    std::size_t nmo_ket,
    double* d_B_mo_out,
    Workspace& ws,
    double cutoff)
{
    const int naux_sh = detail::aux_nshells_for_3c(ev);
    detail::rys_or_general_contract_3c_mo_transform_aux_range_gpu(
        ev,
        0, naux_sh,
        d_C_bra_mo, nmo_bra,
        d_C_ket_mo, nmo_ket,
        d_B_mo_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_mo_transform_device");
}

void contract_3c_ri_exchange_device(
    const Evaluator& ev,
    const double* d_metric_inv_aux,
    const double* d_C_mo,
    std::size_t nmo,
    double* d_K_out,
    Workspace& ws,
    double cutoff)
{
    const double* const c_sets[1] = {d_C_mo};
    const std::size_t nmo_sets[1] = {nmo};
    detail::rys_or_general_contract_3c_ri_exchange_batch_gpu(
        ev,
        d_metric_inv_aux,
        /*nsets=*/1u,
        c_sets,
        nmo_sets,
        d_K_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_ri_exchange_device");
}

void contract_3c_ri_exchange_asymmetric_batch_device(
    const Evaluator& ev,
    const double* d_metric_inv_aux,
    const double* d_C_left_mo,
    std::size_t nmo,
    std::size_t nvecs,
    const double* d_C_right_batch,
    double* d_K_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
        ev,
        d_metric_inv_aux,
        d_C_left_mo,
        nmo,
        nvecs,
        d_C_right_batch,
        d_K_batch_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch_device");
}

// ---------------------------------------------------------------------------
// 4. Device-resident 4-centre 2-index & 4-index AO -> MO transforms
// ---------------------------------------------------------------------------

void contract_4c_half_transform_device(
    const Evaluator& ev,
    const double* d_C_ket1_mo,
    std::size_t nmo_ket1,
    const double* d_C_ket2_mo,
    std::size_t nmo_ket2,
    double* d_half_out,
    Workspace& ws,
    double cutoff)
{
    const int nsh =
        (ev.braket() == BraKet::xx_xx) ? ev.bra_basis().nshells() : 0;
    detail::rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
        ev,
        0, nsh,
        d_C_ket1_mo, nmo_ket1,
        d_C_ket2_mo, nmo_ket2,
        d_half_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_4c_half_transform_device");
}

void contract_4c_mo_transform_device(
    const Evaluator& ev,
    const double* d_C1_mo,
    std::size_t nmo_1,
    const double* d_C2_mo,
    std::size_t nmo_2,
    const double* d_C3_mo,
    std::size_t nmo_3,
    const double* d_C4_mo,
    std::size_t nmo_4,
    double* d_eri_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
        ev,
        0u, nmo_1,
        d_C1_mo, nmo_1,
        d_C2_mo, nmo_2,
        d_C3_mo, nmo_3,
        d_C4_mo, nmo_4,
        d_eri_mo_out,
        /*io_is_device=*/true,
        ws, cutoff,
        "libaoint::gpu::contract_4c_mo_transform_device");
}

// ---------------------------------------------------------------------------
// 5. Device-resident GPU Cauchy-Schwarz diagonal self-bounds
// ---------------------------------------------------------------------------

void compute_pair_schwarz_norms_device(
    const Evaluator& ev,
    double* d_pair_norms_out,
    Workspace& ws)
{
    detail::run_pair_schwarz_norms_gpu(
        ev, d_pair_norms_out, /*out_is_device=*/true, ws,
        "libaoint::gpu::compute_pair_schwarz_norms_device");
}

void compute_aux_schwarz_norms_device(
    const Evaluator& ev,
    double* d_aux_norms_out,
    Workspace& ws)
{
    detail::run_aux_schwarz_norms_gpu(
        ev, d_aux_norms_out, /*out_is_device=*/true, ws,
        "libaoint::gpu::compute_aux_schwarz_norms_device");
}

// ---------------------------------------------------------------------------
// 6. Device-resident 1-electron nuclear derivative contractions & AO matrices
// ---------------------------------------------------------------------------

void contract_1body_deriv1_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_grad_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_gpu(
        1, /*io_is_device=*/true, "libaoint::gpu::contract_1body_deriv1_device",
        ev, d_D, d_grad_out, ws, charge_atoms);
}

void contract_1body_deriv2_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_hess_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_gpu(
        2, /*io_is_device=*/true, "libaoint::gpu::contract_1body_deriv2_device",
        ev, d_D, d_hess_out, ws, charge_atoms);
}

void compute_1body_deriv1_matrices_device(
    const Evaluator& ev,
    double* d_deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    detail::compute_1body_deriv1_matrices_coord_range_gpu(
        ev, 0u, ncoords, d_deriv_matrices_out, /*out_is_device=*/true, ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices_device");
}

void compute_1body_deriv1_matrices_coord_range_device(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* d_deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::compute_1body_deriv1_matrices_coord_range_gpu(
        ev, coord_begin, coord_end, d_deriv_matrices_out, /*out_is_device=*/true,
        ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices_coord_range_device");
}

// ---------------------------------------------------------------------------
// 7. Device-resident arbitrary-grid electrostatic potential contractions
// ---------------------------------------------------------------------------

void contract_grid_potential_to_grids_device(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_D,
    const double* d_grids_xyz,
    std::size_t ngrids,
    double* d_out,
    Workspace& ws)
{
    detail::contract_grid_potential_to_grids_gpu(
        eng, ctx, d_D, d_grids_xyz, ngrids, d_out, /*io_is_device=*/true, ws,
        "libaoint::gpu::contract_grid_potential_to_grids_device");
}

void contract_grid_potential_from_grids_device(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_grids_xyz,
    const double* d_weights,
    std::size_t ngrids,
    double* d_V_out,
    Workspace& ws)
{
    detail::contract_grid_potential_from_grids_gpu(
        eng, ctx, d_grids_xyz, d_weights, ngrids, d_V_out, /*io_is_device=*/true, ws,
        "libaoint::gpu::contract_grid_potential_from_grids_device");
}

void contract_grid_potential_deriv1_device(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_D,
    const double* d_grids_xyz,
    const double* d_weights,
    std::size_t ngrids,
    double* d_grad_atoms_out,
    double* d_grad_grids_out,
    Workspace& ws)
{
    detail::contract_grid_potential_deriv1_gpu(
        eng, ctx, d_D, d_grids_xyz, d_weights, ngrids,
        d_grad_atoms_out, d_grad_grids_out, /*io_is_device=*/true, ws,
        "libaoint::gpu::contract_grid_potential_deriv1_device");
}

void contract_grid_potential_deriv2_device(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_D,
    const double* d_grids_xyz,
    const double* d_weights,
    std::size_t ngrids,
    double* d_hess_atoms_out,
    double* d_hess_grids_diag_out,
    Workspace& ws,
    double* d_hess_atom_grid_out)
{
    detail::contract_grid_potential_deriv2_gpu(
        eng, ctx, d_D, d_grids_xyz, d_weights, ngrids,
        d_hess_atoms_out, d_hess_grids_diag_out, d_hess_atom_grid_out,
        /*io_is_device=*/true, ws,
        "libaoint::gpu::contract_grid_potential_deriv2_device");
}

}  // namespace libaoint::gpu
