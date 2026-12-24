// SPDX-License-Identifier: Apache-2.0
//
// Shared host-side orchestration helpers for 4-centre 2-body nuclear energy
// derivative drivers (`deriv1.cu`, `deriv2.cu`, and `general_2body_4c_fock_deriv.cu`):
//   - `validate_deriv4c_energy_args`: shared argument, range, buffer-overlap,
//     and host-finiteness validation for 1st/2nd energy derivatives.
//   - `Deriv4cEnergyInputs`: `GpuScratchScope`-backed RHF/UHF density upload,
//     symmetry flag detection, and shell-block L1 norm setup.

#pragma once

#include "core/cuda_common.cuh"
#include "core/driver_common.hpp"
#include "core/gpu_matrix_ops.hpp"
#include "core/workspace_gpu.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace libaoint::gpu::detail {

struct Deriv4cValidatedMeta {
    bool is_uhf = false;
    int natoms = 0;
    std::size_t nbf = 0;
    std::size_t mat_elems = 0;
    std::size_t out_elems = 0;
};

inline Deriv4cValidatedMeta validate_deriv4c_energy_args(
    int expected_deriv_order,
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    const double* out_or_d_out,
    bool io_is_device,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta,
    const char* out_name,
    const char* caller)
{
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != expected_deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == " +
            std::to_string(expected_deriv_order));
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            std::string(caller) + ": j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            std::string(caller) + ": bra pair range exceeds [0, num_bra_pairs()]");
    }

    Deriv4cValidatedMeta meta{};
    meta.is_uhf = (Db_or_d_Db != nullptr);
    meta.natoms = basis.natoms();
    meta.nbf = basis.nbf();
    meta.mat_elems = checked_mul_size(meta.nbf, meta.nbf, caller);
    if (meta.is_uhf) (void)checked_mul_size(2u, meta.mat_elems, caller);
    if (dnorms_alpha != nullptr) validate_shell_block_norms(*dnorms_alpha, basis, caller);
    if (dnorms_beta != nullptr) validate_shell_block_norms(*dnorms_beta, basis, caller);

    if (meta.natoms > 0) {
        const std::size_t ncoord_tot =
            checked_mul_size(3u, static_cast<std::size_t>(meta.natoms), caller);
        meta.out_elems = (expected_deriv_order == 1)
            ? ncoord_tot
            : checked_mul_size(ncoord_tot, ncoord_tot, caller);
        if (out_or_d_out == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + ": null " + out_name + " buffer");
        }
        if (meta.nbf > 0) {
            if (Da_or_d_Da == nullptr) {
                throw std::invalid_argument(std::string(caller) + ": null density matrix");
            }
            if (buffers_overlap(Da_or_d_Da, meta.mat_elems, out_or_d_out, meta.out_elems) ||
                (meta.is_uhf &&
                 buffers_overlap(Db_or_d_Db, meta.mat_elems, out_or_d_out, meta.out_elems))) {
                throw std::invalid_argument(
                    std::string(caller) + ": density and " + out_name +
                    " buffers must not overlap");
            }
            if (!io_is_device) {
                validate_host_finite(Da_or_d_Da, meta.mat_elems, "D_alpha", caller);
                if (meta.is_uhf && Db_or_d_Db != Da_or_d_Da) {
                    validate_host_finite(Db_or_d_Db, meta.mat_elems, "D_beta", caller);
                }
            }
        }
    }
    return meta;
}

struct Deriv4cEnergyInputs {
    const double* d_Da = nullptr;
    const double* d_Db = nullptr;
    const std::uint8_t* d_sym_flags = nullptr;
    bool host_da_sym = true;
    bool host_db_sym = true;
    const double* d_pair_max = nullptr;
    const double* d_row_max = nullptr;
    const double* d_global_l1 = nullptr;
    double host_global_l1 = 0.0;
};

// Prepares RHF/UHF density matrices, symmetry flags, and shell-block L1 norms
// on device inside `scope`. Returns `false` if the density is identically zero
// and the caller may exit early.
inline bool prepare_deriv4c_energy_inputs(
    const BasisContext& basis,
    const DeviceBasisCache& bcache,
    std::size_t nbf,
    std::size_t mat_elems,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    bool io_is_device,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta,
    const char* caller,
    GpuScratchScope& scope,
    Deriv4cEnergyInputs& out)
{
    const bool is_uhf = (Db_or_d_Db != nullptr);
    cudaStream_t stream = scope.stream();

    if (!io_is_device) {
        out.host_da_sym = is_exact_symmetric_host_matrix(Da_or_d_Da, nbf);
        out.host_db_sym = !is_uhf
            ? true
            : ((Db_or_d_Db == Da_or_d_Da)
                   ? out.host_da_sym
                   : is_exact_symmetric_host_matrix(Db_or_d_Db, nbf));

        ShellBlockNorms local_dn_a, local_dn_b, combined_dn;
        const ShellBlockNorms* dn_ptr = nullptr;
        if (!is_uhf) {
            dn_ptr = (dnorms_alpha != nullptr)
                ? dnorms_alpha
                : &(local_dn_a = compute_shell_block_norms(basis, Da_or_d_Da));
        } else {
            const ShellBlockNorms& dn_a = (dnorms_alpha != nullptr)
                ? *dnorms_alpha
                : (local_dn_a = compute_shell_block_norms(basis, Da_or_d_Da));
            const ShellBlockNorms& dn_b = (dnorms_beta != nullptr)
                ? *dnorms_beta
                : ((Db_or_d_Db == Da_or_d_Da)
                       ? dn_a
                       : (local_dn_b = compute_shell_block_norms(basis, Db_or_d_Db)));
            combined_dn = combine_uhf_shell_block_norms(basis, dn_a, dn_b, caller);
            dn_ptr = &combined_dn;
        }
        out.host_global_l1 = dn_ptr->global_l1_max;
        if (!(out.host_global_l1 > 0.0)) return false;

        if (!is_uhf) {
            out.d_Da = scope.upload(Da_or_d_Da, mat_elems);
            out.d_Db = nullptr;
        } else {
            double* d_buf = scope.alloc<double>(2u * mat_elems);
            scope.copy_h2d(d_buf, Da_or_d_Da, mat_elems);
            scope.copy_h2d(d_buf + mat_elems, Db_or_d_Db, mat_elems);
            out.d_Da = d_buf;
            out.d_Db = d_buf + mat_elems;
        }
        out.d_pair_max = scope.upload(dn_ptr->pair_l1.data(), dn_ptr->pair_l1.size());
        out.d_row_max = scope.upload(dn_ptr->row_l1_max.data(), dn_ptr->row_l1_max.size());
        out.d_sym_flags = nullptr;
        out.d_global_l1 = nullptr;
        return true;
    }

    out.d_Da = Da_or_d_Da;
    out.d_Db = Db_or_d_Db;
    std::uint8_t* d_sym = scope.alloc<std::uint8_t>(is_uhf ? 2u : 1u);
    launch_detect_device_sym_flags(1u, nbf, out.d_Da, d_sym, stream);
    if (is_uhf) {
        launch_detect_device_sym_flags(1u, nbf, out.d_Db, d_sym + 1, stream);
    }
    out.d_sym_flags = d_sym;

    if (!is_uhf && dnorms_alpha != nullptr) {
        out.host_global_l1 = dnorms_alpha->global_l1_max;
        if (!(out.host_global_l1 > 0.0)) return false;
        out.d_pair_max = scope.upload(dnorms_alpha->pair_l1.data(), dnorms_alpha->pair_l1.size());
        out.d_row_max = scope.upload(dnorms_alpha->row_l1_max.data(), dnorms_alpha->row_l1_max.size());
        out.d_global_l1 = nullptr;
    } else if (is_uhf && dnorms_alpha != nullptr && dnorms_beta != nullptr) {
        const ShellBlockNorms combined =
            combine_uhf_shell_block_norms(basis, *dnorms_alpha, *dnorms_beta, caller);
        out.host_global_l1 = combined.global_l1_max;
        if (!(out.host_global_l1 > 0.0)) return false;
        out.d_pair_max = scope.upload(combined.pair_l1.data(), combined.pair_l1.size());
        out.d_row_max = scope.upload(combined.row_l1_max.data(), combined.row_l1_max.size());
        out.d_global_l1 = nullptr;
    } else {
        const int nsh = bcache.nshells;
        const std::size_t nsh2 =
            static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
        double* d_pm = scope.alloc<double>(nsh2);
        double* d_rm = scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
        out.d_pair_max = d_pm;
        out.d_row_max = d_rm;
        out.d_global_l1 = d_rm + nsh;
        launch_compute_device_shell_l1_norms(
            nsh, nbf, 1u, bcache.d_shells.data(),
            out.d_Da, out.d_Db,
            d_pm, d_rm, d_rm + nsh,
            stream);
    }
    return true;
}

}  // namespace libaoint::gpu::detail
