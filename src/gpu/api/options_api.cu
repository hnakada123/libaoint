// SPDX-License-Identifier: Apache-2.0
//
// Unified Options / Descriptor v2 GPU contraction API (`*_ex`,
// `contract_2body_deriv`, `contract_2body_deriv_uhf`), dispatching host and
// zero-copy device-resident pointers, full and subrange domains, and single /
// batched density or MO contraction workloads.

#include "libaoint/gpu/options.h"

#include "df/df_drivers.hpp"
#include "eri4c/eri4c_drivers.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace libaoint::gpu {

namespace {

inline bool parse_memory_space_is_device(MemorySpace ms, const char* caller)
{
    if (ms == MemorySpace::host) return false;
    if (ms == MemorySpace::device) return true;
    throw std::invalid_argument(
        std::string(caller) + ": invalid MemorySpace code");
}

}  // namespace

void contract_fock_ex(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    const FockOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_fock_ex";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    const std::size_t p_begin =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.begin : 0u;
    const std::size_t p_end =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.end : npairs;

    detail::rys_or_general_contract_fock_batch_range_gpu(
        ev,
        p_begin, p_end,
        opts.ndens,
        D, J, K,
        io_is_device,
        ws, opts.cutoff, opts.dnorms,
        kCaller);
}

void contract_2body_deriv(
    const Evaluator& ev,
    const double* D,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_2body_deriv";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    const std::size_t p_begin =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.begin : 0u;
    const std::size_t p_end =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.end : npairs;

    if (ev.deriv_order() == 1) {
        detail::rys_or_general_contract_2body_deriv1_uhf_range_gpu(
            ev,
            p_begin, p_end,
            D, /*Db_or_d_Db=*/nullptr,
            deriv_out,
            io_is_device,
            ws, opts.j_scale, opts.k_scale, opts.cutoff,
            opts.dnorms, /*dnorms_beta=*/nullptr,
            kCaller);
        return;
    }
    if (ev.deriv_order() == 2) {
        detail::rys_or_general_contract_2body_deriv2_uhf_range_gpu(
            ev,
            p_begin, p_end,
            D, /*Db_or_d_Db=*/nullptr,
            deriv_out,
            io_is_device,
            ws, opts.j_scale, opts.k_scale, opts.cutoff,
            opts.dnorms, /*dnorms_beta=*/nullptr,
            kCaller);
        return;
    }
    throw std::logic_error(
        std::string(kCaller) + ": requires deriv_order == 1 or 2");
}

void contract_2body_deriv_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_2body_deriv_uhf";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    if (ev.bra_basis().natoms() > 0 && ev.bra_basis().nbf() > 0 && D_beta == nullptr) {
        throw std::invalid_argument(
            std::string(kCaller) + ": null spin density matrix");
    }
    const std::size_t npairs = detail::obs_canonical_npairs_for_4c(ev);
    const std::size_t p_begin =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.begin : 0u;
    const std::size_t p_end =
        opts.bra_pair_range.is_subrange ? opts.bra_pair_range.end : npairs;

    if (ev.deriv_order() == 1) {
        detail::rys_or_general_contract_2body_deriv1_uhf_range_gpu(
            ev,
            p_begin, p_end,
            D_alpha, D_beta,
            deriv_out,
            io_is_device,
            ws, opts.j_scale, opts.k_scale, opts.cutoff,
            opts.dnorms, opts.dnorms_beta,
            kCaller);
        return;
    }
    if (ev.deriv_order() == 2) {
        detail::rys_or_general_contract_2body_deriv2_uhf_range_gpu(
            ev,
            p_begin, p_end,
            D_alpha, D_beta,
            deriv_out,
            io_is_device,
            ws, opts.j_scale, opts.k_scale, opts.cutoff,
            opts.dnorms, opts.dnorms_beta,
            kCaller);
        return;
    }
    throw std::logic_error(
        std::string(kCaller) + ": requires deriv_order == 1 or 2");
}

void contract_3c_to_aux_ex(
    const Evaluator& ev,
    const double* D,
    double* v_aux_out,
    Workspace& ws,
    const DfAuxOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_to_aux_ex";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev,
        opts.nvecs,
        D, v_aux_out,
        io_is_device,
        ws, opts.cutoff, opts.dnorms,
        kCaller);
}

void contract_3c_from_aux_ex(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    const DfAuxOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_from_aux_ex";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev,
        opts.nvecs,
        c_aux, J_out,
        io_is_device,
        ws, opts.cutoff,
        kCaller);
}

void contract_3c_ri_exchange_ex(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_batch,
    std::size_t nmo,
    double* K_batch_out,
    Workspace& ws,
    const RiExchangeOptions& opts)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange_ex";
    const bool io_is_device = parse_memory_space_is_device(opts.memory_space, kCaller);
    if (opts.nvecs == 1u &&
        (C_right_batch == nullptr || C_right_batch == C_left_mo)) {
        const double* const c_sets[1] = {C_left_mo};
        const std::size_t nmo_sets[1] = {nmo};
        detail::rys_or_general_contract_3c_ri_exchange_batch_gpu(
            ev,
            metric_inv_aux,
            /*nsets=*/1u,
            c_sets,
            nmo_sets,
            K_batch_out,
            io_is_device,
            ws, opts.cutoff,
            kCaller);
        return;
    }
    detail::rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
        ev,
        metric_inv_aux,
        C_left_mo,
        nmo,
        opts.nvecs,
        C_right_batch,
        K_batch_out,
        io_is_device,
        ws, opts.cutoff,
        kCaller);
}

}  // namespace libaoint::gpu
