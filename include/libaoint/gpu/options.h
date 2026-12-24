// SPDX-License-Identifier: Apache-2.0
//
// Unified options-struct GPU contraction API (`MemorySpace`, `IndexRange`,
// `FockOptions`, `EnergyDerivOptions`, `DfAuxOptions`, `RiExchangeOptions`,
// and `*_ex` / `contract_2body_deriv*` dispatchers).

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include <cstddef>

namespace libaoint::gpu {

// ---------------------------------------------------------------------------
// Unified Options / Descriptor v2 API (host & zero-copy device, full & range,
// single & multi-density / multi-vector batch)
// ---------------------------------------------------------------------------

/// Memory space of input and output tensor pointer arguments passed to the
/// unified `*_ex` and `contract_2body_deriv*` GPU contraction entry points.
enum class MemorySpace {
    host = 0,
    device = 1,
};

/// Optional half-open index subrange `[begin, end)` (`is_subrange == true`),
/// or the full canonical domain (`is_subrange == false`).
struct IndexRange {
    std::size_t begin = 0;
    std::size_t end = 0;
    bool is_subrange = false;

    static constexpr IndexRange full() noexcept
    {
        return IndexRange{0u, 0u, false};
    }

    static constexpr IndexRange slice(std::size_t b, std::size_t e) noexcept
    {
        return IndexRange{b, e, true};
    }
};

/// Options for unified 4-centre Fock contraction `contract_fock_ex`.
struct FockOptions {
    MemorySpace memory_space = MemorySpace::host;
    IndexRange bra_pair_range = IndexRange::full();
    std::size_t ndens = 1;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
};

/// Options for unified 4-centre nuclear energy derivative contractions
/// `contract_2body_deriv` (`ev.deriv_order() == 1` or `2`) and
/// `contract_2body_deriv_uhf` (spin-resolved UHF / UKS).
struct EnergyDerivOptions {
    MemorySpace memory_space = MemorySpace::host;
    IndexRange bra_pair_range = IndexRange::full();
    double j_scale = 1.0;
    double k_scale = 0.0;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
    const ShellBlockNorms* dnorms_beta = nullptr;

    /// Returns default options for pure open-shell UHF (`j_scale = 1.0`,
    /// `k_scale = 1.0`).
    static constexpr EnergyDerivOptions uhf_defaults() noexcept
    {
        EnergyDerivOptions opts{};
        opts.j_scale = 1.0;
        opts.k_scale = 1.0;
        return opts;
    }
};

/// Options for unified 3-centre RI-J auxiliary projections and Coulomb
/// assemblies (`contract_3c_to_aux_ex` and `contract_3c_from_aux_ex`).
struct DfAuxOptions {
    MemorySpace memory_space = MemorySpace::host;
    std::size_t nvecs = 1;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
};

/// Options for unified 3-centre RI-K exchange assembly
/// `contract_3c_ri_exchange_ex`.
struct RiExchangeOptions {
    MemorySpace memory_space = MemorySpace::host;
    std::size_t nvecs = 1;
    double cutoff = -1.0;
};

/// Unified 4-centre Fock builder (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`) dispatching single- or multi-density (`opts.ndens`),
/// full-basis or canonical bra-pair subrange (`opts.bra_pair_range`), and host
/// or zero-copy async device pointers (`opts.memory_space`).
void contract_fock_ex(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    const FockOptions& opts = FockOptions{});

/// Unified 4-centre nuclear gradient (`ev.deriv_order() == 1`, `3 * natoms`
/// output) and nuclear Hessian (`ev.deriv_order() == 2`, `(3 * natoms)^2`
/// output) contraction dispatching full-basis or `opts.bra_pair_range` and
/// host or zero-copy async device pointers (`opts.memory_space`).
void contract_2body_deriv(
    const Evaluator& ev,
    const double* D,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts = EnergyDerivOptions{});

/// Unified spin-resolved open-shell UHF / UKS 4-centre nuclear gradient
/// (`ev.deriv_order() == 1`) and nuclear Hessian (`ev.deriv_order() == 2`)
/// contraction (`opts` defaults to `EnergyDerivOptions::uhf_defaults()`).
void contract_2body_deriv_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts = EnergyDerivOptions::uhf_defaults());

/// Unified 3-centre DF auxiliary projection (`[opts.nvecs, nbf, nbf]` ->
/// `[opts.nvecs, naux]`, host or zero-copy async device pointers).
void contract_3c_to_aux_ex(
    const Evaluator& ev,
    const double* D,
    double* v_aux_out,
    Workspace& ws,
    const DfAuxOptions& opts = DfAuxOptions{});

/// Unified 3-centre DF Coulomb matrix assembly (`[opts.nvecs, naux]` ->
/// `[opts.nvecs, nbf, nbf]`, host or zero-copy async device pointers; ignores
/// `opts.dnorms`).
void contract_3c_from_aux_ex(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    const DfAuxOptions& opts = DfAuxOptions{});

/// Unified 3-centre RI-K orbital exchange assembly (`ev.deriv_order() == 0`,
/// `BraKet::xs_xx` or `BraKet::xx_xs`, host or zero-copy async device pointers).
/// Pass `C_right_batch == nullptr` (or `C_right_batch == C_left_mo`) with
/// `opts.nvecs == 1` for symmetric single-set RI-K, or non-null packed
/// `[opts.nvecs, nbf, nmo]` `C_right_batch` for general asymmetric / response
/// RI-K batches writing `[opts.nvecs, nbf, nbf]` `K_batch_out`.
void contract_3c_ri_exchange_ex(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_batch,
    std::size_t nmo,
    double* K_batch_out,
    Workspace& ws,
    const RiExchangeOptions& opts = RiExchangeOptions{});

}  // namespace libaoint::gpu
