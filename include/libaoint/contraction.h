// SPDX-License-Identifier: Apache-2.0
//
// Direct density-matrix contraction drivers over 4-centre two-electron
// integrals (`BraKet::xx_xx`):
//   - Coulomb (`J`) and Exchange (`K`) Fock-matrix builds (`deriv_order == 0`)
//   - Two-electron nuclear energy gradient (`deriv_order == 1`)
//   - Two-electron nuclear energy Hessian (`deriv_order == 2`)
//
// Separated from `Evaluator`'s core shell-set evaluation responsibilities so
// SCF / response contraction policies remain orthogonal to integral kernels.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/workspace.h"

#include <cstddef>
#include <memory>

namespace libaoint {

struct ShellBlockNorms;

/// Contracts 4-centre 2-body integrals (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`) directly
/// with an `nbf x nbf` row-major density matrix `D` into Coulomb matrix `J`
/// and/or Exchange matrix `K`, exploiting 8-fold permutation symmetry and
/// density-weighted Schwarz screening.
void contract_fock(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_fock` over bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)` (`0 <= bra_pair_begin <= bra_pair_end <= ev.num_bra_pairs()`).
void contract_fock_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 1st nuclear derivatives of 4-centre 2-body integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`) with `D` into
/// `grad_out` (`3 * natoms` elements, zero-initialized by this call).
void contract_2body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_2body_deriv1` over bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv1_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 2nd nuclear derivatives of 4-centre 2-body integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 2`) with `D` into
/// symmetric row-major `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// zero-initialized by this call).
void contract_2body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_2body_deriv2` over bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv2_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Reusable, thread-safe 4-centre Fock contraction plan (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`).
///
/// Precomputes density-matrix symmetry, `ShellBlockNorms`, descending ket
/// Cauchy-Schwarz pair lists, and an `O(1)` `bra_tri`-indexed lookup table once
/// per SCF iteration so concurrent OpenMP / TBB calls to `contract_range`
/// execute in `O(bra_pair_end - bra_pair_begin + surviving_quartets)` time
/// instead of rebuilding `O(N_shell^2)` tables on every range chunk.
///
/// The density matrix buffer `D` is referenced without copying and must remain
/// valid and unmodified for the lifetime of the `FockContractor`.
class FockContractor {
public:
    FockContractor(
        const Evaluator& ev,
        const double* D,
        bool want_j = true,
        bool want_k = true,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr);

    FockContractor(const FockContractor&) = default;
    FockContractor(FockContractor&&) noexcept = default;
    FockContractor& operator=(const FockContractor&) = default;
    FockContractor& operator=(FockContractor&&) noexcept = default;
    ~FockContractor() = default;

    std::size_t nbf() const noexcept;
    std::size_t num_bra_pairs() const noexcept;
    bool density_is_symmetric() const noexcept;

    /// Zero-initializes requested `J` / `K`, contracts all canonical bra pairs,
    /// and folds / symmetrizes `J` (and `K` when `density_is_symmetric()`).
    void contract(double* J, double* K, Workspace& ws) const;

    /// Zero-initializes thread-private `J` / `K`, contracts canonical bra pairs
    /// `[bra_pair_begin, bra_pair_end)` in `O(range)` setup time, and folds /
    /// symmetrizes `J` (and `K` when `density_is_symmetric()`).
    void contract_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        double* J,
        double* K,
        Workspace& ws) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/// Reusable, thread-safe 4-centre nuclear energy derivative contraction plan
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1` for `3 * natoms`
/// nuclear gradient or `ev.deriv_order() == 2` for `(3 * natoms)^2` nuclear
/// Hessian).
///
/// Precomputes density-matrix symmetry, `ShellBlockNorms`, and `Deriv1Screener` /
/// `Deriv2Screener` tables once so concurrent OpenMP / TBB calls to
/// `contract_range` execute in `O(bra_pair_end - bra_pair_begin + candidates)`
/// time with zero per-chunk table rebuilds.
///
/// The density matrix buffer `D` is referenced without copying and must remain
/// valid and unmodified for the lifetime of the `TwoBodyDerivContractor`.
class TwoBodyDerivContractor {
public:
    TwoBodyDerivContractor(
        const Evaluator& ev,
        const double* D,
        double j_scale = 1.0,
        double k_scale = 0.0,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr);

    TwoBodyDerivContractor(const TwoBodyDerivContractor&) = default;
    TwoBodyDerivContractor(TwoBodyDerivContractor&&) noexcept = default;
    TwoBodyDerivContractor& operator=(const TwoBodyDerivContractor&) = default;
    TwoBodyDerivContractor& operator=(TwoBodyDerivContractor&&) noexcept = default;
    ~TwoBodyDerivContractor() = default;

    int deriv_order() const noexcept;
    int natoms() const noexcept;
    std::size_t output_size() const noexcept;
    std::size_t num_bra_pairs() const noexcept;

    /// Zero-initializes `deriv_out` and contracts all canonical bra pairs.
    void contract(double* deriv_out, Workspace& ws) const;

    /// Zero-initializes thread-private `deriv_out` and contracts canonical bra
    /// pairs `[bra_pair_begin, bra_pair_end)` in `O(range)` setup time.
    void contract_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        double* deriv_out,
        Workspace& ws) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace libaoint
