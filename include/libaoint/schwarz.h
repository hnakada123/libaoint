// SPDX-License-Identifier: Apache-2.0
//
// Cauchy-Schwarz upper-bound tables (`SchwarzBounds`) and 1st/2nd-derivative ERI
// quartet screeners (`Deriv1Screener`: Two-List Sorted Bilinear + BOUND;
// `Deriv2Screener`: Three-List Sorted Bilinear).
//
// Memory discipline:
//   All data structures in `SchwarzBounds`, `Deriv1Screener`, and `Deriv2Screener`
//   scale strictly as O(N_shell^2) (never O(N_shell^4)).  Candidate quartets are
//   enumerated either row-by-row (`scan_bra_pair`, ideal for OpenMP dynamic loops
//   with a small thread-local row buffer) or in caller-sized chunks (`next_batch`).

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"
#include "libaoint/context.h"
#include "libaoint/engine.h"
#include "libaoint/evaluator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace libaoint {

/// Entry in a descending Schwarz-sorted shell-pair list (`i >= j`).
struct ShellPairBoundEntry {
    int i = 0;
    int j = 0;
    double norm = 0.0;  ///< sqrt(E_{ij}) = max_{mu in i, nu in j} sqrt(|(mu nu | mu nu)|)
};

/// Precomputed Cauchy-Schwarz self-integral bounds for a two-body operator:
///   - `E_{ij}      = max_{mu in i, nu in j} |(mu nu | mu nu)|` (0th order),
///   - `D^a_{ij,u}  = max_{mu in i, nu in j} |(d_u mu  nu | d_u mu  nu)|` (1st order, slot 0),
///   - `D^b_{ij,u}  = max_{mu in i, nu in j} |(mu  d_u nu | mu  d_u nu)|` (1st order, slot 1),
///   - `H_{ij,pq}   = max_{mu in i, nu in j} |(d_p d_q(mu nu) | d_p d_q(mu nu))|` (2nd order, 0<=p<=q<6),
///   - `E_P^{aux}   = max_{p in P}           |(p | p)|` (optional auxiliary DF basis).
///
/// Derivative bounds `D^a, D^b, H` are computed from exact folded diagonal
/// self-integrals in the target (solid-harmonic or Cartesian) basis, avoiding
/// Cartesian-to-spherical L1 row-norm inflation while remaining strict shell-set
/// upper bounds.
class SchwarzBounds {
public:
    /// Returns true if `oper` (with optional `params`) defines a definite
    /// bilinear kernel for which Cauchy-Schwarz bounds hold (`coulomb`,
    /// `erf_coulomb`, `erfc_coulomb`, same-sign `erfx_coulomb`, `stg_x_coulomb`,
    /// `stg`, `delta`, same-sign `cgtg` / `cgtg_x_coulomb`).
    static bool supports_operator(Operator oper, const any& params = {});

    /// Builds bounds for `basis` (0th order if `max_deriv_order == 0`; up to
    /// 1st order if `max_deriv_order == 1`; up to 2nd order if `max_deriv_order == 2`).
    template <typename Params = Engine::empty_pod>
    SchwarzBounds(const BasisContext& basis,
                  Operator oper = Operator::coulomb,
                  int max_deriv_order = 1,
                  const Params& params = Params{},
                  CartesianShellNormalization cart_norm = CartesianShellNormalization::standard)
        : SchwarzBounds(basis, BasisContext(), oper, max_deriv_order,
                        std::is_empty_v<std::decay_t<Params>> ? any{} : normalize_param(params),
                        cart_norm)
    {
    }

    /// Builds bounds for an orbital `basis` plus an auxiliary fitting `aux_basis`
    /// (adds 2-centre diagonal bounds `aux_eri_bound(P)` for 3-centre / 2-centre DF).
    template <typename Params = Engine::empty_pod>
    SchwarzBounds(const BasisContext& basis,
                  const BasisContext& aux_basis,
                  Operator oper = Operator::coulomb,
                  int max_deriv_order = 0,
                  const Params& params = Params{},
                  CartesianShellNormalization cart_norm = CartesianShellNormalization::standard)
        : SchwarzBounds(basis, aux_basis, oper, max_deriv_order,
                        std::is_empty_v<std::decay_t<Params>> ? any{} : normalize_param(params),
                        cart_norm)
    {
    }

    SchwarzBounds(const SchwarzBounds&) = default;
    SchwarzBounds(SchwarzBounds&&) noexcept = default;
    SchwarzBounds& operator=(const SchwarzBounds&) = default;
    SchwarzBounds& operator=(SchwarzBounds&&) noexcept = default;
    ~SchwarzBounds() = default;

    const BasisContext& basis() const noexcept;
    const BasisContext& aux_basis() const noexcept;
    Operator oper() const noexcept;
    int nshells() const noexcept;
    int aux_nshells() const noexcept;
    int max_deriv_order() const noexcept;
    bool has_deriv1() const noexcept;
    bool has_deriv2() const noexcept;
    bool has_aux() const noexcept;
    bool has_aux_deriv1() const noexcept;
    bool has_aux_deriv2() const noexcept;

    /// Approximate heap storage (in bytes) of the precomputed bound tables.
    std::size_t memory_bytes() const noexcept;

    /// Triangular pair index `p*(p+1)/2 + q` with `p = max(i,j), q = min(i,j)`.
    std::size_t pair_index(int i, int j) const;

    /// `E_{ij} = max |(ij|ij)|` and `sqrt(E_{ij})`.
    double eri_bound(int i, int j) const;
    double schwarz_norm(int i, int j) const;

    /// Auxiliary-shell 2-centre diagonal `E_P = max |(P|P)|` and `sqrt(E_P)`.
    double aux_eri_bound(int p_aux) const;
    double aux_schwarz_norm(int p_aux) const;

    /// Auxiliary-shell 1st-derivative diagonal `D_P,u = max |(d_u P | d_u P)|`
    /// and `sqrt(D_P,u)` (`axis` in `0..2`), plus 2nd-derivative diagonal
    /// `H_P,(u,v) = max |(d_u d_v P | d_u d_v P)|` and `sqrt(H_P,(u,v))`
    /// (`ax1, ax2` in `0..2`).
    double aux_deriv1_bound(int p_aux, int axis) const;
    double aux_deriv1_norm(int p_aux, int axis) const;
    double aux_deriv2_bound(int p_aux, int ax1, int ax2) const;
    double aux_deriv2_norm(int p_aux, int ax1, int ax2) const;

    /// 0th-order Cauchy-Schwarz upper bounds on 4c `(ij|kl)`, 3c `(P|ij)`, 2c `(P|Q)`.
    double quartet_bound_d0(int i, int j, int k, int l) const;
    double triplet_bound_d0(int p_aux, int i, int j) const;
    double aux_pair_bound_d0(int p_aux, int q_aux) const;

    /// 3-centre DF `(P | i j)` 1st- and 2nd-derivative Cauchy-Schwarz upper bounds:
    ///   - `slot` in `0..2` (`0 = P`, `1 = i`, `2 = j`), `axis` in `0..2`;
    ///   - `c1, c2` in `0..8` (`0..2` on `P`, `3..5` on `i`, `6..8` on `j`).
    /// `max_triplet_bound_d1` and `max_triplet_bound_d2` bound all 9 / 45 shell sets
    /// of both `(P | i j)` (`BraKet::xs_xx`) and `(i j | P)` (`BraKet::xx_xs`).
    double triplet_deriv1_slot_bound(int p_aux, int i, int j, int slot, int axis) const;
    double max_triplet_bound_d1(int p_aux, int i, int j) const;
    double triplet_deriv2_block_bound(int p_aux, int i, int j, int c1, int c2) const;
    double max_triplet_bound_d2(int p_aux, int i, int j) const;

    /// 2-centre DF `(P | Q)` 1st- and 2nd-derivative Cauchy-Schwarz upper bounds:
    ///   - `slot` in `0..1` (`0 = P`, `1 = Q`), `axis` in `0..2`;
    ///   - `c1, c2` in `0..5` (`0..2` on `P`, `3..5` on `Q`).
    double aux_pair_deriv1_slot_bound(int p_aux, int q_aux, int slot, int axis) const;
    double max_aux_pair_bound_d1(int p_aux, int q_aux) const;
    double aux_pair_deriv2_block_bound(int p_aux, int q_aux, int c1, int c2) const;
    double max_aux_pair_bound_d2(int p_aux, int q_aux) const;

    /// Orientation-adjusted 1st-derivative pair self-bounds:
    ///   - `deriv1_first_bound(a, b, axis)`  = `D^a_{ab,axis}` (differentiating `a`),
    ///   - `deriv1_second_bound(a, b, axis)` = `D^b_{ab,axis}` (differentiating `b`),
    /// properly swapped when `a < b`.
    double deriv1_first_bound(int a, int b, int axis) const;
    double deriv1_second_bound(int a, int b, int axis) const;
    double deriv1_first_norm(int a, int b, int axis) const;
    double deriv1_second_norm(int a, int b, int axis) const;

    /// Single-slot 1st-derivative bound on `|d/dR_{slot,axis} (ij|kl)|` (`slot` in `0..3`).
    double deriv1_slot_bound(int i, int j, int k, int l, int slot, int axis) const;

    /// Maximum single-slot 1st-derivative bound over all 4 slots and 3 axes.
    double max_quartet_bound_d1(int i, int j, int k, int l) const;

    /// Orientation-adjusted 2nd-derivative pair self-bounds `H_{ab,(p,q)}` and
    /// `sqrt(H_{ab,(p,q)})` (`0 <= p_local, q_local < 6`, where `0..2` differentiate
    /// `a` along `x,y,z` and `3..5` differentiate `b` along `x,y,z`; properly
    /// remapped when `a < b`).
    double deriv2_pair_bound(int a, int b, int p_local, int q_local) const;
    double deriv2_pair_norm(int a, int b, int p_local, int q_local) const;

    /// Exact Cauchy-Schwarz bound on the `(p, q)` 2nd-derivative shell set
    /// `|d^2 / (dR_p dR_q) (ij|kl)|` (`0 <= p, q < 12`, symmetric in `p` and `q`).
    double deriv2_block_bound(int i, int j, int k, int l, int p, int q) const;

    /// Maximum 2nd-derivative Cauchy-Schwarz bound over all 78 blocks `(0 <= p <= q < 12)`:
    /// `max(s2_{ij} * s0_{kl}, s1_{ij} * s1_{kl}, s0_{ij} * s2_{kl})`.
    double max_quartet_bound_d2(int i, int j, int k, int l) const;

    double emax() const noexcept;
    double dmax() const noexcept;
    double hmax() const noexcept;

    /// Returns unique shell pairs `i >= j` with `schwarz_norm(i, j) * sqrt(emax()) >= threshold`,
    /// sorted in descending order of `norm = schwarz_norm(i, j)` for early-exit ket loops.
    std::vector<ShellPairBoundEntry> significant_pairs_d0(double threshold) const;

    struct Impl;
    const Impl& impl() const noexcept { return *impl_; }

private:
    SchwarzBounds(const BasisContext& basis,
                  const BasisContext& aux_basis,
                  Operator oper,
                  int max_deriv_order,
                  const any& params,
                  CartesianShellNormalization cart_norm);

    template <typename Params>
    static any normalize_param(const Params& p)
    {
        using P = std::decay_t<Params>;
        if constexpr (std::is_same_v<P, any>) {
            return p;
        } else if constexpr (std::is_arithmetic_v<P>) {
            return any(static_cast<scalar_type>(p));
        } else if constexpr (std::is_convertible_v<const P&, std::array<scalar_type, 3>>) {
            return any(std::array<scalar_type, 3>(p));
        } else if constexpr (std::is_convertible_v<const P&, ContractedGaussianGeminal>) {
            return any(ContractedGaussianGeminal(p));
        } else {
            return any(p);
        }
    }

    std::shared_ptr<const Impl> impl_;
};

/// Symmetry-unique quartet candidate `(i >= j, k >= l, pair(i,j) >= pair(k,l))`
/// surviving 1st-derivative Schwarz screening, with 3-bit `axis_mask` (`x=1, y=2, z=4`).
struct Deriv1QuartetCandidate {
    int i = 0;
    int j = 0;
    int k = 0;
    int l = 0;
    std::uint8_t axis_mask = 0;
};

/// Thread-local scratch state for row-wise or chunked `Deriv1Screener` traversal
/// (`O(N_shell^2)` bytes, never `O(N_shell^4)`).
class Deriv1ScreenerScratch {
public:
    Deriv1ScreenerScratch();
    ~Deriv1ScreenerScratch();
    Deriv1ScreenerScratch(const Deriv1ScreenerScratch&);
    Deriv1ScreenerScratch(Deriv1ScreenerScratch&&) noexcept;
    Deriv1ScreenerScratch& operator=(const Deriv1ScreenerScratch&);
    Deriv1ScreenerScratch& operator=(Deriv1ScreenerScratch&&) noexcept;

    struct Impl;
    Impl& impl() noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

/// O(N_shell^2)-memory 1st-derivative quartet screener over symmetry-unique
/// shell quartets (`i >= j`, `k >= l`, `ij >= kl`), using two descending-sorted
/// shell-pair lists (`sqrt(E)` and `sqrt(D^a) + sqrt(D^b)`) combined with exact
/// per-atom-group translational-invariance `BOUND` screening `min(B_g, B_tot - B_g)`
/// (omitting 1-centre `(AA|AA)` quartets automatically).
class Deriv1Screener {
public:
    /// @param bounds             precomputed `SchwarzBounds` with `has_deriv1() == true`
    /// @param threshold          omission cutoff `tau > 0`
    /// @param max_density_factor global upper bound on `density_factor` (`P_max`, default 1.0)
    Deriv1Screener(const SchwarzBounds& bounds,
                   double threshold,
                   double max_density_factor = 1.0);

    Deriv1Screener(const Deriv1Screener&) = default;
    Deriv1Screener(Deriv1Screener&&) noexcept = default;
    Deriv1Screener& operator=(const Deriv1Screener&) = default;
    Deriv1Screener& operator=(Deriv1Screener&&) noexcept = default;
    ~Deriv1Screener() = default;

    double threshold() const noexcept;
    double max_density_factor() const noexcept;
    /// Total number of triangular bra pairs `N_shell * (N_shell + 1) / 2`.
    std::size_t num_bra_pairs() const noexcept;

    /// Appends (after clearing `out_row`) all surviving ket quartets `kl <= bra_pair_idx`
    /// for row `bra_pair_idx` (`0 <= bra_pair_idx < num_bra_pairs()`).
    /// Thread-safe when each worker thread uses its own `scratch` and `out_row`.
    void scan_bra_pair(std::size_t bra_pair_idx,
                       Deriv1ScreenerScratch& scratch,
                       std::vector<Deriv1QuartetCandidate>& out_row) const;

    /// Fills up to `max_out` candidates into `out` starting from `*inout_bra_pair_cursor`
    /// (initialize `*inout_bra_pair_cursor = 0` before the first call), using
    /// `scratch` to buffer any remaining candidates from a partially consumed bra row.
    /// Returns the number of candidates written (`0` when traversal is complete).
    std::size_t next_batch(std::size_t* inout_bra_pair_cursor,
                           Deriv1ScreenerScratch& scratch,
                           Deriv1QuartetCandidate* out,
                           std::size_t max_out) const;

    /// Visits every surviving unique quartet `(i, j, k, l, axis_mask)` sequentially
    /// using bounded O(N_shell^2) memory.
    template <typename Fn>
    void for_each_candidate(Fn&& fn) const
    {
        Deriv1ScreenerScratch scratch;
        std::vector<Deriv1QuartetCandidate> row;
        const std::size_t npair = num_bra_pairs();
        for (std::size_t ij = 0; ij < npair; ++ij) {
            scan_bra_pair(ij, scratch, row);
            for (const auto& cand : row) {
                fn(cand);
            }
        }
    }

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/// Symmetry-unique quartet candidate `(i >= j, k >= l, pair(i,j) >= pair(k,l))`
/// surviving 2nd-derivative Schwarz screening (`bound = max_quartet_bound_d2(i,j,k,l)`).
struct Deriv2QuartetCandidate {
    int i = 0;
    int j = 0;
    int k = 0;
    int l = 0;
    double bound = 0.0;
};

/// Thread-local scratch state for row-wise or chunked `Deriv2Screener` traversal
/// (`O(N_shell^2)` bytes, never `O(N_shell^4)`).
class Deriv2ScreenerScratch {
public:
    Deriv2ScreenerScratch();
    ~Deriv2ScreenerScratch();
    Deriv2ScreenerScratch(const Deriv2ScreenerScratch&);
    Deriv2ScreenerScratch(Deriv2ScreenerScratch&&) noexcept;
    Deriv2ScreenerScratch& operator=(const Deriv2ScreenerScratch&);
    Deriv2ScreenerScratch& operator=(Deriv2ScreenerScratch&&) noexcept;

    struct Impl;
    Impl& impl() noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

/// O(N_shell^2)-memory 2nd-derivative quartet screener over symmetry-unique
/// shell quartets (`i >= j`, `k >= l`, `ij >= kl`), using three descending-sorted
/// shell-pair lists (`s0 = sqrt(E)`, `s1 = max sqrt(D)`, `s2 = max sqrt(H)`) so
/// every surviving quartet satisfies `max_quartet_bound_d2(i,j,k,l) * max_density_factor >= threshold`.
class Deriv2Screener {
public:
    /// @param bounds                   precomputed `SchwarzBounds` with `has_deriv2() == true`
    /// @param threshold                omission cutoff `tau > 0`
    /// @param max_density_factor       global upper bound on density factor `P_max` (default 1.0)
    /// @param skip_same_atom_quartets  when true, omits 1-centre `(AA|AA)` quartets whose
    ///                                 summed atomic nuclear Hessian vanishes by translational
    ///                                 invariance (default false: keeps all quartets with
    ///                                 non-negligible raw 78-block shell sets)
    Deriv2Screener(const SchwarzBounds& bounds,
                   double threshold,
                   double max_density_factor = 1.0,
                   bool skip_same_atom_quartets = false);

    Deriv2Screener(const Deriv2Screener&) = default;
    Deriv2Screener(Deriv2Screener&&) noexcept = default;
    Deriv2Screener& operator=(const Deriv2Screener&) = default;
    Deriv2Screener& operator=(Deriv2Screener&&) noexcept = default;
    ~Deriv2Screener() = default;

    double threshold() const noexcept;
    double max_density_factor() const noexcept;
    bool skip_same_atom_quartets() const noexcept;
    /// Total number of triangular bra pairs `N_shell * (N_shell + 1) / 2`.
    std::size_t num_bra_pairs() const noexcept;

    /// Appends (after clearing `out_row`) all surviving ket quartets `kl <= bra_pair_idx`
    /// for row `bra_pair_idx` (`0 <= bra_pair_idx < num_bra_pairs()`).
    /// Thread-safe when each worker thread uses its own `scratch` and `out_row`.
    void scan_bra_pair(std::size_t bra_pair_idx,
                       Deriv2ScreenerScratch& scratch,
                       std::vector<Deriv2QuartetCandidate>& out_row) const;

    /// Fills up to `max_out` candidates into `out` starting from `*inout_bra_pair_cursor`
    /// (initialize `*inout_bra_pair_cursor = 0` before the first call).
    /// Returns the number of candidates written (`0` when traversal is complete).
    std::size_t next_batch(std::size_t* inout_bra_pair_cursor,
                           Deriv2ScreenerScratch& scratch,
                           Deriv2QuartetCandidate* out,
                           std::size_t max_out) const;

    /// Visits every surviving unique quartet `(i, j, k, l, bound)` sequentially
    /// using bounded O(N_shell^2) memory.
    template <typename Fn>
    void for_each_candidate(Fn&& fn) const
    {
        Deriv2ScreenerScratch scratch;
        std::vector<Deriv2QuartetCandidate> row;
        const std::size_t npair = num_bra_pairs();
        for (std::size_t ij = 0; ij < npair; ++ij) {
            scan_bra_pair(ij, scratch, row);
            for (const auto& cand : row) {
                fn(cand);
            }
        }
    }

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace libaoint
