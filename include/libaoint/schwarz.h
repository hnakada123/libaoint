// SPDX-License-Identifier: Apache-2.0
//
// Cauchy-Schwarz upper-bound tables (`SchwarzBounds`) and 1st-derivative ERI
// quartet screeners (`Deriv1Screener`: Two-List Sorted Bilinear + BOUND mode,
// and corrected 14-centre-class `CLASS` mode).
//
// Memory discipline:
//   All data structures in `SchwarzBounds` and `Deriv1Screener` scale strictly
//   as O(N_shell^2) (never O(N_shell^4)).  Candidate quartets are enumerated
//   either row-by-row (`scan_bra_pair`, ideal for OpenMP dynamic loops with a
//   small thread-local row buffer) or in caller-sized chunks (`next_batch`).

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

/// Atomic-centre coincidence classes of a 4-centre integral `(A B | C D)`.
/// `AaAa` vanishes identically for nuclear derivatives by translational invariance.
enum class Deriv1QuartetClass : int {
    AbBb = 0,
    BaBb = 1,
    BbAb = 2,
    BbBa = 3,
    AaBb = 4,
    AbAb = 5,
    AbBa = 6,
    AbCc = 7,
    CcAb = 8,
    BaBc = 9,
    BaCb = 10,
    AbBc = 11,
    AbCb = 12,
    AbCd = 13,
    AaAa = 14,
};

/// Classifies the 4 atom indices of a quartet into one of the 15 centre classes.
/// Negative atom indices (`< 0`, unassigned floating centres) are treated as
/// distinct from every other slot.
Deriv1QuartetClass classify_deriv1_quartet_atoms(
    int atom_a, int atom_b, int atom_c, int atom_d) noexcept;

/// Corrected pair-selection rules of the 14-class derivative Schwarz method
/// (retaining equation identifiers `Eq189`..`Eq197` with the corrected sum
/// factor `4W` in `Eq190`, `2(D^a + D^b)` in `Eq191`/`Eq195` for both cutoff
/// and G1..G4 grouping, and `sqrt(W) sqrt(E) + sqrt(E_max) sqrt(D)` in
/// `Eq196`/`Eq197`).
enum class Deriv1PairRule : int {
    Eq189 = 0,
    Eq190 = 1,
    Eq191 = 2,
    Eq192 = 3,
    Eq193 = 4,
    Eq194 = 5,
    Eq195 = 6,
    Eq196 = 7,
    Eq197 = 8,
};

struct Deriv1PairSelection {
    bool keep = false;
    int group = 0;            ///< 1..4 for G1..G4, or 0 if `value < lower_bound`
    double value = 0.0;       ///< rule selector V
    double lower_bound = 0.0; ///< rule lower cutoff L
};

/// Precomputed Cauchy-Schwarz self-integral bounds for a two-body operator:
///   - `E_{ij}      = max_{mu in i, nu in j} |(mu nu | mu nu)|` (0th order),
///   - `D^a_{ij,u}  = max_{mu in i, nu in j} |(d_u mu  nu | d_u mu  nu)|` (1st order, slot 0),
///   - `D^b_{ij,u}  = max_{mu in i, nu in j} |(mu  d_u nu | mu  d_u nu)|` (1st order, slot 1),
///   - `G_{i,u}     = max_{mu in i}          |(d_u mu d_u mu | d_u mu d_u mu)|` (for CLASS W),
///   - `E_P^{aux}   = max_{p in P}           |(p | p)|` (optional auxiliary DF basis).
///
/// Derivative bounds `D^a, D^b, G` are computed from exact folded diagonal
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

    /// Builds bounds for `basis` (0th order if `max_deriv_order == 0`; 0th and
    /// 1st order if `max_deriv_order == 1`).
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
    bool has_aux() const noexcept;

    /// Triangular pair index `p*(p+1)/2 + q` with `p = max(i,j), q = min(i,j)`.
    std::size_t pair_index(int i, int j) const;

    /// `E_{ij} = max |(ij|ij)|` and `sqrt(E_{ij})`.
    double eri_bound(int i, int j) const;
    double schwarz_norm(int i, int j) const;

    /// Auxiliary-shell 2-centre diagonal `E_P = max |(P|P)|` and `sqrt(E_P)`.
    double aux_eri_bound(int p_aux) const;
    double aux_schwarz_norm(int p_aux) const;

    /// 0th-order Cauchy-Schwarz upper bounds on 4c `(ij|kl)`, 3c `(P|ij)`, 2c `(P|Q)`.
    double quartet_bound_d0(int i, int j, int k, int l) const;
    double triplet_bound_d0(int p_aux, int i, int j) const;
    double aux_pair_bound_d0(int p_aux, int q_aux) const;

    /// Orientation-adjusted 1st-derivative pair self-bounds:
    ///   - `deriv1_first_bound(a, b, axis)`  = `D^a_{ab,axis}` (differentiating `a`),
    ///   - `deriv1_second_bound(a, b, axis)` = `D^b_{ab,axis}` (differentiating `b`),
    /// properly swapped when `a < b`.
    double deriv1_first_bound(int a, int b, int axis) const;
    double deriv1_second_bound(int a, int b, int axis) const;
    double deriv1_first_norm(int a, int b, int axis) const;
    double deriv1_second_norm(int a, int b, int axis) const;

    /// Same-shell double-derivative self-bound `G_{a,axis} = max |(a'_u a'_u | a'_u a'_u)|`.
    double deriv1_aa_bound(int a, int axis) const;

    /// Single-slot 1st-derivative bound on `|d/dR_{slot,axis} (ij|kl)|` (`slot` in `0..3`).
    double deriv1_slot_bound(int i, int j, int k, int l, int slot, int axis) const;

    /// Maximum single-slot 1st-derivative bound over all 4 slots and 3 axes.
    double max_quartet_bound_d1(int i, int j, int k, int l) const;

    double emax() const noexcept;
    double gmax() const noexcept;
    double dmax() const noexcept;
    /// `W = sqrt(emax() * gmax())`.
    double w() const noexcept;

    /// Evaluates corrected CLASS rule `Eq189`..`Eq197` on ordered pair `(a, b)`.
    Deriv1PairSelection select_pair(
        int a, int b, int axis, double threshold, Deriv1PairRule rule) const;

    /// Evaluates the 3-bit `(x=1, y=2, z=4)` CLASS axis mask of `(i, j, k, l)`
    /// (`0` if `(AA|AA)` or omitted on all 3 axes).
    std::uint8_t classify_quartet_axes(int i, int j, int k, int l, double threshold) const;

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

/// Screening algorithm used by `Deriv1Screener`.
enum class Deriv1ScreenMode : int {
    /// Continuous two-list sorted early-exit (`sqrt(E)` and `sqrt(D^a)+sqrt(D^b)`)
    /// combined with exact per-atom-group translational-invariance bounds
    /// `min(B_g, B_tot - B_g)`.  Immune to core-1s `W` inflation and G1..G4
    /// bucket slack, supports global density scaling, and uses O(N_shell^2) memory.
    Bilinear = 0,

    /// Corrected 14-centre-class `CLASS` rules (`Eq189`..`Eq197`, `G1`..`G4` with
    /// `g_bra + g_ket <= 5`, `(AA|AA)` omitted), streamed row-by-row in O(N_shell^2)
    /// memory without allocating an O(N_shell^4) byte mask.
    Class = 1,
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
/// shell quartets (`i >= j`, `k >= l`, `ij >= kl`).
class Deriv1Screener {
public:
    /// @param bounds             precomputed `SchwarzBounds` with `has_deriv1() == true`
    /// @param threshold          omission cutoff `tau > 0`
    /// @param mode               `Deriv1ScreenMode::Bilinear` (recommended) or `Class`
    /// @param max_density_factor global upper bound on `density_factor` (`P_max`) in
    ///                           `Bilinear` mode (ignored in `Class` mode; default 1.0)
    Deriv1Screener(const SchwarzBounds& bounds,
                   double threshold,
                   Deriv1ScreenMode mode = Deriv1ScreenMode::Bilinear,
                   double max_density_factor = 1.0);

    Deriv1Screener(const Deriv1Screener&) = default;
    Deriv1Screener(Deriv1Screener&&) noexcept = default;
    Deriv1Screener& operator=(const Deriv1Screener&) = default;
    Deriv1Screener& operator=(Deriv1Screener&&) noexcept = default;
    ~Deriv1Screener() = default;

    Deriv1ScreenMode mode() const noexcept;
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

}  // namespace libaoint
