// SPDX-License-Identifier: Apache-2.0
//
// Stateless index-based integral Evaluator and thread-local Workspace over
// immutable BasisContext objects.
//
// Combines:
//   - libint2-style type safety, full operator coverage, and single-pass
//     multi-centre geometrical derivatives (orders 0, 1, 2);
//   - libcint/qcint-style pre-validated basis contexts, integer shell indices,
//     caller-owned output buffers, non-zero return flags, and explicit
//     per-thread Workspace scratch;
//   - masked and atom-grouped derivative evaluation so Schwarz / derivative-
//     Schwarz screening (`axis_mask` and multi-slot translational-invariance
//     omission) skips unneeded centres and axes inside the integral kernels.

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"
#include "libaoint/context.h"
#include "libaoint/engine.h"
#include "libaoint/initialize.h"
#include "libaoint/shellpair.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace libaoint {

class SchwarzBounds;
struct ShellBlockNorms;

/// Atomic-group decomposition and translational-invariance plan for the 1st
/// nuclear derivatives of a shell quartet (or 3c / 2c integral).
struct QuartetAtomPlan {
    /// Number of distinct atom / centre groups (0..4).
    /// When `group_count <= 1` (e.g. `(AA|AA)`), all nuclear derivatives vanish
    /// identically by translational invariance and `active_axes == 0`.
    int group_count = 0;

    /// Index in `[0, group_count)` of the group omitted by translational
    /// invariance (`J_skipped = -sum_{g != skipped} J_g`), or -1 if none.
    int skipped_group = -1;

    /// Atom index of each group (`>= 0` for nuclear centres, `< 0` for
    /// unassigned floating centres).
    std::array<int, 4> atom_of_group{{-1, -1, -1, -1}};

    /// 4-bit slot mask (`bit pos` = shell slot `pos` in `0..3`) of each group.
    std::array<std::uint8_t, 4> center_mask_of_group{{0, 0, 0, 0}};

    /// 3-bit Cartesian axis mask (`bit 0 = x, bit 1 = y, bit 2 = z`) of each
    /// non-skipped group (`0` for `skipped_group` and screened-out axes).
    std::array<std::uint8_t, 4> axis_mask_of_group{{0, 0, 0, 0}};

    /// Bitwise OR of `axis_mask_of_group[g]` over all `g != skipped_group`.
    std::uint8_t active_axes = 0;
};

/// Atomic-group decomposition, translational-invariance omission, and
/// per-coordinate-pair block mask for the 2nd nuclear derivatives (Hessian)
/// of a 4-centre shell quartet.
struct QuartetAtomHessianPlan {
    /// Number of distinct atom / centre groups (0..4).
    /// When `group_count <= 1` (e.g. `(AA|AA)`), all nuclear 2nd derivatives
    /// vanish identically by translational invariance (`any_active == false`).
    int group_count = 0;

    /// Index in `[0, group_count)` of the group omitted by translational
    /// invariance, or -1 if none.
    int skipped_group = -1;

    /// Atom index of each group (`>= 0` for nuclear centres, `< 0` for
    /// unassigned floating centres).
    std::array<int, 4> atom_of_group{{-1, -1, -1, -1}};

    /// 4-bit slot mask (`bit pos` = shell slot `pos` in `0..3`) of each group.
    std::array<std::uint8_t, 4> center_mask_of_group{{0, 0, 0, 0}};

    /// Upper-triangle active bitmask for `0 <= p <= q < 12` (`p = 3*g1 + ax1`,
    /// `q = 3*g2 + ax2`): bit `(q - p)` of `active_row_mask[p]` is 1 when
    /// block `(p, q)` is active (`g1, g2 != skipped_group` and not screened out).
    std::array<std::uint16_t, 12> active_row_mask{};

    /// True if at least one upper-triangle block `(p, q)` is active.
    bool any_active = false;

    constexpr bool is_block_active(int p, int q) const noexcept
    {
        if (p > q) {
            const int tmp = p;
            p = q;
            q = tmp;
        }
        if (p < 0 || q >= 12) return false;
        return (active_row_mask[static_cast<std::size_t>(p)] &
                static_cast<std::uint16_t>(1u << (q - p))) != 0;
    }
};

/// Per-thread reusable scratch memory for `Evaluator` calls.
/// Create one `Workspace` per worker thread before an OpenMP / thread-pool
/// loop; `Evaluator` itself is `const` and shared across all threads.
class Workspace {
public:
    Workspace();
    explicit Workspace(std::size_t reserve_doubles);
    Workspace(const Workspace&);
    Workspace(Workspace&&) noexcept;
    Workspace& operator=(const Workspace&);
    Workspace& operator=(Workspace&&) noexcept;
    ~Workspace();

    struct Impl;
    Impl& impl();

private:
    std::unique_ptr<Impl> impl_;
};

class Evaluator {
public:
    using point_charges_type = Engine::point_charges_type;
    using gaussian_charges_type = Engine::gaussian_charges_type;

    /// Single-basis evaluator: all real shell slots index into `basis`.
    /// Suitable for 1-body (`x_x`), 4-centre 2-body (`xx_xx`), 2-centre DF on
    /// an auxiliary basis (`xs_xs`), or single-basis 3-centre (`xs_xx`/`xx_xs`).
    template <typename Params = Engine::default_parameters>
    Evaluator(const BasisContext& basis,
              Operator oper,
              int deriv_order = 0,
              double precision = 0.0,
              const Params& params = Params{},
              BraKet braket = BraKet::invalid)
        : Evaluator(basis, basis, oper, deriv_order, precision, params, braket)
    {
    }

    /// Dual-basis evaluator: bra real shell slot(s) index into `bra_basis` and
    /// ket real shell slot(s) index into `ket_basis`.
    ///   - `BraKet::xs_xx` (3-centre DF `(P|ij)`): `P` in `bra_basis` (aux),
    ///     `i, j` in `ket_basis` (obs).
    ///   - `BraKet::xx_xs` (3-centre DF `(ij|P)`): `i, j` in `bra_basis` (obs),
    ///     `P` in `ket_basis` (aux).
    ///   - `BraKet::xs_xs` (2-centre DF `(P|Q)`): `P` in `bra_basis`, `Q` in `ket_basis`.
    ///   - `BraKet::x_x`   (cross-basis 1-body `<i|O|j>`): `i` in `bra_basis`, `j` in `ket_basis`.
    ///   - `BraKet::xx_xx` (4-centre `(ij|kl)`): `i, j` in `bra_basis`, `k, l` in `ket_basis`.
    template <typename Params = Engine::default_parameters>
    Evaluator(const BasisContext& bra_basis,
              const BasisContext& ket_basis,
              Operator oper,
              int deriv_order = 0,
              double precision = 0.0,
              const Params& params = Params{},
              BraKet braket = BraKet::invalid)
        : Evaluator(bra_basis, ket_basis, oper, deriv_order, precision, braket,
                    make_param_slot(params), std::is_empty_v<std::decay_t<Params>>)
    {
    }

    Evaluator(const Evaluator&);
    Evaluator(Evaluator&&) noexcept;
    Evaluator& operator=(const Evaluator&);
    Evaluator& operator=(Evaluator&&) noexcept;
    ~Evaluator();

    // -----------------------------------------------------------------------
    // Configuration (mutate before sharing `const Evaluator` across threads)
    // -----------------------------------------------------------------------

    template <typename Params>
    Evaluator& set_params(const Params& params)
    {
        set_param_slot(make_param_slot(params));
        return *this;
    }

    /// Sets primitive-pair / fallback quartet screening precision (`<= 0` disables).
    Evaluator& set_precision(double prec);
    double precision() const noexcept;

    /// Sets quartet-level fallback screening method when no `SchwarzBounds` is
    /// attached (`ScreeningMethod::Invalid` disables heuristic quartet skipping
    /// and relies only on explicit `SchwarzBounds` / caller screening).
    Evaluator& set(ScreeningMethod method);
    ScreeningMethod screening_method() const noexcept;

    /// Attaches optional precomputed Schwarz bounds for exact quartet-level
    /// screening against `cutoff` (or `precision()`).  `Evaluator` retains a
    /// shared reference to `SchwarzBounds`; pass `nullptr` to detach.
    Evaluator& set_schwarz_bounds(const SchwarzBounds* bounds);
    const SchwarzBounds* schwarz_bounds() const noexcept;

    Evaluator& prescale_by(double scale);
    double prescaled_by() const noexcept;

    Evaluator& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const noexcept;
    SHGShellOrdering solid_harmonics_ordering() const noexcept;

    Operator oper() const noexcept;
    BraKet braket() const noexcept;
    int deriv_order() const noexcept;
    const BasisContext& bra_basis() const noexcept;
    const BasisContext& ket_basis() const noexcept;

    /// Number of shell sets in the full libint2-compatible layout.
    std::size_t nshellsets() const;

    /// Number of shell sets in the compact 1-body layout: identical to
    /// `nshellsets()` except for `nuclear`-family / `opVop` at `deriv_order == 2`,
    /// where vanishing cross-charge blocks are omitted (`ncomp * (21 + 24 * ncharges)`
    /// instead of quadratic in `ncharges`).
    std::size_t ncompact_shellsets() const;

    /// Number of function elements in one shell set for the given shell indices.
    std::size_t shellset_size(int s1, int s2) const;
    std::size_t shellset_size(int s1, int s2, int s3) const;
    std::size_t shellset_size(int s1, int s2, int s3, int s4) const;

    /// Largest single shell-set element count across all shells in the context(s).
    std::size_t max_shellset_size() const noexcept;

    /// Largest buffer size (`nshellsets() * max_shellset_size()`) required by a
    /// full `compute1` / `compute2` / `compute3c` / `compute2c` call.
    std::size_t max_buffer_size() const;

    // -----------------------------------------------------------------------
    // Thread-safe evaluation into caller-provided `out`
    // -----------------------------------------------------------------------

    /// Evaluates 1-body shell sets (`BraKet::x_x`) into `out` of size at least
    /// `nshellsets() * shellset_size(i, j)` in row-major `[set][mu][nu]` order.
    void compute1(int i, int j, double* out, Workspace& ws) const;

    /// Evaluates 1-body shell sets in compact layout (`ncompact_shellsets()`
    /// sets), avoiding O(ncharges^2) zero blocks for 2nd derivatives of
    /// nuclear-attraction / opVop with large external point-charge sets.
    void compute1_compact(int i, int j, double* out, Workspace& ws) const;

    /// Evaluates 4-centre 2-body shell sets (`BraKet::xx_xx`) into `out` of
    /// size at least `nshellsets() * shellset_size(i, j, k, l)`.
    /// `cutoff < 0` uses `precision()`; `cutoff == 0` disables quartet skipping.
    /// Returns `true` if evaluated, or `false` if screened out (`out` untouched).
    bool compute2(int i, int j, int k, int l,
                  double* out, Workspace& ws, double cutoff = -1.0) const;

    /// Evaluates 3-centre 2-body shell sets:
    ///   - `BraKet::xs_xx`: `(s1 | s2 s3)` (`s1` in `bra_basis`, `s2, s3` in `ket_basis`)
    ///   - `BraKet::xx_xs`: `(s1 s2 | s3)` (`s1, s2` in `bra_basis`, `s3` in `ket_basis`)
    bool compute3c(int s1, int s2, int s3,
                   double* out, Workspace& ws, double cutoff = -1.0) const;

    /// Evaluates a contiguous auxiliary-shell range `[aux_begin, aux_end)` against
    /// a fixed orbital shell pair `(s_obs1, s_obs2)` on a 3-centre 2-body
    /// `Evaluator` (`BraKet::xs_xx` or `BraKet::xx_xs`, `deriv_order()` in `0..2`).
    ///
    ///   - `BraKet::xs_xx`: `P` in `[aux_begin, aux_end)` indexes `bra_basis()`,
    ///     `s_obs1, s_obs2` index `ket_basis()`, writing `(P | s_obs1 s_obs2)`.
    ///   - `BraKet::xx_xs`: `s_obs1, s_obs2` index `bra_basis()`,
    ///     `P` in `[aux_begin, aux_end)` indexes `ket_basis()`, writing `(s_obs1 s_obs2 | P)`.
    ///
    /// Shell sets for `P = aux_begin .. aux_end - 1` are written contiguously into
    /// `out`, where each auxiliary shell `P` occupies `nshellsets() * shellset_size`
    /// elements (screened-out auxiliary shells are zero-filled in `out`).
    /// If `nonzero_flags != nullptr`, sets `nonzero_flags[P - aux_begin]` to `1` if
    /// evaluated or `0` if screened out.  Returns the number of auxiliary shells
    /// in `[aux_begin, aux_end)` that passed screening.
    std::size_t compute3c_batch(
        int aux_begin, int aux_end,
        int s_obs1, int s_obs2,
        double* out,
        Workspace& ws,
        double cutoff = -1.0,
        std::uint8_t* nonzero_flags = nullptr) const;

    /// Evaluates 2-centre 2-body shell sets (`BraKet::xs_xs`, `(p | q)`).
    bool compute2c(int p, int q,
                   double* out, Workspace& ws, double cutoff = -1.0) const;

    // -----------------------------------------------------------------------
    // Masked & atom-grouped derivative evaluation (for Schwarz / CLASS / BOUND)
    // -----------------------------------------------------------------------

    /// Groups the active centres of `(i, j, k, l)` by atom index across any
    /// two-body braket (`BraKet::xx_xx`: all 4 slots; `BraKet::xs_xx`: `(i, _, k, l)`;
    /// `BraKet::xx_xs`: `(i, j, k, _)`; `BraKet::xs_xs`: `(i, _, k, _)` — unit-shell
    /// slot arguments are ignored) and selects `skipped_group` using the engine's
    /// internal derivative cost model.  If `bounds != nullptr` and `threshold > 0`,
    /// applies `BOUND` per-atom-group derivative Schwarz screening (weighted by
    /// `density_factor`, guarding accumulated omitted error on `skipped_group`
    /// to remain strictly `< threshold`).
    QuartetAtomPlan plan_deriv1_atoms(
        int i, int j, int k, int l,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    /// Convenience 3-centre wrapper for `plan_deriv1_atoms` on `BraKet::xs_xx`
    /// (`(s1 | s2 s3)`) or `BraKet::xx_xs` (`(s1 s2 | s3)`).
    QuartetAtomPlan plan_deriv1_atoms_3c(
        int s1, int s2, int s3,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    /// Convenience 2-centre wrapper for `plan_deriv1_atoms` on `BraKet::xs_xs` (`(p | q)`).
    QuartetAtomPlan plan_deriv1_atoms_2c(
        int p, int q,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    /// Evaluates 1st derivatives of `(i, j, k, l)` (any two-body braket,
    /// `deriv_order() == 1`) grouped by atom according to `plan`.
    /// `group_out` is an array of `3 * plan.group_count` pointers: for each
    /// `g != plan.skipped_group` and `axis` in `0..2`, if bit `axis` is set in
    /// `plan.axis_mask_of_group[g]` and `group_out[3 * g + axis] != nullptr`,
    /// writes the sum of slot derivatives belonging to atom group `g` into
    /// `group_out[3 * g + axis]`.
    /// Returns `false` if no active centres/axes remain or if screened out.
    bool compute_deriv1_atoms(
        int i, int j, int k, int l,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Convenience 3-centre wrapper for `compute_deriv1_atoms` on `BraKet::xs_xx`
    /// (`(s1 | s2 s3)`) or `BraKet::xx_xs` (`(s1 s2 | s3)`).
    bool compute_deriv1_atoms_3c(
        int s1, int s2, int s3,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Convenience 2-centre wrapper for `compute_deriv1_atoms` on `BraKet::xs_xs` (`(p | q)`).
    bool compute_deriv1_atoms_2c(
        int p, int q,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Evaluates selected slot 1st derivatives of `(i, j, k, l)` (`BraKet::xx_xx`,
    /// `deriv_order() == 1`).  Only centres with bit `c` set in `eval_center_mask`
    /// (`0..0xF`) and axes where `slot_out[3 * c + axis] != nullptr` are
    /// evaluated and transformed.  When all 4 centres and all 3 axes of an
    /// active axis are requested, 1 centre is automatically omitted and
    /// recovered by translational invariance.
    bool compute_deriv1_masked(
        int i, int j, int k, int l,
        unsigned eval_center_mask,
        const std::array<double*, 12>& slot_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Evaluates selected slot-pair 2nd derivatives of `(i, j, k, l)`
    /// (`BraKet::xx_xx`, `deriv_order() == 2`).  Only centres in
    /// `eval_center_mask` and upper-triangle blocks `p <= q` (`p = 3*X + ax`)
    /// with `slot_out[p * 12 + q] != nullptr` are evaluated.
    bool compute_deriv2_masked(
        int i, int j, int k, int l,
        unsigned eval_center_mask,
        const std::array<double*, 144>& slot_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Groups the 4 centres of `(i, j, k, l)` (`BraKet::xx_xx`) by atom index,
    /// selects `skipped_group` using the 2nd-derivative engine cost model, and
    /// optionally screens upper-triangle atomic Hessian blocks against
    /// `threshold` using `bounds` (guarding accumulated omitted error on
    /// `skipped_group` blocks recovered by translational invariance to remain
    /// strictly `< threshold`).
    QuartetAtomHessianPlan plan_deriv2_atoms(
        int i, int j, int k, int l,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    /// Evaluates 2nd derivatives of `(i, j, k, l)` (`BraKet::xx_xx`,
    /// `deriv_order() == 2`) grouped by atom according to `plan`.
    /// `group_out` is a 12x12 row-major pointer table (`144` entries): for each
    /// upper-triangle coordinate pair `0 <= p <= q < 3 * plan.group_count`
    /// (`p = 3*g1 + ax1`, `q = 3*g2 + ax2`) with `plan.is_block_active(p, q)`
    /// and `group_out[p * 12 + q] != nullptr`, writes the summed atomic 2nd
    /// derivative block of `(g1, ax1; g2, ax2)` (size `shellset_size(i, j, k, l)`).
    bool compute_deriv2_atoms(
        int i, int j, int k, int l,
        const QuartetAtomHessianPlan& plan,
        const std::array<double*, 144>& group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    // -----------------------------------------------------------------------
    // Whole-matrix and shell-slice block evaluation helpers
    // -----------------------------------------------------------------------

    /// Fills the full `nbf_bra x nbf_ket` matrix for a 0th-derivative 1-body
    /// operator (`overlap`, `kinetic`, `nuclear`, etc.) or 2-centre DF
    /// (`BraKet::xs_xs`).  For multi-component operators (`nopers > 1`), writes
    /// `nopers` contiguous row-major matrices `out[(m * nbf_bra + mu) * nbf_ket + nu]`.
    /// Exploits Hermitian symmetry `M[nu, mu] = M[mu, nu]` automatically when
    /// `bra_basis` and `ket_basis` are the same context and the operator is
    /// symmetric.
    void compute_matrix(double* out, Workspace& ws) const;

    /// Fills the basis-function sub-block corresponding to half-open shell ranges
    /// `[bra_sh_begin, bra_sh_end)` and `[ket_sh_begin, ket_sh_end)` for a
    /// 0th-derivative 1-body (`BraKet::x_x`) or 2-centre DF (`BraKet::xs_xs`)
    /// operator.  Writes `nshellsets()` contiguous row-major submatrices of shape
    /// `nbf_sub_bra x nbf_sub_ket` (`nbf_sub_bra = bra_basis().shell_range_nbf(...)`,
    /// `nbf_sub_ket = ket_basis().shell_range_nbf(...)`) into `out`:
    ///   `out[(m * nbf_sub_bra + r) * nbf_sub_ket + c]`.
    /// Screened-out 2-centre blocks (`cutoff < 0` uses `precision()`, `cutoff == 0`
    /// disables skipping) are filled with zeros.  Exploits Hermitian symmetry on
    /// overlapping shell ranges when `bra_basis` and `ket_basis` share the same
    /// context and the operator is symmetric.
    void compute_matrix_block(
        int bra_sh_begin, int bra_sh_end,
        int ket_sh_begin, int ket_sh_end,
        double* out,
        Workspace& ws,
        double cutoff = -1.0) const;

    /// Fills the contiguous 3-centre sub-tensor for half-open shell ranges
    /// `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)` on a
    /// 3-centre 2-body `Evaluator` (`BraKet::xs_xx` or `BraKet::xx_xs`,
    /// `deriv_order()` in `0..2`).
    ///
    /// Let `(n1, n2, n3)` be `shell_range_nbf` of the three shell slices
    /// (`s1` in `bra_basis`, `s2, s3` in `ket_basis` for `BraKet::xs_xx`;
    ///  `s1, s2` in `bra_basis`, `s3` in `ket_basis` for `BraKet::xx_xs`).
    /// Writes `nshellsets()` contiguous row-major 3D blocks of shape
    /// `n1 x n2 x n3` into `out`:
    ///   `out[((set * n1 + b1) * n2 + b2) * n3 + b3]`.
    /// Screened-out triplets (`cutoff < 0` uses `precision()`, `cutoff == 0`
    /// disables skipping) are filled with zeros.  At `deriv_order() == 0`,
    /// exploits ket-pair (`xs_xx`) or bra-pair (`xx_xs`) permutation symmetry
    /// automatically on overlapping shell ranges.
    void compute3c_block(
        int s1_begin, int s1_end,
        int s2_begin, int s2_end,
        int s3_begin, int s3_end,
        double* out,
        Workspace& ws,
        double cutoff = -1.0) const;

    // -----------------------------------------------------------------------
    // Direct in-engine density-matrix contraction drivers (Fock / Grad / Hess)
    // -----------------------------------------------------------------------

    /// Number of symmetry-unique triangular bra shell pairs `N * (N + 1) / 2`
    /// (`N = bra_basis().nshells()`), defining the `[0, num_bra_pairs())` work
    /// range for `contract_fock_range`, `contract_2body_deriv1_range`, and
    /// `contract_2body_deriv2_range`.
    std::size_t num_bra_pairs() const noexcept;

    /// Contracts 4-centre 2-body integrals (`BraKet::xx_xx`, `deriv_order() == 0`,
    /// matching `bra_basis()` and `ket_basis()`) directly with an `nbf x nbf`
    /// row-major density matrix `D` into Coulomb matrix
    ///   `J[mu, nu] = sum_{kappa,lambda} (mu nu | kappa lambda) D[kappa, lambda]`
    /// and/or Exchange matrix
    ///   `K[mu, nu] = sum_{kappa,lambda} (mu kappa | nu lambda) D[kappa, lambda]`,
    /// exploiting 8-fold quartet permutation symmetry and density-weighted
    /// Schwarz screening (`cutoff < 0` uses `precision()`, `cutoff == 0` disables
    /// skipping).  Either `J` or `K` may be `nullptr`; non-null output buffers
    /// are zero-initialized and written in full `nbf x nbf` row-major order.
    void contract_fock(
        const double* D,
        double* J,
        double* K,
        Workspace& ws,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    /// Range-partitioned `contract_fock` over bra shell-pair indices
    /// `[bra_pair_begin, bra_pair_end)` (`0 <= bra_pair_begin <= bra_pair_end <= num_bra_pairs()`).
    /// Summing thread-local `J` / `K` buffers across disjoint slices spanning
    /// `[0, num_bra_pairs())` reproduces `contract_fock` identically.
    void contract_fock_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        const double* D,
        double* J,
        double* K,
        Workspace& ws,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    /// Contracts 1st nuclear derivatives of 4-centre 2-body integrals
    /// (`BraKet::xx_xx`, `deriv_order() == 1`, matching `bra_basis()` and `ket_basis()`)
    /// directly with an `nbf x nbf` row-major density matrix `D` into `grad_out`
    /// (`3 * bra_basis().natoms()` elements, `[atom * 3 + axis]`, zero-initialized
    /// by this call), evaluating the nuclear gradient of
    ///   `E_2e(D) = 0.5 * sum_{mu,nu} D[mu,nu] * (j_scale * J[mu,nu](D) - k_scale * K[mu,nu](D))`
    /// at fixed `D`.  Exploits 8-fold symmetry, `plan_deriv1_atoms` translational
    /// invariance (recovering `skipped_group` in scalar `grad_out`), and
    /// density-weighted Schwarz / `BOUND` screening.
    void contract_2body_deriv1(
        const double* D,
        double* grad_out,
        Workspace& ws,
        double j_scale = 1.0,
        double k_scale = 0.0,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    /// Range-partitioned `contract_2body_deriv1` over bra shell-pair indices
    /// `[bra_pair_begin, bra_pair_end)`.  Summing thread-local `grad_out` buffers
    /// across disjoint slices reproduces `contract_2body_deriv1`.
    void contract_2body_deriv1_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        const double* D,
        double* grad_out,
        Workspace& ws,
        double j_scale = 1.0,
        double k_scale = 0.0,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    /// Contracts 2nd nuclear derivatives of 4-centre 2-body integrals
    /// (`BraKet::xx_xx`, `deriv_order() == 2`, matching `bra_basis()` and `ket_basis()`)
    /// directly with an `nbf x nbf` row-major density matrix `D` into symmetric
    /// row-major `hess_out` (`(3 * natoms) x (3 * natoms)`, zero-initialized by
    /// this call), evaluating the nuclear Hessian of
    ///   `E_2e(D) = 0.5 * sum_{mu,nu} D[mu,nu] * (j_scale * J[mu,nu](D) - k_scale * K[mu,nu](D))`
    /// at fixed `D`.  Exploits 8-fold symmetry, `plan_deriv2_atoms` translational
    /// invariance (recovering `skipped_group` blocks in scalar `hess_out`), and
    /// density-weighted Schwarz / `BOUND` screening.
    void contract_2body_deriv2(
        const double* D,
        double* hess_out,
        Workspace& ws,
        double j_scale = 1.0,
        double k_scale = 0.0,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    /// Range-partitioned `contract_2body_deriv2` over bra shell-pair indices
    /// `[bra_pair_begin, bra_pair_end)`.  Summing thread-local `hess_out` buffers
    /// across disjoint slices reproduces `contract_2body_deriv2`.
    void contract_2body_deriv2_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        const double* D,
        double* hess_out,
        Workspace& ws,
        double j_scale = 1.0,
        double k_scale = 0.0,
        double cutoff = -1.0,
        const ShellBlockNorms* dnorms = nullptr) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    Evaluator(const BasisContext& bra_basis,
              const BasisContext& ket_basis,
              Operator oper,
              int deriv_order,
              double precision,
              BraKet braket,
              detail::OperatorParamSlot init_params,
              bool apply_defaults);

    template <typename Params>
    static detail::OperatorParamSlot make_param_slot(const Params& params)
    {
        detail::OperatorParamSlot slot;
        slot.store(params);
        return slot;
    }

    void set_param_slot(detail::OperatorParamSlot slot);
};

}  // namespace libaoint
