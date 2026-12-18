// SPDX-License-Identifier: Apache-2.0
//
// Stateless index-based integral Evaluator over immutable BasisContext objects.
//
// Combines:
//   - libint2-style type safety, full operator coverage, and single-pass
//     multi-centre geometrical derivatives (orders 0, 1, 2);
//   - libcint/qcint-style pre-validated basis contexts, integer shell indices,
//     caller-owned output buffers, non-zero return flags, and explicit
//     per-thread Workspace scratch (`<libaoint/workspace.h>`);
//   - masked and atom-grouped derivative evaluation so Schwarz / derivative-
//     Schwarz screening (`axis_mask` and multi-slot translational-invariance
//     omission) skips unneeded centres and axes inside the integral kernels.
//
// Direct density-matrix contraction drivers (`contract_fock*`,
// `contract_2body_deriv1*`, `contract_2body_deriv2*`) live in
// `<libaoint/contraction.h>`.

#pragma once

#include "libaoint/braket.h"
#include "libaoint/config.h"
#include "libaoint/context.h"
#include "libaoint/initialize.h"
#include "libaoint/operator_params.h"
#include "libaoint/workspace.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace libaoint {

class SchwarzBounds;

namespace detail {
struct InternalAccess;
}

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

class Evaluator {
public:
    using point_charges_type = operator_traits<Operator::nuclear>::oper_params_type;
    using gaussian_charges_type = GaussianCharges;

    /// Single-basis evaluator: all real shell slots index into `basis`.
    template <typename Params = default_parameters>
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
    template <typename Params = default_parameters>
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

    template <typename Params>
    Evaluator& set_params_checked(const Params& params)
    {
        static_assert(
            is_operator_param_v<Params>,
            "libaoint::Evaluator::set_params_checked: unsupported operator parameter type");
        set_param_slot_checked(make_param_slot(params));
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

    /// Overrides the solid-harmonics ordering for this `Evaluator` instance.
    Evaluator& set(SHGShellOrdering sho);
    SHGShellOrdering solid_harmonics_ordering() const noexcept;

    Operator oper() const noexcept;
    BraKet braket() const noexcept;
    int deriv_order() const noexcept;
    const BasisContext& bra_basis() const noexcept;
    const BasisContext& ket_basis() const noexcept;

    /// Validates any pending `set_params()` update and returns true if the
    /// configured operator vanishes identically (e.g. `prescaled_by() == 0`,
    /// empty `delcgtg2` / `cgtg` geminal, or zero RSH attenuation).
    bool is_zero_operator() const;

    /// Validates any pending `set_params()` update and, if `oper()` is a
    /// two-body Coulomb or range-separated Coulomb operator (`coulomb`,
    /// `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`), writes the normalized
    /// decomposition `full_scale / r12 + erf_scale * erf(omega * r12) / r12`
    /// (`omega >= 0`) and returns true; otherwise returns false.
    bool try_get_rsh_params(double& full_scale, double& erf_scale, double& omega) const;

    /// Validates any pending `set_params()` update and, if `oper()` is a
    /// charge-dependent one-body operator (`nuclear`, `erf_nuclear`,
    /// `erfc_nuclear`, `erfx_nuclear`, `opVop`), writes the normalized radial
    /// potential `full_scale / r + erf_scale * erf(omega * r) / r` (`omega >= 0`),
    /// sets `(charges_out, ncharges_out)` to a read-only view of the configured
    /// point / Gaussian charges (valid until this `Evaluator` is mutated or
    /// destroyed), and returns true; otherwise returns false.
    bool try_get_nuclear_params(
        double& full_scale,
        double& erf_scale,
        double& omega,
        const GaussianCharge*& charges_out,
        std::size_t& ncharges_out) const;

    /// Validates any pending `set_params()` update and, if `oper()` is a
    /// Cartesian or spherical multipole operator (`emultipole1`, `emultipole2`,
    /// `emultipole3`, `sphemultipole`), writes the expansion origin and returns
    /// true; otherwise returns false.
    bool try_get_multipole_origin(std::array<double, 3>& origin) const;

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

    /// Number of symmetry-unique triangular bra shell pairs `N * (N + 1) / 2`
    /// (`N = bra_basis().nshells()`), defining the `[0, num_bra_pairs())` work
    /// range for range-partitioned contraction drivers in `<libaoint/contraction.h>`.
    std::size_t num_bra_pairs() const noexcept;

    // -----------------------------------------------------------------------
    // Thread-safe evaluation into caller-provided `out`
    // -----------------------------------------------------------------------

    void compute1(int i, int j, double* out, Workspace& ws) const;
    void compute1_compact(int i, int j, double* out, Workspace& ws) const;

    bool compute2(int i, int j, int k, int l,
                  double* out, Workspace& ws, double cutoff = -1.0) const;

    bool compute3c(int s1, int s2, int s3,
                   double* out, Workspace& ws, double cutoff = -1.0) const;

    std::size_t compute3c_batch(
        int aux_begin, int aux_end,
        int s_obs1, int s_obs2,
        double* out,
        Workspace& ws,
        double cutoff = -1.0,
        std::uint8_t* nonzero_flags = nullptr) const;

    bool compute2c(int p, int q,
                   double* out, Workspace& ws, double cutoff = -1.0) const;

    // -----------------------------------------------------------------------
    // Masked & atom-grouped derivative evaluation (for Schwarz / CLASS / BOUND)
    // -----------------------------------------------------------------------

    QuartetAtomPlan plan_deriv1_atoms(
        int i, int j, int k, int l,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    QuartetAtomPlan plan_deriv1_atoms_3c(
        int s1, int s2, int s3,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    QuartetAtomPlan plan_deriv1_atoms_2c(
        int p, int q,
        std::uint8_t initial_axis_mask = 0x07u,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    bool compute_deriv1_atoms(
        int i, int j, int k, int l,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv1_atoms_3c(
        int s1, int s2, int s3,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv1_atoms_2c(
        int p, int q,
        const QuartetAtomPlan& plan,
        double* const* group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv1_masked(
        int i, int j, int k, int l,
        unsigned eval_center_mask,
        const std::array<double*, 12>& slot_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv2_masked(
        int i, int j, int k, int l,
        unsigned eval_center_mask,
        const std::array<double*, 144>& slot_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    QuartetAtomHessianPlan plan_deriv2_atoms(
        int i, int j, int k, int l,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    QuartetAtomHessianPlan plan_deriv2_atoms_3c(
        int s1, int s2, int s3,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    QuartetAtomHessianPlan plan_deriv2_atoms_2c(
        int p, int q,
        const SchwarzBounds* bounds = nullptr,
        double threshold = 0.0,
        double density_factor = 1.0) const;

    bool compute_deriv2_atoms(
        int i, int j, int k, int l,
        const QuartetAtomHessianPlan& plan,
        const std::array<double*, 144>& group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv2_atoms_3c(
        int s1, int s2, int s3,
        const QuartetAtomHessianPlan& plan,
        const std::array<double*, 144>& group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    bool compute_deriv2_atoms_2c(
        int p, int q,
        const QuartetAtomHessianPlan& plan,
        const std::array<double*, 144>& group_out,
        Workspace& ws,
        double cutoff = -1.0) const;

    // -----------------------------------------------------------------------
    // Whole-matrix and shell-slice block evaluation helpers
    // -----------------------------------------------------------------------

    void compute_matrix(double* out, Workspace& ws) const;

    void compute_matrix_block(
        int bra_sh_begin, int bra_sh_end,
        int ket_sh_begin, int ket_sh_end,
        double* out,
        Workspace& ws,
        double cutoff = -1.0) const;

    void compute3c_block(
        int s1_begin, int s1_end,
        int s2_begin, int s2_end,
        int s3_begin, int s3_end,
        double* out,
        Workspace& ws,
        double cutoff = -1.0) const;

private:
    friend struct detail::InternalAccess;
    struct Impl;
    Impl& impl();
    const Impl& impl() const;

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
    void set_param_slot_checked(detail::OperatorParamSlot slot);
};

}  // namespace libaoint
