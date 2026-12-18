// SPDX-License-Identifier: Apache-2.0
//
// Orthogonal direct density-matrix contraction drivers and reusable multi-chunk
// contractors over 4-centre two-electron integrals (`contract_fock*`,
// `contract_2body_deriv1*`, `contract_2body_deriv2*`, `FockContractor`,
// `TwoBodyDerivContractor`).

#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "context_internal.hpp"
#include "engine_params.hpp"
#include "workspace_internal.hpp"

#include "engine/contraction_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint {

namespace {

bool is_exact_symmetric_matrix(const double* D, std::size_t nbf) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

bool buffers_overlap_ranges(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_shell_block_norms_values(const ShellBlockNorms& dn, const char* caller)
{
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

const ShellBlockNorms& resolve_shell_block_norms(
    const BasisContext& basis,
    const double* D,
    const ShellBlockNorms* dnorms,
    ShellBlockNorms& local_storage,
    const char* caller)
{
    if (dnorms != nullptr) {
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dnorms->nshells != nsh ||
            dnorms->nbf != basis.nbf() ||
            dnorms->pair_max.size() != n * n ||
            dnorms->pair_l1.size() != n * n ||
            dnorms->row_max.size() != n ||
            dnorms->row_l1_max.size() != n) {
            throw std::invalid_argument(
                std::string(caller) + ": ShellBlockNorms dimension mismatch");
        }
        validate_shell_block_norms_values(*dnorms, caller);
        return *dnorms;
    }
    local_storage = compute_shell_block_norms(basis, D);
    return local_storage;
}

void check_bra_pair_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t total_bra_pairs,
    const char* caller)
{
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            std::string(caller) + ": bra pair range exceeds [0, num_bra_pairs()]");
    }
}

inline std::size_t tri_pair_index_unchecked(int i, int j) noexcept
{
    const int p = (i >= j) ? i : j;
    const int q = (i >= j) ? j : i;
    return static_cast<std::size_t>(p) * (static_cast<std::size_t>(p) + 1u) / 2u +
           static_cast<std::size_t>(q);
}

inline void decode_tri_pair(std::size_t ij, int& out_i, int& out_j) noexcept
{
    int i = static_cast<int>(
        (std::sqrt(8.0 * static_cast<double>(ij) + 1.0) - 1.0) * 0.5);
    while (i > 0 &&
           static_cast<std::size_t>(i) * (static_cast<std::size_t>(i) + 1u) / 2u > ij) {
        --i;
    }
    while (static_cast<std::size_t>(i + 1) * (static_cast<std::size_t>(i) + 2u) / 2u <= ij) {
        ++i;
    }
    out_i = i;
    out_j = static_cast<int>(
        ij - static_cast<std::size_t>(i) * (static_cast<std::size_t>(i) + 1u) / 2u);
}

inline std::size_t shell_size_at(
    const std::vector<std::size_t>& shell2bf,
    std::size_t nbf,
    std::size_t sh) noexcept
{
    const std::size_t next_off = (sh + 1u < shell2bf.size()) ? shell2bf[sh + 1u] : nbf;
    return next_off - shell2bf[sh];
}

template <class Fn>
void for_each_unscreened_quartet_in_range(
    int nshells,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    Fn&& fn)
{
    if (bra_pair_begin >= bra_pair_end || nshells <= 0) return;
    int i_start = 0;
    int j_start = 0;
    decode_tri_pair(bra_pair_begin, i_start, j_start);
    std::size_t ij = bra_pair_begin;
    for (int i = i_start; i < nshells && ij < bra_pair_end; ++i) {
        const int j0 = (i == i_start) ? j_start : 0;
        for (int j = j0; j <= i && ij < bra_pair_end; ++j, ++ij) {
            for (int k = 0; k <= i; ++k) {
                const int lmax = (k == i) ? j : k;
                for (int l = 0; l <= lmax; ++l) {
                    fn(i, j, k, l);
                }
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// FockContractor (`deriv_order == 0`, O(chunk) `contract_range`)
// ---------------------------------------------------------------------------

struct FockContractor::Impl {
    Evaluator ev;
    explicit Impl(const Evaluator& e) : ev(e) {}
    const double* D = nullptr;
    std::size_t nbf = 0;
    std::size_t mat_elems = 0;
    std::size_t total_bra_pairs = 0;
    bool cfg_want_j = true;
    bool cfg_want_k = true;
    bool d_is_sym = true;
    bool active = false;
    bool has_schwarz = false;
    double abs_ps = 1.0;
    double eff_cutoff = 0.0;
    ShellBlockNorms dn;
    std::vector<ShellPairBoundEntry> sig_pairs;
    std::vector<std::int32_t> sig_idx_of_tri;

    void execute_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        double* J,
        double* K,
        Workspace& ws,
        const char* caller) const
    {
        check_bra_pair_range(bra_pair_begin, bra_pair_end, total_bra_pairs, caller);
        if (mat_elems == 0) return;

        const bool want_J = (J != nullptr);
        const bool want_K = (K != nullptr);
        if (!want_J && !want_K) return;
        if ((want_J && !cfg_want_j) || (want_K && !cfg_want_k)) {
            throw std::invalid_argument(
                std::string(caller) +
                ": requested J/K buffer was not enabled when constructing FockContractor");
        }
        if ((want_J && buffers_overlap_ranges(D, mat_elems, J, mat_elems)) ||
            (want_K && buffers_overlap_ranges(D, mat_elems, K, mat_elems)) ||
            (want_J && want_K && buffers_overlap_ranges(J, mat_elems, K, mat_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": D, J, and K buffers must not overlap");
        }
        if (want_J) std::fill_n(J, mat_elems, 0.0);
        if (want_K) std::fill_n(K, mat_elems, 0.0);
        if (!active || bra_pair_begin == bra_pair_end) return;

        auto& cscr = detail::impl_of(ws).contract_scratch;
        const std::size_t max_eri = ev.max_shellset_size();
        if (cscr.size() < max_eri) cscr.resize(max_eri);
        double* const eri_buf = cscr.data();
        const auto& shell2bf = ev.bra_basis().shell2bf();

        auto eval_and_contract_quartet = [&](int i, int j, int k, int l, double dfac) {
            if (!(dfac > 0.0)) return;
            const double q_cut =
                (!has_schwarz && eff_cutoff > 0.0) ? (eff_cutoff / dfac) : 0.0;
            if (!ev.compute2(i, j, k, l, eri_buf, ws, q_cut)) return;

            const auto si = static_cast<std::size_t>(i);
            const auto sj = static_cast<std::size_t>(j);
            const auto sk = static_cast<std::size_t>(k);
            const auto sl = static_cast<std::size_t>(l);
            const double deg =
                ((i == j) ? 0.5 : 1.0) *
                ((k == l) ? 0.5 : 1.0) *
                ((i == k && j == l) ? 0.5 : 1.0);

            engine::scatter_fock_quartet(
                nbf,
                shell_size_at(shell2bf, nbf, si),
                shell_size_at(shell2bf, nbf, sj),
                shell_size_at(shell2bf, nbf, sk),
                shell_size_at(shell2bf, nbf, sl),
                shell2bf[si], shell2bf[sj], shell2bf[sk], shell2bf[sl],
                deg, eri_buf, D, d_is_sym,
                want_J ? J : nullptr,
                want_K ? K : nullptr);
        };

        if (has_schwarz) {
            const std::size_t np = sig_pairs.size();
            for (std::size_t bra_tri = bra_pair_begin; bra_tri < bra_pair_end; ++bra_tri) {
                const std::int32_t p_idx = sig_idx_of_tri[bra_tri];
                if (p_idx < 0) continue;
                const auto& bp = sig_pairs[static_cast<std::size_t>(p_idx)];
                const double bra_d_max = dn.fock_bra_bound(bp.i, bp.j, want_J, want_K);
                if (!(bra_d_max > 0.0)) continue;
                const double ket_min_norm =
                    (eff_cutoff > 0.0) ? (eff_cutoff / (bp.norm * abs_ps * bra_d_max)) : 0.0;

                for (std::size_t q = 0; q < np; ++q) {
                    const auto& kp = sig_pairs[q];
                    if (kp.norm < ket_min_norm) break;
                    const std::size_t ket_tri = tri_pair_index_unchecked(kp.i, kp.j);
                    if (ket_tri > bra_tri) continue;
                    const double dfac =
                        dn.fock_quartet_factor(bp.i, bp.j, kp.i, kp.j, want_J, want_K);
                    if (eff_cutoff > 0.0 && bp.norm * kp.norm * abs_ps * dfac < eff_cutoff) {
                        continue;
                    }
                    eval_and_contract_quartet(bp.i, bp.j, kp.i, kp.j, dfac);
                }
            }
        } else {
            for_each_unscreened_quartet_in_range(
                dn.nshells, bra_pair_begin, bra_pair_end,
                [&](int i, int j, int k, int l) {
                    eval_and_contract_quartet(
                        i, j, k, l, dn.fock_quartet_factor(i, j, k, l, want_J, want_K));
                });
        }

        if (want_J) {
            engine::symmetrize_folded_fock_matrix(nbf, J);
        }
        if (want_K && d_is_sym) {
            engine::symmetrize_folded_fock_matrix(nbf, K);
        }
    }
};

FockContractor::FockContractor(
    const Evaluator& ev,
    const double* D,
    bool want_j,
    bool want_k,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const char* const kCaller = "libaoint::FockContractor";
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::contract_fock: requires BraKet::xx_xx and deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::logic_error(
            "libaoint::contract_fock: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::contract_fock: cutoff must be finite");
    }

    auto state = std::make_shared<Impl>(ev);
    state->D = D;
    state->nbf = basis.nbf();
    state->mat_elems = detail::checked_mul(state->nbf, state->nbf, kCaller);
    state->total_bra_pairs = ev.num_bra_pairs();
    state->cfg_want_j = want_j;
    state->cfg_want_k = want_k;

    if (state->mat_elems > 0 && (want_j || want_k)) {
        if (D == nullptr) {
            throw std::invalid_argument("libaoint::contract_fock: null density matrix");
        }
        state->d_is_sym = is_exact_symmetric_matrix(D, state->nbf);
        state->abs_ps = std::abs(ev.prescaled_by());
        state->eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();

        if (!zero_op && state->abs_ps > 0.0) {
            ShellBlockNorms local_dn;
            const ShellBlockNorms& resolved =
                resolve_shell_block_norms(basis, D, dnorms, local_dn, "libaoint::contract_fock");
            state->dn = (dnorms != nullptr) ? resolved : std::move(local_dn);

            if (state->dn.global_l1_max > 0.0) {
                state->active = true;
                const SchwarzBounds* sb = state->ev.schwarz_bounds();
                if (sb != nullptr) {
                    state->has_schwarz = true;
                    state->sig_pairs = sb->significant_pairs_d0(
                        state->eff_cutoff, state->dn, want_j, want_k, state->abs_ps);
                    state->sig_idx_of_tri.assign(state->total_bra_pairs, -1);
                    const std::size_t np = state->sig_pairs.size();
                    for (std::size_t p = 0; p < np; ++p) {
                        const auto& bp = state->sig_pairs[p];
                        if (!(bp.norm > 0.0)) break;
                        if (state->dn.fock_bra_bound(bp.i, bp.j, want_j, want_k) > 0.0) {
                            const std::size_t tri = tri_pair_index_unchecked(bp.i, bp.j);
                            state->sig_idx_of_tri[tri] = static_cast<std::int32_t>(p);
                        }
                    }
                }
            }
        }
    }
    impl_ = std::move(state);
}

std::size_t FockContractor::nbf() const noexcept { return impl_ ? impl_->nbf : 0u; }
std::size_t FockContractor::num_bra_pairs() const noexcept
{
    return impl_ ? impl_->total_bra_pairs : 0u;
}
bool FockContractor::density_is_symmetric() const noexcept
{
    return impl_ ? impl_->d_is_sym : true;
}

void FockContractor::contract(double* J, double* K, Workspace& ws) const
{
    contract_range(0u, num_bra_pairs(), J, K, ws);
}

void FockContractor::contract_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    double* J,
    double* K,
    Workspace& ws) const
{
    if (!impl_) {
        throw std::logic_error("libaoint::FockContractor: operation on moved-from instance");
    }
    impl_->execute_range(
        bra_pair_begin, bra_pair_end, J, K, ws, "libaoint::FockContractor::contract_range");
}

void contract_fock(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_fock_range(ev, 0u, ev.num_bra_pairs(), D, J, K, ws, cutoff, dnorms);
}

void contract_fock_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const char* const kCaller = "libaoint::contract_fock";
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::contract_fock: requires BraKet::xx_xx and deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::logic_error(
            "libaoint::contract_fock: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::contract_fock: cutoff must be finite");
    }
    check_bra_pair_range(bra_pair_begin, bra_pair_end, ev.num_bra_pairs(), kCaller);

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul(nbf, nbf, kCaller);
    if (mat_elems == 0) return;

    const bool want_J = (J != nullptr);
    const bool want_K = (K != nullptr);
    if (!want_J && !want_K) return;
    if (D == nullptr) {
        throw std::invalid_argument("libaoint::contract_fock: null density matrix");
    }
    if ((want_J && buffers_overlap_ranges(D, mat_elems, J, mat_elems)) ||
        (want_K && buffers_overlap_ranges(D, mat_elems, K, mat_elems)) ||
        (want_J && want_K && buffers_overlap_ranges(J, mat_elems, K, mat_elems))) {
        throw std::invalid_argument(
            "libaoint::contract_fock: D, J, and K buffers must not overlap");
    }
    if (zero_op || bra_pair_begin == bra_pair_end) {
        if (want_J) std::fill_n(J, mat_elems, 0.0);
        if (want_K) std::fill_n(K, mat_elems, 0.0);
        return;
    }

    const FockContractor contractor(ev, D, want_J, want_K, cutoff, dnorms);
    contractor.contract_range(bra_pair_begin, bra_pair_end, J, K, ws);
}

// ---------------------------------------------------------------------------
// Unified `template <int Order>` 1st & 2nd nuclear derivative contraction
// and `TwoBodyDerivContractor`
// ---------------------------------------------------------------------------

namespace {

template <int Order>
struct DerivOrderTraits;

template <>
struct DerivOrderTraits<1> {
    static constexpr const char* kCaller = "libaoint::contract_2body_deriv1";
    static constexpr const char* kReqMsg =
        "libaoint::contract_2body_deriv1: requires BraKet::xx_xx and deriv_order == 1";
    static constexpr const char* kNullOutMsg =
        "libaoint::contract_2body_deriv1: null grad_out buffer";
    static constexpr const char* kOverlapMsg =
        "libaoint::contract_2body_deriv1: D and grad_out buffers must not overlap";
    static constexpr std::size_t kScratchBlocks = 13u;

    static std::size_t output_elems(std::size_t ncoord_tot)
    {
        return ncoord_tot;
    }
};

template <>
struct DerivOrderTraits<2> {
    static constexpr const char* kCaller = "libaoint::contract_2body_deriv2";
    static constexpr const char* kReqMsg =
        "libaoint::contract_2body_deriv2: requires BraKet::xx_xx and deriv_order == 2";
    static constexpr const char* kNullOutMsg =
        "libaoint::contract_2body_deriv2: null hess_out buffer";
    static constexpr const char* kOverlapMsg =
        "libaoint::contract_2body_deriv2: D and hess_out buffers must not overlap";
    static constexpr std::size_t kScratchBlocks = 79u;

    static std::size_t output_elems(std::size_t ncoord_tot)
    {
        return detail::checked_mul(ncoord_tot, ncoord_tot, kCaller);
    }
};

template <int Order>
void contract_deriv_quartet_kernel(
    const Evaluator& ev,
    const BasisContext& basis,
    const SchwarzBounds* sb,
    bool use_sb,
    bool pre_screened,
    double eff_cutoff,
    double abs_ps,
    double j_scale,
    double k_scale,
    const double* D,
    bool d_is_sym,
    const ShellBlockNorms& dn,
    int natoms,
    std::size_t ncoord_tot,
    int i, int j, int k, int l,
    std::uint8_t init_axes,
    double* w_tile,
    double* grp_base,
    double* deriv_out,
    Workspace& ws)
{
    const std::size_t nbf = basis.nbf();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();

    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);

    if (!pre_screened) {
        const double l1_bnd = dn.energy_quartet_factor(i, j, k, l, j_scale, k_scale);
        if (!(l1_bnd > 0.0)) return;
        if (use_sb && eff_cutoff > 0.0) {
            if constexpr (Order == 1) {
                if (sb->max_quartet_bound_d1(i, j, k, l) * abs_ps * l1_bnd < 0.5 * eff_cutoff) {
                    return;
                }
            } else {
                if (16.0 * sb->max_quartet_bound_d2(i, j, k, l) * abs_ps * l1_bnd < eff_cutoff) {
                    return;
                }
            }
        }
        const int ai = shell2atom[si];
        if (ai >= 0 &&
            ai == shell2atom[sj] &&
            ai == shell2atom[sk] &&
            ai == shell2atom[sl]) {
            return;
        }
    }

    const std::size_t ni = shell_size_at(shell2bf, nbf, si);
    const std::size_t nj = shell_size_at(shell2bf, nbf, sj);
    const std::size_t nk = shell_size_at(shell2bf, nbf, sk);
    const std::size_t nl = shell_size_at(shell2bf, nbf, sl);
    const double w_l1 = engine::build_quartet_energy_weights(
        nbf, ni, nj, nk, nl,
        shell2bf[si], shell2bf[sj], shell2bf[sk], shell2bf[sl],
        ShellBlockNorms::canonical_multiplicity(i, j, k, l),
        D, d_is_sym, j_scale, k_scale, w_tile);
    if (!(w_l1 > 0.0)) return;

    const std::size_t out_size = ni * nj * nk * nl;

    if constexpr (Order == 1) {
        const QuartetAtomPlan plan = ev.plan_deriv1_atoms(
            i, j, k, l, init_axes, use_sb ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || plan.active_axes == 0u) return;

        std::array<double*, 12> group_ptrs{};
        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            const std::uint8_t gmask = plan.axis_mask_of_group[static_cast<std::size_t>(g)];
            for (int ax = 0; ax < 3; ++ax) {
                if (gmask & (1u << ax)) {
                    group_ptrs[static_cast<std::size_t>(3 * g + ax)] =
                        grp_base + static_cast<std::size_t>(3 * g + ax) * out_size;
                }
            }
        }

        const double q_cut =
            (eff_cutoff > 0.0 && !use_sb) ? (eff_cutoff / (w_l1 * abs_ps)) : 0.0;
        if (!ev.compute_deriv1_atoms(i, j, k, l, plan, group_ptrs.data(), ws, q_cut)) {
            return;
        }

        double g_grad[4][3]{};
        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            for (int ax = 0; ax < 3; ++ax) {
                const double* b_ptr = group_ptrs[static_cast<std::size_t>(3 * g + ax)];
                if (b_ptr != nullptr) {
                    g_grad[g][ax] = engine::dot_contiguous_simd(w_tile, b_ptr, out_size);
                }
            }
        }
        engine::recover_skipped_atom_grad(plan.group_count, plan.skipped_group, g_grad);

        for (int g = 0; g < plan.group_count; ++g) {
            const int atom = plan.atom_of_group[static_cast<std::size_t>(g)];
            if (atom >= 0 && atom < natoms) {
                double* dst = deriv_out + 3u * static_cast<std::size_t>(atom);
                dst[0] += g_grad[g][0];
                dst[1] += g_grad[g][1];
                dst[2] += g_grad[g][2];
            }
        }
    } else {
        (void)init_axes;
        const QuartetAtomHessianPlan plan = ev.plan_deriv2_atoms(
            i, j, k, l, use_sb ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || !plan.any_active) return;

        const int ncoord = 3 * plan.group_count;
        std::array<double*, 144> group_ptrs{};
        std::size_t n_alloc = 0;
        for (int p = 0; p < ncoord; ++p) {
            if ((p / 3) == plan.skipped_group) continue;
            for (int q = p; q < ncoord; ++q) {
                if ((q / 3) == plan.skipped_group) continue;
                if (plan.is_block_active(p, q)) {
                    group_ptrs[static_cast<std::size_t>(p * 12 + q)] =
                        grp_base + (n_alloc++) * out_size;
                }
            }
        }

        const double q_cut =
            (eff_cutoff > 0.0 && !use_sb) ? (eff_cutoff / (16.0 * w_l1 * abs_ps)) : 0.0;
        if (!ev.compute_deriv2_atoms(i, j, k, l, plan, group_ptrs, ws, q_cut)) {
            return;
        }

        double h_grp[12][12]{};
        for (int p = 0; p < ncoord; ++p) {
            if ((p / 3) == plan.skipped_group) continue;
            for (int q = p; q < ncoord; ++q) {
                if ((q / 3) == plan.skipped_group) continue;
                const double* b_ptr = group_ptrs[static_cast<std::size_t>(p * 12 + q)];
                if (b_ptr != nullptr) {
                    const double val = engine::dot_contiguous_simd(w_tile, b_ptr, out_size);
                    h_grp[p][q] = val;
                    h_grp[q][p] = val;
                }
            }
        }
        engine::recover_skipped_atom_hess(plan.group_count, plan.skipped_group, h_grp);

        for (int g1 = 0; g1 < plan.group_count; ++g1) {
            const int a1 = plan.atom_of_group[static_cast<std::size_t>(g1)];
            if (a1 < 0 || a1 >= natoms) continue;
            for (int g2 = 0; g2 < plan.group_count; ++g2) {
                const int a2 = plan.atom_of_group[static_cast<std::size_t>(g2)];
                if (a2 < 0 || a2 >= natoms) continue;
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    double* dst_row =
                        deriv_out +
                        (3u * static_cast<std::size_t>(a1) + static_cast<std::size_t>(ax1)) *
                            ncoord_tot +
                        3u * static_cast<std::size_t>(a2);
                    const double* src_row = h_grp[3 * g1 + ax1] + 3 * g2;
                    dst_row[0] += src_row[0];
                    dst_row[1] += src_row[1];
                    dst_row[2] += src_row[2];
                }
            }
        }
    }
}

}  // namespace

struct TwoBodyDerivContractor::Impl {
    Evaluator ev;
    explicit Impl(const Evaluator& e) : ev(e) {}
    const double* D = nullptr;
    int order = 1;
    int natoms = 0;
    std::size_t nbf = 0;
    std::size_t mat_elems = 0;
    std::size_t ncoord_tot = 0;
    std::size_t out_elems = 0;
    std::size_t total_bra_pairs = 0;
    double j_scale = 1.0;
    double k_scale = 0.0;
    double abs_ps = 1.0;
    double eff_cutoff = 0.0;
    bool d_is_sym = true;
    bool active = false;
    bool use_sb = false;
    std::shared_ptr<const ShellBlockNorms> dn_ptr;
    std::optional<Deriv1Screener> d1_screener;
    std::optional<Deriv2Screener> d2_screener;

    template <int Order>
    void execute_order_range(
        std::size_t bra_pair_begin,
        std::size_t bra_pair_end,
        double* deriv_out,
        Workspace& ws) const
    {
        using Traits = DerivOrderTraits<Order>;
        check_bra_pair_range(bra_pair_begin, bra_pair_end, total_bra_pairs, Traits::kCaller);
        if (natoms <= 0) return;
        if (deriv_out == nullptr) {
            throw std::invalid_argument(Traits::kNullOutMsg);
        }
        if (nbf > 0 && buffers_overlap_ranges(D, mat_elems, deriv_out, out_elems)) {
            throw std::invalid_argument(Traits::kOverlapMsg);
        }
        std::fill_n(deriv_out, out_elems, 0.0);
        if (!active || bra_pair_begin == bra_pair_end) return;

        auto& ws_impl = detail::impl_of(ws);
        auto& cscr = ws_impl.contract_scratch;
        const std::size_t max_sz = ev.max_shellset_size();
        const std::size_t need_scr =
            detail::checked_mul(Traits::kScratchBlocks, max_sz, Traits::kCaller);
        if (cscr.size() < need_scr) cscr.resize(need_scr);
        double* const w_tile = cscr.data();
        double* const grp_base = cscr.data() + max_sz;

        const BasisContext& basis = ev.bra_basis();
        const SchwarzBounds* sb = ev.schwarz_bounds();
        const ShellBlockNorms& dn = *dn_ptr;

        if constexpr (Order == 1) {
            if (d1_screener.has_value()) {
                auto& scr = ws_impl.d1_screener_scratch;
                auto& row = ws_impl.d1_row_scratch;
                for (std::size_t ij = bra_pair_begin; ij < bra_pair_end; ++ij) {
                    d1_screener->scan_bra_pair(ij, scr, row);
                    for (const auto& cand : row) {
                        contract_deriv_quartet_kernel<1>(
                            ev, basis, sb, use_sb, /*pre_screened=*/true,
                            eff_cutoff, abs_ps, j_scale, k_scale,
                            D, d_is_sym, dn, natoms, ncoord_tot,
                            cand.i, cand.j, cand.k, cand.l, cand.axis_mask,
                            w_tile, grp_base, deriv_out, ws);
                    }
                }
                return;
            }
        } else {
            if (d2_screener.has_value()) {
                auto& scr = ws_impl.d2_screener_scratch;
                auto& row = ws_impl.d2_row_scratch;
                for (std::size_t ij = bra_pair_begin; ij < bra_pair_end; ++ij) {
                    d2_screener->scan_bra_pair(ij, scr, row);
                    for (const auto& cand : row) {
                        contract_deriv_quartet_kernel<2>(
                            ev, basis, sb, use_sb, /*pre_screened=*/true,
                            eff_cutoff, abs_ps, j_scale, k_scale,
                            D, d_is_sym, dn, natoms, ncoord_tot,
                            cand.i, cand.j, cand.k, cand.l, 0x07u,
                            w_tile, grp_base, deriv_out, ws);
                    }
                }
                return;
            }
        }

        for_each_unscreened_quartet_in_range(
            dn.nshells, bra_pair_begin, bra_pair_end,
            [&](int i, int j, int k, int l) {
                contract_deriv_quartet_kernel<Order>(
                    ev, basis, sb, use_sb, /*pre_screened=*/false,
                    eff_cutoff, abs_ps, j_scale, k_scale,
                    D, d_is_sym, dn, natoms, ncoord_tot,
                    i, j, k, l, 0x07u,
                    w_tile, grp_base, deriv_out, ws);
            });
    }

    template <int Order>
    static std::shared_ptr<const Impl> build(
        const Evaluator& ev,
        const double* D,
        double j_scale,
        double k_scale,
        double cutoff,
        const ShellBlockNorms* dnorms,
        bool build_tables_when_active)
    {
        using Traits = DerivOrderTraits<Order>;
        const bool zero_op = ev.is_zero_operator();
        if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != Order) {
            throw std::logic_error(Traits::kReqMsg);
        }
        const BasisContext& basis = ev.bra_basis();
        if (!basis.same_shells(ev.ket_basis()) ||
            !detail::same_atom_map(basis, ev.ket_basis())) {
            throw std::logic_error(
                std::string(Traits::kCaller) + ": bra_basis and ket_basis must match");
        }
        if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
            throw std::invalid_argument(
                std::string(Traits::kCaller) + ": j_scale and k_scale must be finite");
        }
        if (!std::isfinite(cutoff)) {
            throw std::invalid_argument(
                std::string(Traits::kCaller) + ": cutoff must be finite");
        }

        auto state = std::make_shared<Impl>(ev);
        state->D = D;
        state->order = Order;
        state->natoms = basis.natoms();
        state->nbf = basis.nbf();
        state->total_bra_pairs = ev.num_bra_pairs();
        state->j_scale = j_scale;
        state->k_scale = k_scale;

        if (state->natoms <= 0) return state;

        state->ncoord_tot = detail::checked_mul(
            3u, static_cast<std::size_t>(state->natoms), Traits::kCaller);
        state->out_elems = Traits::output_elems(state->ncoord_tot);

        if (state->nbf > 0) {
            if (D == nullptr) {
                throw std::invalid_argument(
                    std::string(Traits::kCaller) + ": null density matrix");
            }
            state->mat_elems = detail::checked_mul(state->nbf, state->nbf, Traits::kCaller);
        } else {
            return state;
        }

        if (!build_tables_when_active || zero_op || (j_scale == 0.0 && k_scale == 0.0)) {
            return state;
        }
        state->abs_ps = std::abs(ev.prescaled_by());
        if (!(state->abs_ps > 0.0)) return state;

        state->d_is_sym = is_exact_symmetric_matrix(D, state->nbf);
        ShellBlockNorms local_dn;
        const ShellBlockNorms& resolved =
            resolve_shell_block_norms(basis, D, dnorms, local_dn, Traits::kCaller);
        state->dn_ptr = (dnorms != nullptr)
                            ? std::make_shared<const ShellBlockNorms>(resolved)
                            : std::make_shared<const ShellBlockNorms>(std::move(local_dn));
        if (!(state->dn_ptr->global_l1_max > 0.0)) return state;

        state->active = true;
        state->eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
        const SchwarzBounds* sb = state->ev.schwarz_bounds();

        if constexpr (Order == 1) {
            state->use_sb =
                (sb != nullptr && sb->has_deriv1() && detail::same_atom_map(sb->basis(), basis));
            if (state->use_sb && state->eff_cutoff > 0.0) {
                state->d1_screener.emplace(
                    *sb, state->eff_cutoff, state->dn_ptr,
                    j_scale, k_scale, /*use_l1_norms=*/true, state->abs_ps);
            }
        } else {
            state->use_sb =
                (sb != nullptr && sb->has_deriv2() && std::isfinite(16.0 * state->abs_ps) &&
                 detail::same_atom_map(sb->basis(), basis));
            if (state->use_sb && state->eff_cutoff > 0.0) {
                state->d2_screener.emplace(
                    *sb, state->eff_cutoff, state->dn_ptr,
                    j_scale, k_scale,
                    /*skip_same_atom_quartets=*/true, /*use_l1_norms=*/true,
                    16.0 * state->abs_ps);
            }
        }
        return state;
    }
};

namespace {

template <int Order>
void contract_2body_deriv_range_impl(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* deriv_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    using Traits = DerivOrderTraits<Order>;
    const bool non_empty_range = (bra_pair_begin < bra_pair_end);
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != Order) {
        throw std::logic_error(Traits::kReqMsg);
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        !detail::same_atom_map(basis, ev.ket_basis())) {
        throw std::logic_error(
            std::string(Traits::kCaller) + ": bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            std::string(Traits::kCaller) + ": j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            std::string(Traits::kCaller) + ": cutoff must be finite");
    }
    check_bra_pair_range(bra_pair_begin, bra_pair_end, ev.num_bra_pairs(), Traits::kCaller);

    const int natoms = basis.natoms();
    if (natoms <= 0) return;
    const std::size_t ncoord_tot =
        detail::checked_mul(3u, static_cast<std::size_t>(natoms), Traits::kCaller);
    const std::size_t out_elems = Traits::output_elems(ncoord_tot);
    if (deriv_out == nullptr) {
        throw std::invalid_argument(Traits::kNullOutMsg);
    }
    const std::size_t nbf = basis.nbf();
    if (nbf > 0) {
        if (D == nullptr) {
            throw std::invalid_argument(
                std::string(Traits::kCaller) + ": null density matrix");
        }
        const std::size_t mat_elems = detail::checked_mul(nbf, nbf, Traits::kCaller);
        if (buffers_overlap_ranges(D, mat_elems, deriv_out, out_elems)) {
            throw std::invalid_argument(Traits::kOverlapMsg);
        }
    }
    if (nbf == 0 || zero_op || !non_empty_range || (j_scale == 0.0 && k_scale == 0.0)) {
        std::fill_n(deriv_out, out_elems, 0.0);
        return;
    }

    const TwoBodyDerivContractor contractor(ev, D, j_scale, k_scale, cutoff, dnorms);
    contractor.contract_range(bra_pair_begin, bra_pair_end, deriv_out, ws);
}

}  // namespace

TwoBodyDerivContractor::TwoBodyDerivContractor(
    const Evaluator& ev,
    const double* D,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    if (ev.braket() != BraKet::xx_xx || (ev.deriv_order() != 1 && ev.deriv_order() != 2)) {
        throw std::logic_error(
            "libaoint::TwoBodyDerivContractor: requires BraKet::xx_xx and deriv_order == 1 or 2");
    }
    if (ev.deriv_order() == 1) {
        impl_ = Impl::build<1>(
            ev, D, j_scale, k_scale, cutoff, dnorms, /*build_tables_when_active=*/true);
    } else {
        impl_ = Impl::build<2>(
            ev, D, j_scale, k_scale, cutoff, dnorms, /*build_tables_when_active=*/true);
    }
}

int TwoBodyDerivContractor::deriv_order() const noexcept { return impl_ ? impl_->order : 0; }
int TwoBodyDerivContractor::natoms() const noexcept { return impl_ ? impl_->natoms : 0; }
std::size_t TwoBodyDerivContractor::output_size() const noexcept
{
    return impl_ ? impl_->out_elems : 0u;
}
std::size_t TwoBodyDerivContractor::num_bra_pairs() const noexcept
{
    return impl_ ? impl_->total_bra_pairs : 0u;
}

void TwoBodyDerivContractor::contract(double* deriv_out, Workspace& ws) const
{
    contract_range(0u, num_bra_pairs(), deriv_out, ws);
}

void TwoBodyDerivContractor::contract_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    double* deriv_out,
    Workspace& ws) const
{
    if (!impl_) {
        throw std::logic_error(
            "libaoint::TwoBodyDerivContractor: operation on moved-from instance");
    }
    if (impl_->order == 1) {
        impl_->execute_order_range<1>(bra_pair_begin, bra_pair_end, deriv_out, ws);
    } else {
        impl_->execute_order_range<2>(bra_pair_begin, bra_pair_end, deriv_out, ws);
    }
}

void contract_2body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv_range_impl<1>(
        ev, 0u, ev.num_bra_pairs(), D, grad_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void contract_2body_deriv1_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv_range_impl<1>(
        ev, bra_pair_begin, bra_pair_end, D, grad_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void contract_2body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv_range_impl<2>(
        ev, 0u, ev.num_bra_pairs(), D, hess_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void contract_2body_deriv2_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv_range_impl<2>(
        ev, bra_pair_begin, bra_pair_end, D, hess_out, ws, j_scale, k_scale, cutoff, dnorms);
}

}  // namespace libaoint
