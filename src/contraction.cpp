// SPDX-License-Identifier: Apache-2.0
//
// Orthogonal direct density-matrix contraction drivers over 4-centre
// two-electron integrals (`contract_fock*`, `contract_2body_deriv1*`,
// `contract_2body_deriv2*`).
//
// Implemented purely on top of the public `Evaluator`, `SchwarzBounds`, and
// `BasisContext` interfaces plus `engine/contraction_kernels.hpp` and
// `Workspace` scratch storage (no dependency on `Evaluator::Impl` or
// `SchwarzBounds::Impl`).

#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "engine_params.hpp"
#include "workspace_internal.hpp"

#include "engine/contraction_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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
                    std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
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
    std::size_t ij = 0;
    for (int i = 0; i < nshells && ij < bra_pair_end; ++i) {
        for (int j = 0; j <= i; ++j, ++ij) {
            if (ij < bra_pair_begin) continue;
            if (ij >= bra_pair_end) break;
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
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, ev.num_bra_pairs(), "libaoint::contract_fock");

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems =
        detail::checked_mul(nbf, nbf, "libaoint::contract_fock");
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
    if (want_J) std::fill_n(J, mat_elems, 0.0);
    if (want_K) std::fill_n(K, mat_elems, 0.0);
    if (zero_op || bra_pair_begin == bra_pair_end) return;

    const double abs_ps = std::abs(ev.prescaled_by());
    if (!(abs_ps > 0.0)) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        basis, D, dnorms, local_dn, "libaoint::contract_fock");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = detail::impl_of(ws).contract_scratch;
    const std::size_t max_eri = ev.max_shellset_size();
    if (cscr.size() < max_eri) cscr.resize(max_eri);
    double* const eri_buf = cscr.data();

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    const auto& shell2bf = basis.shell2bf();

    auto eval_and_contract_quartet = [&](int i, int j, int k, int l, double dfac) {
        if (!(dfac > 0.0)) return;
        const double q_cut = (sb == nullptr && eff_cutoff > 0.0) ? (eff_cutoff / dfac) : 0.0;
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

    if (sb != nullptr) {
        const auto sig_pairs =
            sb->significant_pairs_d0(eff_cutoff, dn, want_J, want_K, abs_ps);
        const std::size_t np = sig_pairs.size();
        for (std::size_t p = 0; p < np; ++p) {
            const auto& bp = sig_pairs[p];
            if (!(bp.norm > 0.0)) break;
            const std::size_t bra_tri = tri_pair_index_unchecked(bp.i, bp.j);
            if (bra_tri < bra_pair_begin || bra_tri >= bra_pair_end) continue;
            const double bra_d_max = dn.fock_bra_bound(bp.i, bp.j, want_J, want_K);
            if (!(bra_d_max > 0.0)) continue;
            const double ket_min_norm =
                (eff_cutoff > 0.0) ? (eff_cutoff / (bp.norm * abs_ps * bra_d_max)) : 0.0;

            for (std::size_t q = 0; q < np; ++q) {
                const auto& kp = sig_pairs[q];
                if (kp.norm < ket_min_norm) break;
                const std::size_t ket_tri = tri_pair_index_unchecked(kp.i, kp.j);
                if (ket_tri > bra_tri) continue;
                const double dfac = dn.fock_quartet_factor(bp.i, bp.j, kp.i, kp.j, want_J, want_K);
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
    contract_2body_deriv1_range(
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
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            "libaoint::contract_2body_deriv1: requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            "libaoint::contract_2body_deriv1: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv1: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv1: cutoff must be finite");
    }
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, ev.num_bra_pairs(),
        "libaoint::contract_2body_deriv1");

    const int natoms = basis.natoms();
    if (natoms <= 0) return;
    const std::size_t ncoord_tot =
        detail::checked_mul(3u, static_cast<std::size_t>(natoms),
                            "libaoint::contract_2body_deriv1");
    if (grad_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv1: null grad_out buffer");
    }
    const std::size_t nbf = basis.nbf();
    if (nbf > 0) {
        if (D == nullptr) {
            throw std::invalid_argument(
                "libaoint::contract_2body_deriv1: null density matrix");
        }
        const std::size_t mat_elems =
            detail::checked_mul(nbf, nbf, "libaoint::contract_2body_deriv1");
        if (buffers_overlap_ranges(D, mat_elems, grad_out, ncoord_tot)) {
            throw std::invalid_argument(
                "libaoint::contract_2body_deriv1: D and grad_out buffers must not overlap");
        }
    }
    std::fill_n(grad_out, ncoord_tot, 0.0);
    if (nbf == 0) return;
    if (zero_op || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }
    const double abs_ps = std::abs(ev.prescaled_by());
    if (!(abs_ps > 0.0)) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        basis, D, dnorms, local_dn, "libaoint::contract_2body_deriv1");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = detail::impl_of(ws).contract_scratch;
    const std::size_t max_sz = ev.max_shellset_size();
    const std::size_t need_scr =
        detail::checked_mul(13u, max_sz, "libaoint::contract_2body_deriv1");
    if (cscr.size() < need_scr) cscr.resize(need_scr);
    double* const w_tile = cscr.data();
    double* const grp_base = cscr.data() + max_sz;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();
    const bool use_sb_d1 =
        (sb != nullptr && sb->has_deriv1() && sb->basis().shell2atom() == shell2atom);

    auto process_quartet = [&](int i, int j, int k, int l, std::uint8_t init_axes) {
        const double l1_bnd = dn.energy_quartet_factor(i, j, k, l, j_scale, k_scale);
        if (!(l1_bnd > 0.0)) return;
        if (use_sb_d1 && eff_cutoff > 0.0) {
            if (sb->max_quartet_bound_d1(i, j, k, l) * abs_ps * l1_bnd < 0.5 * eff_cutoff) {
                return;
            }
        }

        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>(j);
        const auto sk = static_cast<std::size_t>(k);
        const auto sl = static_cast<std::size_t>(l);
        const int ai = shell2atom[si];
        if (ai >= 0 &&
            ai == shell2atom[sj] &&
            ai == shell2atom[sk] &&
            ai == shell2atom[sl]) {
            return;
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

        const QuartetAtomPlan plan = ev.plan_deriv1_atoms(
            i, j, k, l, init_axes, use_sb_d1 ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || plan.active_axes == 0u) return;

        const std::size_t out_size = ni * nj * nk * nl;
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
            (eff_cutoff > 0.0 && !use_sb_d1) ? (eff_cutoff / (w_l1 * abs_ps)) : 0.0;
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
                double* dst = grad_out + 3u * static_cast<std::size_t>(atom);
                dst[0] += g_grad[g][0];
                dst[1] += g_grad[g][1];
                dst[2] += g_grad[g][2];
            }
        }
    };

    if (use_sb_d1 && eff_cutoff > 0.0) {
        Deriv1Screener screener(
            *sb, eff_cutoff, dn, j_scale, k_scale, /*use_l1_norms=*/true, abs_ps);
        Deriv1ScreenerScratch d1_scr;
        std::vector<Deriv1QuartetCandidate> row;
        for (std::size_t ij = bra_pair_begin; ij < bra_pair_end; ++ij) {
            screener.scan_bra_pair(ij, d1_scr, row);
            for (const auto& cand : row) {
                process_quartet(cand.i, cand.j, cand.k, cand.l, cand.axis_mask);
            }
        }
    } else {
        for_each_unscreened_quartet_in_range(
            dn.nshells, bra_pair_begin, bra_pair_end,
            [&](int i, int j, int k, int l) {
                process_quartet(i, j, k, l, 0x07u);
            });
    }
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
    contract_2body_deriv2_range(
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
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 2) {
        throw std::logic_error(
            "libaoint::contract_2body_deriv2: requires BraKet::xx_xx and deriv_order == 2");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            "libaoint::contract_2body_deriv2: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv2: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv2: cutoff must be finite");
    }
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, ev.num_bra_pairs(),
        "libaoint::contract_2body_deriv2");

    const int natoms = basis.natoms();
    if (natoms <= 0) return;
    const std::size_t ncoord_tot =
        detail::checked_mul(3u, static_cast<std::size_t>(natoms),
                            "libaoint::contract_2body_deriv2");
    const std::size_t hess_elems =
        detail::checked_mul(ncoord_tot, ncoord_tot,
                            "libaoint::contract_2body_deriv2");
    if (hess_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::contract_2body_deriv2: null hess_out buffer");
    }
    const std::size_t nbf = basis.nbf();
    if (nbf > 0) {
        if (D == nullptr) {
            throw std::invalid_argument(
                "libaoint::contract_2body_deriv2: null density matrix");
        }
        const std::size_t mat_elems =
            detail::checked_mul(nbf, nbf, "libaoint::contract_2body_deriv2");
        if (buffers_overlap_ranges(D, mat_elems, hess_out, hess_elems)) {
            throw std::invalid_argument(
                "libaoint::contract_2body_deriv2: D and hess_out buffers must not overlap");
        }
    }
    std::fill_n(hess_out, hess_elems, 0.0);
    if (nbf == 0) return;
    if (zero_op || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }
    const double abs_ps = std::abs(ev.prescaled_by());
    if (!(abs_ps > 0.0)) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        basis, D, dnorms, local_dn, "libaoint::contract_2body_deriv2");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = detail::impl_of(ws).contract_scratch;
    const std::size_t max_sz = ev.max_shellset_size();
    const std::size_t need_scr =
        detail::checked_mul(79u, max_sz, "libaoint::contract_2body_deriv2");
    if (cscr.size() < need_scr) cscr.resize(need_scr);
    double* const w_tile = cscr.data();
    double* const grp_base = cscr.data() + max_sz;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    const auto& shell2bf = basis.shell2bf();
    const auto& shell2atom = basis.shell2atom();
    const bool use_sb_d2 =
        (sb != nullptr && sb->has_deriv2() && std::isfinite(16.0 * abs_ps) &&
         sb->basis().shell2atom() == shell2atom);

    auto process_quartet = [&](int i, int j, int k, int l) {
        const double l1_bnd = dn.energy_quartet_factor(i, j, k, l, j_scale, k_scale);
        if (!(l1_bnd > 0.0)) return;
        if (use_sb_d2 && eff_cutoff > 0.0) {
            if (16.0 * sb->max_quartet_bound_d2(i, j, k, l) * abs_ps * l1_bnd < eff_cutoff) {
                return;
            }
        }

        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>(j);
        const auto sk = static_cast<std::size_t>(k);
        const auto sl = static_cast<std::size_t>(l);
        const int ai = shell2atom[si];
        if (ai >= 0 &&
            ai == shell2atom[sj] &&
            ai == shell2atom[sk] &&
            ai == shell2atom[sl]) {
            return;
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

        const QuartetAtomHessianPlan plan = ev.plan_deriv2_atoms(
            i, j, k, l, use_sb_d2 ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || !plan.any_active) return;

        const std::size_t out_size = ni * nj * nk * nl;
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
            (eff_cutoff > 0.0 && !use_sb_d2) ? (eff_cutoff / (16.0 * w_l1 * abs_ps)) : 0.0;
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
                        hess_out +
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
    };

    if (use_sb_d2 && eff_cutoff > 0.0) {
        Deriv2Screener screener(
            *sb, eff_cutoff, dn, j_scale, k_scale,
            /*skip_same_atom_quartets=*/true, /*use_l1_norms=*/true, 16.0 * abs_ps);
        Deriv2ScreenerScratch d2_scr;
        std::vector<Deriv2QuartetCandidate> row;
        for (std::size_t ij = bra_pair_begin; ij < bra_pair_end; ++ij) {
            screener.scan_bra_pair(ij, d2_scr, row);
            for (const auto& cand : row) {
                process_quartet(cand.i, cand.j, cand.k, cand.l);
            }
        }
    } else {
        for_each_unscreened_quartet_in_range(
            dn.nshells, bra_pair_begin, bra_pair_end,
            [&](int i, int j, int k, int l) {
                process_quartet(i, j, k, l);
            });
    }
}

}  // namespace libaoint
