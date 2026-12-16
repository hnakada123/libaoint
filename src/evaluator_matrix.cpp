// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Evaluator` symmetric tile-scanning whole-matrix / sub-block
// assembly drivers (`compute_matrix`, `compute_matrix_block`, `compute3c_block`)
// and direct density-matrix contraction drivers (`contract_fock*`,
// `contract_2body_deriv1*`, `contract_2body_deriv2*`).

#include "evaluator_internal.hpp"

#include "schwarz_internal.hpp"
#include "engine/simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint {

void Evaluator::compute_matrix(double* out, Workspace& ws) const
{
    (void)require_evaluator_impl(impl_);
    compute_matrix_block(
        0, impl_->bra_basis.nshells(),
        0, impl_->ket_basis.nshells(),
        out, ws, -1.0);
}

void Evaluator::compute_matrix_block(
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->deriv_order != 0) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (impl_->braket != BraKet::x_x && impl_->braket != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    impl_->ensure_ready_for_compute();

    const std::size_t nbf_sub_bra =
        impl_->bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket =
        impl_->ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t ncomp = nshellsets();
    const std::size_t mat_elems =
        detail::checked_mul(nbf_sub_bra, nbf_sub_ket, "libaoint::Evaluator::compute_matrix_block");
    const std::size_t total_elems =
        detail::checked_mul(ncomp, mat_elems, "libaoint::Evaluator::compute_matrix_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute_matrix_block: null output buffer");
    }

    const auto& b_impl = impl_->bra_basis.impl();
    const auto& k_impl = impl_->ket_basis.impl();
    const bool same_ctx = (&b_impl == &k_impl) && (impl_->oper != Operator::opVop);
    const bool is_1body = (impl_->braket == BraKet::x_x);

    const int ov_begin = std::max(bra_sh_begin, ket_sh_begin);
    const int ov_end = std::min(bra_sh_end, ket_sh_end);
    const std::size_t bf_bra_base =
        b_impl.shell2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base =
        k_impl.shell2bf[static_cast<std::size_t>(ket_sh_begin)];

    auto& tile = ws.impl().scratch;
    const std::size_t max_tile =
        detail::checked_mul(ncomp, max_shellset_size(), "libaoint::Evaluator::compute_matrix_block");
    if (tile.size() < max_tile) tile.resize(max_tile);

    for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const std::size_t ni = b_impl.shell_sizes[si];
        const std::size_t off_i = b_impl.shell2bf[si] - bf_bra_base;
        const bool i_in_ov = same_ctx && (i >= ov_begin && i < ov_end);

        for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
            const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
            if (both_in_ov && j > i) continue;

            const auto sj = static_cast<std::size_t>(j);
            const std::size_t nj = k_impl.shell_sizes[sj];
            const std::size_t off_j = k_impl.shell2bf[sj] - bf_ket_base;
            const std::size_t block_sz = ni * nj;

            bool nonzero = true;
            if (is_1body) {
                compute1_compact(i, j, tile.data(), ws);
            } else {
                nonzero = compute2c(i, j, tile.data(), ws, cutoff);
            }

            const std::size_t mirror_off_r =
                both_in_ov ? (b_impl.shell2bf[sj] - bf_bra_base) : 0;
            const std::size_t mirror_off_c =
                both_in_ov ? (k_impl.shell2bf[si] - bf_ket_base) : 0;

            for (std::size_t m = 0; m < ncomp; ++m) {
                double* mat = out + m * mat_elems;
                const double* src = tile.data() + m * block_sz;
                if (nonzero) {
                    for (std::size_t a = 0; a < ni; ++a) {
                        double* row = mat + (off_i + a) * nbf_sub_ket + off_j;
                        std::copy_n(src + a * nj, nj, row);
                    }
                    if (both_in_ov && i != j) {
                        for (std::size_t a = 0; a < ni; ++a) {
                            for (std::size_t b = 0; b < nj; ++b) {
                                mat[(mirror_off_r + b) * nbf_sub_ket + (mirror_off_c + a)] =
                                    src[a * nj + b];
                            }
                        }
                    }
                } else {
                    for (std::size_t a = 0; a < ni; ++a) {
                        std::fill_n(mat + (off_i + a) * nbf_sub_ket + off_j, nj, 0.0);
                    }
                    if (both_in_ov && i != j) {
                        for (std::size_t b = 0; b < nj; ++b) {
                            std::fill_n(mat + (mirror_off_r + b) * nbf_sub_ket + mirror_off_c,
                                        ni, 0.0);
                        }
                    }
                }
            }
        }
    }
}

namespace {

template <bool AuxOnBra>
void compute3c_block_scatter(
    const Evaluator& ev,
    const detail::BasisContextImpl& impl1,
    const detail::BasisContextImpl& impl2,
    const detail::BasisContextImpl& impl3,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    std::size_t n2, std::size_t n3,
    std::size_t vol, std::size_t nsets,
    bool use_pair_sym,
    double* out,
    Workspace& ws,
    double cutoff)
{
    constexpr int kAuxTile = 32;
    auto& tile = ws.impl().scratch;
    std::array<std::uint8_t, kAuxTile> flags{};

    const std::size_t bf1_base = impl1.shell2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = impl2.shell2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = impl3.shell2bf[static_cast<std::size_t>(s3_begin)];

    const int obs1_begin = AuxOnBra ? s2_begin : s1_begin;
    const int obs1_end = AuxOnBra ? s2_end : s1_end;
    const int obs2_begin = AuxOnBra ? s3_begin : s2_begin;
    const int obs2_end = AuxOnBra ? s3_end : s2_end;
    const int aux_begin = AuxOnBra ? s1_begin : s3_begin;
    const int aux_end = AuxOnBra ? s1_end : s3_end;

    const auto& obs_impl = AuxOnBra ? impl2 : impl1;
    const auto& aux_impl = AuxOnBra ? impl1 : impl3;
    const std::size_t bf_obs1_base = AuxOnBra ? bf2_base : bf1_base;
    const std::size_t bf_obs2_base = AuxOnBra ? bf3_base : bf2_base;
    const std::size_t bf_aux_base = AuxOnBra ? bf1_base : bf3_base;

    const int ov_begin = std::max(obs1_begin, obs2_begin);
    const int ov_end = std::min(obs1_end, obs2_end);

    for (int o1 = obs1_begin; o1 < obs1_end; ++o1) {
        const auto io1 = static_cast<std::size_t>(o1);
        const std::size_t sz_o1 = obs_impl.shell_sizes[io1];
        const std::size_t r_o1 = obs_impl.shell2bf[io1] - bf_obs1_base;
        const bool o1_in_ov = use_pair_sym && (o1 >= ov_begin && o1 < ov_end);

        for (int o2 = obs2_begin; o2 < obs2_end; ++o2) {
            const bool both_in_ov = o1_in_ov && (o2 >= ov_begin && o2 < ov_end);
            if (both_in_ov && o2 > o1) continue;

            const auto io2 = static_cast<std::size_t>(o2);
            const std::size_t sz_o2 = obs_impl.shell_sizes[io2];
            const std::size_t r_o2 = obs_impl.shell2bf[io2] - bf_obs2_base;
            const std::size_t sz_obs_pair = sz_o1 * sz_o2;
            const std::size_t mirror_o1 =
                both_in_ov ? (obs_impl.shell2bf[io2] - bf_obs1_base) : 0;
            const std::size_t mirror_o2 =
                both_in_ov ? (obs_impl.shell2bf[io1] - bf_obs2_base) : 0;

            for (int a_beg = aux_begin; a_beg < aux_end; a_beg += kAuxTile) {
                const int a_end = std::min(aux_end, a_beg + kAuxTile);
                (void)ev.compute3c_batch(
                    a_beg, a_end, o1, o2, tile.data(), ws, cutoff, flags.data());

                const double* cur_tile = tile.data();
                for (int sa = a_beg; sa < a_end; ++sa) {
                    const auto ia = static_cast<std::size_t>(sa);
                    const std::size_t sz_aux = aux_impl.shell_sizes[ia];
                    const std::size_t r_aux = aux_impl.shell2bf[ia] - bf_aux_base;
                    const std::size_t block_sz = sz_aux * sz_obs_pair;
                    const bool nonzero = (flags[static_cast<std::size_t>(sa - a_beg)] != 0u);

                    const std::size_t sz1 = AuxOnBra ? sz_aux : sz_o1;
                    const std::size_t sz2 = AuxOnBra ? sz_o1 : sz_o2;
                    const std::size_t sz3 = AuxOnBra ? sz_o2 : sz_aux;
                    const std::size_t r1 = AuxOnBra ? r_aux : r_o1;
                    const std::size_t r2 = AuxOnBra ? r_o1 : r_o2;
                    const std::size_t r3 = AuxOnBra ? r_o2 : r_aux;

                    for (std::size_t set = 0; set < nsets; ++set) {
                        double* dst = out + set * vol;
                        const double* src = cur_tile + set * block_sz;
                        if (nonzero) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    std::copy_n(
                                        src + (a * sz2 + b) * sz3,
                                        sz3,
                                        dst + ((r1 + a) * n2 + (r2 + b)) * n3 + r3);
                                }
                            }
                            if (both_in_ov && o1 != o2) {
                                if constexpr (AuxOnBra) {
                                    for (std::size_t a = 0; a < sz1; ++a) {
                                        for (std::size_t b = 0; b < sz2; ++b) {
                                            const double* srow = src + (a * sz2 + b) * sz3;
                                            for (std::size_t c = 0; c < sz3; ++c) {
                                                dst[((r1 + a) * n2 + (mirror_o1 + c)) * n3 +
                                                    (mirror_o2 + b)] = srow[c];
                                            }
                                        }
                                    }
                                } else {
                                    for (std::size_t a = 0; a < sz1; ++a) {
                                        for (std::size_t b = 0; b < sz2; ++b) {
                                            std::copy_n(
                                                src + (a * sz2 + b) * sz3,
                                                sz3,
                                                dst + ((mirror_o1 + b) * n2 + (mirror_o2 + a)) * n3 + r3);
                                        }
                                    }
                                }
                            }
                        } else {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    std::fill_n(
                                        dst + ((r1 + a) * n2 + (r2 + b)) * n3 + r3,
                                        sz3, 0.0);
                                }
                            }
                            if (both_in_ov && o1 != o2) {
                                if constexpr (AuxOnBra) {
                                    for (std::size_t a = 0; a < sz1; ++a) {
                                        for (std::size_t c = 0; c < sz3; ++c) {
                                            std::fill_n(
                                                dst + ((r1 + a) * n2 + (mirror_o1 + c)) * n3 +
                                                    mirror_o2,
                                                sz2, 0.0);
                                        }
                                    }
                                } else {
                                    for (std::size_t b = 0; b < sz2; ++b) {
                                        for (std::size_t a = 0; a < sz1; ++a) {
                                            std::fill_n(
                                                dst + ((mirror_o1 + b) * n2 + (mirror_o2 + a)) * n3 + r3,
                                                sz3, 0.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    cur_tile += nsets * block_sz;
                }
            }
        }
    }
}

}  // namespace

void Evaluator::compute3c_block(
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    Workspace& ws,
    double cutoff) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c_block: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    impl_->ensure_ready_for_compute();

    const bool is_xs_xx = (impl_->braket == BraKet::xs_xx);
    const BasisContext& ctx1 = impl_->bra_basis;
    const BasisContext& ctx2 = is_xs_xx ? impl_->ket_basis : impl_->bra_basis;
    const BasisContext& ctx3 = impl_->ket_basis;

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);
    const std::size_t nsets = nshellsets();

    const std::size_t n23 =
        detail::checked_mul(n2, n3, "libaoint::Evaluator::compute3c_block");
    const std::size_t vol =
        detail::checked_mul(n1, n23, "libaoint::Evaluator::compute3c_block");
    const std::size_t total_elems =
        detail::checked_mul(nsets, vol, "libaoint::Evaluator::compute3c_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c_block: null output buffer");
    }

    constexpr std::size_t kAuxTile = 32;
    auto& tile = ws.impl().scratch;
    const std::size_t max_tile =
        detail::checked_mul(kAuxTile, max_buffer_size(),
                            "libaoint::Evaluator::compute3c_block");
    if (tile.size() < max_tile) tile.resize(max_tile);

    const bool use_pair_sym = (impl_->deriv_order == 0);
    if (is_xs_xx) {
        compute3c_block_scatter<true>(
            *this, ctx1.impl(), ctx2.impl(), ctx3.impl(),
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            n2, n3, vol, nsets, use_pair_sym, out, ws, cutoff);
    } else {
        compute3c_block_scatter<false>(
            *this, ctx1.impl(), ctx2.impl(), ctx3.impl(),
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            n2, n3, vol, nsets, use_pair_sym, out, ws, cutoff);
    }
}

namespace {

bool same_basis_for_contraction(const BasisContext& a, const BasisContext& b) noexcept
{
    if (&a.impl() == &b.impl()) return true;
    return a.impl().shells == b.impl().shells;
}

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

const ShellBlockNorms& resolve_shell_block_norms(
    const BasisContext& basis,
    const double* D,
    const ShellBlockNorms* dnorms,
    ShellBlockNorms& local_storage,
    const char* caller)
{
    if (dnorms != nullptr) {
        const auto& ctx = basis.impl();
        const auto n = ctx.engine_shells.size();
        if (dnorms->nshells != static_cast<int>(n) ||
            dnorms->nbf != ctx.nbf ||
            dnorms->pair_max.size() != n * n ||
            dnorms->pair_l1.size() != n * n ||
            dnorms->row_max.size() != n ||
            dnorms->row_l1_max.size() != n) {
            throw std::invalid_argument(
                std::string(caller) + ": ShellBlockNorms dimension mismatch");
        }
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

inline double dot_contiguous_simd(
    const double* __restrict__ w,
    const double* __restrict__ x,
    std::size_t n) noexcept
{
    engine::Vec8d acc8(0.0);
    std::size_t idx = 0;
    for (; idx + 8 <= n; idx += 8) {
        acc8 = engine::vec8_fmadd(
            engine::Vec8d::loadu(w + idx), engine::Vec8d::loadu(x + idx), acc8);
    }
    double sum = engine::hsum(acc8);
    for (; idx < n; ++idx) sum += w[idx] * x[idx];
    return sum;
}

// Builds the 8-fold canonical quartet weight tile `W[0 .. out_size - 1]` for
// `E_2e(D) = 0.5 * sum_{mu,nu} D[mu,nu] (j_scale * J[mu,nu](D) - k_scale * K[mu,nu](D))`
// and returns `sum_{m=0..out_size-1} |W[m]|`.
inline double build_quartet_energy_weights(
    const detail::BasisContextImpl& ctx,
    const double* __restrict__ D,
    bool d_is_sym,
    int i, int j, int k, int l,
    double j_scale,
    double k_scale,
    double* __restrict__ W_out) noexcept
{
    const auto si = static_cast<std::size_t>(i);
    const auto sj = static_cast<std::size_t>(j);
    const auto sk = static_cast<std::size_t>(k);
    const auto sl = static_cast<std::size_t>(l);
    const std::size_t nbf = ctx.nbf;
    const std::size_t ni = ctx.shell_sizes[si];
    const std::size_t nj = ctx.shell_sizes[sj];
    const std::size_t nk = ctx.shell_sizes[sk];
    const std::size_t nl = ctx.shell_sizes[sl];
    const std::size_t off_i = ctx.shell2bf[si];
    const std::size_t off_j = ctx.shell2bf[sj];
    const std::size_t off_k = ctx.shell2bf[sk];
    const std::size_t off_l = ctx.shell2bf[sl];

    const double mult =
        ((i == j) ? 1.0 : 2.0) *
        ((k == l) ? 1.0 : 2.0) *
        ((i == k && j == l) ? 1.0 : 2.0);
    const double c_j = 0.5 * mult * j_scale;
    const double c_k_sym = -0.25 * mult * k_scale;
    const double c_k_gen = -0.125 * mult * k_scale;
    const bool has_j = (c_j != 0.0);
    const bool has_k = (k_scale != 0.0);

    double l1_sum = 0.0;
    std::size_t m = 0;
    for (std::size_t a = 0; a < ni; ++a) {
        const std::size_t mu = off_i + a;
        const double* __restrict__ d_mu = D + mu * nbf;
        for (std::size_t b = 0; b < nj; ++b) {
            const std::size_t nu = off_j + b;
            const double* __restrict__ d_nu = D + nu * nbf;
            const double d_ij_sym =
                d_is_sym ? d_mu[nu] : (0.5 * (d_mu[nu] + d_nu[mu]));
            const double cj_dij = c_j * d_ij_sym;

            for (std::size_t c = 0; c < nk; ++c) {
                const std::size_t kap = off_k + c;
                const double* __restrict__ d_kap = D + kap * nbf;
                const double d_mu_kap = d_mu[kap];
                const double d_nu_kap = d_nu[kap];
                const double d_kap_mu = d_is_sym ? d_mu_kap : d_kap[mu];
                const double d_kap_nu = d_is_sym ? d_nu_kap : d_kap[nu];

                for (std::size_t d = 0; d < nl; ++d, ++m) {
                    const std::size_t lam = off_l + d;
                    double w = 0.0;
                    if (has_j) {
                        const double d_kl_sym =
                            d_is_sym ? d_kap[lam] : (0.5 * (d_kap[lam] + D[lam * nbf + kap]));
                        w += cj_dij * d_kl_sym;
                    }
                    if (has_k) {
                        if (d_is_sym) {
                            w += c_k_sym * (d_mu_kap * d_nu[lam] + d_mu[lam] * d_nu_kap);
                        } else {
                            const double* __restrict__ d_lam = D + lam * nbf;
                            w += c_k_gen * (d_mu_kap * d_nu[lam] + d_kap_mu * d_lam[nu] +
                                            d_mu[lam] * d_nu_kap + d_lam[mu] * d_kap_nu);
                        }
                    }
                    W_out[m] = w;
                    l1_sum += std::abs(w);
                }
            }
        }
    }
    return l1_sum;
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

std::size_t Evaluator::num_bra_pairs() const noexcept
{
    if (!impl_) return 0u;
    const auto n = static_cast<std::size_t>(impl_->bra_basis.nshells());
    return n * (n + 1u) / 2u;
}

void Evaluator::contract_fock(
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    contract_fock_range(0u, num_bra_pairs(), D, J, K, ws, cutoff, dnorms);
}

void Evaluator::contract_fock_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 0) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_fock: requires BraKet::xx_xx and deriv_order == 0");
    }
    if (!same_basis_for_contraction(impl_->bra_basis, impl_->ket_basis)) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_fock: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff) && cutoff >= 0.0) {
        throw std::invalid_argument("libaoint::Evaluator::contract_fock: cutoff must be finite");
    }
    impl_->ensure_ready_for_compute();
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, num_bra_pairs(), "libaoint::Evaluator::contract_fock");

    const auto& ctx = impl_->bra_basis.impl();
    const std::size_t nbf = ctx.nbf;
    const std::size_t mat_elems =
        detail::checked_mul(nbf, nbf, "libaoint::Evaluator::contract_fock");
    if (mat_elems == 0) return;

    const bool want_J = (J != nullptr);
    const bool want_K = (K != nullptr);
    if (!want_J && !want_K) return;
    if (D == nullptr) {
        throw std::invalid_argument("libaoint::Evaluator::contract_fock: null density matrix");
    }
    if (want_J) std::fill_n(J, mat_elems, 0.0);
    if (want_K) std::fill_n(K, mat_elems, 0.0);
    if (impl_->baked.zero_two_body || bra_pair_begin == bra_pair_end) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        impl_->bra_basis, D, dnorms, local_dn, "libaoint::Evaluator::contract_fock");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = ws.impl().contract_scratch;
    const std::size_t max_eri = max_shellset_size();
    if (cscr.size() < max_eri) cscr.resize(max_eri);
    double* const eri_buf = cscr.data();

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : impl_->precision;
    const double abs_ps = std::abs(impl_->prescale);
    if (!(abs_ps > 0.0)) return;
    const SchwarzBounds* sb = impl_->schwarz_bounds();

    auto eval_and_contract_quartet = [&](int i, int j, int k, int l, double dfac) {
        if (!(dfac > 0.0)) return;
        const auto si = static_cast<std::size_t>(i);
        const auto sj = static_cast<std::size_t>(j);
        const auto sk = static_cast<std::size_t>(k);
        const auto sl = static_cast<std::size_t>(l);
        if (sb == nullptr && eff_cutoff > 0.0) {
            if (!impl_->pass_2body_screening(i, j, k, l, eff_cutoff / dfac, ws.impl())) return;
        }

        const engine::QuartetConfig cfg = impl_->make_quartet_config({
            impl_->bra_modes[si],
            impl_->bra_modes[sj],
            impl_->ket_modes[sk],
            impl_->ket_modes[sl],
        });
        const std::array<const engine::md_eri::Shell*, 4> kshells{
            &ctx.engine_shells[si],
            &ctx.engine_shells[sj],
            &ctx.engine_shells[sk],
            &ctx.engine_shells[sl],
        };
        const std::size_t ni = ctx.shell_sizes[si];
        const std::size_t nj = ctx.shell_sizes[sj];
        const std::size_t nk = ctx.shell_sizes[sk];
        const std::size_t nl = ctx.shell_sizes[sl];
        const std::size_t out_size = ni * nj * nk * nl;
        detail::evaluate_two_body_full(
            cfg, 0, false, kshells, {0, 1, 2, 3}, 0xFu, 4, 1u, out_size, eri_buf);

        const std::size_t off_i = ctx.shell2bf[si];
        const std::size_t off_j = ctx.shell2bf[sj];
        const std::size_t off_k = ctx.shell2bf[sk];
        const std::size_t off_l = ctx.shell2bf[sl];
        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);

        std::size_t m = 0;
        for (std::size_t a = 0; a < ni; ++a) {
            const std::size_t mu = off_i + a;
            for (std::size_t b = 0; b < nj; ++b) {
                const std::size_t nu = off_j + b;
                const double d_ij_sum =
                    d_is_sym ? (2.0 * D[mu * nbf + nu]) : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                double j_ij_acc = 0.0;

                for (std::size_t c = 0; c < nk; ++c) {
                    const std::size_t kap = off_k + c;
                    for (std::size_t d = 0; d < nl; ++d, ++m) {
                        const double g = deg * eri_buf[m];
                        if (g == 0.0) continue;
                        const std::size_t lam = off_l + d;

                        if (want_J) {
                            const double d_kl_sum =
                                d_is_sym ? (2.0 * D[kap * nbf + lam])
                                         : (D[kap * nbf + lam] + D[lam * nbf + kap]);
                            j_ij_acc += g * d_kl_sum;
                            J[kap * nbf + lam] += g * d_ij_sum;
                        }
                        if (want_K) {
                            if (d_is_sym) {
                                K[mu * nbf + kap] += g * D[nu * nbf + lam];
                                K[nu * nbf + kap] += g * D[mu * nbf + lam];
                                K[mu * nbf + lam] += g * D[nu * nbf + kap];
                                K[nu * nbf + lam] += g * D[mu * nbf + kap];
                            } else {
                                K[mu * nbf + kap] += g * D[nu * nbf + lam];
                                K[nu * nbf + kap] += g * D[mu * nbf + lam];
                                K[mu * nbf + lam] += g * D[nu * nbf + kap];
                                K[nu * nbf + lam] += g * D[mu * nbf + kap];
                                K[kap * nbf + mu] += g * D[lam * nbf + nu];
                                K[lam * nbf + mu] += g * D[kap * nbf + nu];
                                K[kap * nbf + nu] += g * D[lam * nbf + mu];
                                K[lam * nbf + nu] += g * D[kap * nbf + mu];
                            }
                        }
                    }
                }
                if (want_J) {
                    J[mu * nbf + nu] += j_ij_acc;
                }
            }
        }
    };

    if (sb != nullptr) {
        const auto sig_pairs =
            sb->significant_pairs_d0(eff_cutoff, dn, want_J, want_K, abs_ps);
        const std::size_t np = sig_pairs.size();
        for (std::size_t p = 0; p < np; ++p) {
            const auto& bp = sig_pairs[p];
            if (!(bp.norm > 0.0)) break;
            const std::size_t bra_tri = sb->impl().tri_index(bp.i, bp.j);
            if (bra_tri < bra_pair_begin || bra_tri >= bra_pair_end) continue;
            const double bra_d_max = dn.fock_bra_bound(bp.i, bp.j, want_J, want_K);
            if (!(bra_d_max > 0.0)) continue;
            const double ket_min_norm =
                (eff_cutoff > 0.0) ? (eff_cutoff / (bp.norm * abs_ps * bra_d_max)) : 0.0;

            for (std::size_t q = 0; q < np; ++q) {
                const auto& kp = sig_pairs[q];
                if (kp.norm < ket_min_norm) break;
                const std::size_t ket_tri = sb->impl().tri_index(kp.i, kp.j);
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
        for (std::size_t p = 0; p < nbf; ++p) {
            J[p * nbf + p] *= 2.0;
            for (std::size_t q = p + 1; q < nbf; ++q) {
                const double s = J[p * nbf + q] + J[q * nbf + p];
                J[p * nbf + q] = s;
                J[q * nbf + p] = s;
            }
        }
    }
    if (want_K && d_is_sym) {
        for (std::size_t p = 0; p < nbf; ++p) {
            K[p * nbf + p] *= 2.0;
            for (std::size_t q = p + 1; q < nbf; ++q) {
                const double s = K[p * nbf + q] + K[q * nbf + p];
                K[p * nbf + q] = s;
                K[q * nbf + p] = s;
            }
        }
    }
}

void Evaluator::contract_2body_deriv1(
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    contract_2body_deriv1_range(
        0u, num_bra_pairs(), D, grad_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void Evaluator::contract_2body_deriv1_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 1) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_2body_deriv1: requires BraKet::xx_xx and deriv_order == 1");
    }
    if (!same_basis_for_contraction(impl_->bra_basis, impl_->ket_basis)) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_2body_deriv1: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv1: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff) && cutoff >= 0.0) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv1: cutoff must be finite");
    }
    impl_->ensure_ready_for_compute();
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, num_bra_pairs(),
        "libaoint::Evaluator::contract_2body_deriv1");

    const auto& ctx = impl_->bra_basis.impl();
    const int natoms = ctx.natoms;
    if (natoms <= 0) return;
    if (grad_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv1: null grad_out buffer");
    }
    std::fill_n(grad_out, 3u * static_cast<std::size_t>(natoms), 0.0);
    if (ctx.nbf == 0) return;
    if (D == nullptr) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv1: null density matrix");
    }
    if (impl_->baked.zero_two_body || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }
    const double abs_ps = std::abs(impl_->prescale);
    if (!(abs_ps > 0.0)) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, ctx.nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        impl_->bra_basis, D, dnorms, local_dn, "libaoint::Evaluator::contract_2body_deriv1");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = ws.impl().contract_scratch;
    const std::size_t max_sz = max_shellset_size();
    const std::size_t need_scr =
        detail::checked_mul(13u, max_sz, "libaoint::Evaluator::contract_2body_deriv1");
    if (cscr.size() < need_scr) cscr.resize(need_scr);
    double* const w_tile = cscr.data();
    double* const grp_base = cscr.data() + max_sz;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : impl_->precision;
    const SchwarzBounds* sb = impl_->schwarz_bounds();
    const bool use_sb_d1 = (sb != nullptr && sb->has_deriv1());

    auto process_quartet = [&](int i, int j, int k, int l, std::uint8_t init_axes) {
        const double l1_bnd = dn.energy_quartet_factor(i, j, k, l, j_scale, k_scale);
        if (!(l1_bnd > 0.0)) return;
        if (use_sb_d1 && eff_cutoff > 0.0) {
            if (sb->max_quartet_bound_d1(i, j, k, l) * abs_ps * l1_bnd < 0.5 * eff_cutoff) {
                return;
            }
        }

        const int ai = ctx.shell2atom[static_cast<std::size_t>(i)];
        if (ai >= 0 &&
            ai == ctx.shell2atom[static_cast<std::size_t>(j)] &&
            ai == ctx.shell2atom[static_cast<std::size_t>(k)] &&
            ai == ctx.shell2atom[static_cast<std::size_t>(l)]) {
            return;
        }

        const double w_l1 = build_quartet_energy_weights(
            ctx, D, d_is_sym, i, j, k, l, j_scale, k_scale, w_tile);
        if (!(w_l1 > 0.0)) return;

        const QuartetAtomPlan plan = plan_deriv1_atoms(
            i, j, k, l, init_axes, use_sb_d1 ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || plan.active_axes == 0u) return;

        const std::size_t out_size = shellset_size(i, j, k, l);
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
        if (!compute_deriv1_atoms(i, j, k, l, plan, group_ptrs.data(), ws, q_cut)) {
            return;
        }

        double g_grad[4][3]{};
        for (int g = 0; g < plan.group_count; ++g) {
            if (g == plan.skipped_group) continue;
            for (int ax = 0; ax < 3; ++ax) {
                const double* b_ptr = group_ptrs[static_cast<std::size_t>(3 * g + ax)];
                if (b_ptr != nullptr) {
                    g_grad[g][ax] = dot_contiguous_simd(w_tile, b_ptr, out_size);
                }
            }
        }
        if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
            for (int ax = 0; ax < 3; ++ax) {
                double s = 0.0;
                for (int g = 0; g < plan.group_count; ++g) {
                    if (g != plan.skipped_group) s += g_grad[g][ax];
                }
                g_grad[plan.skipped_group][ax] = -s;
            }
        }
        for (int g = 0; g < plan.group_count; ++g) {
            const int atom = plan.atom_of_group[static_cast<std::size_t>(g)];
            if (atom >= 0 && atom < natoms) {
                double* dst = grad_out + 3 * atom;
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

void Evaluator::contract_2body_deriv2(
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    contract_2body_deriv2_range(
        0u, num_bra_pairs(), D, hess_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void Evaluator::contract_2body_deriv2_range(
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms) const
{
    (void)require_evaluator_impl(impl_);
    const engine::ScratchScope scratch_scope(ws.impl().engine_scratch);
    if (impl_->braket != BraKet::xx_xx || impl_->deriv_order != 2) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_2body_deriv2: requires BraKet::xx_xx and deriv_order == 2");
    }
    if (!same_basis_for_contraction(impl_->bra_basis, impl_->ket_basis)) {
        throw std::logic_error(
            "libaoint::Evaluator::contract_2body_deriv2: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv2: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff) && cutoff >= 0.0) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv2: cutoff must be finite");
    }
    impl_->ensure_ready_for_compute();
    check_bra_pair_range(
        bra_pair_begin, bra_pair_end, num_bra_pairs(),
        "libaoint::Evaluator::contract_2body_deriv2");

    const auto& ctx = impl_->bra_basis.impl();
    const int natoms = ctx.natoms;
    if (natoms <= 0) return;
    const std::size_t ncoord_tot =
        detail::checked_mul(3u, static_cast<std::size_t>(natoms),
                            "libaoint::Evaluator::contract_2body_deriv2");
    const std::size_t hess_elems =
        detail::checked_mul(ncoord_tot, ncoord_tot,
                            "libaoint::Evaluator::contract_2body_deriv2");
    if (hess_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv2: null hess_out buffer");
    }
    std::fill_n(hess_out, hess_elems, 0.0);
    if (ctx.nbf == 0) return;
    if (D == nullptr) {
        throw std::invalid_argument(
            "libaoint::Evaluator::contract_2body_deriv2: null density matrix");
    }
    if (impl_->baked.zero_two_body || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }
    const double abs_ps = std::abs(impl_->prescale);
    if (!(abs_ps > 0.0)) return;

    const bool d_is_sym = is_exact_symmetric_matrix(D, ctx.nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms& dn = resolve_shell_block_norms(
        impl_->bra_basis, D, dnorms, local_dn, "libaoint::Evaluator::contract_2body_deriv2");
    if (!(dn.global_l1_max > 0.0)) return;

    auto& cscr = ws.impl().contract_scratch;
    const std::size_t max_sz = max_shellset_size();
    const std::size_t need_scr =
        detail::checked_mul(79u, max_sz, "libaoint::Evaluator::contract_2body_deriv2");
    if (cscr.size() < need_scr) cscr.resize(need_scr);
    double* const w_tile = cscr.data();
    double* const grp_base = cscr.data() + max_sz;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : impl_->precision;
    const SchwarzBounds* sb = impl_->schwarz_bounds();
    const bool use_sb_d2 = (sb != nullptr && sb->has_deriv2());

    auto process_quartet = [&](int i, int j, int k, int l) {
        const double l1_bnd = dn.energy_quartet_factor(i, j, k, l, j_scale, k_scale);
        if (!(l1_bnd > 0.0)) return;
        if (use_sb_d2 && eff_cutoff > 0.0) {
            if (16.0 * sb->max_quartet_bound_d2(i, j, k, l) * abs_ps * l1_bnd < eff_cutoff) {
                return;
            }
        }

        const int ai = ctx.shell2atom[static_cast<std::size_t>(i)];
        if (ai >= 0 &&
            ai == ctx.shell2atom[static_cast<std::size_t>(j)] &&
            ai == ctx.shell2atom[static_cast<std::size_t>(k)] &&
            ai == ctx.shell2atom[static_cast<std::size_t>(l)]) {
            return;
        }

        const double w_l1 = build_quartet_energy_weights(
            ctx, D, d_is_sym, i, j, k, l, j_scale, k_scale, w_tile);
        if (!(w_l1 > 0.0)) return;

        const QuartetAtomHessianPlan plan = plan_deriv2_atoms(
            i, j, k, l, use_sb_d2 ? sb : nullptr,
            eff_cutoff, w_l1 * abs_ps);
        if (plan.group_count <= 1 || !plan.any_active) return;

        const std::size_t out_size = shellset_size(i, j, k, l);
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
        if (!compute_deriv2_atoms(i, j, k, l, plan, group_ptrs, ws, q_cut)) {
            return;
        }

        double h_grp[12][12]{};
        for (int p = 0; p < ncoord; ++p) {
            if ((p / 3) == plan.skipped_group) continue;
            for (int q = p; q < ncoord; ++q) {
                if ((q / 3) == plan.skipped_group) continue;
                const double* b_ptr = group_ptrs[static_cast<std::size_t>(p * 12 + q)];
                if (b_ptr != nullptr) {
                    const double val = dot_contiguous_simd(w_tile, b_ptr, out_size);
                    h_grp[p][q] = val;
                    h_grp[q][p] = val;
                }
            }
        }

        const int sk = plan.skipped_group;
        if (sk >= 0 && sk < plan.group_count) {
            for (int p = 0; p < ncoord; ++p) {
                if ((p / 3) == sk) continue;
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    double s = 0.0;
                    for (int g2 = 0; g2 < plan.group_count; ++g2) {
                        if (g2 != sk) s += h_grp[p][3 * g2 + ax2];
                    }
                    const int s2 = 3 * sk + ax2;
                    h_grp[p][s2] = -s;
                    h_grp[s2][p] = -s;
                }
            }
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                const int s1 = 3 * sk + ax1;
                for (int ax2 = ax1; ax2 < 3; ++ax2) {
                    const int s2 = 3 * sk + ax2;
                    double sum1 = 0.0;
                    double sum2 = 0.0;
                    for (int g1 = 0; g1 < plan.group_count; ++g1) {
                        if (g1 != sk) {
                            sum1 += h_grp[3 * g1 + ax1][s2];
                            sum2 += h_grp[3 * g1 + ax2][s1];
                        }
                    }
                    const double val = -0.5 * (sum1 + sum2);
                    h_grp[s1][s2] = val;
                    h_grp[s2][s1] = val;
                }
            }
        }

        for (int g1 = 0; g1 < plan.group_count; ++g1) {
            const int a1 = plan.atom_of_group[static_cast<std::size_t>(g1)];
            if (a1 < 0 || a1 >= natoms) continue;
            for (int g2 = 0; g2 < plan.group_count; ++g2) {
                const int a2 = plan.atom_of_group[static_cast<std::size_t>(g2)];
                if (a2 < 0 || a2 >= natoms) continue;
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    double* dst_row =
                        hess_out + static_cast<std::size_t>(3 * a1 + ax1) * ncoord_tot +
                        static_cast<std::size_t>(3 * a2);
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
