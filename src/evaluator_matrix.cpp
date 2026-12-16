// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Evaluator` symmetric tile-scanning whole-matrix / sub-block
// assembly drivers (`compute_matrix`, `compute_matrix_block`, `compute3c_block`).
// Direct density-matrix contraction drivers live in `src/contraction.cpp`.

#include "evaluator_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace libaoint {

std::size_t Evaluator::num_bra_pairs() const noexcept
{
    if (!impl_) return 0u;
    const auto n = static_cast<std::size_t>(impl_->bra_basis.nshells());
    return n * (n + 1u) / 2u;
}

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
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->deriv_order != 0) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (impl_->braket != BraKet::x_x && impl_->braket != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::Evaluator::compute_matrix_block: cutoff must be finite");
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

    const auto& b_impl = detail::impl_of(impl_->bra_basis);
    const auto& k_impl = detail::impl_of(impl_->ket_basis);
    const bool same_ctx = (&b_impl == &k_impl) && (impl_->oper != Operator::opVop);
    const bool is_1body = (impl_->braket == BraKet::x_x);

    const int ov_begin = std::max(bra_sh_begin, ket_sh_begin);
    const int ov_end = std::min(bra_sh_end, ket_sh_end);
    const std::size_t bf_bra_base =
        b_impl.shell2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base =
        k_impl.shell2bf[static_cast<std::size_t>(ket_sh_begin)];

    auto& tile = ws_impl.scratch;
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
    auto& tile = detail::impl_of(ws).scratch;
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
    auto& ws_impl = detail::impl_of(ws);
    const engine::ScratchScope scratch_scope(ws_impl.engine_scratch);
    if (impl_->braket != BraKet::xs_xx && impl_->braket != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::Evaluator::compute3c_block: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::Evaluator::compute3c_block: cutoff must be finite");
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
    auto& tile = ws_impl.scratch;
    const std::size_t max_tile =
        detail::checked_mul(kAuxTile, max_buffer_size(),
                            "libaoint::Evaluator::compute3c_block");
    if (tile.size() < max_tile) tile.resize(max_tile);

    const bool use_pair_sym = (impl_->deriv_order == 0);
    if (is_xs_xx) {
        compute3c_block_scatter<true>(
            *this, detail::impl_of(ctx1), detail::impl_of(ctx2), detail::impl_of(ctx3),
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            n2, n3, vol, nsets, use_pair_sym, out, ws, cutoff);
    } else {
        compute3c_block_scatter<false>(
            *this, detail::impl_of(ctx1), detail::impl_of(ctx2), detail::impl_of(ctx3),
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            n2, n3, vol, nsets, use_pair_sym, out, ws, cutoff);
    }
}

}  // namespace libaoint
