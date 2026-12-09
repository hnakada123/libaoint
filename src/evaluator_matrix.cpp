// SPDX-License-Identifier: Apache-2.0
//
// `libaoint::Evaluator` symmetric tile-scanning whole-matrix and sub-block
// assembly drivers (`compute_matrix`, `compute_matrix_block`, `compute3c_block`).

#include "evaluator_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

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

    const auto& impl1 = ctx1.impl();
    const auto& impl2 = ctx2.impl();
    const auto& impl3 = ctx3.impl();
    const std::size_t bf1_base = impl1.shell2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = impl2.shell2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = impl3.shell2bf[static_cast<std::size_t>(s3_begin)];

    auto& tile = ws.impl().scratch;
    const std::size_t max_tile = max_buffer_size();
    if (tile.size() < max_tile) tile.resize(max_tile);

    const bool use_pair_sym = (impl_->deriv_order == 0);
    const int ov23_begin = std::max(s2_begin, s3_begin);
    const int ov23_end = std::min(s2_end, s3_end);
    const int ov12_begin = std::max(s1_begin, s2_begin);
    const int ov12_end = std::min(s1_end, s2_end);

    for (int s1 = s1_begin; s1 < s1_end; ++s1) {
        const auto i1 = static_cast<std::size_t>(s1);
        const std::size_t sz1 = impl1.shell_sizes[i1];
        const std::size_t r1 = impl1.shell2bf[i1] - bf1_base;
        const bool s1_in_ov12 =
            use_pair_sym && !is_xs_xx && (s1 >= ov12_begin && s1 < ov12_end);

        for (int s2 = s2_begin; s2 < s2_end; ++s2) {
            const bool both_in_ov12 =
                s1_in_ov12 && (s2 >= ov12_begin && s2 < ov12_end);
            if (both_in_ov12 && s2 > s1) continue;

            const auto i2 = static_cast<std::size_t>(s2);
            const std::size_t sz2 = impl2.shell_sizes[i2];
            const std::size_t r2 = impl2.shell2bf[i2] - bf2_base;
            const bool s2_in_ov23 =
                use_pair_sym && is_xs_xx && (s2 >= ov23_begin && s2 < ov23_end);

            const std::size_t mirror12_r1 =
                both_in_ov12 ? (impl1.shell2bf[i2] - bf1_base) : 0;
            const std::size_t mirror12_r2 =
                both_in_ov12 ? (impl2.shell2bf[i1] - bf2_base) : 0;

            for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                const bool both_in_ov23 =
                    s2_in_ov23 && (s3 >= ov23_begin && s3 < ov23_end);
                if (both_in_ov23 && s3 > s2) continue;

                const auto i3 = static_cast<std::size_t>(s3);
                const std::size_t sz3 = impl3.shell_sizes[i3];
                const std::size_t r3 = impl3.shell2bf[i3] - bf3_base;
                const std::size_t block_sz = sz1 * sz2 * sz3;

                const bool nonzero = compute3c(s1, s2, s3, tile.data(), ws, cutoff);

                const std::size_t mirror23_r2 =
                    both_in_ov23 ? (impl2.shell2bf[i3] - bf2_base) : 0;
                const std::size_t mirror23_r3 =
                    both_in_ov23 ? (impl3.shell2bf[i2] - bf3_base) : 0;

                for (std::size_t set = 0; set < nsets; ++set) {
                    double* dst = out + set * vol;
                    const double* src = tile.data() + set * block_sz;
                    if (nonzero) {
                        for (std::size_t a = 0; a < sz1; ++a) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                std::copy_n(
                                    src + (a * sz2 + b) * sz3,
                                    sz3,
                                    dst + ((r1 + a) * n2 + (r2 + b)) * n3 + r3);
                            }
                        }
                        if (both_in_ov23 && s2 != s3) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    const double* srow = src + (a * sz2 + b) * sz3;
                                    for (std::size_t c = 0; c < sz3; ++c) {
                                        dst[((r1 + a) * n2 + (mirror23_r2 + c)) * n3 +
                                            (mirror23_r3 + b)] = srow[c];
                                    }
                                }
                            }
                        } else if (both_in_ov12 && s1 != s2) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t b = 0; b < sz2; ++b) {
                                    std::copy_n(
                                        src + (a * sz2 + b) * sz3,
                                        sz3,
                                        dst + ((mirror12_r1 + b) * n2 + (mirror12_r2 + a)) * n3 + r3);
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
                        if (both_in_ov23 && s2 != s3) {
                            for (std::size_t a = 0; a < sz1; ++a) {
                                for (std::size_t c = 0; c < sz3; ++c) {
                                    std::fill_n(
                                        dst + ((r1 + a) * n2 + (mirror23_r2 + c)) * n3 + mirror23_r3,
                                        sz2, 0.0);
                                }
                            }
                        } else if (both_in_ov12 && s1 != s2) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                for (std::size_t a = 0; a < sz1; ++a) {
                                    std::fill_n(
                                        dst + ((mirror12_r1 + b) * n2 + (mirror12_r2 + a)) * n3 + r3,
                                        sz3, 0.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint
