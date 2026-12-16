// SPDX-License-Identifier: Apache-2.0

#pragma once

// Low-level SIMD / numerical contraction and translational-invariance
// recovery kernels for 4-center 2-body density-matrix contractions (Fock J/K,
// nuclear gradients, and nuclear Hessians).

#include <cstddef>

namespace libaoint::engine {

// Contiguous dot product `sum_{m=0..n-1} w[m] * x[m]` using 8-lane SIMD FMA.
double dot_contiguous_simd(
    const double* w,
    const double* x,
    std::size_t n) noexcept;

// Builds the 8-fold canonical quartet weight tile `W_out[0 .. ni*nj*nk*nl - 1]`
// for `E_2e(D) = 0.5 * sum_{mu,nu} D[mu,nu] (j_scale * J[mu,nu](D) - k_scale * K[mu,nu](D))`
// given quartet multiplicity `mult in {1, 2, 4, 8}`, and returns `sum_m |W_out[m]|`.
double build_quartet_energy_weights(
    std::size_t nbf,
    std::size_t ni, std::size_t nj, std::size_t nk, std::size_t nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double mult,
    const double* D,
    bool d_is_sym,
    double j_scale,
    double k_scale,
    double* W_out) noexcept;

// Scatters an 8-fold canonical ERI shell quartet `eri_buf[0 .. ni*nj*nk*nl - 1]`
// scaled by `deg` into folded `J` (when non-null) and `K` (when non-null).
// Folded `J` (and `K` when `d_is_sym` is true) must be post-processed once via
// `symmetrize_folded_fock_matrix`.
void scatter_fock_quartet(
    std::size_t nbf,
    std::size_t ni, std::size_t nj, std::size_t nk, std::size_t nl,
    std::size_t off_i, std::size_t off_j, std::size_t off_k, std::size_t off_l,
    double deg,
    const double* eri_buf,
    const double* D,
    bool d_is_sym,
    double* J,
    double* K) noexcept;

// Completes a folded `nbf x nbf` matrix produced by `scatter_fock_quartet`
// (`M_ii <- 2 M_ii`, `M_ij = M_ji <- M_ij + M_ji` for `i < j`).
void symmetrize_folded_fock_matrix(std::size_t nbf, double* M) noexcept;

// Recovers the skipped atom group's 3 gradient components via translational invariance.
void recover_skipped_atom_grad(
    int group_count,
    int skipped_group,
    double (&g_grad)[4][3]) noexcept;

// Recovers the skipped atom group's row/column and diagonal 3x3 blocks in a
// `3*group_count x 3*group_count` group Hessian via translational invariance.
void recover_skipped_atom_hess(
    int group_count,
    int skipped_group,
    double (&h_grp)[12][12]) noexcept;

}  // namespace libaoint::engine
