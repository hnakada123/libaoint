// SPDX-License-Identifier: Apache-2.0
//
// Shared on-chip McMurchie-Davidson AO-Hermite device building blocks for
// nuclear 1st and 2nd derivative contractions (`deriv1.cu`, `deriv2.cu`,
// `cphf_deriv1.cu`, and `df_contraction.cu`).
//
// All `__global__` kernels live directly in their owning `.cu` translation
// units (no header-level `template <int Tag = 0>` ODR hacks).

#pragma once

#include "deriv1_kernels.cuh"
#include "deriv2_kernels.cuh"
#include "general_2body_kernels.cuh"
#include "md_block_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

// Compact 1D Hermite `E` axis strides:
//   - `d1` (`l1, l2 <= 3`, `max_ext <= 4, other <= 3`): `gen_hermite_e_offset(4,3,7) == 179 < 184`
//   - `d2` ket `d1` (`l1, l2 <= 4`, `max_ext <= 5, other <= 4`): `gen_hermite_e_offset(5,4,9) == 249 < 256`
inline constexpr int kDeriv1HermiteEAxisStride3 = 184;
inline constexpr int kDeriv2KetD1AxisStride = 256;

// Packed shared-memory layout for `deriv2` outer + cross 3x3 blocks (`45` doubles = `360 B`):
//   - `cm` (`[0..5]`):    symmetric 3x3 `\nabla_P \nabla_P^T E`
//   - `baa` (`[6..11]`):  symmetric 3x3 bra `\nabla_{o_a} \nabla_{o_a}^T E`
//   - `bacm` (`[12..20]`): general 3x3  bra `\nabla_{o_a} \nabla_P^T E`
//   - `kaa` (`[21..26]`): symmetric 3x3 ket `\nabla_{i_c} \nabla_{i_c}^T E`
//   - `kacm` (`[27..35]`): general 3x3  ket `\nabla_{i_c} \nabla_Q^T E`
//   - `cross` (`[36..44]`): general 3x3 `\nabla_{o_a} \nabla_{i_c}^T E`
inline constexpr int kDeriv2SharedHElems = 45;
inline constexpr int kDeriv2HOffCm = 0;
inline constexpr int kDeriv2HOffBaa = 6;
inline constexpr int kDeriv2HOffBacm = 12;
inline constexpr int kDeriv2HOffKaa = 21;
inline constexpr int kDeriv2HOffKacm = 27;
inline constexpr int kDeriv2HOffCross = 36;

// ---------------------------------------------------------------------------
// Fills shared `s_tuv[h][3]` table up to order `max_ord` on thread 0.
// ---------------------------------------------------------------------------
template <typename HermTableT>
__device__ inline void fill_hermite_tuv_table_device(
    int max_ord,
    const HermTableT& H_tbl,
    std::uint8_t s_tuv[][3]) noexcept
{
    for (int ord = 0; ord <= max_ord; ++ord) {
        for (int t = ord; t >= 0; --t) {
            for (int u = ord - t; u >= 0; --u) {
                const int v = ord - t - u;
                const int h = H_tbl.index[t][u][v];
                s_tuv[h][0] = static_cast<std::uint8_t>(t);
                s_tuv[h][1] = static_cast<std::uint8_t>(u);
                s_tuv[h][2] = static_cast<std::uint8_t>(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluates `R^m_{000}` (`0 <= m <= L <= 24`) for RSH / Coulomb operators:
//   - `L <= kGpuBoysMaxM` (`15`): fast division-free Chebyshev-7 lookup (`0 B` `F[]`)
//   - `16 <= L <= 24` (`g`-shell high-L derivatives): exact `boys_core_integrals_device`
// ---------------------------------------------------------------------------
__device__ inline void eval_rsh_r000_up_to_24_serial_device(
    int L,
    double rho,
    const double pq[3],
    double base_pref,
    const GpuRshParams& rsh,
    const double* __restrict__ boys_grid_flat,
    double* __restrict__ G,
    double* __restrict__ F_scratch) noexcept
{
    if (L <= kGpuBoysMaxM) {
        eval_rsh_r000_compact12_strided_device<1>(
            L, rho, pq, base_pref, rsh, boys_grid_flat, G);
        return;
    }

    const double T =
        rho * std::fma(pq[0], pq[0], std::fma(pq[1], pq[1], pq[2] * pq[2]));
    double* F = F_scratch;
    if (rsh.has_full) {
        boys_core_integrals_device(T, L, F, boys_grid_flat);
        double fac = base_pref * rsh.full_scale;
        const double neg2r = -2.0 * rho;
        for (int m = 0; m <= L; ++m) {
            G[m] = fac * F[m];
            fac *= neg2r;
        }
    } else {
        for (int m = 0; m <= L; ++m) G[m] = 0.0;
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (theta2 > 0.0) {
            boys_core_integrals_device(theta2 * T, L, F, boys_grid_flat);
            double fac = base_pref * (rsh.erf_scale * std::sqrt(theta2));
            const double neg2r = -2.0 * rho * theta2;
            for (int m = 0; m <= L; ++m) {
                G[m] = std::fma(fac, F[m], G[m]);
                fac *= neg2r;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Locally coalesces up to 4 shell-center force vectors `(atoms[0..3], f[0..3][3])`
// in pure scalar registers (`0 B` local stack) before issuing at most one
// `gpu_atomic_add_f64` per unique nuclear coordinate in the quartet.
// ---------------------------------------------------------------------------
__device__ LIBAOINT_GPU_FORCEINLINE void scatter_coalesced_quartet_forces_device(
    const int atoms[4],
    const double forces[4][3],
    int natoms,
    double* __restrict__ grad_out) noexcept
{
    int a0 = (atoms[0] >= 0 && atoms[0] < natoms) ? atoms[0] : -1;
    int a1 = (atoms[1] >= 0 && atoms[1] < natoms) ? atoms[1] : -1;
    int a2 = (atoms[2] >= 0 && atoms[2] < natoms) ? atoms[2] : -1;
    int a3 = (atoms[3] >= 0 && atoms[3] < natoms) ? atoms[3] : -1;

    double f0x = forces[0][0], f0y = forces[0][1], f0z = forces[0][2];
    double f1x = forces[1][0], f1y = forces[1][1], f1z = forces[1][2];
    double f2x = forces[2][0], f2y = forces[2][1], f2z = forces[2][2];
    double f3x = forces[3][0], f3y = forces[3][1], f3z = forces[3][2];

    if (a1 >= 0 && a1 == a0) { f0x += f1x; f0y += f1y; f0z += f1z; a1 = -1; }
    if (a2 >= 0) {
        if (a2 == a0) { f0x += f2x; f0y += f2y; f0z += f2z; a2 = -1; }
        else if (a2 == a1) { f1x += f2x; f1y += f2y; f1z += f2z; a2 = -1; }
    }
    if (a3 >= 0) {
        if (a3 == a0) { f0x += f3x; f0y += f3y; f0z += f3z; a3 = -1; }
        else if (a3 == a1) { f1x += f3x; f1y += f3y; f1z += f3z; a3 = -1; }
        else if (a3 == a2) { f2x += f3x; f2y += f3y; f2z += f3z; a3 = -1; }
    }

    if (a0 >= 0) {
        double* dst = grad_out + 3 * a0;
        if (f0x != 0.0) gpu_atomic_add_f64(dst + 0, f0x);
        if (f0y != 0.0) gpu_atomic_add_f64(dst + 1, f0y);
        if (f0z != 0.0) gpu_atomic_add_f64(dst + 2, f0z);
    }
    if (a1 >= 0) {
        double* dst = grad_out + 3 * a1;
        if (f1x != 0.0) gpu_atomic_add_f64(dst + 0, f1x);
        if (f1y != 0.0) gpu_atomic_add_f64(dst + 1, f1y);
        if (f1z != 0.0) gpu_atomic_add_f64(dst + 2, f1z);
    }
    if (a2 >= 0) {
        double* dst = grad_out + 3 * a2;
        if (f2x != 0.0) gpu_atomic_add_f64(dst + 0, f2x);
        if (f2y != 0.0) gpu_atomic_add_f64(dst + 1, f2y);
        if (f2z != 0.0) gpu_atomic_add_f64(dst + 2, f2z);
    }
    if (a3 >= 0) {
        double* dst = grad_out + 3 * a3;
        if (f3x != 0.0) gpu_atomic_add_f64(dst + 0, f3x);
        if (f3y != 0.0) gpu_atomic_add_f64(dst + 1, f3y);
        if (f3z != 0.0) gpu_atomic_add_f64(dst + 2, f3z);
    }
}

// ---------------------------------------------------------------------------
// Assembles 4 shell-center force vectors from `(f_cm_bra, f_bra_d1, f_ket_d1)`
// using translational invariance and bra/ket pair symmetry.
// ---------------------------------------------------------------------------
__device__ LIBAOINT_GPU_FORCEINLINE void assemble_deriv1_quartet_forces_device(
    bool bra_same,
    bool ket_same,
    bool self_pair,
    bool diff2_bra,
    bool diff2_ket,
    const double f_cm_bra[3],
    const double f_bra_d1[3],
    const double f_ket_d1[3],
    double (&forces)[4][3]) noexcept
{
    LIBAOINT_GPU_UNROLL
    for (int ax = 0; ax < 3; ++ax) {
        forces[0][ax] = 0.0;
        forces[1][ax] = 0.0;
        forces[2][ax] = 0.0;
        forces[3][ax] = 0.0;
        if (self_pair) {
            const double v = 2.0 * f_bra_d1[ax];
            if (!diff2_bra) { forces[0][ax] = v; forces[1][ax] = -v; }
            else { forces[1][ax] = v; forces[0][ax] = -v; }
        } else {
            if (bra_same) {
                forces[0][ax] = f_cm_bra[ax];
            } else if (!diff2_bra) {
                forces[0][ax] = f_bra_d1[ax];
                forces[1][ax] = f_cm_bra[ax] - f_bra_d1[ax];
            } else {
                forces[1][ax] = f_bra_d1[ax];
                forces[0][ax] = f_cm_bra[ax] - f_bra_d1[ax];
            }
            if (ket_same) {
                forces[2][ax] = -f_cm_bra[ax];
            } else if (!diff2_ket) {
                forces[2][ax] = f_ket_d1[ax];
                forces[3][ax] = -f_cm_bra[ax] - f_ket_d1[ax];
            } else {
                forces[3][ax] = f_ket_d1[ax];
                forces[2][ax] = -f_cm_bra[ax] - f_ket_d1[ax];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Coalesces and scatters a 4x4 shell-center Hessian (`144` doubles in shared
// memory) into `hess_out[(3 * natoms) * (3 * natoms)]`.
// ---------------------------------------------------------------------------
__device__ inline void scatter_coalesced_quartet_hess_device(
    const int atoms[4],
    const double* __restrict__ s_h4x4,
    double* __restrict__ s_uh,
    int natoms,
    double* __restrict__ hess_out) noexcept
{
    int u_atoms[4]{-1, -1, -1, -1};
    int slot_of_pos[4]{-1, -1, -1, -1};
    int nu = 0;
    for (int pos = 0; pos < 4; ++pos) {
        const int at = atoms[pos];
        if (at < 0 || at >= natoms) continue;
        int found = -1;
        for (int g = 0; g < nu; ++g) {
            if (u_atoms[g] == at) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = nu++;
            u_atoms[found] = at;
        }
        slot_of_pos[pos] = found;
    }
    if (nu == 0) return;

    for (int i = 0; i < 144; ++i) s_uh[i] = 0.0;
    for (int p1 = 0; p1 < 4; ++p1) {
        const int g1 = slot_of_pos[p1];
        if (g1 < 0) continue;
        for (int p2 = 0; p2 < 4; ++p2) {
            const int g2 = slot_of_pos[p2];
            if (g2 < 0) continue;
            for (int a1 = 0; a1 < 3; ++a1) {
                for (int a2 = 0; a2 < 3; ++a2) {
                    s_uh[((g1 * 4 + g2) * 3 + a1) * 3 + a2] +=
                        s_h4x4[((p1 * 4 + p2) * 3 + a1) * 3 + a2];
                }
            }
        }
    }

    const std::size_t ncoord_tot = 3u * static_cast<std::size_t>(natoms);
    for (int g1 = 0; g1 < nu; ++g1) {
        const std::size_t r0 = 3u * static_cast<std::size_t>(u_atoms[g1]);
        for (int g2 = 0; g2 < nu; ++g2) {
            const std::size_t c0 = 3u * static_cast<std::size_t>(u_atoms[g2]);
            for (int a1 = 0; a1 < 3; ++a1) {
                double* dst_row = hess_out + (r0 + static_cast<std::size_t>(a1)) * ncoord_tot + c0;
                for (int a2 = 0; a2 < 3; ++a2) {
                    const double val =
                        0.5 * (s_uh[((g1 * 4 + g2) * 3 + a1) * 3 + a2] +
                               s_uh[((g2 * 4 + g1) * 3 + a2) * 3 + a1]);
                    if (val != 0.0) {
                        gpu_atomic_add_f64(dst_row + a2, val);
                    }
                }
            }
        }
    }
}

__device__ LIBAOINT_GPU_FORCEINLINE double deriv2_sym6_get_device(
    const double* __restrict__ s6,
    int r,
    int c) noexcept
{
    const int lo = (r <= c) ? r : c;
    const int hi = (r <= c) ? c : r;
    return s6[gpu_tri_index(3, lo, hi)];
}

// ---------------------------------------------------------------------------
// Assembles the 4x4 shell-center Hessian directly from packed shared-memory
// `s_H[45]` on a single thread (`lane == 0` / `tid == 0`) and scatters to
// `d_hess`, eliminating 54 per-thread local doubles (`432 B/thread` stack!).
// Caller must zero `s_h4x4[0..143]` prior to invoking this function.
// ---------------------------------------------------------------------------
__device__ inline void assemble_and_scatter_deriv2_quartet_hess_device(
    const int atoms[4],
    bool bra_same,
    bool ket_same,
    bool diff2_bra,
    bool diff2_ket,
    const double* __restrict__ s_H,
    double* __restrict__ s_h4x4,
    double* __restrict__ s_uh,
    int natoms,
    double* __restrict__ d_hess) noexcept
{
    const double* cm6 = s_H + kDeriv2HOffCm;
    const double* baa6 = s_H + kDeriv2HOffBaa;
    const double* bacm = s_H + kDeriv2HOffBacm;
    const double* kaa6 = s_H + kDeriv2HOffKaa;
    const double* kacm = s_H + kDeriv2HOffKacm;
    const double* xblk = s_H + kDeriv2HOffCross;

    auto set_h4 = [&](int p1, int p2, int r, int c, double v) noexcept {
        s_h4x4[((p1 * 4 + p2) * 3 + r) * 3 + c] = v;
    };

    if (bra_same && ket_same) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const double h_cm = deriv2_sym6_get_device(cm6, r, c);
                set_h4(0, 0, r, c, h_cm);
                set_h4(2, 2, r, c, h_cm);
                set_h4(0, 2, r, c, -h_cm);
                set_h4(2, 0, r, c, -h_cm);
            }
        }
    } else if (!bra_same && ket_same) {
        const int oa = diff2_bra ? 1 : 0;
        const int ob = 1 - oa;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const double h_cm = deriv2_sym6_get_device(cm6, r, c);
                const double h_aa = deriv2_sym6_get_device(baa6, r, c);
                const double h_acm_rc = bacm[3 * r + c];
                const double h_acm_cr = bacm[3 * c + r];
                const double hab = h_acm_rc - h_aa;
                const double hbb = h_cm - h_acm_rc - h_acm_cr + h_aa;
                const double ha_ket = -h_acm_rc;
                const double hb_ket = -(h_cm - h_acm_rc);
                set_h4(oa, oa, r, c, h_aa);
                set_h4(oa, ob, r, c, hab);
                set_h4(ob, oa, c, r, hab);
                set_h4(ob, ob, r, c, hbb);
                set_h4(2, 2, r, c, h_cm);
                set_h4(oa, 2, r, c, ha_ket);
                set_h4(2, oa, c, r, ha_ket);
                set_h4(ob, 2, r, c, hb_ket);
                set_h4(2, ob, c, r, hb_ket);
            }
        }
    } else if (bra_same && !ket_same) {
        const int ka = 2 + (diff2_ket ? 1 : 0);
        const int kb = 2 + (1 - (diff2_ket ? 1 : 0));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const double h_cm = deriv2_sym6_get_device(cm6, r, c);
                const double h_aa = deriv2_sym6_get_device(kaa6, r, c);
                const double h_acm_rc = kacm[3 * r + c];
                const double h_acm_cr = kacm[3 * c + r];
                const double hab = h_acm_rc - h_aa;
                const double hbb = h_cm - h_acm_rc - h_acm_cr + h_aa;
                const double ha_bra = -h_acm_rc;
                const double hb_bra = -(h_cm - h_acm_rc);
                set_h4(ka, ka, r, c, h_aa);
                set_h4(ka, kb, r, c, hab);
                set_h4(kb, ka, c, r, hab);
                set_h4(kb, kb, r, c, hbb);
                set_h4(0, 0, r, c, h_cm);
                set_h4(ka, 0, r, c, ha_bra);
                set_h4(0, ka, c, r, ha_bra);
                set_h4(kb, 0, r, c, hb_bra);
                set_h4(0, kb, c, r, hb_bra);
            }
        }
    } else {
        const int oa = diff2_bra ? 1 : 0;
        const int ob = 1 - oa;
        const int ic = 2 + (diff2_ket ? 1 : 0);
        const int id = 2 + (1 - (diff2_ket ? 1 : 0));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const double h_cm = deriv2_sym6_get_device(cm6, r, c);
                const double h_baa = deriv2_sym6_get_device(baa6, r, c);
                const double h_bacm_rc = bacm[3 * r + c];
                const double h_bacm_cr = bacm[3 * c + r];
                const double h_b_ab = h_bacm_rc - h_baa;
                const double h_b_bb = h_cm - h_bacm_rc - h_bacm_cr + h_baa;
                set_h4(oa, oa, r, c, h_baa);
                set_h4(oa, ob, r, c, h_b_ab);
                set_h4(ob, oa, c, r, h_b_ab);
                set_h4(ob, ob, r, c, h_b_bb);

                const double h_kaa = deriv2_sym6_get_device(kaa6, r, c);
                const double h_kacm_rc = kacm[3 * r + c];
                const double h_kacm_cr = kacm[3 * c + r];
                const double h_k_cd = h_kacm_rc - h_kaa;
                const double h_k_dd = h_cm - h_kacm_rc - h_kacm_cr + h_kaa;
                set_h4(ic, ic, r, c, h_kaa);
                set_h4(ic, id, r, c, h_k_cd);
                set_h4(id, ic, c, r, h_k_cd);
                set_h4(id, id, r, c, h_k_dd);

                const double h_ac = xblk[3 * r + c];
                const double h_ad = -h_bacm_rc - h_ac;
                const double h_bc = -h_kacm_cr - h_ac;
                const double h_bd = -(h_cm - h_bacm_rc) - h_bc;

                set_h4(oa, ic, r, c, h_ac);
                set_h4(ic, oa, c, r, h_ac);
                set_h4(oa, id, r, c, h_ad);
                set_h4(id, oa, c, r, h_ad);
                set_h4(ob, ic, r, c, h_bc);
                set_h4(ic, ob, c, r, h_bc);
                set_h4(ob, id, r, c, h_bd);
                set_h4(id, ob, c, r, h_bd);
            }
        }
    }
    scatter_coalesced_quartet_hess_device(atoms, s_h4x4, s_uh, natoms, d_hess);
}

// ---------------------------------------------------------------------------
// Factorized energy-weight row contraction `U[0..dim_out-1] = sum_{ai} S[ai] * W[ao, ai]`
// supporting RHF & UHF, symmetric & non-symmetric density matrices, with `0 B` 4D `W`!
// `s_T` needs `(di1 + di2) * do2` doubles (`<= 2 * 15 * 15 = 450` doubles).
// ---------------------------------------------------------------------------
template <int Stride>
__device__ inline void compute_factorized_energy_u_row_coop_device(
    int tid,
    const double* __restrict__ s_S_row,
    int do1, int do2,
    int di1, int di2,
    std::size_t off_o1, std::size_t off_o2,
    std::size_t off_i1, std::size_t off_i2,
    std::size_t nbf,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k,
    double* __restrict__ s_T,
    double* __restrict__ s_u_row,
    double* __restrict__ s_red_opt = nullptr) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int dim_out = do1 * do2;
    const int dim_in = di1 * di2;
    const bool is_uhf = (D_beta != nullptr);

    double v_j = 0.0;
    if (has_j) {
        double my_vj = 0.0;
        for (int ai = tid; ai < dim_in; ai += Stride) {
            const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
            const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
            double d_in = da_is_sym
                ? gpu_ldg(D_alpha + kap * nbf + lam)
                : (0.5 * (gpu_ldg(D_alpha + kap * nbf + lam) +
                          gpu_ldg(D_alpha + lam * nbf + kap)));
            if (is_uhf) {
                d_in += db_is_sym
                    ? gpu_ldg(D_beta + kap * nbf + lam)
                    : (0.5 * (gpu_ldg(D_beta + kap * nbf + lam) +
                              gpu_ldg(D_beta + lam * nbf + kap)));
            }
            my_vj = std::fma(s_S_row[ai], d_in, my_vj);
        }
        if constexpr (Stride == 32) {
            (void)s_red_opt;
            my_vj = warp_reduce_sum_f64(my_vj);
            v_j = c_j * __shfl_sync(kFullMask, my_vj, 0);
        } else {
            const int lane = tid & 31;
            const int wid = tid >> 5;
            my_vj = warp_reduce_sum_f64(my_vj);
            if (lane == 0) s_red_opt[wid] = my_vj;
            __syncthreads();
            v_j = c_j * (s_red_opt[0] + s_red_opt[1] + s_red_opt[2] + s_red_opt[3]);
        }
    }

    for (int ao = tid; ao < dim_out; ao += Stride) {
        double val = 0.0;
        if (has_j) {
            const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
            const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
            double d_out = da_is_sym
                ? gpu_ldg(D_alpha + mu * nbf + nu)
                : (0.5 * (gpu_ldg(D_alpha + mu * nbf + nu) +
                          gpu_ldg(D_alpha + nu * nbf + mu)));
            if (is_uhf) {
                d_out += db_is_sym
                    ? gpu_ldg(D_beta + mu * nbf + nu)
                    : (0.5 * (gpu_ldg(D_beta + mu * nbf + nu) +
                              gpu_ldg(D_beta + nu * nbf + mu)));
            }
            val = v_j * d_out;
        }
        s_u_row[ao] = val;
    }
    if constexpr (Stride == 32) {
        __syncwarp(kFullMask);
    } else {
        __syncthreads();
    }

    if (!has_k) return;

    const int n_t1 = di1 * do2;
    const int n_t2 = di2 * do2;
    const int n_t_tot = n_t1 + n_t2;
    double* s_T1 = s_T;
    double* s_T2 = s_T + n_t1;

    const int n_spins = is_uhf ? 2 : 1;
    for (int sp = 0; sp < n_spins; ++sp) {
        const double* D_sp = (sp == 0) ? D_alpha : D_beta;
        const bool sym_sp = (sp == 0) ? da_is_sym : db_is_sym;
        const int n_passes = sym_sp ? 1 : 2;
        const double ck = sym_sp ? c_k_sym : c_k_gen;

        for (int kp = 0; kp < n_passes; ++kp) {
            const bool trD = (kp != 0);
            for (int idx = tid; idx < n_t_tot; idx += Stride) {
                double tv = 0.0;
                if (idx < n_t1) {
                    const int c = idx / do2;
                    const int b = idx % do2;
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                    const double* s_c = s_S_row + c * di2;
                    for (int d = 0; d < di2; ++d) {
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                        const double dv = trD ? gpu_ldg(D_sp + lam * nbf + nu)
                                              : gpu_ldg(D_sp + nu * nbf + lam);
                        tv = std::fma(s_c[d], dv, tv);
                    }
                } else {
                    const int loc = idx - n_t1;
                    const int d = loc / do2;
                    const int b = loc % do2;
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                    for (int c = 0; c < di1; ++c) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                        const double dv = trD ? gpu_ldg(D_sp + kap * nbf + nu)
                                              : gpu_ldg(D_sp + nu * nbf + kap);
                        tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                    }
                }
                s_T[idx] = tv;
            }
            if constexpr (Stride == 32) {
                __syncwarp(kFullMask);
            } else {
                __syncthreads();
            }

            for (int ao = tid; ao < dim_out; ao += Stride) {
                const int a = ao / do2;
                const int b = ao % do2;
                const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                double kv = 0.0;
                for (int c = 0; c < di1; ++c) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                    const double dv = trD ? gpu_ldg(D_sp + kap * nbf + mu)
                                          : gpu_ldg(D_sp + mu * nbf + kap);
                    kv = std::fma(dv, s_T1[c * do2 + b], kv);
                }
                for (int d = 0; d < di2; ++d) {
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                    const double dv = trD ? gpu_ldg(D_sp + lam * nbf + mu)
                                          : gpu_ldg(D_sp + mu * nbf + lam);
                    kv = std::fma(dv, s_T2[d * do2 + b], kv);
                }
                s_u_row[ao] = std::fma(ck, kv, s_u_row[ao]);
            }
            if constexpr (Stride == 32) {
                __syncwarp(kFullMask);
            } else {
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-initialized CTA-shared compact CSR axis table for `0 <= l <= 3` (`s..f`),
// eliminating per-quartet `init_small_axis_csr_serial_device` overhead.
// ---------------------------------------------------------------------------
struct GpuAxisCsrL3 {
    int l = 0;
    int dim_out = 1;
    int nnz = 1;
    std::uint8_t row_ptr[12]{};
    std::uint8_t lx[20]{};
    std::uint8_t ly[20]{};
    std::uint8_t lz[20]{};
    double val[20]{};
};

__device__ inline void init_axis_csr_l3_one_device(
    int l,
    GpuAxisMode mode,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    GpuAxisCsrL3& out) noexcept
{
    out.l = l;
    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = 1.0;
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }
    if (mode == GpuAxisMode::uniform_cartesian) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        const double* corr = ftab.corr[l].data();
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = corr[r];
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }
    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    out.dim_out = csr.dim_out;
    out.nnz = csr.nnz;
    for (int r = 0; r <= csr.dim_out; ++r) {
        out.row_ptr[r] = static_cast<std::uint8_t>(csr.row_ptr[static_cast<std::size_t>(r)]);
    }
    for (int p = 0; p < csr.nnz; ++p) {
        const int col = csr.cols[static_cast<std::size_t>(p)];
        const GpuCcaComp c = gpu_cca_component(l, col);
        out.lx[p] = c.lx;
        out.ly[p] = c.ly;
        out.lz[p] = c.lz;
        out.val[p] = csr.vals[static_cast<std::size_t>(p)];
    }
}

// ---------------------------------------------------------------------------
// Shared Stage-1 4-wide FMA contraction `s_S[r_p, ai] += sum_q (-1)^{ord(q)} R[p+q] * E_in[q, ai]`
// used across `deriv1`, `deriv2`, and `cphf_deriv1` Hermite warp & block kernels.
// ---------------------------------------------------------------------------
template <int Stride>
__device__ LIBAOINT_GPU_FORCEINLINE void accumulate_hermite_stage1_4wide_device(
    int tid,
    int p0,
    int p_cnt,
    int dim_in,
    int nherm_in,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ g_e_in,
    double* __restrict__ s_S) noexcept
{
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int stage1_jobs = p_cnt * n_ai_blk;
    for (int job = tid; job < stage1_jobs; job += Stride) {
        const int r_p = job / n_ai_blk;
        const int ai0 = (job % n_ai_blk) * 4;
        const int p = p0 + r_p;
        const int tp = static_cast<int>(s_tuv[p][0]);
        const int up = static_cast<int>(s_tuv[p][1]);
        const int vp = static_cast<int>(s_tuv[p][2]);
        const bool v1 = (ai0 + 1 < dim_in);
        const bool v2 = (ai0 + 2 < dim_in);
        const bool v3 = (ai0 + 3 < dim_in);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int q = 0; q < nherm_in; ++q) {
            const int tq = static_cast<int>(s_tuv[q][0]);
            const int uq = static_cast<int>(s_tuv[q][1]);
            const int vq = static_cast<int>(s_tuv[q][2]);
            const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
            const double rv =
                (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
            const double* ge = g_e_in + q * dim_in + ai0;
            s0 = std::fma(gpu_ldg(ge), rv, s0);
            if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
            if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
            if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
        }
        double* dst_row = s_S + r_p * dim_in + ai0;
        dst_row[0] += s0;
        if (v1) dst_row[1] += s1;
        if (v2) dst_row[2] += s2;
        if (v3) dst_row[3] += s3;
    }
}

// ---------------------------------------------------------------------------
// Shared Stage-1 4-wide FMA contraction for `deriv2` cross passes (`beta in {0,1,2}`):
// `s_S[(beta * p_cnt + r_p) * dim_in + ai] += sum_{rq} R[p + q0 + rq] * s_D1_in[beta, rq, ai]`.
// ---------------------------------------------------------------------------
template <int Stride>
__device__ LIBAOINT_GPU_FORCEINLINE void accumulate_hermite_cross_stage1_4wide_device(
    int tid,
    int p0,
    int p_cnt,
    int q0,
    int q_cnt,
    int dim_in,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ s_D1_in,
    double* __restrict__ s_S) noexcept
{
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int bp_jobs = p_cnt * n_ai_blk;
    const int stage1_jobs = 3 * bp_jobs;
    const int d1_tot = q_cnt * dim_in;
    for (int job = tid; job < stage1_jobs; job += Stride) {
        const int beta = job / bp_jobs;
        const int rem = job - beta * bp_jobs;
        const int r_p = rem / n_ai_blk;
        const int ai0 = (rem % n_ai_blk) * 4;
        const int p = p0 + r_p;
        const int tp = static_cast<int>(s_tuv[p][0]);
        const int up = static_cast<int>(s_tuv[p][1]);
        const int vp = static_cast<int>(s_tuv[p][2]);
        const bool v1 = (ai0 + 1 < dim_in);
        const bool v2 = (ai0 + 2 < dim_in);
        const bool v3 = (ai0 + 3 < dim_in);
        const double* d1_base = s_D1_in + beta * d1_tot;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int rq = 0; rq < q_cnt; ++rq) {
            const int q = q0 + rq;
            const int h_pq = gpu_hermite_index(
                tp + static_cast<int>(s_tuv[q][0]),
                up + static_cast<int>(s_tuv[q][1]),
                vp + static_cast<int>(s_tuv[q][2]));
            const double rv = s_R[h_pq];
            const double* ge = d1_base + rq * dim_in + ai0;
            s0 = std::fma(ge[0], rv, s0);
            if (v1) s1 = std::fma(ge[1], rv, s1);
            if (v2) s2 = std::fma(ge[2], rv, s2);
            if (v3) s3 = std::fma(ge[3], rv, s3);
        }
        double* dst_row = s_S + (beta * p_cnt + r_p) * dim_in + ai0;
        dst_row[0] += s0;
        if (v1) dst_row[1] += s1;
        if (v2) dst_row[2] += s2;
        if (v3) dst_row[3] += s3;
    }
}

// ---------------------------------------------------------------------------
// Shared CSR pair-AO 1st-derivative Hermite evaluator `(dx_s, dy_s, dz_s)`
// for AO index `(a, b)` and Hermite index `(tp, up, vp)` (`ket_sign = false`).
// ---------------------------------------------------------------------------
template <typename CsrT>
__device__ LIBAOINT_GPU_FORCEINLINE void eval_pair_csr_d1_3_device(
    int a,
    int b,
    int tp,
    int up,
    int vp,
    int d1_flag,
    int d2_flag,
    double ta1,
    double ta2,
    const double* __restrict__ Ex,
    const double* __restrict__ Ey,
    const double* __restrict__ Ez,
    const CsrT& csr1,
    const CsrT& csr2,
    double& dx_s,
    double& dy_s,
    double& dz_s) noexcept
{
    dx_s = 0.0;
    dy_s = 0.0;
    dz_s = 0.0;
    const int p1_end = csr1.row_ptr[a + 1];
    const int p2_beg = csr2.row_ptr[b];
    const int p2_end = csr2.row_ptr[b + 1];
    for (int p1 = csr1.row_ptr[a]; p1 < p1_end; ++p1) {
        const int ix = csr1.lx[p1];
        const int iy = csr1.ly[p1];
        const int iz = csr1.lz[p1];
        const double v1 = csr1.val[p1];
        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
            const int jx = csr2.lx[p2];
            const int jy = csr2.ly[p2];
            const int jz = csr2.lz[p2];
            const int sx = ix + jx;
            const int sy = iy + jy;
            const int sz = iz + jz;
            if (sx + 1 < tp || sy + 1 < up || sz + 1 < vp) continue;
            const double w12 = v1 * csr2.val[p2];

            const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
            const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
            const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;

            if (ey0 != 0.0 && ez0 != 0.0) {
                const double edx = eval_gen_hermite_e_deriv_device(
                    Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false);
                dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
            }
            if (ex0 != 0.0 && ez0 != 0.0) {
                const double edy = eval_gen_hermite_e_deriv_device(
                    Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false);
                dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
            }
            if (ex0 != 0.0 && ey0 != 0.0) {
                const double edz = eval_gen_hermite_e_deriv_device(
                    Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false);
                dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared CSR pair-AO 2nd-derivative (`d2_6`) + mixed internal-CM (`dcm_9`)
// evaluator for AO index `(a, b)` and Hermite index `(tp, up, vp)`.
// ---------------------------------------------------------------------------
template <typename CsrT>
__device__ LIBAOINT_GPU_FORCEINLINE void eval_pair_csr_d2_and_cm_device(
    int a,
    int b,
    int tp,
    int up,
    int vp,
    int d1_f,
    int d2_f,
    double ta1,
    double ta2,
    const double* __restrict__ Ex,
    const double* __restrict__ Ey,
    const double* __restrict__ Ez,
    const CsrT& csr1,
    const CsrT& csr2,
    double (&d2_6)[6],
    double (&dcm_9)[9]) noexcept
{
    LIBAOINT_GPU_UNROLL
    for (int k = 0; k < 6; ++k) d2_6[k] = 0.0;
    LIBAOINT_GPU_UNROLL
    for (int k = 0; k < 9; ++k) dcm_9[k] = 0.0;

    const int p1_end = csr1.row_ptr[a + 1];
    const int p2_beg = csr2.row_ptr[b];
    const int p2_end = csr2.row_ptr[b + 1];

    for (int p1 = csr1.row_ptr[a]; p1 < p1_end; ++p1) {
        const int ix = csr1.lx[p1];
        const int iy = csr1.ly[p1];
        const int iz = csr1.lz[p1];
        const double v1 = csr1.val[p1];
        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
            const int jx = csr2.lx[p2];
            const int jy = csr2.ly[p2];
            const int jz = csr2.lz[p2];
            const int sx = ix + jx;
            const int sy = iy + jy;
            const int sz = iz + jz;
            if (sx + 2 < tp || sy + 2 < up || sz + 2 < vp) continue;
            const double w12 = v1 * csr2.val[p2];

            const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
            const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
            const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;

            const double ex1 = (tp <= sx + 1)
                ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_f, d2_f, ta1, ta2, tp, false)
                : 0.0;
            const double ey1 = (up <= sy + 1)
                ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_f, d2_f, ta1, ta2, up, false)
                : 0.0;
            const double ez1 = (vp <= sz + 1)
                ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_f, d2_f, ta1, ta2, vp, false)
                : 0.0;

            if (ey0 != 0.0 && ez0 != 0.0) {
                const double ex2 = eval_gen_hermite_e_deriv_device(
                    Ex, ix, jx, 2 * d1_f, 2 * d2_f, ta1, ta2, tp, false);
                d2_6[0] = std::fma(w12 * ex2, ey0 * ez0, d2_6[0]);
            }
            if (ez0 != 0.0) d2_6[1] = std::fma(w12 * (ex1 * ey1), ez0, d2_6[1]);
            if (ey0 != 0.0) d2_6[2] = std::fma(w12 * (ex1 * ez1), ey0, d2_6[2]);
            if (ex0 != 0.0 && ez0 != 0.0) {
                const double ey2 = eval_gen_hermite_e_deriv_device(
                    Ey, iy, jy, 2 * d1_f, 2 * d2_f, ta1, ta2, up, false);
                d2_6[3] = std::fma(w12 * ex0, ey2 * ez0, d2_6[3]);
            }
            if (ex0 != 0.0) d2_6[4] = std::fma(w12 * ex0, ey1 * ez1, d2_6[4]);
            if (ex0 != 0.0 && ey0 != 0.0) {
                const double ez2 = eval_gen_hermite_e_deriv_device(
                    Ez, iz, jz, 2 * d1_f, 2 * d2_f, ta1, ta2, vp, false);
                d2_6[5] = std::fma(w12 * (ex0 * ey0), ez2, d2_6[5]);
            }

            if (tp >= 1 && (tp - 1 <= sx + 1) && (up <= sy + 1) && (vp <= sz + 1)) {
                const int t1 = tp - 1;
                const double ex0_m = (t1 <= sx) ? Ex[gen_hermite_e_offset(ix, jx, t1)] : 0.0;
                const double ex1_m = eval_gen_hermite_e_deriv_device(
                    Ex, ix, jx, d1_f, d2_f, ta1, ta2, t1, false);
                if (ey0 != 0.0 && ez0 != 0.0) dcm_9[0] = std::fma(w12 * ex1_m, ey0 * ez0, dcm_9[0]);
                if (ex0_m != 0.0 && ez0 != 0.0) dcm_9[3] = std::fma(w12 * ex0_m, ey1 * ez0, dcm_9[3]);
                if (ex0_m != 0.0 && ey0 != 0.0) dcm_9[6] = std::fma(w12 * (ex0_m * ey0), ez1, dcm_9[6]);
            }
            if (up >= 1 && (tp <= sx + 1) && (up - 1 <= sy + 1) && (vp <= sz + 1)) {
                const int u1 = up - 1;
                const double ey0_m = (u1 <= sy) ? Ey[gen_hermite_e_offset(iy, jy, u1)] : 0.0;
                const double ey1_m = eval_gen_hermite_e_deriv_device(
                    Ey, iy, jy, d1_f, d2_f, ta1, ta2, u1, false);
                if (ey0_m != 0.0 && ez0 != 0.0) dcm_9[1] = std::fma(w12 * ex1, ey0_m * ez0, dcm_9[1]);
                if (ex0 != 0.0 && ez0 != 0.0) dcm_9[4] = std::fma(w12 * ex0, ey1_m * ez0, dcm_9[4]);
                if (ex0 != 0.0 && ey0_m != 0.0) dcm_9[7] = std::fma(w12 * (ex0 * ey0_m), ez1, dcm_9[7]);
            }
            if (vp >= 1 && (tp <= sx + 1) && (up <= sy + 1) && (vp - 1 <= sz + 1)) {
                const int v1_idx = vp - 1;
                const double ez0_m = (v1_idx <= sz) ? Ez[gen_hermite_e_offset(iz, jz, v1_idx)] : 0.0;
                const double ez1_m = eval_gen_hermite_e_deriv_device(
                    Ez, iz, jz, d1_f, d2_f, ta1, ta2, v1_idx, false);
                if (ey0 != 0.0 && ez0_m != 0.0) dcm_9[2] = std::fma(w12 * ex1, ey0 * ez0_m, dcm_9[2]);
                if (ex0 != 0.0 && ez0_m != 0.0) dcm_9[5] = std::fma(w12 * ex0, ey1 * ez0_m, dcm_9[5]);
                if (ex0 != 0.0 && ey0 != 0.0) dcm_9[8] = std::fma(w12 * (ex0 * ey0), ez1_m, dcm_9[8]);
            }
        }
    }
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
