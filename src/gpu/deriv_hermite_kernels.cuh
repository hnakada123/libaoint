// SPDX-License-Identifier: Apache-2.0
//
// On-chip McMurchie-Davidson AO-Hermite (`d_e_tilde` + 1st/2nd Hermite
// derivative recurrence + factorized `J`/`K` contraction) CUDA kernels and
// shared device building blocks for nuclear 1st and 2nd derivative contractions
// (`deriv1`, `deriv2`, `cphf_deriv1`, and 3c DF `d1`/`d2`).
//
// Key architectural invariants:
//   - Zero global DRAM scratch (`0 B` per block) and zero local-memory stack
//     spills across all `la, lb, lc, ld <= 4` (`s, p, d, f, g`) shells.
//   - Reuses persistent `DeviceBasisCache::d_e_tilde` for all undifferentiated
//     bra/ket pairs and center-of-mass pair translations `\nabla_P R_{t,u,v}`.
//   - Exploits concentric pair coincidence (`atom_1 == atom_2` -> zero
//     derivative `E` construction!) and self-quartet antisymmetry (`\nabla_P E = 0`).
//   - Factorizes quartet energy weights `W_{ab,cd}` (`J` into `O(dim)` 1D dot
//     products and `K` into `O(dim^{1.5})` 2D intermediates `s_T`), avoiding any
//     4D `W[a,b,c,d]` buffer up to Cartesian `(gg|gg)`.
//   - All kernel static shared-memory footprints are strictly `< 48 KB`
//     (`49,152 B` Pascal `sm_61` hardware limit).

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

// Compact 1D Hermite `E` axis strides for `d1`:
//   - `l1, l2 <= 1` (`max_ext <= 2, other <= 1`): max `gen_hermite_e_offset(2,1,3) == 71 < 72`
//   - `l1, l2 <= 2` (`max_ext <= 3, other <= 2`): max `gen_hermite_e_offset(3,2,5) == 119 < 120`
//   - `l1, l2 <= 3` (`max_ext <= 4, other <= 3`): max `gen_hermite_e_offset(4,3,7) == 179 < 184`
inline constexpr int kDeriv1HermiteEAxisStride1 = 72;
inline constexpr int kDeriv1HermiteEAxisStride2 = 120;
inline constexpr int kDeriv1HermiteEAxisStride3 = 184;

// Evaluates `R^m_{000}` (`0 <= m <= L <= 24`) for RSH / Coulomb operators:
//   - `L <= kGpuBoysMaxM` (`15`): fast division-free Chebyshev-7 lookup (`0 B` `F[]`)
//   - `16 <= L <= 24` (`g`-shell high-L derivatives): exact `boys_core_integrals_device`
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

// Locally coalesces up to 4 shell-center force vectors `(atoms[0..3], f[0..3][3])`
// in pure scalar registers (`0 B` local stack) before issuing at most one
// `gpu_atomic_add_f64` per unique nuclear coordinate in the quartet.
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
// 1. Stack-free pure-register `(ss|ss)` 1st-derivative kernel (`L_total == 0`)
//    1 thread = 1 quartet, `0 B` shared memory, `0 B` local stack, zero Rys
//    table lookups, zero `sqrt()` / FP64 division (`gpu_rsqrt` + Chebyshev-7).
// ---------------------------------------------------------------------------
template <int Tag = 0>
__global__ __launch_bounds__(128, 8) void deriv1_ssss_hermite_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *d_num_tasks) return;

    const QuartetTask qt = tasks[tid];
    const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
    const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
    if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData si = shells[bp_entry.i];
    const GpuShellData sj = shells[bp_entry.j];
    const GpuShellData sk = shells[kp_entry.i];
    const GpuShellData sl = shells[kp_entry.j];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) return;
    if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) return;

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const double mult =
        gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
    const double c_j = 0.5 * mult * prescale * j_scale;
    const double c_k_sym = -0.25 * mult * prescale * k_scale;
    const double c_k_gen = -0.125 * mult * prescale * k_scale;
    const double w0 = compute_uhf_quartet_energy_weight_elem_device(
        nbf,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        D_alpha, da_is_sym, D_beta, db_is_sym,
        c_j, c_k_sym, c_k_gen, (c_j != 0.0), (k_scale != 0.0));
    if (w0 == 0.0) return;

    const bool bra_same = (atoms[0] == atoms[1]);
    const bool ket_same = (atoms[2] == atoms[3]);
    const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);

    double f_cm[3]{0.0, 0.0, 0.0};
    double f_a[3]{0.0, 0.0, 0.0};
    double f_c[3]{0.0, 0.0, 0.0};

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        const double ta_b = bp.two_alpha_a;
        const double wb = ta_b * bp.half_inv;
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
            const double ex41 = rsqrt_s * rsqrt_s;
            const double rho = (bp.zeta * kp.zeta) * ex41;
            const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
            double G[2];
            eval_r000_static_device<1, false>(
                rho, pq, base_pref, rsh, tables.boys_grid_cheb, G);

            const double g1x = pq[0] * G[1];
            const double g1y = pq[1] * G[1];
            const double g1z = pq[2] * G[1];
            if (!self_pair) {
                f_cm[0] += g1x;
                f_cm[1] += g1y;
                f_cm[2] += g1z;
            }
            if (!bra_same) {
                f_a[0] = std::fma(ta_b * bp.minus_first[0], G[0], std::fma(wb, g1x, f_a[0]));
                f_a[1] = std::fma(ta_b * bp.minus_first[1], G[0], std::fma(wb, g1y, f_a[1]));
                f_a[2] = std::fma(ta_b * bp.minus_first[2], G[0], std::fma(wb, g1z, f_a[2]));
            }
            if (!ket_same && !self_pair) {
                const double ta_k = kp.two_alpha_a;
                const double wk = ta_k * kp.half_inv;
                f_c[0] = std::fma(ta_k * kp.minus_first[0], G[0], std::fma(-wk, g1x, f_c[0]));
                f_c[1] = std::fma(ta_k * kp.minus_first[1], G[0], std::fma(-wk, g1y, f_c[1]));
                f_c[2] = std::fma(ta_k * kp.minus_first[2], G[0], std::fma(-wk, g1z, f_c[2]));
            }
        }
    }

    double forces[4][3]{};
    if (self_pair) {
        for (int ax = 0; ax < 3; ++ax) {
            const double v = (2.0 * w0) * f_a[ax];
            forces[0][ax] = v;
            forces[1][ax] = -v;
        }
    } else {
        for (int ax = 0; ax < 3; ++ax) {
            if (bra_same) {
                forces[0][ax] = w0 * f_cm[ax];
            } else {
                forces[0][ax] = w0 * f_a[ax];
                forces[1][ax] = w0 * (f_cm[ax] - f_a[ax]);
            }
            if (ket_same) {
                forces[2][ax] = -w0 * f_cm[ax];
            } else {
                forces[2][ax] = w0 * f_c[ax];
                forces[3][ax] = w0 * (-f_cm[ax] - f_c[ax]);
            }
        }
    }
    scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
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
// eliminating all per-quartet `init_small_axis_csr_serial_device` overhead.
// Max `dim_out <= 10`, max `nnz <= 16` (`20` capacity with padding).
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

// Compact 24-double 1D Hermite `E` builder & 1st-derivative evaluator for
// `so1.l + so2.l <= 2` (`(l1_max + 1) * (l2_max + 1) <= 6`, `t <= 3`).
__device__ LIBAOINT_GPU_FORCEINLINE void build_compact24_hermite_e_axis_device(
    int l1_max,
    int l2_max,
    double half_inv,
    double minus_first,
    double minus_second,
    double* __restrict__ E) noexcept
{
    const int js = l2_max + 1;
    for (int k = 0; k < 24; ++k) E[k] = 0.0;
    E[0] = 1.0;
    for (int i = 0; i < l1_max; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double v = (t > 0) ? (half_inv * E[(i * js) * 4 + (t - 1)]) : 0.0;
            if (t <= i) v = std::fma(minus_first, E[(i * js) * 4 + t], v);
            if (t + 1 <= i) {
                v = std::fma(static_cast<double>(t + 1), E[(i * js) * 4 + (t + 1)], v);
            }
            E[((i + 1) * js) * 4 + t] = v;
        }
    }
    for (int i = 0; i <= l1_max; ++i) {
        for (int j = 0; j < l2_max; ++j) {
            const int deg = i + j;
            for (int t = 0; t <= deg + 1; ++t) {
                double v = (t > 0) ? (half_inv * E[(i * js + j) * 4 + (t - 1)]) : 0.0;
                if (t <= deg) v = std::fma(minus_second, E[(i * js + j) * 4 + t], v);
                if (t + 1 <= deg) {
                    v = std::fma(static_cast<double>(t + 1), E[(i * js + j) * 4 + (t + 1)], v);
                }
                E[(i * js + (j + 1)) * 4 + t] = v;
            }
        }
    }
}

__device__ LIBAOINT_GPU_FORCEINLINE double eval_compact24_hermite_e_d1_device(
    const double* __restrict__ E,
    int js,
    int i,
    int j,
    int d1_flag,
    double ta1,
    double ta2,
    int t) noexcept
{
    if (d1_flag != 0) {
        double r = (t <= i + 1 + j) ? (ta1 * E[((i + 1) * js + j) * 4 + t]) : 0.0;
        if (i >= 1 && t <= i - 1 + j) {
            r -= static_cast<double>(i) * E[((i - 1) * js + j) * 4 + t];
        }
        return r;
    }
    double r = (t <= i + j + 1) ? (ta2 * E[(i * js + (j + 1)) * 4 + t]) : 0.0;
    if (j >= 1 && t <= i + j - 1) {
        r -= static_cast<double>(j) * E[(i * js + (j - 1)) * 4 + t];
    }
    return r;
}

// ---------------------------------------------------------------------------
// 2A. 1-Thread-per-Quartet Low-`L` AO-Hermite `d1` kernel
//     (`1 <= L_total <= 3` and `la + lb <= 2, lc + ld <= 2`, `32` independent
//      threads/block = 32 quartets/block, `42.5 KB < 48 KB` shared memory,
//      zero intra-quartet barriers, `W` built ONCE per quartet!).
// ---------------------------------------------------------------------------
template <int Tag = 0>
__global__ __launch_bounds__(32, 2) void deriv1_low_l_hermite_1t_kernel(
    bool prefer_bra_outer,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    __shared__ GpuAxisCsrL3 s_csr_tab[3][4];
    __shared__ double s_W_thr[32][27];
    __shared__ double s_S_thr[32][60];
    __shared__ double s_work_thr[32][72];
    __shared__ std::uint8_t s_tuv[20][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int lt = static_cast<int>(threadIdx.x);
    if (lt < 12) {
        init_axis_csr_l3_one_device(
            lt >> 2, static_cast<GpuAxisMode>(lt & 3), *tables.fused_xform,
            s_csr_tab[lt >> 2][lt & 3]);
    }
    if (lt == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= 3; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    double* my_W = s_W_thr[lt];
    double* my_S = s_S_thr[lt];
    double* my_work = s_work_thr[lt];

    const unsigned int gtid = blockIdx.x * 32u + static_cast<unsigned int>(lt);
    const unsigned int gstep = gridDim.x * 32u;

    for (unsigned int t_idx = gtid; t_idx < n_tasks; t_idx += gstep) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const int di_a = si.dim_out;
        const int di_b = sj.dim_out;
        const int di_c = sk.dim_out;
        const int di_d = sl.dim_out;
        const int dim_bra = di_a * di_b;
        const int dim_ket = di_c * di_d;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double w_l1 = 0.0;
        for (int ab = 0; ab < dim_bra; ++ab) {
            const std::size_t mu = off_i + static_cast<std::size_t>(ab / di_b);
            const std::size_t nu = off_j + static_cast<std::size_t>(ab % di_b);
            for (int cd = 0; cd < dim_ket; ++cd) {
                const std::size_t kap = off_k + static_cast<std::size_t>(cd / di_d);
                const std::size_t lam = off_l + static_cast<std::size_t>(cd % di_d);
                const double wv = compute_uhf_quartet_energy_weight_elem_device(
                    nbf, mu, nu, kap, lam,
                    D_alpha, da_is_sym, D_beta, db_is_sym,
                    c_j, c_k_sym, c_k_gen, has_j, has_k);
                my_W[ab * dim_ket + cd] = wv;
                w_l1 += std::abs(wv);
            }
        }
        if (!(w_l1 > 0.0)) continue;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = !prefer_bra_outer;
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            const GpuShellPairEntry& op_entry = ket_outer ? kp_entry : bp_entry;
            const GpuShellPairEntry& ip_entry = ket_outer ? bp_entry : kp_entry;
            const std::int64_t o_e_base = ket_outer ? ket_e_base : bra_e_base;
            const std::int64_t i_e_base = ket_outer ? bra_e_base : ket_e_base;
            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const int do2 = so2.dim_out;
            const int dim_out = ket_outer ? dim_ket : dim_bra;
            const int dim_in = ket_outer ? dim_bra : dim_ket;

            const int l_out = so1.l + so2.l;
            const int l_in = (ket_outer ? (si.l + sj.l) : (sk.l + sl.l));
            const int L_r = l_out + l_in + 1;
            const int nherm_out = gpu_num_hermite(l_out);
            const int nherm_out1 = gpu_num_hermite(l_out + 1);
            const int nherm_in = gpu_num_hermite(l_in);
            const int e_out_sz = nherm_out * dim_out;
            const int e_in_sz = nherm_in * dim_in;

            const GpuAxisCsrL3& csr1 = s_csr_tab[so1.l][so1.axis_mode & 3];
            const GpuAxisCsrL3& csr2 = s_csr_tab[so2.l][so2.axis_mode & 3];

            const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
            const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

            const int p_tile = 60 / dim_in;
            const int d1_flag = diff2 ? 0 : 1;
            const int d2_flag = diff2 ? 1 : 0;
            const int l1_max = so1.l + d1_flag;
            const int l2_max = so2.l + d2_flag;
            const int js = l2_max + 1;

            double p_cm[3]{0.0, 0.0, 0.0};
            double p_d1[3]{0.0, 0.0, 0.0};

            for (int io = 0; io < op_entry.nprim_pairs; ++io) {
                const double op_cx = o_pp[io].center[0];
                const double op_cy = o_pp[io].center[1];
                const double op_cz = o_pp[io].center[2];
                const double op_zeta = o_pp[io].zeta;
                const double op_hinv = o_pp[io].half_inv;
                const double op_pref = o_pp[io].pref;
                const double op_ta1 = o_pp[io].two_alpha_a;
                const double op_ta2 = o_pp[io].two_alpha_b;
                const double op_m1x = o_pp[io].minus_first[0];
                const double op_m1y = o_pp[io].minus_first[1];
                const double op_m1z = o_pp[io].minus_first[2];
                const double op_m2x = o_pp[io].minus_second[0];
                const double op_m2y = o_pp[io].minus_second[1];
                const double op_m2z = o_pp[io].minus_second[2];
                const double* g_e_out =
                    d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

                for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
                    const int p_cnt =
                        ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
                    const int s_tot = p_cnt * dim_in;
                    for (int k = 0; k < s_tot; ++k) my_S[k] = 0.0;

                    for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                        const double pq[3] = {
                            op_cx - i_pp[ii].center[0],
                            op_cy - i_pp[ii].center[1],
                            op_cz - i_pp[ii].center[2],
                        };
                        const double ip_zeta = i_pp[ii].zeta;
                        const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                        const double ex41 = rsqrt_s * rsqrt_s;
                        const double rho = (op_zeta * ip_zeta) * ex41;
                        const double base_pref = kGpuTwoPi52 * rsqrt_s;

                        eval_rsh_hermite_r4_serial_device(
                            L_r, rho, pq, base_pref, rsh, tables, my_work);

                        const double* g_e_in =
                            d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                        for (int r_p = 0; r_p < p_cnt; ++r_p) {
                            const int p = p0 + r_p;
                            const int tp = static_cast<int>(s_tuv[p][0]);
                            const int up = static_cast<int>(s_tuv[p][1]);
                            const int vp = static_cast<int>(s_tuv[p][2]);
                            double* dst_row = my_S + r_p * dim_in;
                            for (int q = 0; q < nherm_in; ++q) {
                                const int tq = static_cast<int>(s_tuv[q][0]);
                                const int uq = static_cast<int>(s_tuv[q][1]);
                                const int vq = static_cast<int>(s_tuv[q][2]);
                                const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
                                const double rv = (((tq + uq + vq) & 1) != 0)
                                    ? -my_work[h_pq]
                                    : my_work[h_pq];
                                const double* ge = g_e_in + q * dim_in;
                                for (int ai = 0; ai < dim_in; ++ai) {
                                    dst_row[ai] = std::fma(gpu_ldg(ge + ai), rv, dst_row[ai]);
                                }
                            }
                        }
                    }

                    double* Ex = my_work;
                    double* Ey = my_work + 24;
                    double* Ez = my_work + 48;
                    if (want_d1) {
                        build_compact24_hermite_e_axis_device(
                            l1_max, l2_max, op_hinv, op_m1x, op_m2x, Ex);
                        build_compact24_hermite_e_axis_device(
                            l1_max, l2_max, op_hinv, op_m1y, op_m2y, Ey);
                        build_compact24_hermite_e_axis_device(
                            l1_max, l2_max, op_hinv, op_m1z, op_m2z, Ez);
                    }

                    for (int r_p = 0; r_p < p_cnt; ++r_p) {
                        const int p = p0 + r_p;
                        const int tp = static_cast<int>(s_tuv[p][0]);
                        const int up = static_cast<int>(s_tuv[p][1]);
                        const int vp = static_cast<int>(s_tuv[p][2]);
                        const int px = (want_cm && tp > 0) ? gpu_hermite_index(tp - 1, up, vp) : -1;
                        const int py = (want_cm && up > 0) ? gpu_hermite_index(tp, up - 1, vp) : -1;
                        const int pz = (want_cm && vp > 0) ? gpu_hermite_index(tp, up, vp - 1) : -1;
                        const double* s_row = my_S + r_p * dim_in;

                        for (int ao = 0; ao < dim_out; ++ao) {
                            double u_val = 0.0;
                            if (!ket_outer) {
                                const double* w_ao = my_W + ao * dim_in;
                                for (int ai = 0; ai < dim_in; ++ai) {
                                    u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                                }
                            } else {
                                for (int ai = 0; ai < dim_in; ++ai) {
                                    u_val = std::fma(my_W[ai * dim_out + ao], s_row[ai], u_val);
                                }
                            }
                            if (u_val == 0.0) continue;

                            if (px >= 0) p_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), u_val, p_cm[0]);
                            if (py >= 0) p_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), u_val, p_cm[1]);
                            if (pz >= 0) p_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), u_val, p_cm[2]);

                            if (want_d1) {
                                const double uv = op_pref * u_val;
                                const int a = ao / do2;
                                const int b = ao % do2;
                                const int p1_end = csr1.row_ptr[a + 1];
                                const int p2_beg = csr2.row_ptr[b];
                                const int p2_end = csr2.row_ptr[b + 1];
                                double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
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
                                        const double ex0 = (tp <= sx) ? Ex[(ix * js + jx) * 4 + tp] : 0.0;
                                        const double ey0 = (up <= sy) ? Ey[(iy * js + jy) * 4 + up] : 0.0;
                                        const double ez0 = (vp <= sz) ? Ez[(iz * js + jz) * 4 + vp] : 0.0;
                                        if (ey0 != 0.0 && ez0 != 0.0) {
                                            const double edx = eval_compact24_hermite_e_d1_device(
                                                Ex, js, ix, jx, d1_flag, op_ta1, op_ta2, tp);
                                            dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
                                        }
                                        if (ex0 != 0.0 && ez0 != 0.0) {
                                            const double edy = eval_compact24_hermite_e_d1_device(
                                                Ey, js, iy, jy, d1_flag, op_ta1, op_ta2, up);
                                            dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
                                        }
                                        if (ex0 != 0.0 && ey0 != 0.0) {
                                            const double edz = eval_compact24_hermite_e_d1_device(
                                                Ez, js, iz, jz, d1_flag, op_ta1, op_ta2, vp);
                                            dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
                                        }
                                    }
                                }
                                p_d1[0] = std::fma(uv, dx_s, p_d1[0]);
                                p_d1[1] = std::fma(uv, dy_s, p_d1[1]);
                                p_d1[2] = std::fma(uv, dz_s, p_d1[2]);
                            }
                        }
                    }
                }
            }

            if (want_cm) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                }
            }
            if (want_d1) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                    else f_bra_d1[ax] = p_d1[ax];
                }
            }
        }

        double forces[4][3]{};
        LIBAOINT_GPU_UNROLL
        for (int ax = 0; ax < 3; ++ax) {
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
        scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
    }
}

// ---------------------------------------------------------------------------
// 2B. Multi-Warp (`NWarps` = 4 or 2) AO-Hermite `d1` kernel with precomputed
//     quartet energy weight matrix `s_W[dim_bra * dim_ket]` and CTA-shared
//     `GpuAxisCsrL3` (`la, lb, lc, ld <= 3`, `L_total <= 11`, `0 B` Stage-2
//     global DRAM `D` loads, 1 single fused Stage-2 warp loop per `io`!).
// ---------------------------------------------------------------------------
template <int MaxS, int EAxisStride>
__device__ inline void eval_deriv1_outer_pass_warp_w_device(
    int lane,
    bool ket_outer,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_cm,
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = MaxS / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const double op_cx = o_pp[io].center[0];
        const double op_cy = o_pp[io].center[1];
        const double op_cz = o_pp[io].center[2];
        const double op_zeta = o_pp[io].zeta;
        const double op_hinv = o_pp[io].half_inv;
        const double op_pref = o_pp[io].pref;
        const double op_ta1 = o_pp[io].two_alpha_a;
        const double op_ta2 = o_pp[io].two_alpha_b;
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            const int stage1_jobs = p_cnt * n_ai_blk;
            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - i_pp[ii].center[0],
                    op_cy - i_pp[ii].center[1],
                    op_cz - i_pp[ii].center[2],
                };
                const double ip_zeta = i_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = lane; job < stage1_jobs; job += 32) {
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
                            (((tq + uq + vq) & 1) != 0) ? -s_scratch[h_pq] : s_scratch[h_pq];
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
                __syncwarp(kFullMask);
            }

            double* s_e_ax = s_scratch;
            if (want_d1) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * EAxisStride);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + EAxisStride;
            const double* Ez = s_e_ax + 2 * EAxisStride;

            // Single fused parallel Stage-2 loop across `(r_p, ao)` (`1` barrier per `io`!)
            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                    }
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                    }
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp > 0)) {
                    if (tp > 0) {
                        const int px = gpu_hermite_index(tp - 1, up, vp);
                        my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), u_val, my_cm[0]);
                    }
                    if (up > 0) {
                        const int py = gpu_hermite_index(tp, up - 1, vp);
                        my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), u_val, my_cm[1]);
                    }
                    if (vp > 0) {
                        const int pz = gpu_hermite_index(tp, up, vp - 1);
                        my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), u_val, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double uv = op_pref * u_val;
                    const int a = ao / do2;
                    const int b = ao % do2;
                    const int p1_end = s_csr1.row_ptr[a + 1];
                    const int p2_beg = s_csr2.row_ptr[b];
                    const int p2_end = s_csr2.row_ptr[b + 1];
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                        const int ix = s_csr1.lx[p1];
                        const int iy = s_csr1.ly[p1];
                        const int iz = s_csr1.lz[p1];
                        const double v1 = s_csr1.val[p1];
                        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                            const int jx = s_csr2.lx[p2];
                            const int jy = s_csr2.ly[p2];
                            const int jz = s_csr2.lz[p2];
                            const int sx = ix + jx;
                            const int sy = iy + jy;
                            const int sz = iz + jz;
                            if (sx + 1 < tp || sy + 1 < up || sz + 1 < vp) continue;
                            const double w12 = v1 * s_csr2.val[p2];

                            const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
                            const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
                            const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;

                            if (ey0 != 0.0 && ez0 != 0.0) {
                                const double edx = eval_gen_hermite_e_deriv_device(
                                    Ex, ix, jx, d1_flag, d2_flag, op_ta1, op_ta2, tp, false);
                                dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
                            }
                            if (ex0 != 0.0 && ez0 != 0.0) {
                                const double edy = eval_gen_hermite_e_deriv_device(
                                    Ey, iy, jy, d1_flag, d2_flag, op_ta1, op_ta2, up, false);
                                dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
                            }
                            if (ex0 != 0.0 && ey0 != 0.0) {
                                const double edz = eval_gen_hermite_e_deriv_device(
                                    Ez, iz, jz, d1_flag, d2_flag, op_ta1, op_ta2, vp, false);
                                dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
                            }
                        }
                    }
                    my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                    my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                    my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        out_f_cm[ax] = __shfl_sync(kFullMask, v_cm, 0);
        out_f_d1[ax] = __shfl_sync(kFullMask, v_d1, 0);
    }
}

template <int NWarps, int MaxS, int MaxW, int MaxScratch, int EAxisStride, int MaxTuv, int MinBlocksPerSm>
__global__ __launch_bounds__(32 * NWarps, MinBlocksPerSm) void deriv1_hermite_mwarp_w_kernel(
    int max_pair_ord1,
    bool prefer_bra_outer,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    __shared__ double s_S_warp[NWarps][MaxS];
    __shared__ double s_W_warp[NWarps][MaxW];
    __shared__ double s_scratch_warp[NWarps][MaxScratch];
    __shared__ double s_G_warp[NWarps][16];
    __shared__ GpuAxisCsrL3 s_csr_tab[4][4];
    __shared__ std::uint8_t s_tuv[MaxTuv][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= max_pair_ord1; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp =
        blockIdx.x * static_cast<unsigned int>(NWarps) + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * static_cast<unsigned int>(NWarps);
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];

    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const int di_b = sj.dim_out;
        const int di_d = sl.dim_out;
        const int dim_bra = si.dim_out * di_b;
        const int dim_ket = sk.dim_out * di_d;
        const int tot_w = dim_bra * dim_ket;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double my_w_l1 = 0.0;
        for (int idx = lane; idx < tot_w; idx += 32) {
            const int ab = idx / dim_ket;
            const int cd = idx % dim_ket;
            const std::size_t mu = off_i + static_cast<std::size_t>(ab / di_b);
            const std::size_t nu = off_j + static_cast<std::size_t>(ab % di_b);
            const std::size_t kap = off_k + static_cast<std::size_t>(cd / di_d);
            const std::size_t lam = off_l + static_cast<std::size_t>(cd % di_d);
            const double wv = compute_uhf_quartet_energy_weight_elem_device(
                nbf, mu, nu, kap, lam,
                D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
            s_W[idx] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (!(__shfl_sync(kFullMask, my_w_l1, 0) > 0.0)) continue;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = !prefer_bra_outer;
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_warp_w_device<MaxS, EAxisStride>(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d1, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, p_cm, p_d1);

            if (want_cm) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                }
            }
            if (want_d1) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                    else f_bra_d1[ax] = p_d1[ax];
                }
            }
        }

        double forces[4][3]{};
        LIBAOINT_GPU_UNROLL
        for (int ax = 0; ax < 3; ++ax) {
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

        if (lane == 0) {
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 4B. 2-Warp (`64` threads = 2 quartets/block) AO-Hermite `deriv2` (Hessian)
//     kernel for `la, lb, lc, ld <= 2` (`dim_bra * dim_ket <= 625`, 100% of
//     `s, p, d` Hessian quartets above Tier-1!) with precomputed `s_W[625]`
//     and CTA-shared `GpuAxisCsrL3` (`45.1 KB < 48 KB`, 2 blocks/SM!).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv2KetD1AxisStride = 256;   // > gen_hermite_e_offset(5, 4, 9) == 249
inline constexpr int kDeriv2WarpBufCap = 650;
inline constexpr int kDeriv2WarpD1InCap = 350;
inline constexpr int kDeriv2WarpScratchCap = 1056;

__device__ inline void scatter_coalesced_quartet_hess_device(
    const int atoms[4],
    const double* __restrict__ s_h4x4,  // `4 * 4 * 3 * 3 = 144` doubles in shared memory
    double* __restrict__ s_uh,          // `4 * 4 * 3 * 3 = 144` doubles in shared memory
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

__device__ LIBAOINT_GPU_FORCEINLINE void unpack_sym6_to_3x3_device(
    const double s6[6],
    double (&m)[3][3]) noexcept
{
    m[0][0] = s6[0]; m[0][1] = s6[1]; m[0][2] = s6[2];
    m[1][0] = s6[1]; m[1][1] = s6[3]; m[1][2] = s6[4];
    m[2][0] = s6[2]; m[2][1] = s6[4]; m[2][2] = s6[5];
}

__device__ inline void eval_deriv2_outer_pass_warp_w_device(
    int lane,
    bool ket_outer,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double (&out_h_cm)[3][3],
    double (&out_h_oa_oa)[3][3],
    double (&out_h_oa_cm)[3][3]) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2WarpBufCap / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const double op_cx = o_pp[io].center[0];
        const double op_cy = o_pp[io].center[1];
        const double op_cz = o_pp[io].center[2];
        const double op_zeta = o_pp[io].zeta;
        const double op_hinv = o_pp[io].half_inv;
        const double op_pref = o_pp[io].pref;
        const double op_ta1 = o_pp[io].two_alpha_a;
        const double op_ta2 = o_pp[io].two_alpha_b;
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            const int stage1_jobs = p_cnt * n_ai_blk;
            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - i_pp[ii].center[0],
                    op_cy - i_pp[ii].center[1],
                    op_cz - i_pp[ii].center[2],
                };
                const double ip_zeta = i_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = lane; job < stage1_jobs; job += 32) {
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
                            (((tq + uq + vq) & 1) != 0) ? -s_scratch[h_pq] : s_scratch[h_pq];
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
                __syncwarp(kFullMask);
            }

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * kGenHermiteEAxisSize);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    if (tp >= 2) my_cm6[0] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 2, up, vp) * dim_out + ao), u_val, my_cm6[0]);
                    if (tp >= 1 && up >= 1) my_cm6[1] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up - 1, vp) * dim_out + ao), u_val, my_cm6[1]);
                    if (tp >= 1 && vp >= 1) my_cm6[2] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up, vp - 1) * dim_out + ao), u_val, my_cm6[2]);
                    if (up >= 2) my_cm6[3] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 2, vp) * dim_out + ao), u_val, my_cm6[3]);
                    if (up >= 1 && vp >= 1) my_cm6[4] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 1, vp - 1) * dim_out + ao), u_val, my_cm6[4]);
                    if (vp >= 2) my_cm6[5] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up, vp - 2) * dim_out + ao), u_val, my_cm6[5]);
                }

                if (want_d_out) {
                    const double uv = op_pref * u_val;
                    const int a = ao / do2;
                    const int b = ao % do2;
                    const int p1_end = s_csr1.row_ptr[a + 1];
                    const int p2_beg = s_csr2.row_ptr[b];
                    const int p2_end = s_csr2.row_ptr[b + 1];

                    double d2_0 = 0.0, d2_1 = 0.0, d2_2 = 0.0, d2_3 = 0.0, d2_4 = 0.0, d2_5 = 0.0;
                    double dcm[9]{};

                    for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                        const int ix = s_csr1.lx[p1];
                        const int iy = s_csr1.ly[p1];
                        const int iz = s_csr1.lz[p1];
                        const double v1 = s_csr1.val[p1];
                        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                            const int jx = s_csr2.lx[p2];
                            const int jy = s_csr2.ly[p2];
                            const int jz = s_csr2.lz[p2];
                            const int sx = ix + jx;
                            const int sy = iy + jy;
                            const int sz = iz + jz;
                            if (sx + 2 < tp || sy + 2 < up || sz + 2 < vp) continue;
                            const double w12 = v1 * s_csr2.val[p2];

                            const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
                            const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
                            const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;

                            const double ex1 = (tp <= sx + 1)
                                ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_f, d2_f, op_ta1, op_ta2, tp, false)
                                : 0.0;
                            const double ey1 = (up <= sy + 1)
                                ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_f, d2_f, op_ta1, op_ta2, up, false)
                                : 0.0;
                            const double ez1 = (vp <= sz + 1)
                                ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_f, d2_f, op_ta1, op_ta2, vp, false)
                                : 0.0;

                            if (ey0 != 0.0 && ez0 != 0.0) {
                                const double ex2 = eval_gen_hermite_e_deriv_device(
                                    Ex, ix, jx, 2 * d1_f, 2 * d2_f, op_ta1, op_ta2, tp, false);
                                d2_0 = std::fma(w12 * ex2, ey0 * ez0, d2_0);
                            }
                            if (ez0 != 0.0) d2_1 = std::fma(w12 * (ex1 * ey1), ez0, d2_1);
                            if (ey0 != 0.0) d2_2 = std::fma(w12 * (ex1 * ez1), ey0, d2_2);
                            if (ex0 != 0.0 && ez0 != 0.0) {
                                const double ey2 = eval_gen_hermite_e_deriv_device(
                                    Ey, iy, jy, 2 * d1_f, 2 * d2_f, op_ta1, op_ta2, up, false);
                                d2_3 = std::fma(w12 * ex0, ey2 * ez0, d2_3);
                            }
                            if (ex0 != 0.0) d2_4 = std::fma(w12 * ex0, ey1 * ez1, d2_4);
                            if (ex0 != 0.0 && ey0 != 0.0) {
                                const double ez2 = eval_gen_hermite_e_deriv_device(
                                    Ez, iz, jz, 2 * d1_f, 2 * d2_f, op_ta1, op_ta2, vp, false);
                                d2_5 = std::fma(w12 * (ex0 * ey0), ez2, d2_5);
                            }

                            if (tp >= 1 && (tp - 1 <= sx + 1) && (up <= sy + 1) && (vp <= sz + 1)) {
                                const int t1 = tp - 1;
                                const double ex0_m = (t1 <= sx) ? Ex[gen_hermite_e_offset(ix, jx, t1)] : 0.0;
                                const double ex1_m = eval_gen_hermite_e_deriv_device(
                                    Ex, ix, jx, d1_f, d2_f, op_ta1, op_ta2, t1, false);
                                if (ey0 != 0.0 && ez0 != 0.0) dcm[0] = std::fma(w12 * ex1_m, ey0 * ez0, dcm[0]);
                                if (ex0_m != 0.0 && ez0 != 0.0) dcm[3] = std::fma(w12 * ex0_m, ey1 * ez0, dcm[3]);
                                if (ex0_m != 0.0 && ey0 != 0.0) dcm[6] = std::fma(w12 * (ex0_m * ey0), ez1, dcm[6]);
                            }
                            if (up >= 1 && (tp <= sx + 1) && (up - 1 <= sy + 1) && (vp <= sz + 1)) {
                                const int u1 = up - 1;
                                const double ey0_m = (u1 <= sy) ? Ey[gen_hermite_e_offset(iy, jy, u1)] : 0.0;
                                const double ey1_m = eval_gen_hermite_e_deriv_device(
                                    Ey, iy, jy, d1_f, d2_f, op_ta1, op_ta2, u1, false);
                                if (ey0_m != 0.0 && ez0 != 0.0) dcm[1] = std::fma(w12 * ex1, ey0_m * ez0, dcm[1]);
                                if (ex0 != 0.0 && ez0 != 0.0) dcm[4] = std::fma(w12 * ex0, ey1_m * ez0, dcm[4]);
                                if (ex0 != 0.0 && ey0_m != 0.0) dcm[7] = std::fma(w12 * (ex0 * ey0_m), ez1, dcm[7]);
                            }
                            if (vp >= 1 && (tp <= sx + 1) && (up <= sy + 1) && (vp - 1 <= sz + 1)) {
                                const int v1_idx = vp - 1;
                                const double ez0_m = (v1_idx <= sz) ? Ez[gen_hermite_e_offset(iz, jz, v1_idx)] : 0.0;
                                const double ez1_m = eval_gen_hermite_e_deriv_device(
                                    Ez, iz, jz, d1_f, d2_f, op_ta1, op_ta2, v1_idx, false);
                                if (ey0 != 0.0 && ez0_m != 0.0) dcm[2] = std::fma(w12 * ex1, ey0 * ez0_m, dcm[2]);
                                if (ex0 != 0.0 && ez0_m != 0.0) dcm[5] = std::fma(w12 * ex0, ey1 * ez0_m, dcm[5]);
                                if (ex0 != 0.0 && ey0 != 0.0) dcm[8] = std::fma(w12 * (ex0 * ey0), ez1_m, dcm[8]);
                            }
                        }
                    }
                    my_oa2_6[0] = std::fma(uv, d2_0, my_oa2_6[0]);
                    my_oa2_6[1] = std::fma(uv, d2_1, my_oa2_6[1]);
                    my_oa2_6[2] = std::fma(uv, d2_2, my_oa2_6[2]);
                    my_oa2_6[3] = std::fma(uv, d2_3, my_oa2_6[3]);
                    my_oa2_6[4] = std::fma(uv, d2_4, my_oa2_6[4]);
                    my_oa2_6[5] = std::fma(uv, d2_5, my_oa2_6[5]);
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < 9; ++k) my_oacm[k] = std::fma(uv, dcm[k], my_oacm[k]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    double red_cm6[6]{}, red_oa2[6]{};
    for (int k = 0; k < 6; ++k) {
        red_cm6[k] = __shfl_sync(kFullMask, warp_reduce_sum_f64(my_cm6[k]), 0);
        red_oa2[k] = __shfl_sync(kFullMask, warp_reduce_sum_f64(my_oa2_6[k]), 0);
    }
    unpack_sym6_to_3x3_device(red_cm6, out_h_cm);
    unpack_sym6_to_3x3_device(red_oa2, out_h_oa_oa);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_h_oa_cm[r][c] =
                __shfl_sync(kFullMask, warp_reduce_sum_f64(my_oacm[3 * r + c]), 0);
        }
    }
}

__device__ inline void eval_deriv2_cross_pass_warp_w_device(
    int lane,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr_b1,
    const GpuAxisCsrL3& s_csr_b2,
    const GpuAxisCsrL3& s_csr_k1,
    const GpuAxisCsrL3& s_csr_k2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double (&out_h_cross)[3][3]) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do2 = sb2.dim_out;
    const int dim_out = sb1.dim_out * do2;
    const int di2 = sk2.dim_out;
    const int dim_in = sk1.dim_out * di2;

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2WarpBufCap / dim_in3;
    const int q_tile = kDeriv2WarpD1InCap / dim_in3;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[3][3]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const double op_cx = b_pp[io].center[0];
        const double op_cy = b_pp[io].center[1];
        const double op_cz = b_pp[io].center[2];
        const double op_zeta = b_pp[io].zeta;
        const double op_hinv = b_pp[io].half_inv;
        const double op_pref = b_pp[io].pref;
        const double op_ta1 = b_pp[io].two_alpha_a;
        const double op_ta2 = b_pp[io].two_alpha_b;

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            const int bp_jobs = p_cnt * n_ai_blk;
            const int stage1_jobs = 3 * bp_jobs;
            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - k_pp[ii].center[0],
                    op_cy - k_pp[ii].center[1],
                    op_cz - k_pp[ii].center[2],
                };
                const double ip_zeta = k_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                double* s_ket_e_ax = s_scratch + nh_r;
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        k_pp[ii].half_inv,
                        k_pp[ii].minus_first[lane], k_pp[ii].minus_second[lane],
                        s_ket_e_ax + lane * kDeriv2KetD1AxisStride);
                }
                __syncwarp(kFullMask);

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = k_pp[ii].pref;
                const double kta1 = k_pp[ii].two_alpha_a;
                const double kta2 = k_pp[ii].two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = lane; idx < d1_tot; idx += 32) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        const int c = ai / di2;
                        const int d = ai % di2;
                        const int p1_end = s_csr_k1.row_ptr[c + 1];
                        const int p2_beg = s_csr_k2.row_ptr[d];
                        const int p2_end = s_csr_k2.row_ptr[d + 1];
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        for (int p1 = s_csr_k1.row_ptr[c]; p1 < p1_end; ++p1) {
                            const int ix = s_csr_k1.lx[p1];
                            const int iy = s_csr_k1.ly[p1];
                            const int iz = s_csr_k1.lz[p1];
                            const double v1 = s_csr_k1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr_k2.lx[p2];
                                const int jy = s_csr_k2.ly[p2];
                                const int jz = s_csr_k2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + 1 < tq || sy + 1 < uq || sz + 1 < vq) continue;
                                const double w12 = v1 * s_csr_k2.val[p2];
                                const double ex0 =
                                    (tq <= sx) ? Kx[gen_hermite_e_offset(ix, jx, tq)] : 0.0;
                                const double ey0 =
                                    (uq <= sy) ? Ky[gen_hermite_e_offset(iy, jy, uq)] : 0.0;
                                const double ez0 =
                                    (vq <= sz) ? Kz[gen_hermite_e_offset(iz, jz, vq)] : 0.0;
                                if (ey0 != 0.0 && ez0 != 0.0) {
                                    const double ex1 = eval_gen_hermite_e_deriv_device(
                                        Kx, ix, jx, kd1, kd2, kta1, kta2, tq, /*ket_sign=*/false);
                                    sum0 = std::fma(w12 * ex1, ey0 * ez0, sum0);
                                }
                                if (ex0 != 0.0 && ez0 != 0.0) {
                                    const double ey1 = eval_gen_hermite_e_deriv_device(
                                        Ky, iy, jy, kd1, kd2, kta1, kta2, uq, /*ket_sign=*/false);
                                    sum1 = std::fma(w12 * ex0, ey1 * ez0, sum1);
                                }
                                if (ex0 != 0.0 && ey0 != 0.0) {
                                    const double ez1 = eval_gen_hermite_e_deriv_device(
                                        Kz, iz, jz, kd1, kd2, kta1, kta2, vq, /*ket_sign=*/false);
                                    sum2 = std::fma(w12 * (ex0 * ey0), ez1, sum2);
                                }
                            }
                        }
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncwarp(kFullMask);

                    for (int job = lane; job < stage1_jobs; job += 32) {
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
                            const double rv = s_scratch[h_pq];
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
                    __syncwarp(kFullMask);
                }
            }

            double* s_e_ax = s_scratch;
            if (lane < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op_hinv,
                    b_pp[io].minus_first[lane], b_pp[io].minus_second[lane],
                    s_e_ax + lane * kGenHermiteEAxisSize);
            }
            __syncwarp(kFullMask);

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row0 = s_S + r_p * dim_in;
                const double* s_row1 = s_row0 + s_stride;
                const double* s_row2 = s_row1 + s_stride;
                const double* w_ao = s_W + ao * dim_in;
                double u0 = 0.0, u1 = 0.0, u2 = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const double wv = w_ao[ai];
                    u0 = std::fma(wv, s_row0[ai], u0);
                    u1 = std::fma(wv, s_row1[ai], u1);
                    u2 = std::fma(wv, s_row2[ai], u2);
                }
                if (u0 == 0.0 && u1 == 0.0 && u2 == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const int a = ao / do2;
                const int b = ao % do2;
                const int p1_end = s_csr_b1.row_ptr[a + 1];
                const int p2_beg = s_csr_b2.row_ptr[b];
                const int p2_end = s_csr_b2.row_ptr[b + 1];
                double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                for (int p1 = s_csr_b1.row_ptr[a]; p1 < p1_end; ++p1) {
                    const int ix = s_csr_b1.lx[p1];
                    const int iy = s_csr_b1.ly[p1];
                    const int iz = s_csr_b1.lz[p1];
                    const double v1 = s_csr_b1.val[p1];
                    for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                        const int jx = s_csr_b2.lx[p2];
                        const int jy = s_csr_b2.ly[p2];
                        const int jz = s_csr_b2.lz[p2];
                        const int sx = ix + jx;
                        const int sy = iy + jy;
                        const int sz = iz + jz;
                        if (sx + 1 < tp || sy + 1 < up || sz + 1 < vp) continue;
                        const double w12 = v1 * s_csr_b2.val[p2];
                        const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
                        const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
                        const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;
                        if (ey0 != 0.0 && ez0 != 0.0) {
                            const double edx = eval_gen_hermite_e_deriv_device(
                                Ex, ix, jx, bd1, bd2, op_ta1, op_ta2, tp, false);
                            dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
                        }
                        if (ex0 != 0.0 && ez0 != 0.0) {
                            const double edy = eval_gen_hermite_e_deriv_device(
                                Ey, iy, jy, bd1, bd2, op_ta1, op_ta2, up, false);
                            dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
                        }
                        if (ex0 != 0.0 && ey0 != 0.0) {
                            const double edz = eval_gen_hermite_e_deriv_device(
                                Ez, iz, jz, bd1, bd2, op_ta1, op_ta2, vp, false);
                            dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
                        }
                    }
                }
                const double uv0 = op_pref * u0;
                const double uv1 = op_pref * u1;
                const double uv2 = op_pref * u2;
                my_cross[0][0] = std::fma(uv0, dx_s, my_cross[0][0]);
                my_cross[1][0] = std::fma(uv0, dy_s, my_cross[1][0]);
                my_cross[2][0] = std::fma(uv0, dz_s, my_cross[2][0]);
                my_cross[0][1] = std::fma(uv1, dx_s, my_cross[0][1]);
                my_cross[1][1] = std::fma(uv1, dy_s, my_cross[1][1]);
                my_cross[2][1] = std::fma(uv1, dz_s, my_cross[2][1]);
                my_cross[0][2] = std::fma(uv2, dx_s, my_cross[0][2]);
                my_cross[1][2] = std::fma(uv2, dy_s, my_cross[1][2]);
                my_cross[2][2] = std::fma(uv2, dz_s, my_cross[2][2]);
            }
            __syncwarp(kFullMask);
        }
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_h_cross[r][c] =
                __shfl_sync(kFullMask, warp_reduce_sum_f64(my_cross[r][c]), 0);
        }
    }
}

template <int Tag = 0>
__global__ __launch_bounds__(64, 2) void deriv2_hermite_2warp_w_kernel(
    int max_pair_ord2,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S_warp[2][kDeriv2WarpBufCap];
    __shared__ double s_W_warp[2][625];
    __shared__ double s_D1_in_warp[2][kDeriv2WarpD1InCap];
    __shared__ double s_scratch_warp[2][kDeriv2WarpScratchCap];
    __shared__ double s_G_warp[2][16];
    __shared__ GpuAxisCsrL3 s_csr_tab[3][4];
    __shared__ std::uint8_t s_tuv[84][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 12) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= max_pair_ord2; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 2u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 2u;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_D1_in = s_D1_in_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const int di_b = sj.dim_out;
        const int di_d = sl.dim_out;
        const int dim_bra = si.dim_out * di_b;
        const int dim_ket = sk.dim_out * di_d;
        const int tot_w = dim_bra * dim_ket;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double my_w_l1 = 0.0;
        for (int idx = lane; idx < tot_w; idx += 32) {
            const int ab = idx / dim_ket;
            const int cd = idx % dim_ket;
            const std::size_t mu = off_i + static_cast<std::size_t>(ab / di_b);
            const std::size_t nu = off_j + static_cast<std::size_t>(ab % di_b);
            const std::size_t kap = off_k + static_cast<std::size_t>(cd / di_d);
            const std::size_t lam = off_l + static_cast<std::size_t>(cd % di_d);
            const double wv = compute_uhf_quartet_energy_weight_elem_device(
                nbf, mu, nu, kap, lam,
                D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
            s_W[idx] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (!(__shfl_sync(kFullMask, my_w_l1, 0) > 0.0)) continue;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same) ? 2 : 1;
        double h_cm[3][3]{}, h_baa[3][3]{}, h_bacm[3][3]{}, h_kaa[3][3]{}, h_kacm[3][3]{};
        double h_cross[3][3]{};

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            double p_cm[3][3]{}, p_aa[3][3]{}, p_acm[3][3]{};
            eval_deriv2_outer_pass_warp_w_device(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d_out, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, p_cm, p_aa, p_acm);

            if (want_cm) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) h_cm[r][c] = p_cm[r][c];
            }
            if (want_d_out) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        if (ket_outer) {
                            h_kaa[r][c] = p_aa[r][c];
                            h_kacm[r][c] = p_acm[r][c];
                        } else {
                            h_baa[r][c] = p_aa[r][c];
                            h_bacm[r][c] = p_acm[r][c];
                        }
                    }
                }
            }
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_warp_w_device(
                lane, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                diff2_bra, diff2_ket,
                s_tuv,
                s_csr_tab[si.l][si.axis_mode & 3],
                s_csr_tab[sj.l][sj.axis_mode & 3],
                s_csr_tab[sk.l][sk.axis_mode & 3],
                s_csr_tab[sl.l][sl.axis_mode & 3],
                s_W, s_S, s_D1_in, s_scratch, s_G, h_cross);
        }

        for (int idx = lane; idx < 144; idx += 32) s_S[idx] = 0.0;
        __syncwarp(kFullMask);

        if (lane == 0) {
            auto h4 = [&](int p1, int p2, int r, int c) -> double& {
                return s_S[((p1 * 4 + p2) * 3 + r) * 3 + c];
            };
            if (bra_same && ket_same) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        h4(0, 0, r, c) = h_cm[r][c];
                        h4(2, 2, r, c) = h_cm[r][c];
                        h4(0, 2, r, c) = -h_cm[r][c];
                        h4(2, 0, r, c) = -h_cm[r][c];
                    }
                }
            } else if (!bra_same && ket_same) {
                const int oa = diff2_bra ? 1 : 0;
                const int ob = 1 - oa;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double hab = h_bacm[r][c] - h_baa[r][c];
                        const double hbb = h_cm[r][c] - h_bacm[r][c] - h_bacm[c][r] + h_baa[r][c];
                        const double ha_ket = -h_bacm[r][c];
                        const double hb_ket = -(h_cm[r][c] - h_bacm[r][c]);
                        h4(oa, oa, r, c) = h_baa[r][c];
                        h4(oa, ob, r, c) = hab;
                        h4(ob, oa, c, r) = hab;
                        h4(ob, ob, r, c) = hbb;
                        h4(2, 2, r, c) = h_cm[r][c];
                        h4(oa, 2, r, c) = ha_ket;
                        h4(2, oa, c, r) = ha_ket;
                        h4(ob, 2, r, c) = hb_ket;
                        h4(2, ob, c, r) = hb_ket;
                    }
                }
            } else if (bra_same && !ket_same) {
                const int ka = 2 + (diff2_ket ? 1 : 0);
                const int kb = 2 + (1 - (diff2_ket ? 1 : 0));
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double hab = h_kacm[r][c] - h_kaa[r][c];
                        const double hbb = h_cm[r][c] - h_kacm[r][c] - h_kacm[c][r] + h_kaa[r][c];
                        const double ha_bra = -h_kacm[r][c];
                        const double hb_bra = -(h_cm[r][c] - h_kacm[r][c]);
                        h4(ka, ka, r, c) = h_kaa[r][c];
                        h4(ka, kb, r, c) = hab;
                        h4(kb, ka, c, r) = hab;
                        h4(kb, kb, r, c) = hbb;
                        h4(0, 0, r, c) = h_cm[r][c];
                        h4(ka, 0, r, c) = ha_bra;
                        h4(0, ka, c, r) = ha_bra;
                        h4(kb, 0, r, c) = hb_bra;
                        h4(0, kb, c, r) = hb_bra;
                    }
                }
            } else {
                const int oa = diff2_bra ? 1 : 0;
                const int ob = 1 - oa;
                const int ic = 2 + (diff2_ket ? 1 : 0);
                const int id = 2 + (1 - (diff2_ket ? 1 : 0));
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double h_b_ab = h_bacm[r][c] - h_baa[r][c];
                        const double h_b_bb = h_cm[r][c] - h_bacm[r][c] - h_bacm[c][r] + h_baa[r][c];
                        h4(oa, oa, r, c) = h_baa[r][c];
                        h4(oa, ob, r, c) = h_b_ab;
                        h4(ob, oa, c, r) = h_b_ab;
                        h4(ob, ob, r, c) = h_b_bb;

                        const double h_k_cd = h_kacm[r][c] - h_kaa[r][c];
                        const double h_k_dd = h_cm[r][c] - h_kacm[r][c] - h_kacm[c][r] + h_kaa[r][c];
                        h4(ic, ic, r, c) = h_kaa[r][c];
                        h4(ic, id, r, c) = h_k_cd;
                        h4(id, ic, c, r) = h_k_cd;
                        h4(id, id, r, c) = h_k_dd;

                        const double h_ac = h_cross[r][c];
                        const double h_ad = -h_bacm[r][c] - h_ac;
                        const double h_bc = -h_kacm[c][r] - h_ac;
                        const double h_bd = -(h_cm[r][c] - h_bacm[r][c]) - h_bc;

                        h4(oa, ic, r, c) = h_ac;
                        h4(ic, oa, c, r) = h_ac;
                        h4(oa, id, r, c) = h_ad;
                        h4(id, oa, c, r) = h_ad;
                        h4(ob, ic, r, c) = h_bc;
                        h4(ic, ob, c, r) = h_bc;
                        h4(ob, id, r, c) = h_bd;
                        h4(id, ob, c, r) = h_bd;
                    }
                }
            }
            scatter_coalesced_quartet_hess_device(atoms, s_S, s_S + 144, natoms, d_hess);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 3. 128-thread block-cooperative AO-Hermite `d1` kernel (`la, lb, lc, ld <= 4`,
//    up to Cartesian `(gg|gg)`, `L_r = L_total + 1 <= 17`, `0 B` DRAM scratch!).
//    Static shared memory:
//      `s_S[3000]` (24,000 B) + `s_scratch[1728]` (13,824 B) + `s_csr` (1,120 B)
//      + `s_tuv[220][3]` (660 B) + `s_red[4][8]` (256 B) + `s_G[20]` (160 B)
//      = 40,020 B (39.08 KB < 48 KB Pascal `sm_61` limit, 2 blocks/SM!).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv1BlockBufCap = 3000;
inline constexpr int kDeriv1BlockScratchCap = 1728;  // >= max(nherm(17)=1140, 3*351 + 225 + 450 = 1728)

__device__ inline void eval_deriv1_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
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
    bool want_cm,
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][8],
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

    if (want_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv1BlockBufCap / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};
    double vj_red[4];
    (void)vj_red;

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            // Stage 1: `s_scratch` holds `s_R[0 .. nherm(L_r)-1]` (`<= 1140`)
            const int stage1_jobs = p_cnt * n_ai_blk;
            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = tid; job < stage1_jobs; job += 128) {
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
                            (((tq + uq + vq) & 1) != 0) ? -s_scratch[h_pq] : s_scratch[h_pq];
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
                __syncthreads();
            }

            // Stage 2: overlay `s_e_ax[3*351=1053]` + `s_u_row[225]` + `s_T[450]` in `s_scratch[1728]`
            double* s_e_ax = s_scratch;
            if (want_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d1 ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
            double* s_T = s_u_row + 225;
            double s_vj_buf[4];
            (void)s_vj_buf;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                compute_factorized_energy_u_row_coop_device<128>(
                    tid, s_S + r_p * dim_in,
                    do1, do2, di1, di2,
                    off_o1, off_o2, off_i1, off_i2,
                    nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                    c_j, c_k_sym, c_k_gen, has_j, has_k,
                    s_T, s_u_row, vj_shared);

                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp > 0)) {
                    const int px = (tp > 0) ? gpu_hermite_index(tp - 1, up, vp) : -1;
                    const int py = (up > 0) ? gpu_hermite_index(tp, up - 1, vp) : -1;
                    const int pz = (vp > 0) ? gpu_hermite_index(tp, up, vp - 1) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (px >= 0) my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), uv, my_cm[0]);
                        if (py >= 0) my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), uv, my_cm[1]);
                        if (pz >= 0) my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), uv, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];
                        double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + 1 < tp || sy + 1 < up || sz + 1 < vp) continue;
                                const double w12 = v1 * s_csr2.val[p2];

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
                        my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                        my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                        my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        if (lane == 0) {
            s_red[wid][ax] = v_cm;
            s_red[wid][3 + ax] = v_d1;
        }
    }
    __syncthreads();
    for (int ax = 0; ax < 3; ++ax) {
        out_f_cm[ax] = s_red[0][ax] + s_red[1][ax] + s_red[2][ax] + s_red[3][ax];
        out_f_d1[ax] = s_red[0][3 + ax] + s_red[1][3 + ax] + s_red[2][3 + ax] + s_red[3][3 + ax];
    }
    __syncthreads();
}

template <int Tag = 0>
__global__ __launch_bounds__(128, 2) void deriv1_hermite_block_kernel(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    __shared__ double s_S[kDeriv1BlockBufCap];
    __shared__ double s_scratch[kDeriv1BlockScratchCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_red[4][8];
    __shared__ double s_G[20];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H24 = *tables.hermite24;
        for (int ord = 0; ord <= max_pair_ord1; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H24.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_block_device(
                tid,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                ket_outer ? sk : si,
                ket_outer ? sl : sj,
                ket_outer ? si : sk,
                ket_outer ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                want_cm, want_d1, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, p_cm, p_d1);

            if (want_cm) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                }
            }
            if (want_d1) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                    else f_bra_d1[ax] = p_d1[ax];
                }
            }
        }

        double forces[4][3]{};
        LIBAOINT_GPU_UNROLL
        for (int ax = 0; ax < 3; ++ax) {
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

        if (tid == 0) {
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncthreads();
    }
}

// ===========================================================================
// 4. 128-thread block-cooperative AO-Hermite `deriv2` (Hessian) kernel
//    (`la, lb, lc, ld <= 4` = 100% of `deriv2` angular momenta, `L_r <= 18`,
//     `0 B` global DRAM scratch, `0 B` local stack, `< 47.1 KB` shared memory).
// ===========================================================================
inline constexpr int kDeriv2BlockBufCap = 2400;
inline constexpr int kDeriv2BlockScratchCap = 2112;  // >= max(nherm(18)+3*256=2098, 3*351+225+450=1728)
inline constexpr int kDeriv2BlockD1InCap = 900;

// Evaluates outer-pair `deriv2` quantities in one Stage-1 pass (`0 <= p < nherm(l_out + 2)`):
//   - `out_h_cm[3][3]`    (`want_cm == true`): `\nabla_P \nabla_P^T E`
//   - `out_h_oa_oa[3][3]` (`want_d_out == true`): `\nabla_{o_a} \nabla_{o_a}^T E`
//   - `out_h_oa_cm[3][3]` (`want_d_out == true`): `\nabla_{o_a} \nabla_P^T E`
__device__ inline void eval_deriv2_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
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
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double (&out_h_cm)[3][3],
    double (&out_h_oa_oa)[3][3],
    double (&out_h_oa_cm)[3][3]) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

    if (want_d_out && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2BlockBufCap / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            const int stage1_jobs = p_cnt * n_ai_blk;
            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = tid; job < stage1_jobs; job += 128) {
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
                            (((tq + uq + vq) & 1) != 0) ? -s_scratch[h_pq] : s_scratch[h_pq];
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
                __syncthreads();
            }

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d_out ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                compute_factorized_energy_u_row_coop_device<128>(
                    tid, s_S + r_p * dim_in,
                    do1, do2, di1, di2,
                    off_o1, off_o2, off_i1, off_i2,
                    nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                    c_j, c_k_sym, c_k_gen, has_j, has_k,
                    s_T, s_u_row, vj_shared);

                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    const int p_xx = (tp >= 2) ? gpu_hermite_index(tp - 2, up, vp) : -1;
                    const int p_xy = (tp >= 1 && up >= 1) ? gpu_hermite_index(tp - 1, up - 1, vp) : -1;
                    const int p_xz = (tp >= 1 && vp >= 1) ? gpu_hermite_index(tp - 1, up, vp - 1) : -1;
                    const int p_yy = (up >= 2) ? gpu_hermite_index(tp, up - 2, vp) : -1;
                    const int p_yz = (up >= 1 && vp >= 1) ? gpu_hermite_index(tp, up - 1, vp - 1) : -1;
                    const int p_zz = (vp >= 2) ? gpu_hermite_index(tp, up, vp - 2) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (p_xx >= 0) my_cm6[0] = std::fma(gpu_ldg(g_e_out + p_xx * dim_out + ao), uv, my_cm6[0]);
                        if (p_xy >= 0) my_cm6[1] = std::fma(gpu_ldg(g_e_out + p_xy * dim_out + ao), uv, my_cm6[1]);
                        if (p_xz >= 0) my_cm6[2] = std::fma(gpu_ldg(g_e_out + p_xz * dim_out + ao), uv, my_cm6[2]);
                        if (p_yy >= 0) my_cm6[3] = std::fma(gpu_ldg(g_e_out + p_yy * dim_out + ao), uv, my_cm6[3]);
                        if (p_yz >= 0) my_cm6[4] = std::fma(gpu_ldg(g_e_out + p_yz * dim_out + ao), uv, my_cm6[4]);
                        if (p_zz >= 0) my_cm6[5] = std::fma(gpu_ldg(g_e_out + p_zz * dim_out + ao), uv, my_cm6[5]);
                    }
                }

                if (want_d_out) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];

                        double d2_0 = 0.0, d2_1 = 0.0, d2_2 = 0.0, d2_3 = 0.0, d2_4 = 0.0, d2_5 = 0.0;
                        double dcm[9]{};

                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + 2 < tp || sy + 2 < up || sz + 2 < vp) continue;
                                const double w12 = v1 * s_csr2.val[p2];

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
                                    d2_0 = std::fma(w12 * ex2, ey0 * ez0, d2_0);
                                }
                                if (ez0 != 0.0) d2_1 = std::fma(w12 * (ex1 * ey1), ez0, d2_1);
                                if (ey0 != 0.0) d2_2 = std::fma(w12 * (ex1 * ez1), ey0, d2_2);
                                if (ex0 != 0.0 && ez0 != 0.0) {
                                    const double ey2 = eval_gen_hermite_e_deriv_device(
                                        Ey, iy, jy, 2 * d1_f, 2 * d2_f, ta1, ta2, up, false);
                                    d2_3 = std::fma(w12 * ex0, ey2 * ez0, d2_3);
                                }
                                if (ex0 != 0.0) d2_4 = std::fma(w12 * ex0, ey1 * ez1, d2_4);
                                if (ex0 != 0.0 && ey0 != 0.0) {
                                    const double ez2 = eval_gen_hermite_e_deriv_device(
                                        Ez, iz, jz, 2 * d1_f, 2 * d2_f, ta1, ta2, vp, false);
                                    d2_5 = std::fma(w12 * (ex0 * ey0), ez2, d2_5);
                                }

                                // `H_{o_a, CM}[\alpha, \beta]` at shifted `(tp - \delta_{\beta,0}, ...)`
                                if (tp >= 1 && (tp - 1 <= sx + 1) && (up <= sy + 1) && (vp <= sz + 1)) {
                                    const int t1 = tp - 1;
                                    const double ex0_m = (t1 <= sx) ? Ex[gen_hermite_e_offset(ix, jx, t1)] : 0.0;
                                    const double ex1_m = eval_gen_hermite_e_deriv_device(
                                        Ex, ix, jx, d1_f, d2_f, ta1, ta2, t1, false);
                                    if (ey0 != 0.0 && ez0 != 0.0) dcm[0] = std::fma(w12 * ex1_m, ey0 * ez0, dcm[0]);
                                    if (ex0_m != 0.0 && ez0 != 0.0) dcm[3] = std::fma(w12 * ex0_m, ey1 * ez0, dcm[3]);
                                    if (ex0_m != 0.0 && ey0 != 0.0) dcm[6] = std::fma(w12 * (ex0_m * ey0), ez1, dcm[6]);
                                }
                                if (up >= 1 && (tp <= sx + 1) && (up - 1 <= sy + 1) && (vp <= sz + 1)) {
                                    const int u1 = up - 1;
                                    const double ey0_m = (u1 <= sy) ? Ey[gen_hermite_e_offset(iy, jy, u1)] : 0.0;
                                    const double ey1_m = eval_gen_hermite_e_deriv_device(
                                        Ey, iy, jy, d1_f, d2_f, ta1, ta2, u1, false);
                                    if (ey0_m != 0.0 && ez0 != 0.0) dcm[1] = std::fma(w12 * ex1, ey0_m * ez0, dcm[1]);
                                    if (ex0 != 0.0 && ez0 != 0.0) dcm[4] = std::fma(w12 * ex0, ey1_m * ez0, dcm[4]);
                                    if (ex0 != 0.0 && ey0_m != 0.0) dcm[7] = std::fma(w12 * (ex0 * ey0_m), ez1, dcm[7]);
                                }
                                if (vp >= 1 && (tp <= sx + 1) && (up <= sy + 1) && (vp - 1 <= sz + 1)) {
                                    const int v1_idx = vp - 1;
                                    const double ez0_m = (v1_idx <= sz) ? Ez[gen_hermite_e_offset(iz, jz, v1_idx)] : 0.0;
                                    const double ez1_m = eval_gen_hermite_e_deriv_device(
                                        Ez, iz, jz, d1_f, d2_f, ta1, ta2, v1_idx, false);
                                    if (ey0 != 0.0 && ez0_m != 0.0) dcm[2] = std::fma(w12 * ex1, ey0 * ez0_m, dcm[2]);
                                    if (ex0 != 0.0 && ez0_m != 0.0) dcm[5] = std::fma(w12 * ex0, ey1 * ez0_m, dcm[5]);
                                    if (ex0 != 0.0 && ey0 != 0.0) dcm[8] = std::fma(w12 * (ex0 * ey0), ez1_m, dcm[8]);
                                }
                            }
                        }

                        my_oa2_6[0] = std::fma(uv, d2_0, my_oa2_6[0]);
                        my_oa2_6[1] = std::fma(uv, d2_1, my_oa2_6[1]);
                        my_oa2_6[2] = std::fma(uv, d2_2, my_oa2_6[2]);
                        my_oa2_6[3] = std::fma(uv, d2_3, my_oa2_6[3]);
                        my_oa2_6[4] = std::fma(uv, d2_4, my_oa2_6[4]);
                        my_oa2_6[5] = std::fma(uv, d2_5, my_oa2_6[5]);
                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < 9; ++k) {
                            my_oacm[k] = std::fma(uv, dcm[k], my_oacm[k]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    double red_cm6[6]{}, red_oa2[6]{}, red_oacm[9]{};

    for (int k = 0; k < 6; ++k) {
        const double v1 = warp_reduce_sum_f64(my_cm6[k]);
        const double v2 = warp_reduce_sum_f64(my_oa2_6[k]);
        if (lane == 0) {
            s_red[wid][k] = v1;
            s_red[wid][6 + k] = v2;
        }
    }
    __syncthreads();
    for (int k = 0; k < 6; ++k) {
        red_cm6[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
        red_oa2[k] = s_red[0][6 + k] + s_red[1][6 + k] + s_red[2][6 + k] + s_red[3][6 + k];
    }
    __syncthreads();

    for (int k = 0; k < 9; ++k) {
        const double v = warp_reduce_sum_f64(my_oacm[k]);
        if (lane == 0) s_red[wid][k] = v;
    }
    __syncthreads();
    for (int k = 0; k < 9; ++k) {
        red_oacm[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
    }
    __syncthreads();

    unpack_sym6_to_3x3_device(red_cm6, out_h_cm);
    unpack_sym6_to_3x3_device(red_oa2, out_h_oa_oa);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_h_oa_cm[r][c] = red_oacm[3 * r + c];
        }
    }
}

// Evaluates the single `3x3` cross bra-ket block `H_{o_a, i_c}[\alpha][\beta]`
// (`\alpha` on bra shell `o_a`, `\beta` on ket shell `i_c`) for 4-center non-concentric
// quartets (`so1.atom != so2.atom && si1.atom != si2.atom`).
__device__ inline void eval_deriv2_cross_pass_block_device(
    int tid,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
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
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr_b1,
    GpuSmallAxisCsr& s_csr_b2,
    GpuSmallAxisCsr& s_csr_k1,
    GpuSmallAxisCsr& s_csr_k2,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double (&out_h_cross)[3][3]) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do1 = sb1.dim_out;
    const int do2 = sb2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = sk1.dim_out;
    const int di2 = sk2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(sb1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(sb2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(sk1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(sk2.bf_offset);

    if (tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            sb1.l, static_cast<GpuAxisMode>(sb1.axis_mode), ftab, s_csr_b1);
        init_small_axis_csr_serial_device(
            sb2.l, static_cast<GpuAxisMode>(sb2.axis_mode), ftab, s_csr_b2);
        init_small_axis_csr_serial_device(
            sk1.l, static_cast<GpuAxisMode>(sk1.axis_mode), ftab, s_csr_k1);
        init_small_axis_csr_serial_device(
            sk2.l, static_cast<GpuAxisMode>(sk2.axis_mode), ftab, s_csr_k2);
    }
    __syncthreads();

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2BlockBufCap / dim_in3;
    const int q_tile = kDeriv2BlockD1InCap / dim_in3;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[3][3]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = b_pp[io];

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            const int bp_jobs = p_cnt * n_ai_blk;
            const int stage1_jobs = 3 * bp_jobs;
            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = k_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                double* s_ket_e_ax = s_scratch + nh_r;
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        ip.half_inv,
                        ip.minus_first[tid], ip.minus_second[tid],
                        s_ket_e_ax + tid * kDeriv2KetD1AxisStride);
                }
                __syncthreads();

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = ip.pref;
                const double kta1 = ip.two_alpha_a;
                const double kta2 = ip.two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = tid; idx < d1_tot; idx += 128) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        const int c = ai / di2;
                        const int d = ai % di2;
                        const int p1_end = s_csr_k1.row_ptr[c + 1];
                        const int p2_beg = s_csr_k2.row_ptr[d];
                        const int p2_end = s_csr_k2.row_ptr[d + 1];
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        for (int p1 = s_csr_k1.row_ptr[c]; p1 < p1_end; ++p1) {
                            const int ix = s_csr_k1.lx[p1];
                            const int iy = s_csr_k1.ly[p1];
                            const int iz = s_csr_k1.lz[p1];
                            const double v1 = s_csr_k1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr_k2.lx[p2];
                                const int jy = s_csr_k2.ly[p2];
                                const int jz = s_csr_k2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + 1 < tq || sy + 1 < uq || sz + 1 < vq) continue;
                                const double w12 = v1 * s_csr_k2.val[p2];
                                const double ex0 =
                                    (tq <= sx) ? Kx[gen_hermite_e_offset(ix, jx, tq)] : 0.0;
                                const double ey0 =
                                    (uq <= sy) ? Ky[gen_hermite_e_offset(iy, jy, uq)] : 0.0;
                                const double ez0 =
                                    (vq <= sz) ? Kz[gen_hermite_e_offset(iz, jz, vq)] : 0.0;
                                if (ey0 != 0.0 && ez0 != 0.0) {
                                    const double ex1 = eval_gen_hermite_e_deriv_device(
                                        Kx, ix, jx, kd1, kd2, kta1, kta2, tq, /*ket_sign=*/false);
                                    sum0 = std::fma(w12 * ex1, ey0 * ez0, sum0);
                                }
                                if (ex0 != 0.0 && ez0 != 0.0) {
                                    const double ey1 = eval_gen_hermite_e_deriv_device(
                                        Ky, iy, jy, kd1, kd2, kta1, kta2, uq, /*ket_sign=*/false);
                                    sum1 = std::fma(w12 * ex0, ey1 * ez0, sum1);
                                }
                                if (ex0 != 0.0 && ey0 != 0.0) {
                                    const double ez1 = eval_gen_hermite_e_deriv_device(
                                        Kz, iz, jz, kd1, kd2, kta1, kta2, vq, /*ket_sign=*/false);
                                    sum2 = std::fma(w12 * (ex0 * ey0), ez1, sum2);
                                }
                            }
                        }
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncthreads();

                    for (int job = tid; job < stage1_jobs; job += 128) {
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
                            const double rv = s_scratch[h_pq];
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
                    __syncthreads();
                }
            }

            // Stage 2: evaluate bra `\tilde{D}^{1,bra}_{\alpha, p, ao}` once per `(p, ao)`
            // and contract with `U_\beta[p]` (`\beta = 0, 1, 2`).
            double* s_e_ax = s_scratch;
            if (tid < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op.half_inv,
                    op.minus_first[tid], op.minus_second[tid],
                    s_e_ax + tid * kGenHermiteEAxisSize);
            }
            __syncthreads();

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = s_scratch + 3 * kGenHermiteEAxisSize;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const double pref = op.pref;
                const double ta1 = op.two_alpha_a;
                const double ta2 = op.two_alpha_b;

                double dx0 = 0.0, dy0 = 0.0, dz0 = 0.0;
                double dx1 = 0.0, dy1 = 0.0, dz1 = 0.0;
                for (int slot = 0; slot < 2; ++slot) {
                    const int ao = tid + slot * 128;
                    if (ao >= dim_out) break;
                    const int a = ao / do2;
                    const int b = ao % do2;
                    const int p1_end = s_csr_b1.row_ptr[a + 1];
                    const int p2_beg = s_csr_b2.row_ptr[b];
                    const int p2_end = s_csr_b2.row_ptr[b + 1];
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    for (int p1 = s_csr_b1.row_ptr[a]; p1 < p1_end; ++p1) {
                        const int ix = s_csr_b1.lx[p1];
                        const int iy = s_csr_b1.ly[p1];
                        const int iz = s_csr_b1.lz[p1];
                        const double v1 = s_csr_b1.val[p1];
                        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                            const int jx = s_csr_b2.lx[p2];
                            const int jy = s_csr_b2.ly[p2];
                            const int jz = s_csr_b2.lz[p2];
                            const int sx = ix + jx;
                            const int sy = iy + jy;
                            const int sz = iz + jz;
                            if (sx + 1 < tp || sy + 1 < up || sz + 1 < vp) continue;
                            const double w12 = v1 * s_csr_b2.val[p2];
                            const double ex0 = (tp <= sx) ? Ex[gen_hermite_e_offset(ix, jx, tp)] : 0.0;
                            const double ey0 = (up <= sy) ? Ey[gen_hermite_e_offset(iy, jy, up)] : 0.0;
                            const double ez0 = (vp <= sz) ? Ez[gen_hermite_e_offset(iz, jz, vp)] : 0.0;
                            if (ey0 != 0.0 && ez0 != 0.0) {
                                const double edx = eval_gen_hermite_e_deriv_device(
                                    Ex, ix, jx, bd1, bd2, ta1, ta2, tp, false);
                                dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
                            }
                            if (ex0 != 0.0 && ez0 != 0.0) {
                                const double edy = eval_gen_hermite_e_deriv_device(
                                    Ey, iy, jy, bd1, bd2, ta1, ta2, up, false);
                                dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
                            }
                            if (ex0 != 0.0 && ey0 != 0.0) {
                                const double edz = eval_gen_hermite_e_deriv_device(
                                    Ez, iz, jz, bd1, bd2, ta1, ta2, vp, false);
                                dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
                            }
                        }
                    }
                    if (slot == 0) {
                        dx0 = dx_s; dy0 = dy_s; dz0 = dz_s;
                    } else {
                        dx1 = dx_s; dy1 = dy_s; dz1 = dz_s;
                    }
                }

                for (int beta = 0; beta < 3; ++beta) {
                    compute_factorized_energy_u_row_coop_device<128>(
                        tid, s_S + (beta * p_cnt + r_p) * dim_in,
                        do1, do2, di1, di2,
                        off_o1, off_o2, off_i1, off_i2,
                        nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k,
                        s_T, s_u_row, vj_shared);
                    if (tid < dim_out) {
                        const double uv0 = pref * s_u_row[tid];
                        my_cross[0][beta] = std::fma(uv0, dx0, my_cross[0][beta]);
                        my_cross[1][beta] = std::fma(uv0, dy0, my_cross[1][beta]);
                        my_cross[2][beta] = std::fma(uv0, dz0, my_cross[2][beta]);
                    }
                    if (tid + 128 < dim_out) {
                        const double uv1 = pref * s_u_row[tid + 128];
                        my_cross[0][beta] = std::fma(uv1, dx1, my_cross[0][beta]);
                        my_cross[1][beta] = std::fma(uv1, dy1, my_cross[1][beta]);
                        my_cross[2][beta] = std::fma(uv1, dz1, my_cross[2][beta]);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double v = warp_reduce_sum_f64(my_cross[r][c]);
            if (lane == 0) s_red[wid][3 * r + c] = v;
        }
    }
    __syncthreads();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const int idx = 3 * r + c;
            out_h_cross[r][c] = s_red[0][idx] + s_red[1][idx] + s_red[2][idx] + s_red[3][idx];
        }
    }
    __syncthreads();
}

template <int Tag = 0>
__global__ __launch_bounds__(128, 2) void deriv2_hermite_block_kernel(
    int max_pair_ord2,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S[kDeriv2BlockBufCap];
    __shared__ double s_scratch[kDeriv2BlockScratchCap];
    __shared__ double s_D1_in[kDeriv2BlockD1InCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ GpuSmallAxisCsr s_csr_in1;
    __shared__ GpuSmallAxisCsr s_csr_in2;
    __shared__ std::uint8_t s_tuv[286][3];
    __shared__ double s_red[4][16];
    __shared__ double s_G[22];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H24 = *tables.hermite24;
        for (int ord = 0; ord <= max_pair_ord2; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H24.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same) ? 2 : 1;
        double h_cm[3][3]{}, h_baa[3][3]{}, h_bacm[3][3]{}, h_kaa[3][3]{}, h_kacm[3][3]{};
        double h_cross[3][3]{};

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            double p_cm[3][3]{}, p_aa[3][3]{}, p_acm[3][3]{};
            eval_deriv2_outer_pass_block_device(
                tid,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                ket_outer ? sk : si,
                ket_outer ? sl : sj,
                ket_outer ? si : sk,
                ket_outer ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                want_cm, want_d_out, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, p_cm, p_aa, p_acm);

            if (want_cm) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) h_cm[r][c] = p_cm[r][c];
            }
            if (want_d_out) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        if (ket_outer) {
                            h_kaa[r][c] = p_aa[r][c];
                            h_kacm[r][c] = p_acm[r][c];
                        } else {
                            h_baa[r][c] = p_aa[r][c];
                            h_bacm[r][c] = p_acm[r][c];
                        }
                    }
                }
            }
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_block_device(
                tid, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                diff2_bra, diff2_ket,
                s_tuv, s_csr1, s_csr2, s_csr_in1, s_csr_in2,
                s_S, s_D1_in, s_scratch, s_G, s_red, h_cross);
        }

        // Overlay `s_h4x4[0..143]` and `s_uh[144..287]` onto dead `s_S[2400]` (`0 B` stack!)
        for (int idx = tid; idx < 144; idx += 128) s_S[idx] = 0.0;
        __syncthreads();

        if (tid == 0) {
            auto h4 = [&](int p1, int p2, int r, int c) -> double& {
                return s_S[((p1 * 4 + p2) * 3 + r) * 3 + c];
            };
            if (bra_same && ket_same) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        h4(0, 0, r, c) = h_cm[r][c];
                        h4(2, 2, r, c) = h_cm[r][c];
                        h4(0, 2, r, c) = -h_cm[r][c];
                        h4(2, 0, r, c) = -h_cm[r][c];
                    }
                }
            } else if (!bra_same && ket_same) {
                const int oa = diff2_bra ? 1 : 0;
                const int ob = 1 - oa;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double hab = h_bacm[r][c] - h_baa[r][c];
                        const double hbb = h_cm[r][c] - h_bacm[r][c] - h_bacm[c][r] + h_baa[r][c];
                        const double ha_ket = -h_bacm[r][c];
                        const double hb_ket = -(h_cm[r][c] - h_bacm[r][c]);
                        h4(oa, oa, r, c) = h_baa[r][c];
                        h4(oa, ob, r, c) = hab;
                        h4(ob, oa, c, r) = hab;
                        h4(ob, ob, r, c) = hbb;
                        h4(2, 2, r, c) = h_cm[r][c];
                        h4(oa, 2, r, c) = ha_ket;
                        h4(2, oa, c, r) = ha_ket;
                        h4(ob, 2, r, c) = hb_ket;
                        h4(2, ob, c, r) = hb_ket;
                    }
                }
            } else if (bra_same && !ket_same) {
                const int ka = 2 + (diff2_ket ? 1 : 0);
                const int kb = 2 + (1 - (diff2_ket ? 1 : 0));
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double hab = h_kacm[r][c] - h_kaa[r][c];
                        const double hbb = h_cm[r][c] - h_kacm[r][c] - h_kacm[c][r] + h_kaa[r][c];
                        const double ha_bra = -h_kacm[r][c];
                        const double hb_bra = -(h_cm[r][c] - h_kacm[r][c]);
                        h4(ka, ka, r, c) = h_kaa[r][c];
                        h4(ka, kb, r, c) = hab;
                        h4(kb, ka, c, r) = hab;
                        h4(kb, kb, r, c) = hbb;
                        h4(0, 0, r, c) = h_cm[r][c];
                        h4(ka, 0, r, c) = ha_bra;
                        h4(0, ka, c, r) = ha_bra;
                        h4(kb, 0, r, c) = hb_bra;
                        h4(0, kb, c, r) = hb_bra;
                    }
                }
            } else {
                const int oa = diff2_bra ? 1 : 0;
                const int ob = 1 - oa;
                const int ic = 2 + (diff2_ket ? 1 : 0);
                const int id = 2 + (1 - (diff2_ket ? 1 : 0));
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        const double h_b_ab = h_bacm[r][c] - h_baa[r][c];
                        const double h_b_bb = h_cm[r][c] - h_bacm[r][c] - h_bacm[c][r] + h_baa[r][c];
                        h4(oa, oa, r, c) = h_baa[r][c];
                        h4(oa, ob, r, c) = h_b_ab;
                        h4(ob, oa, c, r) = h_b_ab;
                        h4(ob, ob, r, c) = h_b_bb;

                        const double h_k_cd = h_kacm[r][c] - h_kaa[r][c];
                        const double h_k_dd = h_cm[r][c] - h_kacm[r][c] - h_kacm[c][r] + h_kaa[r][c];
                        h4(ic, ic, r, c) = h_kaa[r][c];
                        h4(ic, id, r, c) = h_k_cd;
                        h4(id, ic, c, r) = h_k_cd;
                        h4(id, id, r, c) = h_k_dd;

                        const double h_ac = h_cross[r][c];
                        const double h_ad = -h_bacm[r][c] - h_ac;
                        const double h_bc = -h_kacm[c][r] - h_ac;
                        const double h_bd = -(h_cm[r][c] - h_bacm[r][c]) - h_bc;

                        h4(oa, ic, r, c) = h_ac;
                        h4(ic, oa, c, r) = h_ac;
                        h4(oa, id, r, c) = h_ad;
                        h4(id, oa, c, r) = h_ad;
                        h4(ob, ic, r, c) = h_bc;
                        h4(ic, ob, c, r) = h_bc;
                        h4(ob, id, r, c) = h_bd;
                        h4(id, ob, c, r) = h_bd;
                    }
                }
            }
            scatter_coalesced_quartet_hess_device(atoms, s_S, s_S + 144, natoms, d_hess);
        }
        __syncthreads();
    }
}

// ===========================================================================
// 5. 128-thread block-cooperative AO-Hermite `fock_deriv1` (CPHF/CPKS) kernel
//    (`la, lb, lc, ld <= 4`, `0 B` global DRAM scratch, factorized `J` & `K`,
//     `< 47.2 KB` static shared memory).
// ===========================================================================
inline constexpr int kCphfHermiteBufCap = 2025;
inline constexpr int kCphfHermiteScratchCap = 1140;  // >= max(nherm(17)=1140, 3*351=1053)

struct CphfPlaneTarget {
    int n = 0;
    int rel_plane[2]{0, 0};
    double scale[2]{0.0, 0.0};
};

__device__ LIBAOINT_GPU_FORCEINLINE void add_cphf_plane_target_device(
    int atom,
    int ax,
    double coeff,
    std::size_t sub_c0,
    std::size_t sub_c1,
    CphfPlaneTarget& tgt) noexcept
{
    if (atom < 0 || coeff == 0.0) return;
    const auto coord = static_cast<std::size_t>(3 * atom + ax);
    if (coord < sub_c0 || coord >= sub_c1) return;
    const int rel = static_cast<int>(coord - sub_c0);
    for (int i = 0; i < tgt.n; ++i) {
        if (tgt.rel_plane[i] == rel) {
            tgt.scale[i] += coeff;
            return;
        }
    }
    if (tgt.n < 2) {
        tgt.rel_plane[tgt.n] = rel;
        tgt.scale[tgt.n] = coeff;
        ++tgt.n;
    }
}

// Accumulates one factorized `(s_e_row[0..dim_out-1], s_S_row[0..dim_in-1])` rank-1 Hermite
// slice into local folded `s_J_out`, `s_J_in`, and `s_K` accumulators? Even cleaner:
// given `s_S[0..p_cnt-1, dim_in]` and an operator (either `CM[ax]` or `D1[ax]`) that has
// `tgt.n > 0` active coordinate planes in `[sub_c0, sub_c1)`, accumulates across all `r_p`
// into `s_J_out[dim_out]`, `s_J_in[dim_in]`, and `s_K[nK]`, and flushes ONCE to `tgt`!
__device__ inline void scatter_cphf_factorized_operator_tile_block_device(
    int tid,
    int op_kind,  // 0..2: CM_x/y/z, 3..5: D1_x/y/z
    const CphfPlaneTarget& tgt,
    int p0,
    int p_cnt,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair& op,
    const double* __restrict__ g_e_out,
    const double* __restrict__ s_e_ax,
    int d1_flag,
    int d2_flag,
    const GpuSmallAxisCsr& s_csr1,
    const GpuSmallAxisCsr& s_csr2,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_S,
    std::size_t nbf,
    std::size_t sub_nc,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_red4) noexcept
{
    if (tgt.n <= 0) return;
    if (tgt.n == 1 && tgt.scale[0] == 0.0) return;
    if (tgt.n == 2 && tgt.scale[0] == 0.0 && tgt.scale[1] == 0.0) return;

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);
    const std::size_t mat_elems = nbf * nbf;

    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;

    double* s_J_out = s_J_acc;
    double* s_J_in = s_J_acc + 225;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const double* Ex = s_e_ax;
    const double* Ey = s_e_ax + kGenHermiteEAxisSize;
    const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        const bool want_j = (J_sub_out != nullptr);
        const bool want_k = (K_sub_out != nullptr);
        const int k_passes = (want_k && !d_is_sym) ? 2 : 1;

        if (want_j) {
            for (int i = tid; i < dim_out; i += 128) s_J_out[i] = 0.0;
            for (int i = tid; i < dim_in; i += 128) s_J_in[i] = 0.0;
        }
        if (want_k) {
            for (int i = tid; i < nK; i += 128) s_K[i] = 0.0;
        }
        __syncthreads();

        // Pass over `r_p = 0 .. p_cnt - 1` accumulating `s_J_out`, `s_J_in`, and `s_K` (`trD = false`)
        for (int r_p = 0; r_p < p_cnt; ++r_p) {
            const int p = p0 + r_p;
            const int tp = static_cast<int>(s_tuv[p][0]);
            const int up = static_cast<int>(s_tuv[p][1]);
            const int vp = static_cast<int>(s_tuv[p][2]);

            // Materialize `s_e_row[0..dim_out-1]` for `(op_kind, p)`
            if (op_kind < 3) {
                int p_sh = -1;
                if (op_kind == 0 && tp > 0) p_sh = gpu_hermite_index(tp - 1, up, vp);
                if (op_kind == 1 && up > 0) p_sh = gpu_hermite_index(tp, up - 1, vp);
                if (op_kind == 2 && vp > 0) p_sh = gpu_hermite_index(tp, up, vp - 1);
                if (p_sh < 0) continue;
                const double* src = g_e_out + p_sh * dim_out;
                for (int ao = tid; ao < dim_out; ao += 128) s_e_row[ao] = gpu_ldg(src + ao);
            } else {
                const int dax = op_kind - 3;
                const double pref = op.pref;
                const double ta1 = op.two_alpha_a;
                const double ta2 = op.two_alpha_b;
                for (int ao = tid; ao < dim_out; ao += 128) {
                    const int a = ao / do2;
                    const int b = ao % do2;
                    const int p1_end = s_csr1.row_ptr[a + 1];
                    const int p2_beg = s_csr2.row_ptr[b];
                    const int p2_end = s_csr2.row_ptr[b + 1];
                    double sum = 0.0;
                    for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                        const int ix = s_csr1.lx[p1];
                        const int iy = s_csr1.ly[p1];
                        const int iz = s_csr1.lz[p1];
                        const double v1 = s_csr1.val[p1];
                        for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                            const int jx = s_csr2.lx[p2];
                            const int jy = s_csr2.ly[p2];
                            const int jz = s_csr2.lz[p2];
                            const int sx = ix + jx;
                            const int sy = iy + jy;
                            const int sz = iz + jz;
                            if (sx + (dax == 0 ? 1 : 0) < tp ||
                                sy + (dax == 1 ? 1 : 0) < up ||
                                sz + (dax == 2 ? 1 : 0) < vp) {
                                continue;
                            }
                            const double ex = (dax == 0)
                                ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false)
                                : Ex[gen_hermite_e_offset(ix, jx, tp)];
                            if (ex == 0.0) continue;
                            const double ey = (dax == 1)
                                ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false)
                                : Ey[gen_hermite_e_offset(iy, jy, up)];
                            if (ey == 0.0) continue;
                            const double ez = (dax == 2)
                                ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false)
                                : Ez[gen_hermite_e_offset(iz, jz, vp)];
                            sum = std::fma((v1 * s_csr2.val[p2]) * (ex * ey), ez, sum);
                        }
                    }
                    s_e_row[ao] = pref * sum;
                }
            }
            __syncthreads();

            const double* s_S_row = s_S + r_p * dim_in;

            if (want_j) {
                double my_v = 0.0;
                for (int ai = tid; ai < dim_in; ai += 128) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    const double d_in_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                        : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    my_v = std::fma(s_S_row[ai], d_in_s, my_v);
                }
                double my_u = 0.0;
                for (int ao = tid; ao < dim_out; ao += 128) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    const double d_out_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                        : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                    my_u = std::fma(s_e_row[ao], d_out_s, my_u);
                }
                my_v = warp_reduce_sum_f64(my_v);
                my_u = warp_reduce_sum_f64(my_u);
                if (lane == 0) {
                    s_red4[wid] = my_v;
                    s_red4[4 + wid] = my_u;
                }
                __syncthreads();
                const double v_tot = s_red4[0] + s_red4[1] + s_red4[2] + s_red4[3];
                const double u_tot = s_red4[4] + s_red4[5] + s_red4[6] + s_red4[7];
                for (int ao = tid; ao < dim_out; ao += 128) {
                    s_J_out[ao] = std::fma(s_e_row[ao], v_tot, s_J_out[ao]);
                }
                for (int ai = tid; ai < dim_in; ai += 128) {
                    s_J_in[ai] = std::fma(s_S_row[ai], u_tot, s_J_in[ai]);
                }
                __syncthreads();
            }

            if (want_k) {
                for (int idx = tid; idx < nK; idx += 128) {
                    double tv = 0.0;
                    if (idx < n_cb) {
                        const int c = idx / do2;
                        const int b = idx % do2;
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                        for (int d = 0; d < di2; ++d) {
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + nu * nbf + lam), tv);
                        }
                    } else if (idx < n_cb + n_ca) {
                        const int loc = idx - n_cb;
                        const int c = loc / do1;
                        const int a = loc % do1;
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                        for (int d = 0; d < di2; ++d) {
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + mu * nbf + lam), tv);
                        }
                    } else if (idx < n_cb + n_ca + n_db) {
                        const int loc = idx - (n_cb + n_ca);
                        const int d = loc / do2;
                        const int b = loc % do2;
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                        for (int c = 0; c < di1; ++c) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + nu * nbf + kap), tv);
                        }
                    } else {
                        const int loc = idx - (n_cb + n_ca + n_db);
                        const int d = loc / do1;
                        const int a = loc % do1;
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                        for (int c = 0; c < di1; ++c) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + mu * nbf + kap), tv);
                        }
                    }
                    s_T[idx] = tv;
                }
                __syncthreads();

                for (int idx = tid; idx < nK; idx += 128) {
                    double kv = 0.0;
                    if (idx < n_ca) {
                        const int a = idx / di1;
                        const int c = idx % di1;
                        const double* t_cb = s_T + c * do2;
                        const double* e_a = s_e_row + a * do2;
                        for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_cb[b], kv);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        const int b = loc / di1;
                        const int c = loc % di1;
                        const double* t_ca = s_T + n_cb + c * do1;
                        for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_ca[a], kv);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        const int a = loc / di2;
                        const int d = loc % di2;
                        const double* t_db = s_T + n_cb + n_ca + d * do2;
                        const double* e_a = s_e_row + a * do2;
                        for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_db[b], kv);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        const int b = loc / di2;
                        const int d = loc % di2;
                        const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                        for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_da[a], kv);
                    }
                    s_K[idx] += kv;
                }
                __syncthreads();
            }
        }

        // Flush `s_J_out`, `s_J_in`, and `s_K` (`trD == false`) to active target planes
        for (int ti = 0; ti < tgt.n; ++ti) {
            const double sc = tgt.scale[ti];
            if (sc == 0.0) continue;
            const std::size_t p_off =
                (dm * sub_nc + static_cast<std::size_t>(tgt.rel_plane[ti])) * mat_elems;
            if (want_j) {
                double* J = J_sub_out + p_off;
                for (int ao = tid; ao < dim_out; ao += 128) {
                    const double val = sc * s_J_out[ao];
                    if (val != 0.0) {
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                        gpu_atomic_add_f64(J + mu * nbf + nu, val);
                    }
                }
                for (int ai = tid; ai < dim_in; ai += 128) {
                    const double val = sc * s_J_in[ai];
                    if (val != 0.0) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                        gpu_atomic_add_f64(J + kap * nbf + lam, val);
                    }
                }
            }
            if (want_k) {
                double* K = K_sub_out + p_off;
                for (int idx = tid; idx < nK; idx += 128) {
                    const double val = sc * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0, r_i = 0;
                    if (idx < n_ca) {
                        r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                        r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                        r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    }
                    gpu_atomic_add_f64(K + r_o * nbf + r_i, val);
                }
            }
        }
        __syncthreads();

        // Non-symmetric `D` second `K` pass (`trD == true`)
        if (k_passes == 2) {
            for (int i = tid; i < nK; i += 128) s_K[i] = 0.0;
            __syncthreads();
            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                if (op_kind < 3) {
                    int p_sh = -1;
                    if (op_kind == 0 && tp > 0) p_sh = gpu_hermite_index(tp - 1, up, vp);
                    if (op_kind == 1 && up > 0) p_sh = gpu_hermite_index(tp, up - 1, vp);
                    if (op_kind == 2 && vp > 0) p_sh = gpu_hermite_index(tp, up, vp - 1);
                    if (p_sh < 0) continue;
                    const double* src = g_e_out + p_sh * dim_out;
                    for (int ao = tid; ao < dim_out; ao += 128) s_e_row[ao] = gpu_ldg(src + ao);
                } else {
                    const int dax = op_kind - 3;
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];
                        double sum = 0.0;
                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + (dax == 0 ? 1 : 0) < tp ||
                                    sy + (dax == 1 ? 1 : 0) < up ||
                                    sz + (dax == 2 ? 1 : 0) < vp) {
                                    continue;
                                }
                                const double ex = (dax == 0)
                                    ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false)
                                    : Ex[gen_hermite_e_offset(ix, jx, tp)];
                                if (ex == 0.0) continue;
                                const double ey = (dax == 1)
                                    ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false)
                                    : Ey[gen_hermite_e_offset(iy, jy, up)];
                                if (ey == 0.0) continue;
                                const double ez = (dax == 2)
                                    ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false)
                                    : Ez[gen_hermite_e_offset(iz, jz, vp)];
                                sum = std::fma((v1 * s_csr2.val[p2]) * (ex * ey), ez, sum);
                            }
                        }
                        s_e_row[ao] = pref * sum;
                    }
                }
                __syncthreads();

                const double* s_S_row = s_S + r_p * dim_in;
                for (int idx = tid; idx < nK; idx += 128) {
                    double tv = 0.0;
                    if (idx < n_cb) {
                        const int c = idx / do2;
                        const int b = idx % do2;
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                        for (int d = 0; d < di2; ++d) {
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + lam * nbf + nu), tv);
                        }
                    } else if (idx < n_cb + n_ca) {
                        const int loc = idx - n_cb;
                        const int c = loc / do1;
                        const int a = loc % do1;
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                        for (int d = 0; d < di2; ++d) {
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + lam * nbf + mu), tv);
                        }
                    } else if (idx < n_cb + n_ca + n_db) {
                        const int loc = idx - (n_cb + n_ca);
                        const int d = loc / do2;
                        const int b = loc % do2;
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                        for (int c = 0; c < di1; ++c) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + kap * nbf + nu), tv);
                        }
                    } else {
                        const int loc = idx - (n_cb + n_ca + n_db);
                        const int d = loc / do1;
                        const int a = loc % do1;
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                        for (int c = 0; c < di1; ++c) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                            tv = std::fma(s_S_row[c * di2 + d], gpu_ldg(D + kap * nbf + mu), tv);
                        }
                    }
                    s_T[idx] = tv;
                }
                __syncthreads();

                for (int idx = tid; idx < nK; idx += 128) {
                    double kv = 0.0;
                    if (idx < n_ca) {
                        const int a = idx / di1;
                        const int c = idx % di1;
                        const double* t_cb = s_T + c * do2;
                        const double* e_a = s_e_row + a * do2;
                        for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_cb[b], kv);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        const int b = loc / di1;
                        const int c = loc % di1;
                        const double* t_ca = s_T + n_cb + c * do1;
                        for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_ca[a], kv);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        const int a = loc / di2;
                        const int d = loc % di2;
                        const double* t_db = s_T + n_cb + n_ca + d * do2;
                        const double* e_a = s_e_row + a * do2;
                        for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_db[b], kv);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        const int b = loc / di2;
                        const int d = loc % di2;
                        const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                        for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_da[a], kv);
                    }
                    s_K[idx] += kv;
                }
                __syncthreads();
            }

            for (int ti = 0; ti < tgt.n; ++ti) {
                const double sc = tgt.scale[ti];
                if (sc == 0.0) continue;
                double* K = K_sub_out +
                    (dm * sub_nc + static_cast<std::size_t>(tgt.rel_plane[ti])) * mat_elems;
                for (int idx = tid; idx < nK; idx += 128) {
                    const double val = sc * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0, r_i = 0;
                    if (idx < n_ca) {
                        r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                        r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                        r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    }
                    gpu_atomic_add_f64(K + r_i * nbf + r_o, val);
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline void eval_fock_deriv1_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_d1,
    bool diff_second_shell,
    const CphfPlaneTarget cm_tgt[3],
    const CphfPlaneTarget d1_tgt[3],
    std::size_t nbf,
    std::size_t sub_nc,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_G,
    double* __restrict__ s_red8) noexcept
{
    const bool any_cm = (cm_tgt[0].n > 0) || (cm_tgt[1].n > 0) || (cm_tgt[2].n > 0);
    const bool any_d1 = want_d1 && ((d1_tgt[0].n > 0) || (d1_tgt[1].n > 0) || (d1_tgt[2].n > 0));
    if (!any_cm && !any_d1) return;

    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int dim_out = so1.dim_out * so2.dim_out;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    if (any_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kCphfHermiteBufCap / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            const int stage1_jobs = p_cnt * n_ai_blk;
            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = tid; job < stage1_jobs; job += 128) {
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
                            (((tq + uq + vq) & 1) != 0) ? -s_scratch[h_pq] : s_scratch[h_pq];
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
                __syncthreads();
            }

            if (any_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_scratch + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }

            if (any_cm) {
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_cphf_factorized_operator_tile_block_device(
                        tid, ax, cm_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                        J_sub_out, K_sub_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
            if (any_d1) {
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_cphf_factorized_operator_tile_block_device(
                        tid, 3 + ax, d1_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                        J_sub_out, K_sub_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
        }
    }
}

template <int Tag = 0>
__global__ __launch_bounds__(128, 2) void fock_deriv1_hermite_block_kernel(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
{
    __shared__ double s_S[kCphfHermiteBufCap];
    __shared__ double s_scratch[kCphfHermiteScratchCap];
    __shared__ double s_T[900];
    __shared__ double s_K[900];
    __shared__ double s_e_row[225];
    __shared__ double s_J_acc[450];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_G[20];
    __shared__ double s_red8[8];
    __shared__ CphfPlaneTarget s_cm_tgt[2][3];
    __shared__ CphfPlaneTarget s_d1_tgt[2][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H24 = *tables.hermite24;
        for (int ord = 0; ord <= max_pair_ord1; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H24.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const std::size_t sub_nc = sub_c1 - sub_c0;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        int n_passes = 1;
        bool pass_ket_outer[2]{false, true};
        bool pass_want_d1[2]{false, false};
        bool pass_diff2[2]{false, false};

        if (tid == 0) {
            for (int p = 0; p < 2; ++p) {
                for (int ax = 0; ax < 3; ++ax) {
                    s_cm_tgt[p][ax] = CphfPlaneTarget{};
                    s_d1_tgt[p][ax] = CphfPlaneTarget{};
                }
            }
            if (bra_same && ket_same) {
                const bool bra_outer = (bp_entry.nprim_pairs <= kp_entry.nprim_pairs);
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(
                        bra_outer ? atoms[0] : atoms[2], ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(
                        bra_outer ? atoms[2] : atoms[0], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                }
            } else if (!bra_same && ket_same) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(atoms[2], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(a_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else if (bra_same && !ket_same) {
                const int a_diff = diff2_ket ? atoms[3] : atoms[2];
                const int a_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(atoms[0], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(a_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else if (self_pair) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_diff, ax, +(2.0 * scale), sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -(2.0 * scale), sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else {
                const int b_diff = diff2_bra ? atoms[1] : atoms[0];
                const int b_oth = diff2_bra ? atoms[0] : atoms[1];
                const int k_diff = diff2_ket ? atoms[3] : atoms[2];
                const int k_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(b_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(k_oth, ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(b_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(b_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(k_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[1][ax]);
                    add_cphf_plane_target_device(k_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[1][ax]);
                }
            }
        }
        __syncthreads();

        if (bra_same && ket_same) {
            pass_ket_outer[0] = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
            pass_want_d1[0] = false;
        } else if (!bra_same && ket_same) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else if (bra_same && !ket_same) {
            pass_ket_outer[0] = true;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_ket;
        } else if (self_pair) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else {
            n_passes = 2;
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
            pass_ket_outer[1] = true;
            pass_want_d1[1] = true;
            pass_diff2[1] = diff2_ket;
        }

        for (int pass = 0; pass < n_passes; ++pass) {
            const bool ko = pass_ket_outer[pass];
            eval_fock_deriv1_outer_pass_block_device(
                tid,
                ko ? kp_entry : bp_entry,
                ko ? bp_entry : kp_entry,
                ko ? ket_e_base : bra_e_base,
                ko ? bra_e_base : ket_e_base,
                ko ? sk : si,
                ko ? sl : sj,
                ko ? si : sk,
                ko ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                pass_want_d1[pass], pass_diff2[pass],
                s_cm_tgt[pass], s_d1_tgt[pass],
                nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                J_sub_out, K_sub_out, s_tuv, s_csr1, s_csr2,
                s_S, s_scratch, s_e_row, s_J_acc, s_T, s_K, s_G, s_red8);
        }
        __syncthreads();
    }
}

// ===========================================================================
// 6. 4-Warp AO-Hermite J-Engine 3c DF `d1` kernel (`contract_3c_deriv1`)
//    (`l_aux <= 4`, `l_obs_i, l_obs_j <= 3`, `l_aux + l_obs_i + l_obs_j <= 11`,
//     `0 B` local stack, `0 B` global scratch, `41.0 KB < 48 KB` shared memory,
//     reusing `obs_cache.d_e_tilde` + `tables.aux_sparse_ehat`).
// ===========================================================================
template <int Tag = 0>
__global__ __launch_bounds__(128, 2) void df_3c_contract_d1_hermite_4warp_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_pair_e_offsets,
    const double* __restrict__ d_obs_e_tilde,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    int natoms,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    __shared__ double s_R_warp[4][552];      // `>= max(nherm(12)=455, 3*184=552)`
    __shared__ double s_w_obs_warp[4][100];  // `<= 10 * 10`
    __shared__ double s_d0_warp[4][84];      // `nherm(6) = 84`
    __shared__ double s_d1_warp[4][360];     // `3 * nherm(7) = 360`
    __shared__ double s_c_warp[4][35];       // `nherm(4) = 35`
    __shared__ GpuSmallAxisCsr s_csr1_warp[4];
    __shared__ GpuSmallAxisCsr s_csr2_warp[4];
    __shared__ std::uint8_t s_tuv[120][3];

    if (num_tasks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= 7; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int warp_step = static_cast<int>(gridDim.x) * 4;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_R = s_R_warp[warp_id];
    double* s_w_obs = s_w_obs_warp[warp_id];
    double* s_d0 = s_d0_warp[warp_id];
    double* s_d1 = s_d1_warp[warp_id];
    double* s_c = s_c_warp[warp_id];
    GpuSmallAxisCsr& csr1 = s_csr1_warp[warp_id];
    GpuSmallAxisCsr& csr2 = s_csr2_warp[warp_id];

    for (int t_idx = global_warp; t_idx < num_tasks; t_idx += warp_step) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int atoms[4] = {sp.atom, -1, s_hi.atom, s_lo.atom};
        if (sp.atom == s_hi.atom && s_hi.atom == s_lo.atom) continue;
        if (sp.atom < 0 && s_hi.atom < 0 && s_lo.atom < 0) continue;

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int dim_obs = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_sh = (kp_entry.i == kp_entry.j);

        double my_w_l1 = 0.0;
        for (int ab = lane; ab < dim_obs; ab += 32) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(ab / dim_lo);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(ab % dim_lo);
            const double dval = same_sh
                ? gpu_ldg(d_D + mu * nbf + nu)
                : (gpu_ldg(d_D + mu * nbf + nu) + gpu_ldg(d_D + nu * nbf + mu));
            const double wv = prescale * dval;
            s_w_obs[ab] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (!(__shfl_sync(kFullMask, my_w_l1, 0) > 0.0)) continue;

        double my_c_l1 = 0.0;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        for (int a = lane; a < sp.dim_out; a += 32) {
            my_c_l1 += std::abs(gpu_ldg(d_c_aux + bf_p + static_cast<std::size_t>(a)));
        }
        my_c_l1 = warp_reduce_sum_f64(my_c_l1);
        if (!(__shfl_sync(kFullMask, my_c_l1, 0) > 0.0)) continue;

        const bool obs_same_atom = (s_hi.atom == s_lo.atom);
        const bool diff2 = (s_lo.l < s_hi.l);
        const int kd1 = diff2 ? 0 : 1;
        const int kd2 = diff2 ? 1 : 0;

        if (!obs_same_atom && lane == 0) {
            const auto& ftab = *tables.fused_xform;
            init_small_axis_csr_serial_device(
                s_hi.l, static_cast<GpuAxisMode>(s_hi.axis_mode), ftab, csr1);
            init_small_axis_csr_serial_device(
                s_lo.l, static_cast<GpuAxisMode>(s_lo.axis_mode), ftab, csr2);
        }
        __syncwarp(kFullMask);

        const int l_aux = sp.l;
        const int l_obs = s_hi.l + s_lo.l;
        const int L_r = l_aux + l_obs + 1;
        const int nherm_aux = gpu_num_hermite(l_aux);
        const int nherm_obs = gpu_num_hermite(l_obs);
        const int nherm_obs1 = gpu_num_hermite(l_obs + 1);
        const int e_obs_sz = nherm_obs * dim_obs;
        const std::int64_t obs_e_base = obs_pair_e_offsets[task.obs_pair_idx];

        const GpuAuxSparseEHat& g_ehat =
            tables.aux_sparse_ehat[gpu_aux_sparse_ehat_table_index(
                l_aux, static_cast<GpuAxisMode>(sp.axis_mode))];
        const GpuRysPreparedPair* aux_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* obs_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        double my_cm[3]{0.0, 0.0, 0.0};
        double my_obs_d1[3]{0.0, 0.0, 0.0};

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = obs_pp[ik];
            const double* g_e_obs =
                d_obs_e_tilde + obs_e_base + static_cast<std::int64_t>(ik) * e_obs_sz;

            // Fold `D` into signed ket Hermite `s_d0[0..nherm_obs-1]`
            for (int q = lane; q < nherm_obs; q += 32) {
                double sum = 0.0;
                const double* eq = g_e_obs + q * dim_obs;
                for (int ab = 0; ab < dim_obs; ++ab) {
                    sum = std::fma(gpu_ldg(eq + ab), s_w_obs[ab], sum);
                }
                const int ord_q =
                    static_cast<int>(s_tuv[q][0]) +
                    static_cast<int>(s_tuv[q][1]) +
                    static_cast<int>(s_tuv[q][2]);
                s_d0[q] = ((ord_q & 1) != 0) ? -sum : sum;
            }
            __syncwarp(kFullMask);

            // If non-concentric orbital pair, build signed ket derivative `s_d1[3 * nherm_obs1]`
            if (!obs_same_atom) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        s_hi.l + kd1, s_lo.l + kd2,
                        kp.half_inv,
                        kp.minus_first[lane], kp.minus_second[lane],
                        s_R + lane * kDeriv1HermiteEAxisStride3);
                }
                __syncwarp(kFullMask);

                const double* Ex = s_R;
                const double* Ey = s_R + kDeriv1HermiteEAxisStride3;
                const double* Ez = s_R + 2 * kDeriv1HermiteEAxisStride3;
                const double kpref = kp.pref;
                const double ta1 = kp.two_alpha_a;
                const double ta2 = kp.two_alpha_b;

                for (int q = lane; q < nherm_obs1; q += 32) {
                    const int tq = static_cast<int>(s_tuv[q][0]);
                    const int uq = static_cast<int>(s_tuv[q][1]);
                    const int vq = static_cast<int>(s_tuv[q][2]);
                    double sx_acc = 0.0, sy_acc = 0.0, sz_acc = 0.0;
                    for (int ab = 0; ab < dim_obs; ++ab) {
                        const double wv = s_w_obs[ab];
                        if (wv == 0.0) continue;
                        const int a = ab / dim_lo;
                        const int b = ab % dim_lo;
                        const int p1_end = csr1.row_ptr[a + 1];
                        const int p2_beg = csr2.row_ptr[b];
                        const int p2_end = csr2.row_ptr[b + 1];
                        double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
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
                                if (sx + 1 < tq || sy + 1 < uq || sz + 1 < vq) continue;
                                const double w12 = v1 * csr2.val[p2];
                                const double ex0 = (tq <= sx)
                                    ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, 0, 0, ta1, ta2, tq, true)
                                    : 0.0;
                                const double ey0 = (uq <= sy)
                                    ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, 0, 0, ta1, ta2, uq, true)
                                    : 0.0;
                                const double ez0 = (vq <= sz)
                                    ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, 0, 0, ta1, ta2, vq, true)
                                    : 0.0;
                                if (ey0 != 0.0 && ez0 != 0.0) {
                                    const double edx = eval_gen_hermite_e_deriv_device(
                                        Ex, ix, jx, kd1, kd2, ta1, ta2, tq, true);
                                    dx_s = std::fma(w12 * edx, ey0 * ez0, dx_s);
                                }
                                if (ex0 != 0.0 && ez0 != 0.0) {
                                    const double edy = eval_gen_hermite_e_deriv_device(
                                        Ey, iy, jy, kd1, kd2, ta1, ta2, uq, true);
                                    dy_s = std::fma(w12 * ex0, edy * ez0, dy_s);
                                }
                                if (ex0 != 0.0 && ey0 != 0.0) {
                                    const double edz = eval_gen_hermite_e_deriv_device(
                                        Ez, iz, jz, kd1, kd2, ta1, ta2, vq, true);
                                    dz_s = std::fma(w12 * (ex0 * ey0), edz, dz_s);
                                }
                            }
                        }
                        sx_acc = std::fma(wv, dx_s, sx_acc);
                        sy_acc = std::fma(wv, dy_s, sy_acc);
                        sz_acc = std::fma(wv, dz_s, sz_acc);
                    }
                    s_d1[0 * nherm_obs1 + q] = kpref * sx_acc;
                    s_d1[1 * nherm_obs1 + q] = kpref * sy_acc;
                    s_d1[2 * nherm_obs1 + q] = kpref * sz_acc;
                }
                __syncwarp(kFullMask);
            }

            // Contract across auxiliary primitives `ip`
            for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
                const GpuRysPreparedPair bp = aux_pp[ip];
                for (int p = lane; p < nherm_aux; p += 32) s_c[p] = 0.0;
                __syncwarp(kFullMask);

                if (lane == 0) {
                    const double bpref = bp.pref;
                    const double hinv = bp.half_inv;
                    for (int a = 0; a < sp.dim_out; ++a) {
                        const double ca =
                            bpref * gpu_ldg(d_c_aux + bf_p + static_cast<std::size_t>(a));
                        if (ca == 0.0) continue;
                        const int e0 = g_ehat.row_ptr[a];
                        const int e1 = g_ehat.row_ptr[a + 1];
                        for (int e = e0; e < e1; ++e) {
                            const int hp = gpu_hermite_index(
                                static_cast<int>(g_ehat.t1[e]),
                                static_cast<int>(g_ehat.u1[e]),
                                static_cast<int>(g_ehat.v1[e]));
                            s_c[hp] = std::fma(
                                ca * gpu_ldg(&g_ehat.val[e]),
                                gpu_int_pow_small(hinv, static_cast<int>(g_ehat.sigma_pow[e])),
                                s_c[hp]);
                        }
                    }
                }
                __syncwarp(kFullMask);

                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (bp.zeta * kp.zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_R);

                const int pq0_tot = nherm_aux * nherm_obs;
                for (int idx = lane; idx < pq0_tot; idx += 32) {
                    const int p = idx / nherm_obs;
                    const int q = idx % nherm_obs;
                    const double cpq = s_c[p] * s_d0[q];
                    if (cpq == 0.0) continue;
                    const int ts = static_cast<int>(s_tuv[p][0]) + static_cast<int>(s_tuv[q][0]);
                    const int us = static_cast<int>(s_tuv[p][1]) + static_cast<int>(s_tuv[q][1]);
                    const int vs = static_cast<int>(s_tuv[p][2]) + static_cast<int>(s_tuv[q][2]);
                    my_cm[0] = std::fma(cpq, s_R[gpu_hermite_index(ts + 1, us, vs)], my_cm[0]);
                    my_cm[1] = std::fma(cpq, s_R[gpu_hermite_index(ts, us + 1, vs)], my_cm[1]);
                    my_cm[2] = std::fma(cpq, s_R[gpu_hermite_index(ts, us, vs + 1)], my_cm[2]);
                }

                if (!obs_same_atom) {
                    const int pq1_tot = nherm_aux * nherm_obs1;
                    for (int idx = lane; idx < pq1_tot; idx += 32) {
                        const int p = idx / nherm_obs1;
                        const int q = idx % nherm_obs1;
                        const double cp = s_c[p];
                        if (cp == 0.0) continue;
                        const int ts = static_cast<int>(s_tuv[p][0]) + static_cast<int>(s_tuv[q][0]);
                        const int us = static_cast<int>(s_tuv[p][1]) + static_cast<int>(s_tuv[q][1]);
                        const int vs = static_cast<int>(s_tuv[p][2]) + static_cast<int>(s_tuv[q][2]);
                        const double rv = cp * s_R[gpu_hermite_index(ts, us, vs)];
                        my_obs_d1[0] = std::fma(rv, s_d1[0 * nherm_obs1 + q], my_obs_d1[0]);
                        my_obs_d1[1] = std::fma(rv, s_d1[1 * nherm_obs1 + q], my_obs_d1[1]);
                        my_obs_d1[2] = std::fma(rv, s_d1[2 * nherm_obs1 + q], my_obs_d1[2]);
                    }
                }
                __syncwarp(kFullMask);
            }
        }

        double f_cm[3]{}, f_od1[3]{};
        for (int ax = 0; ax < 3; ++ax) {
            f_cm[ax] = warp_reduce_sum_f64(my_cm[ax]);
            f_od1[ax] = warp_reduce_sum_f64(my_obs_d1[ax]);
        }
        if (lane == 0) {
            double forces[4][3]{};
            for (int ax = 0; ax < 3; ++ax) {
                forces[0][ax] = f_cm[ax];
                if (obs_same_atom) {
                    forces[2][ax] = -f_cm[ax];
                } else if (!diff2) {
                    forces[2][ax] = f_od1[ax];
                    forces[3][ax] = -f_cm[ax] - f_od1[ax];
                } else {
                    forces[3][ax] = f_od1[ax];
                    forces[2][ax] = -f_cm[ax] - f_od1[ax];
                }
            }
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncwarp(kFullMask);
    }
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
