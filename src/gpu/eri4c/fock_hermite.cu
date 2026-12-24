// SPDX-License-Identifier: Apache-2.0
//
// Dual-`C_top` AO-Hermite McMurchie-Davidson 4-centre Fock contraction kernels
// (`5 <= L_total <= 12`, `la, lb, lc, ld <= 4`) and host launcher.

#include "eri4c/fock_hermite.hpp"

#include "core/ao_transform.cuh"
#include "core/md_block_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

namespace {

// ---------------------------------------------------------------------------
// Step 2a-MD: On-Chip McMurchie-Davidson AO-Hermite Fock Kernels with Dual
//   `C_top` Separation (`5 <= L_total <= 12`, `la, lb, lc, ld <= 4`, persistent
//   or bounded chunked `d_e_tilde`, `0 B` global DRAM ERI scratch, factorized
//   `J` & `K` with 0 intra-quartet atomic serialization!).
//
//   Dual `C_top` separation splits both inner (`q`) and outer (`p`) Hermite
//   indices into `[0 .. n_low - 1]` (dense low-order `E_tilde`, 33%..75% smaller)
//   and `[n_low .. nherm - 1]` (constant sparse `tables.pair_top_csr`):
//     - Inner top order skips global `E_tilde` loads completely (and in
//       `fock_hermite_block_kernel`, is hoisted OUT of the `ii` primitive loop
//       by accumulating `s_R_top` in idle `s_TK[0..454]`).
//     - Outer top order accumulates `s_W_top` across ALL `io` outer primitives
//       and executes its Stage-2 `J`/`K` contraction ONCE per quartet after the
//       `io` loop using sparse `C_top` with 0 extra bytes of shared memory!
//
//   - `fock_hermite_4warp_kernel<512, 172>`: 4 warps = 4 quartets/block,
//     `22.4 KB` shared -> **4 blocks/SM = 160 concurrent quartets on GTX 1060!**
//   - `fock_hermite_4warp_kernel<1024, 292>`: 4 warps = 4 quartets/block,
//     `42.6 KB` shared -> **2 blocks/SM = 80 concurrent quartets on GTX 1060!**
//   - `fock_hermite_block_kernel`: 128 threads = 1 quartet/block (`<= (ff|ff)`),
//     `43.6 KB` shared -> **2 blocks/SM = 20 concurrent quartets, 0 B DRAM!**
// ---------------------------------------------------------------------------
template <int GroupSize>
__device__ LIBAOINT_GPU_FORCEINLINE void fock_hermite_sync_group_device() noexcept
{
    if constexpr (GroupSize == 32) {
        __syncwarp(0xffffffffu);
    } else {
        __syncthreads();
    }
}

__device__ inline void init_fock_hermite_tuv_device(
    int l_out,
    int l_in,
    const ::libaoint::detail::GpuHermiteTables12& H12,
    std::uint8_t s_tuv[][3]) noexcept
{
    if (threadIdx.x == 0) {
        const int max_pair_ord = (l_out > l_in) ? l_out : l_in;
        for (int ord = 0; ord <= max_pair_ord; ++ord) {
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
}

// Single-pass dual-`C_top` Stage-1 contraction (`4warp` kernels, 0 B extra shared):
// splits low-order dense (`q < n_low_in`) and top-order sparse (`top_in`) loops
// into disjoint register live ranges to avoid register spills at 4 blocks/SM.
template <int GroupSize>
__device__ inline void fock_hermite_stage1_dual_top_device(
    int gid,
    int dim_in,
    int l_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    bool use_top_in,
    const GpuPairTopCsr* __restrict__ top_in,
    double sigma_out,
    double sigma_in,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ g_e_in,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    if (n_low_in > 0) {
        const int n_ai_blk = (dim_in + 3) >> 2;
        const int stage1_jobs = n_ai_blk * nherm_out;
        for (int job = gid; job < stage1_jobs; job += GroupSize) {
            const int ai_blk = job / nherm_out;
            const int p = job % nherm_out;
            const int ai0 = ai_blk * 4;
            const int tp = static_cast<int>(s_tuv[p][0]);
            const int up = static_cast<int>(s_tuv[p][1]);
            const int vp = static_cast<int>(s_tuv[p][2]);
            const bool v1 = (ai0 + 1 < dim_in);
            const bool v2 = (ai0 + 2 < dim_in);
            const bool v3 = (ai0 + 3 < dim_in);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;

            for (int q = 0; q < n_low_in; ++q) {
                const int tq = static_cast<int>(s_tuv[q][0]);
                const int uq = static_cast<int>(s_tuv[q][1]);
                const int vq = static_cast<int>(s_tuv[q][2]);
                const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
                const double rv = (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
                const double* ge = g_e_in + q * dim_in + ai0;
                s0 = std::fma(gpu_ldg(ge), rv, s0);
                if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
                if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
                if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
            }

            if (p < n_low_out) {
                s_W_low[(ai0 + 0) * n_low_out + p] += s0;
                if (v1) s_W_low[(ai0 + 1) * n_low_out + p] += s1;
                if (v2) s_W_low[(ai0 + 2) * n_low_out + p] += s2;
                if (v3) s_W_low[(ai0 + 3) * n_low_out + p] += s3;
            } else {
                const int pt = p - n_low_out;
                s_W_top[(ai0 + 0) * n_top_out + pt] =
                    std::fma(sigma_out, s0, s_W_top[(ai0 + 0) * n_top_out + pt]);
                if (v1) {
                    s_W_top[(ai0 + 1) * n_top_out + pt] =
                        std::fma(sigma_out, s1, s_W_top[(ai0 + 1) * n_top_out + pt]);
                }
                if (v2) {
                    s_W_top[(ai0 + 2) * n_top_out + pt] =
                        std::fma(sigma_out, s2, s_W_top[(ai0 + 2) * n_top_out + pt]);
                }
                if (v3) {
                    s_W_top[(ai0 + 3) * n_top_out + pt] =
                        std::fma(sigma_out, s3, s_W_top[(ai0 + 3) * n_top_out + pt]);
                }
            }
        }
    }

    if (use_top_in) {
        const int stage1_jobs = dim_in * nherm_out;
        for (int job = gid; job < stage1_jobs; job += GroupSize) {
            const int ai = job / nherm_out;
            const int p = job % nherm_out;
            double tsum = 0.0;
            if (l_in == 0) {
                tsum = s_R[p];
            } else {
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const int nz_end = static_cast<int>(top_in->row_ptr[ai + 1]);
                for (int nz = static_cast<int>(top_in->row_ptr[ai]); nz < nz_end; ++nz) {
                    const int q = n_low_in + static_cast<int>(top_in->q_top[nz]);
                    const int h_pq = gpu_hermite_index(
                        tp + static_cast<int>(s_tuv[q][0]),
                        up + static_cast<int>(s_tuv[q][1]),
                        vp + static_cast<int>(s_tuv[q][2]));
                    tsum = std::fma(gpu_ldg(&top_in->val[nz]), s_R[h_pq], tsum);
                }
            }
            if (p < n_low_out) {
                s_W_low[ai * n_low_out + p] =
                    std::fma(sigma_in, tsum, s_W_low[ai * n_low_out + p]);
            } else {
                const int pt = p - n_low_out;
                s_W_top[ai * n_top_out + pt] =
                    std::fma(sigma_out * sigma_in, tsum, s_W_top[ai * n_top_out + pt]);
            }
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

// Low-order-only Stage-1 contraction (`block` kernel, `q = 0 .. n_low_in - 1`).
template <int GroupSize>
__device__ inline void fock_hermite_stage1_low_device(
    int gid,
    int dim_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    double sigma_out,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ g_e_in,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int stage1_jobs = n_ai_blk * nherm_out;
    for (int job = gid; job < stage1_jobs; job += GroupSize) {
        const int ai_blk = job / nherm_out;
        const int p = job % nherm_out;
        const int ai0 = ai_blk * 4;
        const int tp = static_cast<int>(s_tuv[p][0]);
        const int up = static_cast<int>(s_tuv[p][1]);
        const int vp = static_cast<int>(s_tuv[p][2]);
        const bool v1 = (ai0 + 1 < dim_in);
        const bool v2 = (ai0 + 2 < dim_in);
        const bool v3 = (ai0 + 3 < dim_in);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int q = 0; q < n_low_in; ++q) {
            const int tq = static_cast<int>(s_tuv[q][0]);
            const int uq = static_cast<int>(s_tuv[q][1]);
            const int vq = static_cast<int>(s_tuv[q][2]);
            const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
            const double rv = (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
            const double* ge = g_e_in + q * dim_in + ai0;
            s0 = std::fma(gpu_ldg(ge), rv, s0);
            if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
            if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
            if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
        }
        if (p < n_low_out) {
            s_W_low[(ai0 + 0) * n_low_out + p] += s0;
            if (v1) s_W_low[(ai0 + 1) * n_low_out + p] += s1;
            if (v2) s_W_low[(ai0 + 2) * n_low_out + p] += s2;
            if (v3) s_W_low[(ai0 + 3) * n_low_out + p] += s3;
        } else {
            const int pt = p - n_low_out;
            s_W_top[(ai0 + 0) * n_top_out + pt] =
                std::fma(sigma_out, s0, s_W_top[(ai0 + 0) * n_top_out + pt]);
            if (v1) {
                s_W_top[(ai0 + 1) * n_top_out + pt] =
                    std::fma(sigma_out, s1, s_W_top[(ai0 + 1) * n_top_out + pt]);
            }
            if (v2) {
                s_W_top[(ai0 + 2) * n_top_out + pt] =
                    std::fma(sigma_out, s2, s_W_top[(ai0 + 2) * n_top_out + pt]);
            }
            if (v3) {
                s_W_top[(ai0 + 3) * n_top_out + pt] =
                    std::fma(sigma_out, s3, s_W_top[(ai0 + 3) * n_top_out + pt]);
            }
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

// Hoisted inner top-order Stage-1 contraction (`block` kernel, runs ONCE after
// the entire `ii` primitive loop using pre-summed `s_R_top[n_low_in .. nherm_L - 1]`).
template <int GroupSize>
__device__ inline void fock_hermite_stage1_top_from_rsum_device(
    int gid,
    int dim_in,
    int l_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    const GpuPairTopCsr* __restrict__ top_in,
    double sigma_out,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R_top,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    const int stage1_jobs = dim_in * nherm_out;
    for (int job = gid; job < stage1_jobs; job += GroupSize) {
        const int ai = job / nherm_out;
        const int p = job % nherm_out;
        double tsum = 0.0;
        if (l_in == 0) {
            tsum = s_R_top[p];
        } else {
            const int tp = static_cast<int>(s_tuv[p][0]);
            const int up = static_cast<int>(s_tuv[p][1]);
            const int vp = static_cast<int>(s_tuv[p][2]);
            const int nz_end = static_cast<int>(top_in->row_ptr[ai + 1]);
            for (int nz = static_cast<int>(top_in->row_ptr[ai]); nz < nz_end; ++nz) {
                const int q = n_low_in + static_cast<int>(top_in->q_top[nz]);
                const int h_pq = gpu_hermite_index(
                    tp + static_cast<int>(s_tuv[q][0]),
                    up + static_cast<int>(s_tuv[q][1]),
                    vp + static_cast<int>(s_tuv[q][2]));
                tsum = std::fma(gpu_ldg(&top_in->val[nz]), s_R_top[h_pq], tsum);
            }
        }
        if (p < n_low_out) {
            s_W_low[ai * n_low_out + p] += tsum;
        } else {
            const int pt = p - n_low_out;
            s_W_top[ai * n_top_out + pt] =
                std::fma(sigma_out, tsum, s_W_top[ai * n_top_out + pt]);
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

template <int GroupSize>
__device__ inline void fock_hermite_stage2_jk_device(
    int gid,
    int do1, int do2,
    int di1, int di2,
    int nherm_out,
    std::size_t off_o1, std::size_t off_o2,
    std::size_t off_i1, std::size_t off_i2,
    double scale,
    const double* __restrict__ s_W,
    const double* __restrict__ g_e_out,
    double* s_R,
    double* s_T,
    double* s_K,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch) noexcept
{
    if (nherm_out <= 0) return;
    const int dim_out = do1 * do2;
    const int dim_in = di1 * di2;
    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;
    const std::size_t mat_elems = nbf * nbf;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
        double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

        // Factorized O(dim * nherm) Coulomb J contraction (`s_R` holds v_out & u_in)
        if (J != nullptr) {
            double* v_out = s_R;
            double* u_in = s_R + nherm_out;
            for (int p = gid; p < nherm_out; p += GroupSize) {
                double sv = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    const double d_in_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                        : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    sv = std::fma(s_W[ai * nherm_out + p], d_in_s, sv);
                }
                v_out[p] = sv;

                double su = 0.0;
                const double* e_p = g_e_out + p * dim_out;
                for (int ao = 0; ao < dim_out; ++ao) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    const double d_out_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                        : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                    su = std::fma(gpu_ldg(e_p + ao), d_out_s, su);
                }
                u_in[p] = su;
            }
            fock_hermite_sync_group_device<GroupSize>();

            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                double sum = 0.0;
                for (int p = 0; p < nherm_out; ++p) {
                    sum = std::fma(gpu_ldg(g_e_out + p * dim_out + ao), v_out[p], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    gpu_atomic_add_f64(J + mu * nbf + nu, val);
                }
            }
            for (int ai = gid; ai < dim_in; ai += GroupSize) {
                double sum = 0.0;
                const double* w_ai = s_W + ai * nherm_out;
                for (int p = 0; p < nherm_out; ++p) {
                    sum = std::fma(w_ai[p], u_in[p], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    gpu_atomic_add_f64(J + kap * nbf + lam, val);
                }
            }
            fock_hermite_sync_group_device<GroupSize>();
        }

        // Factorized zero-intra-atomic Exchange K contraction
        if (K != nullptr) {
            const int k_passes = d_is_sym ? 1 : 2;
            for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                const bool trD = (kp_pass != 0);
                for (int idx = gid; idx < nK; idx += GroupSize) s_K[idx] = 0.0;
                fock_hermite_sync_group_device<GroupSize>();

                for (int p = 0; p < nherm_out; ++p) {
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();

                    const double* e_p = g_e_out + p * dim_out;
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = e_p + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(gpu_ldg(e_a + b), t_cb[b], kv);
                            }
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(gpu_ldg(e_p + a * do2 + b), t_ca[a], kv);
                            }
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = e_p + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(gpu_ldg(e_a + b), t_db[b], kv);
                            }
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(gpu_ldg(e_p + a * do2 + b), t_da[a], kv);
                            }
                        }
                        s_K[idx] += kv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();
                }

                for (int idx = gid; idx < nK; idx += GroupSize) {
                    const double val = scale * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0;
                    std::size_t r_i = 0;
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
                    if (!trD) {
                        gpu_atomic_add_f64(K + r_o * nbf + r_i, val);
                    } else {
                        gpu_atomic_add_f64(K + r_i * nbf + r_o, val);
                    }
                }
                fock_hermite_sync_group_device<GroupSize>();
            }
        }
    }
}

// Hoisted outer top-order Stage-2 `J`/`K` contraction (runs ONCE per quartet
// AFTER the entire `io` outer primitive loop using constant sparse `top_out`
// and dead `s_W` as `s_e_top_row[dim_out]` — 0 global `E_tilde` reads!).
template <int GroupSize>
__device__ inline void fock_hermite_stage2_jk_top_device(
    int gid,
    int do1, int do2,
    int di1, int di2,
    int l_out,
    int n_top_out,
    const GpuPairTopCsr* __restrict__ top_out,
    std::size_t off_o1, std::size_t off_o2,
    std::size_t off_i1, std::size_t off_i2,
    double scale,
    const double* __restrict__ s_W_top,
    double* __restrict__ s_e_top_row,
    double* s_R,
    double* s_T,
    double* s_K,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch) noexcept
{
    if (n_top_out <= 0) return;
    const int dim_out = do1 * do2;
    const int dim_in = di1 * di2;
    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;
    const std::size_t mat_elems = nbf * nbf;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
        double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

        if (J != nullptr) {
            double* v_out = s_R;
            double* u_in = s_R + n_top_out;
            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                s_e_top_row[ao] = d_is_sym
                    ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                    : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
            }
            for (int pt = gid; pt < n_top_out; pt += GroupSize) {
                double sv = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    const double d_in_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                        : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    sv = std::fma(s_W_top[ai * n_top_out + pt], d_in_s, sv);
                }
                v_out[pt] = sv;
            }
            fock_hermite_sync_group_device<GroupSize>();

            if (l_out == 0) {
                if (gid == 0) u_in[0] = s_e_top_row[0];
            } else {
                for (int pt = gid; pt < n_top_out; pt += GroupSize) {
                    double su = 0.0;
                    for (int ao = 0; ao < dim_out; ++ao) {
                        const double d_ao = s_e_top_row[ao];
                        const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                        for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                            if (static_cast<int>(top_out->q_top[nz]) == pt) {
                                su = std::fma(gpu_ldg(&top_out->val[nz]), d_ao, su);
                            }
                        }
                    }
                    u_in[pt] = su;
                }
            }
            fock_hermite_sync_group_device<GroupSize>();

            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                double sum = 0.0;
                if (l_out == 0) {
                    sum = v_out[0];
                } else {
                    const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                    for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                        sum = std::fma(
                            gpu_ldg(&top_out->val[nz]),
                            v_out[static_cast<int>(top_out->q_top[nz])],
                            sum);
                    }
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    gpu_atomic_add_f64(J + mu * nbf + nu, val);
                }
            }
            for (int ai = gid; ai < dim_in; ai += GroupSize) {
                double sum = 0.0;
                const double* w_ai = s_W_top + ai * n_top_out;
                for (int pt = 0; pt < n_top_out; ++pt) {
                    sum = std::fma(w_ai[pt], u_in[pt], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    gpu_atomic_add_f64(J + kap * nbf + lam, val);
                }
            }
            fock_hermite_sync_group_device<GroupSize>();
        }

        if (K != nullptr) {
            const int k_passes = d_is_sym ? 1 : 2;
            for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                const bool trD = (kp_pass != 0);
                for (int idx = gid; idx < nK; idx += GroupSize) s_K[idx] = 0.0;
                fock_hermite_sync_group_device<GroupSize>();

                for (int pt = 0; pt < n_top_out; ++pt) {
                    for (int ao = gid; ao < dim_out; ao += GroupSize) {
                        double cv = 0.0;
                        if (l_out == 0) {
                            cv = 1.0;
                        } else {
                            const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                            for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                                if (static_cast<int>(top_out->q_top[nz]) == pt) {
                                    cv = gpu_ldg(&top_out->val[nz]);
                                    break;
                                }
                            }
                        }
                        s_e_top_row[ao] = cv;
                    }
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();

                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = s_e_top_row + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(e_a[b], t_cb[b], kv);
                            }
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(s_e_top_row[a * do2 + b], t_ca[a], kv);
                            }
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = s_e_top_row + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(e_a[b], t_db[b], kv);
                            }
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(s_e_top_row[a * do2 + b], t_da[a], kv);
                            }
                        }
                        s_K[idx] += kv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();
                }

                for (int idx = gid; idx < nK; idx += GroupSize) {
                    const double val = scale * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0;
                    std::size_t r_i = 0;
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
                    if (!trD) {
                        gpu_atomic_add_f64(K + r_o * nbf + r_i, val);
                    } else {
                        gpu_atomic_add_f64(K + r_i * nbf + r_o, val);
                    }
                }
                fock_hermite_sync_group_device<GroupSize>();
            }
        }
    }
}

template <int MaxW, int MaxR>
__global__ __launch_bounds__(128, (MaxW <= 512) ? 4 : 2)
void fock_hermite_4warp_kernel(
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    int outer_e_idx_base,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    bool outer_e_low_only,
    int inner_e_idx_base,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    bool inner_e_low_only,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_W_warp[4][MaxW];
    __shared__ double s_R_warp[4][MaxR];
    __shared__ std::uint8_t s_tuv[165][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);
    init_fock_hermite_tuv_device(l_out, l_in, *tables.hermite12, s_tuv);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 4u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 4u;
    double* s_W = s_W_warp[warp_id];
    double* s_R = s_R_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i, o2 = op_entry.j;
        const int i1 = ip_entry.i, i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1], so2 = shells[o2];
        const GpuShellData si1 = shells[i1], si2 = shells[i2];
        const int do1 = so1.dim_out, do2 = so2.dim_out, dim_out = do1 * do2;
        const int di1 = si1.dim_out, di2 = si2.dim_out, dim_in = di1 * di2;
        const int nK = (di1 + di2) * (do1 + do2);

        const GpuPairTopCsr* top_out = (l_out >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  so1.l, static_cast<GpuAxisMode>(so1.axis_mode),
                  so2.l, static_cast<GpuAxisMode>(so2.axis_mode))]
            : nullptr;
        const GpuPairTopCsr* top_in = (l_in >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  si1.l, static_cast<GpuAxisMode>(si1.axis_mode),
                  si2.l, static_cast<GpuAxisMode>(si2.axis_mode))]
            : nullptr;
        const bool use_top_out = (l_out == 0) || (top_out != nullptr && top_out->valid != 0);
        const bool use_top_in = (l_in == 0) || (top_in != nullptr && top_in->valid != 0);
        const int n_low_out = use_top_out
            ? ((l_out > 0) ? gpu_num_hermite(l_out - 1) : 0)
            : nherm_out;
        const int n_top_out = nherm_out - n_low_out;
        const int n_low_in = use_top_in
            ? ((l_in > 0) ? gpu_num_hermite(l_in - 1) : 0)
            : nherm_in;

        const int w_low_total = dim_in * n_low_out;
        const int w_top_total = dim_in * n_top_out;
        double* s_W_low = s_W;
        double* s_W_top = s_W + (MaxW - w_top_total);

        const int e_out_stride = (outer_e_low_only ? n_low_out : nherm_out) * dim_out;
        const int e_in_stride = (inner_e_low_only ? n_low_in : nherm_in) * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const double in_top_sign = ((l_in & 1) != 0) ? -1.0 : 1.0;

        const std::int64_t o_e_base =
            (n_low_out > 0 && outer_e_offsets != nullptr && outer_e_tilde != nullptr)
                ? outer_e_offsets[static_cast<int>(o_pair_idx) - outer_e_idx_base]
                : -1;
        const std::int64_t i_e_base =
            (n_low_in > 0 && inner_e_offsets != nullptr && inner_e_tilde != nullptr)
                ? inner_e_offsets[static_cast<int>(i_pair_idx) - inner_e_idx_base]
                : -1;
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        for (int idx = lane; idx < w_top_total; idx += 32) s_W_top[idx] = 0.0;
        __syncwarp(0xffffffffu);

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            const double sigma_out =
                use_top_out ? (op.pref * gpu_int_pow_small(op.half_inv, l_out)) : 1.0;
            for (int idx = lane; idx < w_low_total; idx += 32) s_W_low[idx] = 0.0;
            __syncwarp(0xffffffffu);

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op.zeta * ip.zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(L_tot, rho, pq, base_pref, rsh, tables, s_R);

                const double sigma_in =
                    use_top_in ? (in_top_sign * ip.pref * gpu_int_pow_small(ip.half_inv, l_in)) : 0.0;
                const double* g_e_in = (n_low_in > 0)
                    ? (inner_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_stride)
                    : nullptr;
                fock_hermite_stage1_dual_top_device<32>(
                    lane, dim_in, l_in, nherm_out, n_low_out, n_top_out, n_low_in,
                    use_top_in, top_in, sigma_out, sigma_in,
                    s_tuv, s_R, g_e_in, s_W_low, s_W_top);
            }

            if (n_low_out > 0) {
                const double* g_e_out =
                    outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_stride;
                fock_hermite_stage2_jk_device<32>(
                    lane, do1, do2, di1, di2, n_low_out,
                    static_cast<std::size_t>(so1.bf_offset),
                    static_cast<std::size_t>(so2.bf_offset),
                    static_cast<std::size_t>(si1.bf_offset),
                    static_cast<std::size_t>(si2.bf_offset),
                    scale, s_W_low, g_e_out, s_R, s_R, s_R + nK,
                    nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
            }
        }

        if (n_top_out > 0) {
            fock_hermite_stage2_jk_top_device<32>(
                lane, do1, do2, di1, di2, l_out, n_top_out, top_out,
                static_cast<std::size_t>(so1.bf_offset),
                static_cast<std::size_t>(so2.bf_offset),
                static_cast<std::size_t>(si1.bf_offset),
                static_cast<std::size_t>(si2.bf_offset),
                scale, s_W_top, s_W, s_R, s_R, s_R + nK,
                nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
        }
    }
}

// 128-thread block-cooperative on-chip AO-Hermite Fock kernel for large quartets
// (`1024 < w_per_q <= 4116`, `nK <= 400`, `L_tot <= 12`, e.g. `(fd|dd)`..`(ff|ff)`).
// Static shared memory: `(4116 + 455 + 800 + 13) * 8 + 495 = 43,567 B < 49,152 B`!
__global__ __launch_bounds__(128, 2) void fock_hermite_block_kernel(
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    int outer_e_idx_base,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    bool outer_e_low_only,
    int inner_e_idx_base,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    bool inner_e_low_only,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_W[4116];
    __shared__ double s_R[455];
    __shared__ double s_TK[800];  // [0..454] reused as `s_R_top` during `ii` loop; [0..399]/[400..799] as `s_T`/`s_K` in Stage 2
    __shared__ double s_G[13];
    __shared__ std::uint8_t s_tuv[165][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const auto& H12 = *tables.hermite12;
    const int L_tot = l_out + l_in;
    const int nherm_L = gpu_num_hermite(L_tot);
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);
    init_fock_hermite_tuv_device(l_out, l_in, H12, s_tuv);

    double* s_T = s_TK;
    double* s_K = s_TK + 400;
    double* s_R_top = s_TK;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i, o2 = op_entry.j;
        const int i1 = ip_entry.i, i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1], so2 = shells[o2];
        const GpuShellData si1 = shells[i1], si2 = shells[i2];
        const int do1 = so1.dim_out, do2 = so2.dim_out, dim_out = do1 * do2;
        const int di1 = si1.dim_out, di2 = si2.dim_out, dim_in = di1 * di2;

        const GpuPairTopCsr* top_out = (l_out >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  so1.l, static_cast<GpuAxisMode>(so1.axis_mode),
                  so2.l, static_cast<GpuAxisMode>(so2.axis_mode))]
            : nullptr;
        const GpuPairTopCsr* top_in = (l_in >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  si1.l, static_cast<GpuAxisMode>(si1.axis_mode),
                  si2.l, static_cast<GpuAxisMode>(si2.axis_mode))]
            : nullptr;
        const bool use_top_out = (l_out == 0) || (top_out != nullptr && top_out->valid != 0);
        const bool use_top_in = (l_in == 0) || (top_in != nullptr && top_in->valid != 0);
        const int n_low_out = use_top_out
            ? ((l_out > 0) ? gpu_num_hermite(l_out - 1) : 0)
            : nherm_out;
        const int n_top_out = nherm_out - n_low_out;
        const int n_low_in = use_top_in
            ? ((l_in > 0) ? gpu_num_hermite(l_in - 1) : 0)
            : nherm_in;

        const int w_low_total = dim_in * n_low_out;
        const int w_top_total = dim_in * n_top_out;
        double* s_W_low = s_W;
        double* s_W_top = s_W + (4116 - w_top_total);

        const int e_out_stride = (outer_e_low_only ? n_low_out : nherm_out) * dim_out;
        const int e_in_stride = (inner_e_low_only ? n_low_in : nherm_in) * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const double in_top_sign = ((l_in & 1) != 0) ? -1.0 : 1.0;

        const std::int64_t o_e_base =
            (n_low_out > 0 && outer_e_offsets != nullptr && outer_e_tilde != nullptr)
                ? outer_e_offsets[static_cast<int>(o_pair_idx) - outer_e_idx_base]
                : -1;
        const std::int64_t i_e_base =
            (n_low_in > 0 && inner_e_offsets != nullptr && inner_e_tilde != nullptr)
                ? inner_e_offsets[static_cast<int>(i_pair_idx) - inner_e_idx_base]
                : -1;
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        for (int idx = tid; idx < w_top_total; idx += 128) s_W_top[idx] = 0.0;
        __syncthreads();

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            const double sigma_out =
                use_top_out ? (op.pref * gpu_int_pow_small(op.half_inv, l_out)) : 1.0;
            for (int idx = tid; idx < w_low_total; idx += 128) s_W_low[idx] = 0.0;
            if (use_top_in) {
                for (int h = n_low_in + tid; h < nherm_L; h += 128) s_R_top[h] = 0.0;
            }
            __syncthreads();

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
                    eval_rsh_r000_compact12_device(
                        L_tot, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_tot, H12, s_G, pq, s_R);

                if (use_top_in) {
                    const double sigma_in =
                        in_top_sign * ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                    for (int h = n_low_in + tid; h < nherm_L; h += 128) {
                        s_R_top[h] = std::fma(sigma_in, s_R[h], s_R_top[h]);
                    }
                }

                if (n_low_in > 0) {
                    const double* g_e_in =
                        inner_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_stride;
                    fock_hermite_stage1_low_device<128>(
                        tid, dim_in, nherm_out, n_low_out, n_top_out, n_low_in,
                        sigma_out, s_tuv, s_R, g_e_in, s_W_low, s_W_top);
                } else {
                    __syncthreads();
                }
            }

            if (use_top_in) {
                fock_hermite_stage1_top_from_rsum_device<128>(
                    tid, dim_in, l_in, nherm_out, n_low_out, n_top_out, n_low_in,
                    top_in, sigma_out, s_tuv, s_R_top, s_W_low, s_W_top);
            }

            if (n_low_out > 0) {
                const double* g_e_out =
                    outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_stride;
                fock_hermite_stage2_jk_device<128>(
                    tid, do1, do2, di1, di2, n_low_out,
                    static_cast<std::size_t>(so1.bf_offset),
                    static_cast<std::size_t>(so2.bf_offset),
                    static_cast<std::size_t>(si1.bf_offset),
                    static_cast<std::size_t>(si2.bf_offset),
                    scale, s_W_low, g_e_out, s_R, s_T, s_K,
                    nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
            }
        }

        if (n_top_out > 0) {
            fock_hermite_stage2_jk_top_device<128>(
                tid, do1, do2, di1, di2, l_out, n_top_out, top_out,
                static_cast<std::size_t>(so1.bf_offset),
                static_cast<std::size_t>(so2.bf_offset),
                static_cast<std::size_t>(si1.bf_offset),
                static_cast<std::size_t>(si2.bf_offset),
                scale, s_W_top, s_W, s_R, s_T, s_K,
                nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
        }
    }
}


}  // namespace

void launch_fock_hermite_md(
    FockHermiteVariant variant,
    unsigned int blocks,
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    int o_e_idx_base,
    const std::int64_t* o_e_off,
    const double* o_e_val,
    bool o_e_low,
    int i_e_idx_base,
    const std::int64_t* i_e_off,
    const double* i_e_val,
    bool i_e_low,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* d_D_batch,
    const std::uint8_t* d_sym_flags,
    bool single_d_is_sym,
    double* d_J_batch,
    double* d_K_batch,
    cudaStream_t stream)
{
    if (blocks == 0) return;
    switch (variant) {
    case FockHermiteVariant::Warp4Small:
        fock_hermite_4warp_kernel<512, 172><<<blocks, 128u, 0, stream>>>(
            l_out, l_in, outer_is_bra,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            o_e_idx_base, o_e_off, o_e_val, o_e_low,
            i_e_idx_base, i_e_off, i_e_val, i_e_low,
            rsh, prescale, tables,
            nbf, ndens, d_D_batch, d_sym_flags, single_d_is_sym,
            d_J_batch, d_K_batch);
        break;
    case FockHermiteVariant::Warp4Large:
        fock_hermite_4warp_kernel<1024, 292><<<blocks, 128u, 0, stream>>>(
            l_out, l_in, outer_is_bra,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            o_e_idx_base, o_e_off, o_e_val, o_e_low,
            i_e_idx_base, i_e_off, i_e_val, i_e_low,
            rsh, prescale, tables,
            nbf, ndens, d_D_batch, d_sym_flags, single_d_is_sym,
            d_J_batch, d_K_batch);
        break;
    case FockHermiteVariant::Block:
        fock_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
            l_out, l_in, outer_is_bra,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            o_e_idx_base, o_e_off, o_e_val, o_e_low,
            i_e_idx_base, i_e_off, i_e_val, i_e_low,
            rsh, prescale, tables,
            nbf, ndens, d_D_batch, d_sym_flags, single_d_is_sym,
            d_J_batch, d_K_batch);
        break;
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
