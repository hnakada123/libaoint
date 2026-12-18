// SPDX-License-Identifier: Apache-2.0
//
// Pure ISO C++17 leaf header defining mathematical constants, combinatorics,
// axis-convention enums, and POD table layouts shared identically across the
// CPU integral engine (`libaoint::engine`), the host bridge, and CUDA device
// translation units (`libaoint::gpu`).
//
// Kept strictly free of C++20 constructs (`<span>`, `concepts`) and CPU SIMD
// headers (`<immintrin.h>`, `<arm_neon.h>`) so `nvcc`, Clang CUDA, and C++17
// TUs can include it directly without binary-mirror redefinitions or UB casts.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA__)
#define LIBAOINT_HOST_DEVICE __host__ __device__
#define LIBAOINT_FORCEINLINE __forceinline__
#else
#define LIBAOINT_HOST_DEVICE
#define LIBAOINT_FORCEINLINE inline
#endif

namespace libaoint::engine {

// ---------------------------------------------------------------------------
// Fundamental mathematical & table constants
// ---------------------------------------------------------------------------
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kSqrtPi = 1.772453850905516027298167483341145182798;
inline constexpr double kTwoPi52 = 34.98683665524973;  // 2 * pi^2.5

inline constexpr int kEngineMaxL = 6;
inline constexpr int kGeneralMaxL = 8;
inline constexpr int kMaxHermiteOrder24 = 24;

inline constexpr int kBoysOrder = 7;
inline constexpr int kBoysMaxM = 15;
inline constexpr double kBoysDelta = 0.125;
inline constexpr double kBoysInvDelta = 8.0;
inline constexpr double kBoysTMax = 40.0;
inline constexpr double kBoysExactMidRangeTMax = 72.0;
inline constexpr int kBoysNGrid = 320;

inline constexpr double kErfcxMaxX = 8.0;
inline constexpr double kErfcxInvStep = 16.0;
inline constexpr int kErfcxNGrid = 128;
inline constexpr int kErfcxGridOrder = 7;
inline constexpr int kErfcxAsympOrder = 8;

inline constexpr int kRysNMax = 13;
inline constexpr int kRysMSub = 154;
inline constexpr int kRysOffRow = kRysMSub + 1;

// ---------------------------------------------------------------------------
// Combinatorial & indexing helpers (host + device constexpr)
// ---------------------------------------------------------------------------
LIBAOINT_HOST_DEVICE constexpr int ncart(int l) noexcept
{
    return (l + 1) * (l + 2) / 2;
}

LIBAOINT_HOST_DEVICE constexpr int num_tetrahedral_hermite(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

LIBAOINT_HOST_DEVICE constexpr int cca_index(int l, int lx, int ly) noexcept
{
    const int rem = l - lx;
    return rem * (rem + 1) / 2 + (rem - ly);
}

LIBAOINT_HOST_DEVICE constexpr int cca_cartesian_index(int l, int lx, int lz) noexcept
{
    const int r = l - lx;
    return (r * (r + 1)) / 2 + lz;
}

LIBAOINT_HOST_DEVICE constexpr int tri_index(int n, int p, int q) noexcept
{
    return p * n - p * (p - 1) / 2 + (q - p);
}

LIBAOINT_HOST_DEVICE constexpr int odd_double_factorial(int n) noexcept
{
    int result = 1;
    for (int k = 2 * n - 1; k > 1; k -= 2) {
        result *= k;
    }
    return result;
}

LIBAOINT_HOST_DEVICE constexpr double odd_double_factorial_d(int n) noexcept
{
    double result = 1.0;
    for (int k = 2 * n - 1; k > 1; k -= 2) {
        result *= static_cast<double>(k);
    }
    return result;
}

LIBAOINT_HOST_DEVICE constexpr int standard_to_gaussian_row(int l, int row) noexcept
{
    const int m = row - l;
    return m == 0 ? 0 : (m > 0 ? 2 * m - 1 : -2 * m);
}

struct CcaComponent {
    std::uint8_t lx;
    std::uint8_t ly;
    std::uint8_t lz;
};

namespace detail_cca {

inline constexpr int kMaxCcaL = 8;
inline constexpr int kTotalCcaComponents = 165;  // sum_{l=0..8} (l+1)(l+2)/2

struct CcaTableData {
    std::array<CcaComponent, kTotalCcaComponents> comps{};
    std::array<int, kMaxCcaL + 2> offsets{};
};

inline constexpr CcaTableData kCcaTable = []() constexpr {
    CcaTableData t{};
    int pos = 0;
    for (int l = 0; l <= kMaxCcaL; ++l) {
        t.offsets[static_cast<std::size_t>(l)] = pos;
        for (int lx = l; lx >= 0; --lx) {
            for (int ly = l - lx; ly >= 0; --ly) {
                t.comps[static_cast<std::size_t>(pos++)] = {
                    static_cast<std::uint8_t>(lx),
                    static_cast<std::uint8_t>(ly),
                    static_cast<std::uint8_t>(l - lx - ly),
                };
            }
        }
    }
    t.offsets[static_cast<std::size_t>(kMaxCcaL + 1)] = pos;
    return t;
}();

}  // namespace detail_cca

LIBAOINT_HOST_DEVICE constexpr CcaComponent cca_component(int l, int idx) noexcept
{
#if defined(__CUDA_ARCH__)
    int pos = 0;
    for (int lx = l; lx >= 0; --lx) {
        const int rem = l - lx;
        const int row_len = rem + 1;
        if (idx < pos + row_len) {
            const int off = idx - pos;
            const int ly = rem - off;
            return {
                static_cast<std::uint8_t>(lx),
                static_cast<std::uint8_t>(ly),
                static_cast<std::uint8_t>(l - lx - ly),
            };
        }
        pos += row_len;
    }
    return {0, 0, 0};
#else
    return detail_cca::kCcaTable.comps[static_cast<std::size_t>(
        detail_cca::kCcaTable.offsets[static_cast<std::size_t>(l)] + idx)];
#endif
}

// ---------------------------------------------------------------------------
// Per-shell output basis convention (shared by CPU engine and GPU kernels)
// ---------------------------------------------------------------------------
enum class ShellAxisMode : std::uint8_t {
    uniform_cartesian = 0,  // internal per-component normalized Cartesian: ncart(l)
    xl_cartesian = 1,       // libint2 x^l-normalized Cartesian: ncart(l)
    pure_standard = 2,      // solid harmonics, m = -l .. +l: 2*l + 1
    pure_gaussian = 3,      // solid harmonics, m = 0, +1, -1, ...: 2*l + 1
};

LIBAOINT_HOST_DEVICE constexpr int axis_output_dim(int l, ShellAxisMode mode) noexcept
{
    if (l <= 0) return 1;
    if (mode == ShellAxisMode::pure_standard || mode == ShellAxisMode::pure_gaussian) {
        return 2 * l + 1;
    }
    return ncart(l);
}

LIBAOINT_HOST_DEVICE constexpr bool is_xl_axis_identity(int l, ShellAxisMode mode) noexcept
{
    return l <= 0 || mode == ShellAxisMode::xl_cartesian ||
           (l == 1 && mode == ShellAxisMode::uniform_cartesian);
}

LIBAOINT_HOST_DEVICE constexpr bool is_uniform_axis_identity(int l, ShellAxisMode mode) noexcept
{
    return l <= 0 || mode == ShellAxisMode::uniform_cartesian ||
           (l == 1 && mode == ShellAxisMode::xl_cartesian);
}

// ---------------------------------------------------------------------------
// General isotropic two-body kernel term & RSH attenuation parameters
// ---------------------------------------------------------------------------
enum class KernelKind {
    coulomb,           // 1 / r
    erf_coulomb,       // erf(omega r) / r
    gaussian,          // exp(-gamma r^2)
    gaussian_coulomb,  // exp(-gamma r^2) / r
    r2_gaussian,       // r^2 exp(-gamma r^2)
    delta,             // delta(r), the three-dimensional delta function
    r12,               // r
    yukawa,            // exp(-zeta r) / r
    slater,            // exp(-zeta r)
};

struct KernelTerm {
    KernelKind kind = KernelKind::coulomb;
    double coef = 1.0;
    double param = 0.0;
};

LIBAOINT_HOST_DEVICE inline void normalize_kernel_term(
    KernelKind& kind, double& coef, double& param) noexcept
{
    if (kind == KernelKind::erf_coulomb) {
        if (param < 0.0) {
            param = -param;
            coef = -coef;
        }
        if (!std::isnan(param) && !std::isfinite(param * param)) {
            kind = KernelKind::coulomb;
            param = 0.0;
        }
    } else if (kind == KernelKind::yukawa && 0.25 * param * param == 0.0) {
        kind = KernelKind::coulomb;
        param = 0.0;
    } else if (kind == KernelKind::slater && 0.25 * param * param == 0.0) {
        kind = KernelKind::gaussian;
        param = 0.0;
    }
}

LIBAOINT_HOST_DEVICE inline double normalize_rsh_scales(
    double& full_scale, double& erf_scale, double& omega) noexcept
{
    if (omega < 0.0) {
        omega = -omega;
        erf_scale = -erf_scale;
    }
    if (omega == 0.0) erf_scale = 0.0;
    const double omega2 = omega * omega;
    if (!std::isfinite(omega2)) {
        full_scale += erf_scale;
        erf_scale = 0.0;
        omega = 0.0;
        return 0.0;
    }
    if (erf_scale == 0.0) {
        omega = 0.0;
        return 0.0;
    }
    return omega2;
}

struct RshParams {
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    bool has_full = true;
    bool has_lr = false;

    LIBAOINT_HOST_DEVICE static RshParams from_scales(
        double full_s, double erf_s, double omega) noexcept
    {
        const double w2 = normalize_rsh_scales(full_s, erf_s, omega);
        RshParams op{};
        op.full_scale = full_s;
        op.erf_scale = erf_s;
        op.omega2 = w2;
        op.has_full = (op.full_scale != 0.0);
        op.has_lr = (op.erf_scale != 0.0 && op.omega2 > 0.0);
        return op;
    }

    LIBAOINT_HOST_DEVICE bool is_zero() const noexcept
    {
        return !has_full && !has_lr;
    }
};

// ---------------------------------------------------------------------------
// POD Transformation, Hermite, Spherical-Multipole, and Quadrature Tables
// ---------------------------------------------------------------------------
struct PureCsrMatrix {
    static constexpr int kMaxNnz = 256;
    int dim_in = 1;
    int dim_out = 1;
    int g_stride = 4;
    int nnz = 0;
    std::array<int, 2 * kGeneralMaxL + 3> row_ptr{};
    std::array<int, kMaxNnz> cols{};
    std::array<double, kMaxNnz> vals{};
    // Pre-transposed 32-byte-aligned dense matrix [dim_in x g_stride].
    alignas(32) std::array<double, ((kGeneralMaxL + 1) * (kGeneralMaxL + 2) / 2) *
                                       (((2 * kGeneralMaxL + 1) + 3) & ~3)>
        mat_T{};

    LIBAOINT_HOST_DEVICE constexpr double at(int row, int col) const noexcept
    {
        return mat_T[static_cast<std::size_t>(col * g_stride + row)];
    }
};

struct FusedTransformTables {
    static constexpr int kMaxL = kGeneralMaxL;
    static constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;  // 45 for l=8
    static constexpr int kMaxCartPadded = (kMaxCart + 3) & ~3;      // 48 for l=8

    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_idx{};
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_axis{};
    std::array<std::array<std::array<int, 3>, kMaxCart>, kMaxL + 1> shift_col{};

    std::array<PureCsrMatrix, kMaxL + 1> csr_std{};
    std::array<PureCsrMatrix, kMaxL + 1> csr_gauss{};
    std::array<PureCsrMatrix, kMaxL + 1> csr_std_over_corr{};
    std::array<PureCsrMatrix, kMaxL + 1> csr_gauss_over_corr{};
    std::array<std::array<double, kMaxCart>, kMaxL + 1> corr{};
    std::array<std::array<double, kMaxCart>, kMaxL + 1> inv_corr{};
};

const FusedTransformTables& fused_transform_tables();

template <int MaxOrder, bool WithShifts = false>
struct TetrahedralHermiteTables {
    static constexpr int kMaxOrder = MaxOrder;
    static constexpr int kMaxTerms = num_tetrahedral_hermite(MaxOrder);
    static constexpr int kStepT = (MaxOrder + 1) * (MaxOrder + 1);

    std::array<short, kMaxTerms> lower1{};
    std::array<short, kMaxTerms> lower2{};
    std::array<unsigned char, kMaxTerms> axis{};
    std::array<double, kMaxTerms> coef{};
    short index[MaxOrder + 1][MaxOrder + 1][MaxOrder + 1]{};
    short shift1[WithShifts ? 3 : 1][WithShifts ? kMaxTerms : 1]{};
    short shift2[WithShifts ? 6 : 1][WithShifts ? kMaxTerms : 1]{};
};

template <int MaxOrder, bool WithShifts = false>
const TetrahedralHermiteTables<MaxOrder, WithShifts>& tetrahedral_hermite_tables()
{
    static const TetrahedralHermiteTables<MaxOrder, WithShifts> tables = [] {
        TetrahedralHermiteTables<MaxOrder, WithShifts> h{};
        int pos = 0;
        for (int order = 0; order <= MaxOrder; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    h.index[t][u][order - t - u] = static_cast<short>(pos++);
                }
            }
        }
        if constexpr (WithShifts) {
            for (int order = 0; order < MaxOrder; ++order) {
                for (int t = order; t >= 0; --t) {
                    for (int u = order - t; u >= 0; --u) {
                        const int v = order - t - u;
                        const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                        h.shift1[0][p] = h.index[t + 1][u][v];
                        h.shift1[1][p] = h.index[t][u + 1][v];
                        h.shift1[2][p] = h.index[t][u][v + 1];
                        if (order + 2 <= MaxOrder) {
                            h.shift2[0][p] = h.index[t + 2][u][v];
                            h.shift2[1][p] = h.index[t + 1][u + 1][v];
                            h.shift2[2][p] = h.index[t + 1][u][v + 1];
                            h.shift2[3][p] = h.index[t][u + 2][v];
                            h.shift2[4][p] = h.index[t][u + 1][v + 1];
                            h.shift2[5][p] = h.index[t][u][v + 2];
                        }
                    }
                }
            }
        }
        for (int order = 1; order <= MaxOrder; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    const int v = order - t - u;
                    const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                    int ax = 2;
                    int power = v;
                    int low[3] = {t, u, v};
                    if (t > 0) {
                        ax = 0;
                        power = t;
                    } else if (u > 0) {
                        ax = 1;
                        power = u;
                    }
                    low[ax] -= 1;
                    h.axis[p] = static_cast<unsigned char>(ax);
                    h.lower1[p] = h.index[low[0]][low[1]][low[2]];
                    h.coef[p] = static_cast<double>(power - 1);
                    if (power > 1) {
                        low[ax] -= 1;
                        h.lower2[p] = h.index[low[0]][low[1]][low[2]];
                    } else {
                        h.lower2[p] = 0;
                    }
                }
            }
        }
        return h;
    }();
    return tables;
}

// Real spherical multipole projection CSR table up to hexadecapole order 4
// (25 Racah-normalized spherical operators from 35 Cartesian moments;
// Perez-Jorda & Yang, 1996).
struct SpheMultipoleCsr {
    std::array<int, 26> row_ptr{};
    std::array<int, 128> moment{};
    std::array<double, 128> coef{};
};

const SpheMultipoleCsr& spherical_multipole_csr();

// Gauss-Legendre quadrature nodes and weights mapped to [0, 1].
template <int N>
struct GaussLegendreRule {
    alignas(32) double x[N]{};
    alignas(32) double w[N]{};
};

template <int N>
inline const GaussLegendreRule<N>& gauss_legendre_rule()
{
    static const GaussLegendreRule<N> rule = [] {
        GaussLegendreRule<N> g{};
        const long double pi = 3.141592653589793238462643383279502884L;
        for (int i = 0; i < N; ++i) {
            long double z = std::cos(pi * (i + 0.75L) / (N + 0.5L));
            long double dp = 0;
            for (int it = 0; it < 100; ++it) {
                long double p0 = 1, p1 = z;
                for (int k = 2; k <= N; ++k) {
                    const long double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = N * (z * p1 - p0) / (z * z - 1);
                const long double dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-19L) break;
            }
            g.x[i] = static_cast<double>(0.5L * (1 + z));
            g.w[i] = static_cast<double>(1 / ((1 - z * z) * dp * dp));
        }
        return g;
    }();
    return rule;
}

}  // namespace libaoint::engine
