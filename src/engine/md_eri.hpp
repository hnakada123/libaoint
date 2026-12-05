// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <string>
#include <vector>

namespace gtoint::engine::md_eri {

constexpr int kMaxAngularMomentum = 6;          // up to i
constexpr int kMaxCartesian = 28;               // i shell size
// Shells the general path (md_general) and the derivative shifts accept:
// the optimized kernels and their tables stop at kMaxAngularMomentum.
constexpr int kMaxShellL = 8;
constexpr int kMaxShellCartesian = 45;
constexpr int kMaxPairT = 2 * kMaxAngularMomentum;
constexpr int kMaxESize =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) * (kMaxPairT + 1);

struct AngularIndex {
    int lx;
    int ly;
    int lz;
};

struct Primitive {
    double exponent = 0.0;
    double coefficient = 0.0;
};

struct Shell {
    int l = 0;
    std::array<double, 3> center{0.0, 0.0, 0.0};
    std::vector<Primitive> primitives;
    bool is_sp = false;
    std::vector<Primitive> sp_s_primitives;
    std::vector<Primitive> sp_p_primitives;
    int sp_s_shell_index = -1;
    int sp_p_shell_index = -1;
};

enum class ExecutionPath {
    Scalar,
    Simd
};

enum class NormalizationConvention {
    Cartesian,
    ShellCommon,
    Unnormalized
};

enum class CoordinateRotation {
    Auto,
    None,
    PopleHehre
};

enum class BasisType {
    Cartesian,
    Spherical
};

struct Result {
    int na = 0;
    int nb = 0;
    int nc = 0;
    int nd = 0;
    std::vector<double> values;
};

struct ComputeOptions {
    ExecutionPath path = ExecutionPath::Simd;
    NormalizationConvention normalization = NormalizationConvention::Cartesian;
    CoordinateRotation rotation = CoordinateRotation::Auto;
    BasisType basis = BasisType::Cartesian;
};

int num_cartesian(int l);
int num_spherical(int l);
const std::vector<AngularIndex>& cartesian_components(int l);
int e_index(int i, int j, int t, int jmax, int tmax);

// Build the dense Cart→SH transformation matrix T for angular momentum l.
// T has dimensions [n_sph × n_cart] stored row-major: T[ish * n_cart + icart].
// The caller must provide a buffer of at least num_spherical(l) * num_cartesian(l)
// doubles. The matrix is designed so that:
//   SH-ERI[m] = Σ_cart T[m, cart] * C-ERI_cart[cart]
// where C-ERI_cart uses the Cartesian normalization convention.
void build_cart2sph_matrix(int l, double* T);

double primitive_cartesian_normalization(
    double exponent,
    const AngularIndex& component);

double shell_common_normalization(double exponent, int l);

std::string format_component_order(int l);

}  // namespace gtoint::engine::md_eri
