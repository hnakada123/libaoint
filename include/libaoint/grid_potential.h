// SPDX-License-Identifier: Apache-2.0
//
// libaoint extension: arbitrary-grid electrostatic potential integral engine
// (int1e_grids equivalent).
//
// Computes <s1| v(|r - R_g|) |s2> (positive unit test charge) and optional
// geometrical derivatives of order 1 or 2 for an arbitrary batch of grid
// points R_g, reusing the shell-pair Hermite expansion across all grid points
// with 4-lane SIMD batching.

#pragma once

#include "libaoint/config.h"
#include "libaoint/initialize.h"
#include "libaoint/shell.h"

#include <array>
#include <cstddef>
#include <vector>

namespace libaoint {

class GridPotentialEngine {
public:
    /// @param max_l        largest shell angular momentum (<= max_am(deriv_order))
    /// @param deriv_order  geometrical derivative order: 0, 1 or 2
    explicit GridPotentialEngine(int max_l, int deriv_order = 0);

    /// Bare Coulomb kernel v(r) = 1 / r (default).
    GridPotentialEngine& set_coulomb();
    /// Long-range kernel v(r) = erf(omega r) / r.
    GridPotentialEngine& set_erf(double omega);
    /// Short-range kernel v(r) = erfc(omega r) / r.
    GridPotentialEngine& set_erfc(double omega);
    /// General range-separated kernel v(r) = (lambda erf(omega r) + sigma erfc(omega r)) / r.
    GridPotentialEngine& set_erfx(double omega, double lambda, double sigma);
    /// Direct linear combination v(r) = full_scale / r + erf_scale * erf(omega r) / r.
    GridPotentialEngine& set_attenuation(double full_scale, double erf_scale, double omega);

    GridPotentialEngine& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const
    {
        return cartesian_normalization_;
    }
    SHGShellOrdering solid_harmonics_ordering() const { return solid_harmonics_ordering_; }

    GridPotentialEngine& prescale_by(double sc);
    double prescaled_by() const { return prescale_; }

    GridPotentialEngine& set_max_l(std::size_t L);
    std::size_t max_l() const { return static_cast<std::size_t>(max_l_); }
    int deriv_order() const { return deriv_order_; }

    /// Number of derivative sets per grid point:
    ///   deriv_order == 0 -> 1
    ///   deriv_order == 1 -> 9  (A_x..A_z, B_x..B_z, G_x..G_z)
    ///   deriv_order == 2 -> 45 (upper triangle over the 9 coordinates A_x..G_z)
    std::size_t nderiv_sets() const;

    /// Evaluates integrals directly into caller-provided `out` of size at least
    /// `nderiv_sets() * ngrids * s1.size() * s2.size()`.
    ///
    /// Row-major layout:
    ///   out[(d * ngrids + g) * (s1.size() * s2.size()) + i * s2.size() + j]
    /// where d in [0, nderiv_sets()), g in [0, ngrids), i in [0, s1.size()),
    /// j in [0, s2.size()).
    void compute(const Shell& s1, const Shell& s2,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out) const;

    void compute(const Shell& s1, const Shell& s2,
                 const std::vector<std::array<double, 3>>& grids,
                 double* out) const
    {
        compute(s1, s2, grids.data(), grids.size(), out);
    }

    /// Convenience overload returning an engine-owned buffer (valid until the
    /// next call to this overload or destruction of the engine).
    const std::vector<double>& compute(const Shell& s1, const Shell& s2,
                                       const std::array<double, 3>* grids,
                                       std::size_t ngrids);

    const std::vector<double>& compute(const Shell& s1, const Shell& s2,
                                       const std::vector<std::array<double, 3>>& grids)
    {
        return compute(s1, s2, grids.data(), grids.size());
    }

private:
    int max_l_ = 0;
    int deriv_order_ = 0;
    double full_scale_ = 1.0;
    double erf_scale_ = 0.0;
    double omega_ = 0.0;
    double prescale_ = 1.0;
    CartesianShellNormalization cartesian_normalization_ = CartesianShellNormalization::standard;
    SHGShellOrdering solid_harmonics_ordering_ = SHGShellOrdering_Standard;
    std::vector<double> storage_;
};

}  // namespace libaoint
