// SPDX-License-Identifier: Apache-2.0
//
// libaoint extension: arbitrary-grid electrostatic potential integral engine
// (int1e_grids equivalent).
//
// Computes <s1| v(|r - R_g|) |s2> (positive unit test charge) and optional
// geometrical derivatives of order 1 or 2 for an arbitrary batch of grid
// points R_g, reusing the shell-pair Hermite expansion across all grid points
// with 4/8-lane SIMD batching.

#pragma once

#include "libaoint/config.h"
#include "libaoint/initialize.h"
#include "libaoint/shell.h"
#include "libaoint/span.h"
#include "libaoint/workspace.h"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace libaoint {

class BasisContext;

namespace detail {
struct InternalAccess;
}

class GridPotentialEngine {
public:
    /// @param max_l        largest shell angular momentum (<= max_am(deriv_order))
    /// @param deriv_order  geometrical derivative order: 0, 1 or 2
    explicit GridPotentialEngine(int max_l, int deriv_order = 0);

    GridPotentialEngine(const GridPotentialEngine&);
    GridPotentialEngine(GridPotentialEngine&&) noexcept;
    GridPotentialEngine& operator=(const GridPotentialEngine&);
    GridPotentialEngine& operator=(GridPotentialEngine&&) noexcept;
    ~GridPotentialEngine();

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

    double full_scale() const noexcept;
    double erf_scale() const noexcept;
    double omega() const noexcept;

    GridPotentialEngine& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const noexcept;

    GridPotentialEngine& set(SHGShellOrdering sho);
    SHGShellOrdering solid_harmonics_ordering() const noexcept;

    GridPotentialEngine& prescale_by(double sc);
    double prescaled_by() const noexcept;

    GridPotentialEngine& set_max_l(std::size_t L);
    std::size_t max_l() const noexcept;
    int deriv_order() const noexcept;

    /// Number of derivative sets per grid point:
    ///   deriv_order == 0 -> 1
    ///   deriv_order == 1 -> 9  (A_x..A_z, B_x..B_z, G_x..G_z)
    ///   deriv_order == 2 -> 45 (upper triangle over the 9 coordinates A_x..G_z)
    std::size_t nderiv_sets() const;

    /// Evaluates integrals directly into caller-provided `out` of size at least
    /// `nderiv_sets() * ngrids * s1.size() * s2.size()`.
    void compute(const Shell& s1, const Shell& s2,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out) const;

    void compute(const Shell& s1, const Shell& s2,
                 const std::vector<std::array<double, 3>>& grids,
                 double* out) const
    {
        compute(s1, s2, grids.data(), grids.size(), out);
    }

    void compute(const Shell& s1, const Shell& s2,
                 Span<const std::array<double, 3>> grids,
                 double* out) const
    {
        compute(s1, s2, grids.data(), grids.size(), out);
    }

    /// Evaluates integrals using explicit per-thread `Workspace` scratch
    /// (reclaimed deterministically when `ws` is destroyed).
    void compute(const Shell& s1, const Shell& s2,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out, Workspace& ws) const;

    void compute(const Shell& s1, const Shell& s2,
                 const std::vector<std::array<double, 3>>& grids,
                 double* out, Workspace& ws) const
    {
        compute(s1, s2, grids.data(), grids.size(), out, ws);
    }

    void compute(const Shell& s1, const Shell& s2,
                 Span<const std::array<double, 3>> grids,
                 double* out, Workspace& ws) const
    {
        compute(s1, s2, grids.data(), grids.size(), out, ws);
    }

    /// Fast index-based overloads operating directly on pre-validated
    /// `BasisContext` shells (with optional explicit `Workspace` scratch).
    void compute(const BasisContext& ctx, int i, int j,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out) const;

    void compute(const BasisContext& ctx, int i, int j,
                 Span<const std::array<double, 3>> grids,
                 double* out) const
    {
        compute(ctx, i, j, grids.data(), grids.size(), out);
    }

    void compute(const BasisContext& ctx, int i, int j,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out, Workspace& ws) const;

    void compute(const BasisContext& ctx, int i, int j,
                 Span<const std::array<double, 3>> grids,
                 double* out, Workspace& ws) const
    {
        compute(ctx, i, j, grids.data(), grids.size(), out, ws);
    }

    void compute(const BasisContext& bra_ctx, int i,
                 const BasisContext& ket_ctx, int j,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out) const;

    void compute(const BasisContext& bra_ctx, int i,
                 const BasisContext& ket_ctx, int j,
                 Span<const std::array<double, 3>> grids,
                 double* out) const
    {
        compute(bra_ctx, i, ket_ctx, j, grids.data(), grids.size(), out);
    }

    void compute(const BasisContext& bra_ctx, int i,
                 const BasisContext& ket_ctx, int j,
                 const std::array<double, 3>* grids, std::size_t ngrids,
                 double* out, Workspace& ws) const;

    void compute(const BasisContext& bra_ctx, int i,
                 const BasisContext& ket_ctx, int j,
                 Span<const std::array<double, 3>> grids,
                 double* out, Workspace& ws) const
    {
        compute(bra_ctx, i, ket_ctx, j, grids.data(), grids.size(), out, ws);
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

    const std::vector<double>& compute(const Shell& s1, const Shell& s2,
                                       Span<const std::array<double, 3>> grids)
    {
        return compute(s1, s2, grids.data(), grids.size());
    }

private:
    friend struct detail::InternalAccess;
    struct Impl;
    Impl& impl();
    const Impl& impl() const;

    std::unique_ptr<Impl> impl_;
};

}  // namespace libaoint
