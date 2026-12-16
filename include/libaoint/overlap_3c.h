// SPDX-License-Identifier: Apache-2.0
//
// libaoint extension: 3-center 1-electron overlap integral engine
// (int3c1e equivalent).
//
// Computes <s1 s2 s3> = integral phi_1(r) phi_2(r) phi_3(r) d^3r and optional
// 1st and 2nd geometrical derivatives with respect to (A, B, C).

#pragma once

#include "libaoint/config.h"
#include "libaoint/initialize.h"
#include "libaoint/shell.h"
#include "libaoint/workspace.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace libaoint {

class BasisContext;

namespace detail {
struct InternalAccess;
}

class ThreeCenterOverlapEngine {
public:
    /// @param max_l        largest shell angular momentum (<= max_am_fitting(deriv_order):
    ///                     7 for d0, 6 for d1, 5 for d2)
    /// @param deriv_order  geometrical derivative order: 0, 1 or 2
    explicit ThreeCenterOverlapEngine(int max_l, int deriv_order = 0);

    ThreeCenterOverlapEngine(const ThreeCenterOverlapEngine&);
    ThreeCenterOverlapEngine(ThreeCenterOverlapEngine&&) noexcept;
    ThreeCenterOverlapEngine& operator=(const ThreeCenterOverlapEngine&);
    ThreeCenterOverlapEngine& operator=(ThreeCenterOverlapEngine&&) noexcept;
    ~ThreeCenterOverlapEngine();

    ThreeCenterOverlapEngine& set(CartesianShellNormalization norm);
    CartesianShellNormalization cartesian_shell_normalization() const noexcept;

    ThreeCenterOverlapEngine& set(SHGShellOrdering sho);
    SHGShellOrdering solid_harmonics_ordering() const noexcept;

    ThreeCenterOverlapEngine& prescale_by(double sc);
    double prescaled_by() const noexcept;

    ThreeCenterOverlapEngine& set_max_l(std::size_t L);
    std::size_t max_l() const noexcept;
    int deriv_order() const noexcept;

    /// Number of derivative shell sets:
    ///   deriv_order == 0 -> 1
    ///   deriv_order == 1 -> 9  (A_x..A_z, B_x..B_z, C_x..C_z)
    ///   deriv_order == 2 -> 45 (upper triangle over the 9 coordinates A_x..C_z)
    std::size_t nderiv_sets() const;

    /// Evaluates integrals directly into caller-provided `out` of size at least
    /// `nderiv_sets() * s1.size() * s2.size() * s3.size()`.
    void compute(const Shell& s1, const Shell& s2, const Shell& s3, double* out) const;
    void compute(const Shell& s1, const Shell& s2, const Shell& s3,
                 double* out, Workspace& ws) const;

    /// Fast index-based overloads operating directly on pre-validated
    /// `BasisContext` shells without per-call `Shell` validation or copying.
    void compute(const BasisContext& ctx, int i, int j, int k, double* out) const;
    void compute(const BasisContext& ctx, int i, int j, int k,
                 double* out, Workspace& ws) const;
    void compute(const BasisContext& ctx1, int i,
                 const BasisContext& ctx2, int j,
                 const BasisContext& ctx3, int k,
                 double* out) const;
    void compute(const BasisContext& ctx1, int i,
                 const BasisContext& ctx2, int j,
                 const BasisContext& ctx3, int k,
                 double* out, Workspace& ws) const;

    /// Convenience overload returning an engine-owned vector of shell-set
    /// pointers (matching libaoint::Engine::compute() semantics).
    const std::vector<const double*>& compute(const Shell& s1, const Shell& s2, const Shell& s3);

    const std::vector<const double*>& results() const;

private:
    friend struct detail::InternalAccess;
    struct Impl;
    Impl& impl();
    const Impl& impl() const;

    std::unique_ptr<Impl> impl_;
};

}  // namespace libaoint
