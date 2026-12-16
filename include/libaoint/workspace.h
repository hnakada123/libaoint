// SPDX-License-Identifier: Apache-2.0
//
// Explicit per-thread reusable scratch memory (`Workspace`) shared across
// `Evaluator`, `contract_*`, `GridPotentialEngine`, and
// `ThreeCenterOverlapEngine`.

#pragma once

#include <cstddef>
#include <memory>

namespace libaoint {

namespace detail {
struct InternalAccess;
}

/// Per-thread reusable scratch memory for stateless integral and contraction
/// calls.  Create one `Workspace` per worker thread before an OpenMP /
/// thread-pool loop; `Evaluator`, `GridPotentialEngine`, and
/// `ThreeCenterOverlapEngine` are `const` and shared across all threads, and
/// all internal scratch memory is reclaimed deterministically when `Workspace`
/// is destroyed or `release()` is called.
class Workspace {
public:
    Workspace();
    explicit Workspace(std::size_t reserve_doubles);
    Workspace(const Workspace&);
    Workspace(Workspace&&) noexcept;
    Workspace& operator=(const Workspace&);
    Workspace& operator=(Workspace&&) noexcept;
    ~Workspace();

    /// Pre-allocates at least `reserve_doubles` elements in the primary scratch
    /// buffer without shrinking existing allocations.
    void reserve(std::size_t reserve_doubles);

    /// Releases all dynamically allocated internal buffers and pair caches.
    void release() noexcept;

private:
    friend struct detail::InternalAccess;
    struct Impl;
    Impl& impl();
    const Impl& impl() const;

    std::unique_ptr<Impl> impl_;
};

}  // namespace libaoint
