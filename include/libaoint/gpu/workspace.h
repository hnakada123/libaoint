// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU execution workspace (`libaoint::gpu::Workspace`), device capability
// queries, and fallback policy types.
//
// Public headers in `<libaoint/gpu/...>` are strictly ISO C++17 compliant and
// intentionally free of `<cuda_runtime.h>` so downstream C++ translation units
// compile with any standard host C++ compiler.

#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace libaoint::gpu {

namespace detail {
struct GpuInternalAccess;
}

/// Controls behaviour when a GPU driver entry point receives an operator or
/// configuration that has no native GPU kernel implementation yet.
enum class FallbackPolicy : std::uint8_t {
    /// Throw `libaoint::gpu::unsupported_operation` (default).
    error = 0,
    /// Automatically delegate the call to the CPU `libaoint` implementation.
    cpu_fallback = 1,
};

/// Thrown when a GPU entry point is invoked with an operator, braket, or
/// derivative order not supported on the GPU and `FallbackPolicy::error` is active.
class unsupported_operation : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

/// Returns true if at least one usable CUDA GPU device is available at runtime.
bool is_available() noexcept;

/// Returns the number of CUDA GPU devices visible to the current process (`0` if none).
int device_count() noexcept;

/// Per-stream / per-thread reusable GPU workspace holding a CUDA stream,
/// device-resident math tables, cached `BasisContext` SoA / Schwarz pair buckets,
/// and grow-only device scratch buffers.
///
/// Not thread-safe for concurrent calls sharing the same `gpu::Workspace`
/// instance; create one `gpu::Workspace` per host worker thread or stream.
class Workspace {
public:
    explicit Workspace(int device_id = 0,
                       FallbackPolicy policy = FallbackPolicy::error);

    /// Creates a `Workspace` bound to a caller-owned `cudaStream_t` (passed as
    /// `void*` so `<cuda_runtime.h>` is not required in host C++ headers).
    /// The caller retains ownership of `cuda_stream`, which must belong to
    /// `device_id` and outlive this `Workspace`.
    static Workspace from_cuda_stream(
        int device_id,
        void* cuda_stream,
        FallbackPolicy policy = FallbackPolicy::error);

    Workspace(Workspace&&) noexcept;
    Workspace& operator=(Workspace&&) noexcept;
    ~Workspace();

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    int device_id() const noexcept;
    void* cuda_stream() const noexcept;

    Workspace& set_fallback_policy(FallbackPolicy policy) noexcept;
    FallbackPolicy fallback_policy() const noexcept;

    /// Blocks the calling host thread until all work queued on this workspace's
    /// CUDA stream has completed.
    void synchronize();

    /// Synchronizes the stream (ignoring errors during teardown) and frees all
    /// dynamically allocated device scratch buffers and cached basis data.
    void release() noexcept;

private:
    friend struct detail::GpuInternalAccess;
    struct Impl;
    Impl& impl();
    const Impl& impl() const;

    explicit Workspace(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};

}  // namespace libaoint::gpu
