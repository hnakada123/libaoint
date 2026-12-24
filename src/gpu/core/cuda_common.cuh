// SPDX-License-Identifier: Apache-2.0
//
// Low-level CUDA device / runtime abstraction layer for `libaoint_gpu`:
//   - Thin CUDA / host-emulation qualifiers (`LIBAOINT_GPU_DEVICE`, etc.)
//   - Read-only cache loads (`gpu_ldg`) and warp reductions (`warp_reduce_sum_f64`)
//   - Architecture-portable FP64 `gpu_atomic_add_f64` (native `atomicAdd` on
//     `sm_60+`, `atomicCAS` fallback on older targets)
//   - RAII CUDA device restoration guard (`ScopedCudaDevice`)
//   - Stream-ordered / pool-aware grow-only `DeviceBuffer<T>`
//   - Segmented 256-byte-aligned O(1) bump `GpuScratchArena` & `GpuScratchScope`
//     (nested-scope safe: outer pointers are never invalidated by inner growth).

#pragma once

#if defined(__CUDACC__) || defined(__CUDA__) || defined(LIBAOINT_USE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__CUDA__)
#define LIBAOINT_GPU_HOST_DEVICE __host__ __device__
#define LIBAOINT_GPU_DEVICE __device__
#define LIBAOINT_GPU_GLOBAL __global__
#define LIBAOINT_GPU_FORCEINLINE __forceinline__
#else
#define LIBAOINT_GPU_HOST_DEVICE
#define LIBAOINT_GPU_DEVICE
#define LIBAOINT_GPU_GLOBAL
#define LIBAOINT_GPU_FORCEINLINE inline
#endif

#if defined(__NVCC__) || defined(__CUDA_ARCH__)
#define LIBAOINT_GPU_NOINLINE __noinline__
#else
#define LIBAOINT_GPU_NOINLINE
#endif

namespace libaoint::gpu::detail {

template <typename T>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE T gpu_ldg(const T* ptr) noexcept
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double gpu_rsqrt(double x) noexcept
{
#if defined(__CUDA_ARCH__)
    return ::rsqrt(x);
#else
    return 1.0 / std::sqrt(x);
#endif
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void gpu_atomic_add_f64(
    double* address, double val) noexcept
{
    if (val == 0.0) return;
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 600
    atomicAdd(address, val);
#else
    auto* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed = 0;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
#else
    *address += val;
#endif
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE unsigned int gpu_atomic_add_u32(
    unsigned int* address, unsigned int val) noexcept
{
#if defined(__CUDA_ARCH__)
    return atomicAdd(address, val);
#else
    const unsigned int old = *address;
    *address = old + val;
    return old;
#endif
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double warp_reduce_sum_f64(double v) noexcept
{
#if defined(__CUDA_ARCH__)
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
#else
    return v;
#endif
}

#if defined(__CUDACC__) || defined(__CUDA__) || defined(LIBAOINT_USE_CUDA_RUNTIME)

inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line)
{
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("libaoint::gpu CUDA error at ") + file + ":" +
            std::to_string(line) + " (" + expr + "): " + cudaGetErrorString(err));
    }
}

#define LIBAOINT_CUDA_CHECK(expr) \
    ::libaoint::gpu::detail::check_cuda((expr), #expr, __FILE__, __LINE__)

/// Saves the calling host thread's active CUDA device and restores it on scope exit.
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_device) : target_(target_device)
    {
        if (cudaGetDevice(&prev_) == cudaSuccess) {
            has_prev_ = true;
            if (prev_ != target_) {
                LIBAOINT_CUDA_CHECK(cudaSetDevice(target_));
            }
        } else {
            (void)cudaGetLastError();
            LIBAOINT_CUDA_CHECK(cudaSetDevice(target_));
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

    ~ScopedCudaDevice() noexcept
    {
        if (has_prev_ && prev_ != target_) {
            (void)cudaSetDevice(prev_);
        }
    }

private:
    int prev_ = 0;
    int target_ = 0;
    bool has_prev_ = false;
};

/// Cached per-device query for CUDA 11.2+ stream-ordered memory pool support.
inline bool device_supports_async_mempool(int device_id) noexcept
{
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
    static constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cache[kMaxCachedDevices]{};
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        const int cached = cache[device_id].load(std::memory_order_relaxed);
        if (cached != 0) return cached == 2;
    }
    int supported = 0;
    const cudaError_t err =
        cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_id);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        supported = 0;
    }
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        cache[device_id].store((supported > 0) ? 2 : 1, std::memory_order_relaxed);
    }
    return supported > 0;
#else
    (void)device_id;
    return false;
#endif
}

/// Exception-safe grow-only device memory buffer bound to a specific CUDA device.
/// Uses stream-ordered `cudaMallocAsync`/`cudaFreeAsync` when a CUDA stream is
/// provided and the device supports memory pools; otherwise synchronizes the
/// stream before synchronous `cudaFree` when growing an active buffer.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(int device_id) noexcept : device_id_(device_id) {}

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_),
          cap_(other.cap_),
          device_id_(other.device_id_),
          allocated_async_(other.allocated_async_)
    {
        other.ptr_ = nullptr;
        other.cap_ = 0;
        other.allocated_async_ = false;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            cap_ = other.cap_;
            device_id_ = other.device_id_;
            allocated_async_ = other.allocated_async_;
            other.ptr_ = nullptr;
            other.cap_ = 0;
            other.allocated_async_ = false;
        }
        return *this;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() noexcept { release(); }

    void set_device_id(int device_id) noexcept
    {
        if (device_id_ != device_id) {
            release();
            device_id_ = device_id;
        }
    }

    int device_id() const noexcept { return device_id_; }

    /// Ensures capacity for at least `count` elements of `T` (contents are NOT preserved on realloc).
    void ensure(std::size_t count, cudaStream_t stream = nullptr)
    {
        if (count <= cap_) return;
        constexpr std::size_t kMaxCount = std::numeric_limits<std::size_t>::max() / sizeof(T);
        if (count > kMaxCount) {
            throw std::overflow_error("libaoint::gpu::DeviceBuffer: allocation size overflow");
        }
        std::size_t new_cap = count;
        if (cap_ > 0) {
            const std::size_t grown = (cap_ <= kMaxCount - (cap_ >> 1))
                                          ? (cap_ + (cap_ >> 1))
                                          : kMaxCount;
            if (grown > new_cap) new_cap = grown;
        }

        ScopedCudaDevice guard(device_id_);
        const bool use_async = (stream != nullptr) && device_supports_async_mempool(device_id_);
        if (ptr_ != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
            if (allocated_async_ && stream != nullptr) {
                (void)cudaFreeAsync(ptr_, stream);
            } else
#endif
            {
                if (stream != nullptr) {
                    (void)cudaStreamSynchronize(stream);
                }
                (void)cudaFree(ptr_);
            }
            ptr_ = nullptr;
            cap_ = 0;
            allocated_async_ = false;
        }

        void* raw = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
        if (use_async) {
            LIBAOINT_CUDA_CHECK(cudaMallocAsync(&raw, new_cap * sizeof(T), stream));
            ptr_ = static_cast<T*>(raw);
            cap_ = new_cap;
            allocated_async_ = true;
            return;
        }
#endif
        (void)use_async;
        LIBAOINT_CUDA_CHECK(cudaMalloc(&raw, new_cap * sizeof(T)));
        ptr_ = static_cast<T*>(raw);
        cap_ = new_cap;
        allocated_async_ = false;
    }

    void upload(const T* host_src, std::size_t count, cudaStream_t stream)
    {
        if (count == 0) return;
        ensure(count, stream);
        ScopedCudaDevice guard(device_id_);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void download(T* host_dst, std::size_t count, cudaStream_t stream) const
    {
        if (count == 0) return;
        ScopedCudaDevice guard(device_id_);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    void zero(std::size_t count, cudaStream_t stream)
    {
        if (count == 0) return;
        ensure(count, stream);
        ScopedCudaDevice guard(device_id_);
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count * sizeof(T), stream));
    }

    void release(cudaStream_t stream = nullptr) noexcept
    {
        if (ptr_ != nullptr) {
            int prev = 0;
            const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
            if (!have_prev) (void)cudaGetLastError();
            if (!have_prev || prev != device_id_) {
                (void)cudaSetDevice(device_id_);
            }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
            if (allocated_async_ && stream != nullptr) {
                (void)cudaFreeAsync(ptr_, stream);
            } else
#endif
            {
                (void)stream;
                (void)cudaFree(ptr_);
            }
            if (have_prev && prev != device_id_) {
                (void)cudaSetDevice(prev);
            }
            ptr_ = nullptr;
            cap_ = 0;
            allocated_async_ = false;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t capacity() const noexcept { return cap_; }

private:
    T* ptr_ = nullptr;
    std::size_t cap_ = 0;
    int device_id_ = 0;
    bool allocated_async_ = false;
};

inline constexpr std::size_t kGpuArenaAlign = 256u;

constexpr std::size_t align_up_gpu_arena(std::size_t offset) noexcept
{
    return (offset + (kGpuArenaAlign - 1u)) & ~(kGpuArenaAlign - 1u);
}

/// Segmented 256-byte-aligned device bump-pointer arena owned by `gpu::Workspace::Impl`.
///
/// Guarantees:
///   1. O(1) pointer-bump suballocation with zero CUDA runtime calls once warmed up.
///   2. Nested `GpuScratchScope` safety: if an inner scope exceeds the active slab's
///      remaining capacity while outer pointers are live (`offset > 0` or `slab > 0`),
///      allocation spills into an overflow slab without ever freeing or relocating
///      any slab holding live outer-scope pointers.
///   3. Automatic coalescing: after all scopes exit (`scope_depth == 0`), the next
///      top-level allocation consolidates peak capacity into slab 0 and drops
///      any temporary overflow slabs.
class GpuScratchArena {
public:
    struct Mark {
        std::size_t slab_idx = 0;
        std::size_t offset = 0;
        std::size_t total_bytes = 0;
    };

    explicit GpuScratchArena(int device_id = 0) noexcept : device_id_(device_id) {}

    GpuScratchArena(GpuScratchArena&&) noexcept = default;
    GpuScratchArena& operator=(GpuScratchArena&&) noexcept = default;
    GpuScratchArena(const GpuScratchArena&) = delete;
    GpuScratchArena& operator=(const GpuScratchArena&) = delete;

    void set_device_id(int device_id) noexcept
    {
        if (device_id_ != device_id) {
            release();
            device_id_ = device_id;
        }
    }

    int device_id() const noexcept { return device_id_; }

    Mark enter_scope() noexcept
    {
        const Mark m{active_slab_, active_offset_, current_total_bytes_};
        ++scope_depth_;
        return m;
    }

    void leave_scope(Mark m) noexcept
    {
        active_slab_ = m.slab_idx;
        active_offset_ = m.offset;
        current_total_bytes_ = m.total_bytes;
        if (scope_depth_ > 0) --scope_depth_;
        if (scope_depth_ == 0) {
            active_slab_ = 0;
            active_offset_ = 0;
            current_total_bytes_ = 0;
        }
    }

    void* alloc_bytes(std::size_t nbytes, cudaStream_t stream)
    {
        if (nbytes == 0) return nullptr;
        if (nbytes > std::numeric_limits<std::size_t>::max() - kGpuArenaAlign) {
            throw std::overflow_error("libaoint::gpu::GpuScratchArena: allocation size overflow");
        }
        const std::size_t aligned_req = align_up_gpu_arena(nbytes);
        if (aligned_req > std::numeric_limits<std::size_t>::max() - current_total_bytes_) {
            throw std::overflow_error("libaoint::gpu::GpuScratchArena: cumulative size overflow");
        }
        const std::size_t next_total_bytes = current_total_bytes_ + aligned_req;
        const std::size_t next_peak_bytes = std::max(peak_bytes_, next_total_bytes);

        // Top-level empty arena: coalesce any prior overflow slabs into slab 0.
        if (active_slab_ == 0 && active_offset_ == 0) {
            if (slabs_.empty()) {
                slabs_.emplace_back(device_id_);
            } else if (slabs_.size() > 1) {
                for (std::size_t i = 1; i < slabs_.size(); ++i) {
                    slabs_[i].release(stream);
                }
                slabs_.resize(1);
            }
            const std::size_t target = std::max(aligned_req, next_peak_bytes);
            slabs_[0].ensure(target, stream);
            current_total_bytes_ = next_total_bytes;
            peak_bytes_ = next_peak_bytes;
            active_offset_ = aligned_req;
            return slabs_[0].data();
        }

        // Fast path: bump within current active slab.
        if (active_slab_ < slabs_.size()) {
            const std::size_t off = align_up_gpu_arena(active_offset_);
            if (off <= slabs_[active_slab_].capacity() &&
                aligned_req <= slabs_[active_slab_].capacity() - off) {
                current_total_bytes_ = next_total_bytes;
                peak_bytes_ = next_peak_bytes;
                active_offset_ = off + aligned_req;
                return slabs_[active_slab_].data() + off;
            }
        }

        // Spill to next overflow slab without touching live slabs `0..active_slab_`.
        const std::size_t next_idx = active_slab_ + 1u;
        while (slabs_.size() <= next_idx) {
            slabs_.emplace_back(device_id_);
        }
        slabs_[next_idx].ensure(aligned_req, stream);
        current_total_bytes_ = next_total_bytes;
        peak_bytes_ = next_peak_bytes;
        active_slab_ = next_idx;
        active_offset_ = aligned_req;
        return slabs_[next_idx].data();
    }

    void release(cudaStream_t stream = nullptr) noexcept
    {
        for (auto& s : slabs_) {
            s.release(stream);
        }
        slabs_.clear();
        active_slab_ = 0;
        active_offset_ = 0;
        current_total_bytes_ = 0;
        peak_bytes_ = 0;
        scope_depth_ = 0;
    }

private:
    int device_id_ = 0;
    std::vector<DeviceBuffer<std::uint8_t>> slabs_;
    std::size_t active_slab_ = 0;
    std::size_t active_offset_ = 0;
    std::size_t current_total_bytes_ = 0;
    std::size_t peak_bytes_ = 0;
    std::size_t scope_depth_ = 0;
};

/// RAII lexical scope for O(1) suballocations from `GpuScratchArena`.
/// Rewinds the arena bump cursor on destruction with zero CUDA runtime calls.
class GpuScratchScope {
public:
    GpuScratchScope(GpuScratchArena& arena, cudaStream_t stream) noexcept
        : arena_(arena),
          stream_(stream),
          mark_(arena.enter_scope())
    {
    }

    GpuScratchScope(const GpuScratchScope&) = delete;
    GpuScratchScope& operator=(const GpuScratchScope&) = delete;

    ~GpuScratchScope() noexcept
    {
        arena_.leave_scope(mark_);
    }

    template <typename T>
    T* alloc(std::size_t count)
    {
        if (count == 0) return nullptr;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("libaoint::gpu::GpuScratchScope: allocation size overflow");
        }
        return static_cast<T*>(arena_.alloc_bytes(count * sizeof(T), stream_));
    }

    template <typename T>
    T* zero(std::size_t count)
    {
        if (count == 0) return nullptr;
        T* ptr = alloc<T>(count);
        ScopedCudaDevice guard(arena_.device_id());
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream_));
        return ptr;
    }

    template <typename T>
    T* upload(const T* host_src, std::size_t count)
    {
        if (count == 0) return nullptr;
        T* ptr = alloc<T>(count);
        copy_h2d(ptr, host_src, count);
        return ptr;
    }

    template <typename T>
    void copy_h2d(T* d_dst, const T* host_src, std::size_t count) const
    {
        if (count == 0) return;
        ScopedCudaDevice guard(arena_.device_id());
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_dst, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream_));
    }

    template <typename T>
    void copy_d2h(T* host_dst, const T* d_src, std::size_t count) const
    {
        if (count == 0) return;
        ScopedCudaDevice guard(arena_.device_id());
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            host_dst, d_src, count * sizeof(T), cudaMemcpyDeviceToHost, stream_));
    }

    template <typename T>
    void memset_zero(T* d_dst, std::size_t count) const
    {
        if (count == 0) return;
        ScopedCudaDevice guard(arena_.device_id());
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_dst, 0, count * sizeof(T), stream_));
    }

    cudaStream_t stream() const noexcept { return stream_; }

private:
    GpuScratchArena& arena_;
    cudaStream_t stream_ = nullptr;
    GpuScratchArena::Mark mark_{};
};

#endif  // __CUDACC__ || LIBAOINT_USE_CUDA_RUNTIME

}  // namespace libaoint::gpu::detail
