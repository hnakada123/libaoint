// SPDX-License-Identifier: Apache-2.0
//
// Low-level CUDA device / runtime abstraction layer for `libaoint_gpu`:
//   - Thin CUDA / host-emulation qualifiers (`LIBAOINT_GPU_DEVICE`, etc.)
//   - Read-only cache loads (`gpu_ldg`) and warp reductions (`warp_reduce_sum_f64`)
//   - Architecture-portable FP64 `gpu_atomic_add_f64` (native `atomicAdd` on
//     `sm_60+`, `atomicCAS` fallback on older targets)
//   - RAII CUDA device restoration guard (`ScopedCudaDevice`) and exception-safe
//     grow-only device buffer (`DeviceBuffer<T>`).

#pragma once

#if defined(__CUDACC__) || defined(__CUDA__) || defined(LIBAOINT_USE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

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

/// Exception-safe grow-only device memory buffer bound to a specific CUDA device.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(int device_id) noexcept : device_id_(device_id) {}

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_),
          cap_(other.cap_),
          device_id_(other.device_id_)
    {
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            cap_ = other.cap_;
            device_id_ = other.device_id_;
            other.ptr_ = nullptr;
            other.cap_ = 0;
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

    /// Ensures capacity for at least `count` elements of `T` (contents are NOT preserved on realloc).
    void ensure(std::size_t count)
    {
        if (count <= cap_) return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("libaoint::gpu::DeviceBuffer: allocation size overflow");
        }
        ScopedCudaDevice guard(device_id_);
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
        void* raw = nullptr;
        LIBAOINT_CUDA_CHECK(cudaMalloc(&raw, count * sizeof(T)));
        ptr_ = static_cast<T*>(raw);
        cap_ = count;
    }

    void upload(const T* host_src, std::size_t count, cudaStream_t stream)
    {
        if (count == 0) return;
        ensure(count);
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
        ensure(count);
        ScopedCudaDevice guard(device_id_);
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count * sizeof(T), stream));
    }

    void release() noexcept
    {
        if (ptr_ != nullptr) {
            int prev = 0;
            const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
            if (!have_prev) (void)cudaGetLastError();
            if (!have_prev || prev != device_id_) {
                (void)cudaSetDevice(device_id_);
            }
            (void)cudaFree(ptr_);
            if (have_prev && prev != device_id_) {
                (void)cudaSetDevice(prev);
            }
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t capacity() const noexcept { return cap_; }

private:
    T* ptr_ = nullptr;
    std::size_t cap_ = 0;
    int device_id_ = 0;
};

#endif  // __CUDACC__ || LIBAOINT_USE_CUDA_RUNTIME

}  // namespace libaoint::gpu::detail
