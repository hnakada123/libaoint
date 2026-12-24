// SPDX-License-Identifier: Apache-2.0
//
// Minimal host-side CUDA runtime & device intrinsic mock header used strictly
// by `tools/verify_gpu_host.py` in CI / non-CUDA environments to compile-check
// and link-verify all `src/gpu/*.cu`, `src/gpu/api/c_api_gpu.cpp`, `tests/test_gpu.cpp`,
// and `tests/test_gpu_c_api.c` translation units with GCC and Clang.

#pragma once

#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__ static
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif

struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3() noexcept = default;
    constexpr dim3(unsigned int vx, unsigned int vy = 1, unsigned int vz = 1) noexcept
        : x(vx), y(vy), z(vz) {}
};

struct uint3 {
    unsigned int x = 0, y = 0, z = 0;
};

inline thread_local uint3 threadIdx{};
inline thread_local uint3 blockIdx{};
inline thread_local dim3 blockDim{};
inline thread_local dim3 gridDim{};

inline void __syncthreads() noexcept {}
inline void __syncwarp(unsigned int = 0xffffffffu) noexcept {}

template <typename T>
inline T __ldg(const T* p) noexcept { return *p; }

template <typename T>
inline T __shfl_sync(unsigned int, T v, int, int = 32) noexcept { return v; }

inline double __shfl_down_sync(unsigned int, double v, int, int = 32) noexcept { return v; }

inline double atomicAdd(double* addr, double val) noexcept {
    const double old = *addr;
    *addr += val;
    return old;
}
inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) noexcept {
    const unsigned int old = *addr;
    *addr += val;
    return old;
}
inline int atomicAdd(int* addr, int val) noexcept {
    const int old = *addr;
    *addr += val;
    return old;
}
inline unsigned long long int atomicCAS(
    unsigned long long int* addr,
    unsigned long long int compare,
    unsigned long long int val) noexcept {
    const unsigned long long int old = *addr;
    if (old == compare) *addr = val;
    return old;
}
inline long long int __double_as_longlong(double v) noexcept {
    long long int out = 0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}
inline double __longlong_as_double(long long int v) noexcept {
    double out = 0.0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNoDevice = 100,
};

struct CUstream_st;
using cudaStream_t = CUstream_st*;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum cudaDeviceAttr {
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrMemoryPoolsSupported = 115,
};

enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3,
};

struct cudaPointerAttributes {
    cudaMemoryType type = cudaMemoryTypeHost;
    int device = 0;
    void* devicePointer = nullptr;
    void* hostPointer = nullptr;
};

inline constexpr unsigned int cudaStreamDefault = 0x00u;
inline constexpr unsigned int cudaStreamNonBlocking = 0x01u;

inline const char* cudaGetErrorString(cudaError_t err) noexcept {
    return (err == cudaSuccess) ? "no error" : "cuda stub error";
}
inline cudaError_t cudaGetLastError() noexcept { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() noexcept { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* count) noexcept {
    if (!count) return cudaErrorInvalidValue;
    *count = 1;
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* device) noexcept {
    if (!device) return cudaErrorInvalidValue;
    *device = 0;
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int device) noexcept {
    return (device == 0) ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int) noexcept {
    if (!value) return cudaErrorInvalidValue;
    if (attr == cudaDevAttrMultiProcessorCount) *value = 16;
    else if (attr == cudaDevAttrMemoryPoolsSupported) *value = 1;
    else *value = 1;
    return cudaSuccess;
}
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) noexcept {
    if (!attr) return cudaErrorInvalidValue;
    attr->type = cudaMemoryTypeDevice;
    attr->device = 0;
    attr->devicePointer = const_cast<void*>(ptr);
    attr->hostPointer = const_cast<void*>(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) noexcept {
    if (!pStream) return cudaErrorInvalidValue;
    *pStream = reinterpret_cast<cudaStream_t>(0x1);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int) noexcept {
    if (!pStream) return cudaErrorInvalidValue;
    *pStream = reinterpret_cast<cudaStream_t>(0x1);
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t) noexcept { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) noexcept { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() noexcept { return cudaSuccess; }

inline cudaError_t cudaMalloc(void** devPtr, std::size_t size) noexcept {
    if (!devPtr) return cudaErrorInvalidValue;
    *devPtr = std::malloc(size > 0 ? size : 1);
    return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* devPtr) noexcept {
    std::free(devPtr);
    return cudaSuccess;
}
inline cudaError_t cudaMallocAsync(void** devPtr, std::size_t size, cudaStream_t) noexcept {
    return cudaMalloc(devPtr, size);
}
inline cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t) noexcept {
    return cudaFree(devPtr);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind) noexcept {
    if (count > 0 && dst != src) std::memcpy(dst, src, count);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(
    void* dst, const void* src, std::size_t count, cudaMemcpyKind, cudaStream_t) noexcept {
    if (count > 0 && dst != src) std::memcpy(dst, src, count);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* devPtr, int value, std::size_t count) noexcept {
    if (count > 0) std::memset(devPtr, value, count);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, std::size_t count, cudaStream_t) noexcept {
    if (count > 0) std::memset(devPtr, value, count);
    return cudaSuccess;
}

inline void __cuda_verify_launch(
    dim3 grid, dim3 block, std::size_t shmem = 0, cudaStream_t stream = nullptr) noexcept {
    (void)grid;
    (void)block;
    (void)shmem;
    (void)stream;
}
