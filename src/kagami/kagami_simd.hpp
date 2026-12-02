// SPDX-License-Identifier: Apache-2.0

#pragma once

// The McMurchie-Davidson kernels are written against std::experimental::simd
// (Parallelism TS v2).  libstdc++ ships it; MSVC's standard library does not
// ship <experimental/simd> at all.  This header provides the small part of
// that interface the kernels actually use -- construction, element-aligned
// load/store, arithmetic, reduce and sqrt -- so one kernel source compiles
// either way.
//
// Where the library advertises Parallelism TS v2 support, `liberi_kagami_simd` is
// an alias for `std::experimental`, preserving the libstdc++ implementation.
// A header alone is insufficient: Apple libc++ ships <experimental/simd>
// with disabled/incomplete interfaces.  Use the portable implementation there.
// Define KAGAMI_FORCE_PORTABLE_SIMD to take the
// fallback on a compiler that has the real thing; that is how the fallback is
// checked.

#include <cstddef>

#if defined(__has_include)
#  if __has_include(<experimental/simd>)
#    include <experimental/simd>
#    if defined(__cpp_lib_experimental_parallel_simd) && __cpp_lib_experimental_parallel_simd >= 201803
#      define KAGAMI_HAVE_EXPERIMENTAL_SIMD 1
#    endif
#  endif
#endif

#if defined(KAGAMI_HAVE_EXPERIMENTAL_SIMD) && !defined(KAGAMI_FORCE_PORTABLE_SIMD)

namespace liberi_kagami_simd = std::experimental;

#else

#include <cmath>

namespace liberi_kagami_simd {

// Load/store flags.  Only the element-aligned one is used by the kernels; the
// vector-aligned tag exists so that either spelling compiles.
struct element_aligned_tag {};
struct vector_aligned_tag {};
inline constexpr element_aligned_tag element_aligned{};
inline constexpr vector_aligned_tag vector_aligned{};

// A fixed-width pack held as a plain array.  Every operation is a short
// countable loop, which is the shape auto-vectorisers handle well, so the
// kernels stay vectorised even without the Parallelism TS type.
template <class T, std::size_t N>
class fixed_size_simd {
public:
    using value_type = T;

    fixed_size_simd() = default;

    // Broadcast.  Implicit, matching the TS, so that `pack * 2.0` compiles.
    fixed_size_simd(T value)
    {
        for (std::size_t i = 0; i < N; ++i) {
            lanes_[i] = value;
        }
    }

    template <class Flags>
    fixed_size_simd(const T* mem, Flags flags)
    {
        copy_from(mem, flags);
    }

    static constexpr std::size_t size() { return N; }

    template <class Flags>
    void copy_from(const T* mem, Flags)
    {
        for (std::size_t i = 0; i < N; ++i) {
            lanes_[i] = mem[i];
        }
    }

    template <class Flags>
    void copy_to(T* mem, Flags) const
    {
        for (std::size_t i = 0; i < N; ++i) {
            mem[i] = lanes_[i];
        }
    }

    T operator[](std::size_t i) const { return lanes_[i]; }
    T& operator[](std::size_t i) { return lanes_[i]; }

    fixed_size_simd& operator+=(const fixed_size_simd& o)
    {
        for (std::size_t i = 0; i < N; ++i) { lanes_[i] += o.lanes_[i]; }
        return *this;
    }
    fixed_size_simd& operator-=(const fixed_size_simd& o)
    {
        for (std::size_t i = 0; i < N; ++i) { lanes_[i] -= o.lanes_[i]; }
        return *this;
    }
    fixed_size_simd& operator*=(const fixed_size_simd& o)
    {
        for (std::size_t i = 0; i < N; ++i) { lanes_[i] *= o.lanes_[i]; }
        return *this;
    }
    fixed_size_simd& operator/=(const fixed_size_simd& o)
    {
        for (std::size_t i = 0; i < N; ++i) { lanes_[i] /= o.lanes_[i]; }
        return *this;
    }

    friend fixed_size_simd operator+(fixed_size_simd a, const fixed_size_simd& b)
    {
        return a += b;
    }
    friend fixed_size_simd operator-(fixed_size_simd a, const fixed_size_simd& b)
    {
        return a -= b;
    }
    friend fixed_size_simd operator*(fixed_size_simd a, const fixed_size_simd& b)
    {
        return a *= b;
    }
    friend fixed_size_simd operator/(fixed_size_simd a, const fixed_size_simd& b)
    {
        return a /= b;
    }

    fixed_size_simd operator-() const
    {
        fixed_size_simd r;
        for (std::size_t i = 0; i < N; ++i) { r.lanes_[i] = -lanes_[i]; }
        return r;
    }
    fixed_size_simd operator+() const { return *this; }

private:
    T lanes_[N] {};
};

// 32 bytes is the pack width the x86 kernels were tuned for: four doubles.
template <class T>
using native_simd = fixed_size_simd<T, 32 / sizeof(T)>;

template <class T, std::size_t N>
T reduce(const fixed_size_simd<T, N>& v)
{
    T sum = v[0];
    for (std::size_t i = 1; i < N; ++i) {
        sum += v[i];
    }
    return sum;
}

template <class T, std::size_t N>
fixed_size_simd<T, N> sqrt(const fixed_size_simd<T, N>& v)
{
    fixed_size_simd<T, N> r;
    for (std::size_t i = 0; i < N; ++i) {
        r[i] = std::sqrt(v[i]);
    }
    return r;
}

}  // namespace liberi_kagami_simd

#endif  // KAGAMI_HAVE_EXPERIMENTAL_SIMD
