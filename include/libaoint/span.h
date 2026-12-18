// SPDX-License-Identifier: Apache-2.0
//
// Lightweight ISO C++17 non-owning contiguous view `libaoint::Span<T>`.

#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace libaoint {

template <typename T>
class Span;

namespace detail {

template <typename T>
struct is_span_type : std::false_type {};

template <typename T>
struct is_span_type<Span<T>> : std::true_type {};

template <typename T>
struct is_std_array_type : std::false_type {};

template <typename T, std::size_t N>
struct is_std_array_type<std::array<T, N>> : std::true_type {};

template <typename From, typename To>
using is_element_array_convertible = std::is_convertible<From (*)[], To (*)[]>;

template <typename Cont, typename T, typename = void>
struct is_span_compatible_container : std::false_type {};

template <typename Cont, typename T>
struct is_span_compatible_container<
    Cont,
    T,
    std::void_t<
        decltype(std::declval<Cont&>().data()),
        decltype(std::declval<Cont&>().size())>>
    : std::conjunction<
          std::negation<is_span_type<std::remove_cv_t<std::remove_reference_t<Cont>>>>,
          std::negation<is_std_array_type<std::remove_cv_t<std::remove_reference_t<Cont>>>>,
          std::negation<std::is_array<std::remove_cv_t<std::remove_reference_t<Cont>>>>,
          std::is_pointer<decltype(std::declval<Cont&>().data())>,
          std::is_convertible<decltype(std::declval<Cont&>().size()), std::size_t>,
          is_element_array_convertible<
              std::remove_pointer_t<decltype(std::declval<Cont&>().data())>,
              T>> {};

}  // namespace detail

/// Non-owning contiguous sequence view compatible with ISO C++17.
template <typename T>
class Span {
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using pointer = T*;
    using const_pointer = const T*;
    using reference = T&;
    using const_reference = const T&;
    using iterator = T*;
    using const_iterator = const T*;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    static constexpr size_type npos = std::numeric_limits<size_type>::max();

    constexpr Span() noexcept = default;

    constexpr Span(pointer ptr, size_type count) noexcept
        : data_(ptr), size_(count)
    {
    }

    constexpr Span(pointer first, pointer last) noexcept
        : data_(first), size_(static_cast<size_type>(last - first))
    {
    }

    template <std::size_t N>
    constexpr Span(element_type (&arr)[N]) noexcept
        : data_(arr), size_(N)
    {
    }

    template <
        typename U,
        std::size_t N,
        std::enable_if_t<detail::is_element_array_convertible<U, T>::value, int> = 0>
    constexpr Span(std::array<U, N>& arr) noexcept
        : data_(arr.data()), size_(N)
    {
    }

    template <
        typename U,
        std::size_t N,
        std::enable_if_t<detail::is_element_array_convertible<const U, T>::value, int> = 0>
    constexpr Span(const std::array<U, N>& arr) noexcept
        : data_(arr.data()), size_(N)
    {
    }

    template <
        typename U,
        std::enable_if_t<detail::is_element_array_convertible<U, T>::value, int> = 0>
    constexpr Span(const Span<U>& other) noexcept
        : data_(other.data()), size_(other.size())
    {
    }

    template <
        typename Cont,
        std::enable_if_t<detail::is_span_compatible_container<Cont, T>::value, int> = 0>
    constexpr Span(Cont&& cont) noexcept(
        noexcept(cont.data()) && noexcept(cont.size()))
        : data_(cont.data()), size_(static_cast<size_type>(cont.size()))
    {
    }

    constexpr Span(const Span&) noexcept = default;
    constexpr Span& operator=(const Span&) noexcept = default;

    constexpr pointer data() const noexcept { return data_; }
    constexpr size_type size() const noexcept { return size_; }
    constexpr size_type size_bytes() const noexcept { return size_ * sizeof(element_type); }
    constexpr bool empty() const noexcept { return size_ == 0u; }

    constexpr reference operator[](size_type idx) const noexcept { return data_[idx]; }

    constexpr reference at(size_type idx) const
    {
        if (idx >= size_) {
            throw std::out_of_range("libaoint::Span::at: index out of range");
        }
        return data_[idx];
    }

    constexpr reference front() const noexcept { return data_[0]; }
    constexpr reference back() const noexcept { return data_[size_ - 1u]; }

    constexpr iterator begin() const noexcept { return data_; }
    constexpr iterator end() const noexcept { return data_ + size_; }
    constexpr const_iterator cbegin() const noexcept { return data_; }
    constexpr const_iterator cend() const noexcept { return data_ + size_; }
    constexpr reverse_iterator rbegin() const noexcept { return reverse_iterator(end()); }
    constexpr reverse_iterator rend() const noexcept { return reverse_iterator(begin()); }
    constexpr const_reverse_iterator crbegin() const noexcept
    {
        return const_reverse_iterator(cend());
    }
    constexpr const_reverse_iterator crend() const noexcept
    {
        return const_reverse_iterator(cbegin());
    }

    constexpr Span first(size_type count) const
    {
        if (count > size_) {
            throw std::out_of_range("libaoint::Span::first: count exceeds size");
        }
        return Span(data_, count);
    }

    constexpr Span last(size_type count) const
    {
        if (count > size_) {
            throw std::out_of_range("libaoint::Span::last: count exceeds size");
        }
        return Span(data_ + (size_ - count), count);
    }

    constexpr Span subspan(size_type offset, size_type count = npos) const
    {
        if (offset > size_) {
            throw std::out_of_range("libaoint::Span::subspan: offset exceeds size");
        }
        const size_type rem = size_ - offset;
        if (count == npos) return Span(data_ + offset, rem);
        if (count > rem) {
            throw std::out_of_range("libaoint::Span::subspan: count exceeds remaining size");
        }
        return Span(data_ + offset, count);
    }

private:
    pointer data_ = nullptr;
    size_type size_ = 0u;
};

template <typename T>
constexpr Span<T> make_span(T* ptr, std::size_t count) noexcept
{
    return Span<T>(ptr, count);
}

template <typename T, std::size_t N>
constexpr Span<T> make_span(T (&arr)[N]) noexcept
{
    return Span<T>(arr);
}

template <typename Cont>
constexpr auto make_span(Cont& cont) noexcept(noexcept(cont.data()) && noexcept(cont.size()))
    -> Span<std::remove_pointer_t<decltype(cont.data())>>
{
    return Span<std::remove_pointer_t<decltype(cont.data())>>(cont);
}

}  // namespace libaoint
