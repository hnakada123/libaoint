// SPDX-License-Identifier: Apache-2.0
//
// A dense array with any number of dimensions, the last index running
// fastest.  Same interface as libint2's <libint2/tensor.h>.

#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libaoint {

template <typename T>
struct Tensor {
    Tensor() = default;
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) = default;
    ~Tensor() = default;

    /// A tensor of the given dimensions, its elements value-initialized.
    template <typename... Extents,
              std::enable_if_t<(sizeof...(Extents) > 0) &&
                                   std::conjunction_v<std::is_integral<Extents>...>,
                               int> = 0>
    Tensor(Extents... extents)
    {
        auto check_extent = [](auto d) -> std::size_t {
            if constexpr (std::is_signed_v<decltype(d)>) {
                if (d < 0) {
                    throw std::invalid_argument("libaoint::Tensor: negative dimension");
                }
            }
            return static_cast<std::size_t>(d);
        };
        extents_ = {check_extent(extents)...};
        weights_.assign(extents_.size(), 1);
        std::size_t size = 1;
        for (std::size_t d = extents_.size(); d-- > 0;) {
            weights_[d] = size;
            if (extents_[d] != 0 && size > std::numeric_limits<std::size_t>::max() / extents_[d]) {
                throw std::overflow_error("libaoint::Tensor: total size overflow");
            }
            size *= extents_[d];
        }
        elements_.assign(size, T());
    }

    T* data() { return elements_.data(); }
    const T* data() const { return elements_.data(); }

    /// Pointer to the element with the given indices; fewer indices than
    /// dimensions address the first element of a sub-array.
    template <typename... Indices>
    T* data(Indices... index)
    {
        return elements_.data() + offset(index...);
    }
    template <typename... Indices>
    const T* data(Indices... index) const
    {
        return elements_.data() + offset(index...);
    }

    template <typename... Indices>
    T& operator()(Indices... index)
    {
        const std::size_t off = offset(index...);
        if (off >= elements_.size()) {
            throw std::out_of_range("libaoint::Tensor: invalid element access");
        }
        return elements_[off];
    }
    template <typename... Indices>
    const T& operator()(Indices... index) const
    {
        const std::size_t off = offset(index...);
        if (off >= elements_.size()) {
            throw std::out_of_range("libaoint::Tensor: invalid element access");
        }
        return elements_[off];
    }

private:
    template <typename... Indices>
    std::size_t offset(Indices... index) const
    {
        if constexpr (sizeof...(Indices) == 0) {
            return 0;
        } else {
            if (sizeof...(Indices) > weights_.size()) {
                throw std::out_of_range("libaoint::Tensor: too many indices");
            }
            auto check_index = [](auto idx) -> std::size_t {
                if constexpr (std::is_signed_v<decltype(idx)>) {
                    if (idx < 0) {
                        throw std::out_of_range("libaoint::Tensor: negative index");
                    }
                }
                return static_cast<std::size_t>(idx);
            };
            const std::size_t indices[sizeof...(Indices)] = {check_index(index)...};
            std::size_t result = 0;
            for (std::size_t d = 0; d < sizeof...(Indices); ++d) {
                if (indices[d] >= extents_[d]) {
                    throw std::out_of_range("libaoint::Tensor: index out of range");
                }
                result += indices[d] * weights_[d];
            }
            return result;
        }
    }

    std::vector<T> elements_;
    std::vector<std::size_t> extents_;  // size of every dimension
    std::vector<std::size_t> weights_;  // what a step in every dimension adds to the offset
};

}  // namespace libaoint
