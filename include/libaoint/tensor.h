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
public:
    Tensor() = default;
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) = default;
    ~Tensor() = default;

    /// A tensor of the given dimensions, its elements value-initialized.
    template <typename... Dims,
              std::enable_if_t<(sizeof...(Dims) > 0) && (std::is_integral_v<Dims> && ...), int> = 0>
    Tensor(Dims... dims)
    {
        auto check_dim = [](auto d) -> std::size_t {
            if constexpr (std::is_signed_v<decltype(d)>) {
                if (d < 0) {
                    throw std::invalid_argument("libaoint::Tensor: negative dimension");
                }
            }
            return static_cast<std::size_t>(d);
        };
        dims_ = {check_dim(dims)...};
        strides_.assign(dims_.size(), 1);
        std::size_t size = 1;
        for (std::size_t d = dims_.size(); d-- > 0;) {
            strides_[d] = size;
            if (dims_[d] != 0 && size > std::numeric_limits<std::size_t>::max() / dims_[d]) {
                throw std::overflow_error("libaoint::Tensor: total size overflow");
            }
            size *= dims_[d];
        }
        data_.assign(size, T());
    }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    /// Pointer to the element with the given indices; fewer indices than
    /// dimensions address the first element of a sub-array.
    template <typename... MultiIndex>
    T* data(MultiIndex... index)
    {
        return data_.data() + offset(index...);
    }
    template <typename... MultiIndex>
    const T* data(MultiIndex... index) const
    {
        return data_.data() + offset(index...);
    }

    template <typename... MultiIndex>
    T& operator()(MultiIndex... index)
    {
        const std::size_t off = offset(index...);
        if (off >= data_.size()) {
            throw std::out_of_range("libaoint::Tensor: invalid element access");
        }
        return data_[off];
    }
    template <typename... MultiIndex>
    const T& operator()(MultiIndex... index) const
    {
        const std::size_t off = offset(index...);
        if (off >= data_.size()) {
            throw std::out_of_range("libaoint::Tensor: invalid element access");
        }
        return data_[off];
    }

private:
    template <typename... MultiIndex>
    std::size_t offset(MultiIndex... index) const
    {
        if constexpr (sizeof...(MultiIndex) == 0) {
            return 0;
        } else {
            if (sizeof...(MultiIndex) > strides_.size()) {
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
            const std::size_t indices[sizeof...(MultiIndex)] = {check_index(index)...};
            std::size_t result = 0;
            for (std::size_t d = 0; d < sizeof...(MultiIndex); ++d) {
                if (indices[d] >= dims_[d]) {
                    throw std::out_of_range("libaoint::Tensor: index out of range");
                }
                result += indices[d] * strides_[d];
            }
            return result;
        }
    }

    std::vector<std::size_t> dims_;
    std::vector<std::size_t> strides_;
    std::vector<T> data_;
};

}  // namespace libaoint
