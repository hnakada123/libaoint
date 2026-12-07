// SPDX-License-Identifier: Apache-2.0
//
// A dense array with any number of dimensions, the last index running
// fastest.  Same interface as libint2's <libint2/tensor.h>.

#pragma once

#include <cstddef>
#include <type_traits>
#include <vector>

namespace gtoint {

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
    Tensor(Dims... dims) : dims_{static_cast<std::size_t>(dims)...}
    {
        strides_.assign(dims_.size(), 1);
        std::size_t size = 1;
        for (std::size_t d = dims_.size(); d-- > 0;) {
            strides_[d] = size;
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
        return data_[offset(index...)];
    }
    template <typename... MultiIndex>
    const T& operator()(MultiIndex... index) const
    {
        return data_[offset(index...)];
    }

private:
    template <typename... MultiIndex>
    std::size_t offset(MultiIndex... index) const
    {
        if constexpr (sizeof...(MultiIndex) == 0) {
            return 0;
        } else {
            const std::size_t indices[sizeof...(MultiIndex)] = {
                static_cast<std::size_t>(index)...};
            std::size_t result = 0;
            for (std::size_t d = 0; d < sizeof...(MultiIndex); ++d) {
                result += indices[d] * strides_[d];
            }
            return result;
        }
    }

    std::vector<std::size_t> dims_;
    std::vector<std::size_t> strides_;
    std::vector<T> data_;
};

}  // namespace gtoint
