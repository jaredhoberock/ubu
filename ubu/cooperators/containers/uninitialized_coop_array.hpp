#pragma once

#include "../../detail/prologue.hpp"
#include "../../places/memory/pointers/reinterpret_pointer.hpp"
#include "../../tensors/coordinates/traits/default_coordinate.hpp"
#include "../../tensors/vectors/fancy_span.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../primitives/coop_alloca.hpp"
#include "../primitives/coop_dealloca.hpp"
#include "../primitives/synchronize_and_count.hpp"
#include "../traits/cooperator_pointer.hpp"
#include "../traits/cooperator_size.hpp"
#include <concepts>
#include <cstddef>
#include <optional>
#include <memory>

namespace ubu
{

template<class T, allocating_cooperator C, integral_like S = default_coordinate_t<cooperator_size_t<C>>>
class uninitialized_coop_array
{
  static_assert(alignof(T) <= alignof(std::max_align_t));

  public:
    using pointer = reinterpret_pointer_result_t<T,cooperator_pointer_t<C>>;

    constexpr uninitialized_coop_array(C& self, S size)
      : self_{self},
        size_{size},
        data_{reinterpret_pointer<T>(coop_alloca(self_, size_ * sizeof(T)))}
    {}

    constexpr ~uninitialized_coop_array()
    {
      coop_dealloca(self_, size_ * sizeof(T));
    }

    constexpr fancy_span<pointer,S> all() const
    {
      return {data(), size()};
    }

    constexpr S size() const
    {
      return size_;
    }

    template<std::integral I>
    constexpr decltype(auto) operator[](I i)
    {
      return data_[i];
    }

    template<std::integral I>
    constexpr decltype(auto) operator[](I i) const
    {
      return data_[i];
    }

    template<std::integral I, class... Args>
      requires std::constructible_from<T,Args&&...>
    constexpr decltype(auto) construct_at(I i, Args&&... args)
    {
      return *std::construct_at(&data_[i], std::forward<Args>(args)...);
    }

    template<std::integral I>
    constexpr S assign_and_count(C& self, I i, std::optional<T> value)
    {
      if(value)
      {
        operator[](i) = *value;
      }

      return synchronize_and_count(self, value.has_value());
    }

    template<std::integral I>
    constexpr S assign_if_valid_index_and_count(C& self, I i, std::optional<T> value)
    {
      return assign_and_count(self, i, i < size() ? value : std::nullopt);
    }

    template<std::integral I>
    constexpr std::optional<T> shuffle_if_valid_index(C& self, I dest_idx, std::optional<T> value)
    {
      std::optional<T> result;

      if(id(self) < assign_if_valid_index_and_count(self, dest_idx, value))
      {
        result = operator[](id(self));
      }

      return result;
    }

    constexpr pointer data() const
    {
      return data_;
    }

  private:
    C self_;
    [[no_unique_address]] S size_;
    pointer data_;
};

} // end ubu

#include "../../detail/epilogue.hpp"

