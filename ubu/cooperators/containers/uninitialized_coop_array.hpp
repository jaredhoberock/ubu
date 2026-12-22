#pragma once

#include "../../detail/prologue.hpp"
#include "../../places/memory/pointers/reinterpret_pointer.hpp"
#include "../../tensors/coordinates/traits/default_coordinate.hpp"
#include "../../tensors/vectors/fancy_span.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../primitives/coop_alloca.hpp"
#include "../primitives/coop_dealloca.hpp"
#include "../traits/cooperator_pointer.hpp"
#include "../traits/cooperator_size.hpp"
#include <concepts>
#include <cstddef>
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

