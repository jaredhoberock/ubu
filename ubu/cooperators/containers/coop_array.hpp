#pragma once

#include "../../detail/prologue.hpp"
#include "../../tensors/coordinates/traits/default_coordinate.hpp"
#include "../../tensors/traits/tensor_element.hpp"
#include "../../tensors/traits/tensor_size.hpp"
#include "../../tensors/vectors/sized_vector_like.hpp"
#include "../../tensors/views/repeat.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../algorithms/coop_copy.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../traits/cooperator_size.hpp"
#include "uninitialized_coop_array.hpp"
#include <concepts>

namespace ubu
{

// coop_array is an uninitialized_coop_array whose constructors give each element a value
// when a constructor returns, each thread of the group may read every element
//
// XXX the elements are not destroyed
template<class T, allocating_cooperator C, integral_like S = default_coordinate_t<cooperator_size_t<C>>>
class coop_array : public uninitialized_coop_array<T,C,S>
{
  private:
    using super_t = uninitialized_coop_array<T,C,S>;

  public:
    // the array has a copy of each element of source
    // XXX source is taken by reference because a copy of it, handed on by the constructor below,
    //     is left in a kernel's local memory
    template<sized_vector_like V>
      requires std::constructible_from<T,tensor_element_t<V>>
    constexpr coop_array(C& self, const V& source)
      : super_t(self, source.size())
    {
      // coop_copy returns after every thread has copied its share of source
      coop_copy(self, source, this->all());
    }

    // the array has size elements, each a copy of value
    constexpr coop_array(C& self, S size, const T& value)
      : coop_array(self, repeat(value, size))
    {}
};

template<allocating_cooperator C, sized_vector_like V>
coop_array(C,V) -> coop_array<tensor_element_t<V>,C,tensor_size_t<V>>;

} // end ubu

#include "../../detail/epilogue.hpp"
