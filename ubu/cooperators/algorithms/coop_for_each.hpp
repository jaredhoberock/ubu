#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/coordinates/element.hpp"
#include "../../tensors/element_exists.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../concepts/cooperator.hpp"
#include "../primitives/synchronize.hpp"
#include "cyclic_share.hpp"
#include <concepts>
#include <utility>

namespace ubu
{
namespace detail
{


// calls f on each element of vector that exists, in order
// XXX reorganize this into ubu/algorithms/sequential/for_each.hpp if we decide that's necessary
template<vector_like V, std::invocable<tensor_reference_t<V>> F>
constexpr void for_each(V vector, F f)
{
  for(int i = 0; i < shape(vector); ++i)
  {
    if(element_exists(vector, i))
    {
      f(element(vector, i));
    }
  }
}


} // end detail

// calls f on each element of tensor that exists
// each element is visited by exactly one thread of self
template<cooperator C, tensor T, std::invocable<tensor_reference_t<T>> F>
constexpr void coop_for_each(C self, T tensor, F f)
{
  // do my portion of the problem: my share of the tensor's elements
  detail::for_each(cyclic_share(self, tensor), f);

  // wait for the rest of the group
  synchronize(self);
}

} // end ubu

#include "../../detail/epilogue.hpp"

