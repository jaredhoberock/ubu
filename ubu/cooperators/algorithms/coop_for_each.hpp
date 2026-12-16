#pragma once

#include "../../detail/prologue.hpp"

#include "../../utilities/integrals/ceil_div.hpp"
#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/coordinates/element.hpp"
#include "../../tensors/element_exists.hpp"
#include "../../tensors/matrices/row.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/shapes/shape_size.hpp"
#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../../tensors/views/reshape.hpp"
#include "../concepts/cooperator.hpp"
#include "../primitives/id.hpp"
#include "../primitives/size.hpp"
#include "../primitives/synchronize.hpp"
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
  // view the tensor as a matrix with a row for each thread
  // each column is a run of size(self) neighboring elements of the tensor, one for each thread
  // the last column may be incomplete; its missing elements do not exist
  auto num_columns = ceil_div(shape_size(shape(tensor)), size(self));
  auto matrix = reshape(tensor, std::pair(size(self), num_columns));

  // my row has the tensor's elements number id(self), id(self) + size(self), id(self) + 2 * size(self), ...
  auto my_row = row(matrix, id(self));

  // do my portion of the problem
  detail::for_each(my_row, f);

  // wait for the rest of the group
  synchronize(self);
}

} // end ubu

#include "../../detail/epilogue.hpp"

