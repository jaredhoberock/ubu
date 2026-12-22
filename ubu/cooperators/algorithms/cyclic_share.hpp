#pragma once

#include "../../detail/prologue.hpp"

#include "../../utilities/integrals/ceil_div.hpp"
#include "../../tensors/concepts/tensor.hpp"
#include "../../tensors/matrices/row.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/shapes/shape_size.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../../tensors/views/reshape.hpp"
#include "../concepts/semicooperator.hpp"
#include "../primitives/id.hpp"
#include "../primitives/size.hpp"
#include <utility>

namespace ubu
{

// cyclic_share(self, tensor) returns a view of this thread's share of the elements of tensor
// the threads of self share out the elements in cyclic order
//
// that is, when the elements of tensor are numbered 0, 1, 2, ... in colexicographic order,
// this thread's share has the elements number
//
//   id(self), id(self) + 1 * size(self), id(self) + 2 * size(self), ...
//
// each element of tensor is in the share of exactly one thread of self
// an element of the share exists if tensor has an element with its number, and that element exists
template<semicooperator C, tensor T>
constexpr vector_like auto cyclic_share(C self, T&& tensor)
{
  // view the tensor as a matrix with a row for each thread
  // each column is a run of size(self) neighboring elements of the tensor, one for each thread
  // the last column may be incomplete; its missing elements do not exist
  auto num_columns = ceil_div(shape_size(shape(tensor)), size(self));
  auto matrix = reshape(std::forward<T>(tensor), std::pair(size(self), num_columns));

  // my row has the tensor's elements number id(self), id(self) + size(self), id(self) + 2 * size(self), ...
  return row(matrix, id(self));
}

} // end ubu

#include "../../detail/epilogue.hpp"
