#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "../shapes/shape.hpp"
#include "compose.hpp"
#include "layouts/compact_left_major_layout.hpp"
#include "layouts/lifting_layout.hpp"
#include <utility>

namespace ubu
{

// reshape(tensor, shape) returns a view of tensor's elements with the given shape
//
// the elements keep their order: when the elements of tensor and the elements of the result are each
// numbered 0, 1, 2, ... in colexicographic order, element number i of the result is element number i of tensor
//
// the given shape may hold fewer elements than tensor or more
// an element of the result exists if tensor has an element with its number, and that element exists
template<tensor T, coordinate S>
constexpr view auto reshape(T&& tensor, const S& shape)
{
  // compact_left_major_layout maps a coordinate of the result to its number,
  // and lift maps that number to a coordinate of tensor
  return compose(std::forward<T>(tensor), compose(lift(ubu::shape(tensor)), compact_left_major_layout(shape)));
}

} // end ubu

#include "../../detail/epilogue.hpp"

