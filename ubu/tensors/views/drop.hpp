#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../coordinates/concepts/congruent.hpp"
#include "../coordinates/coordinate_difference.hpp"
#include "../detail/coordinate_min.hpp"
#include "../shapes/shape.hpp"
#include "../traits/tensor_shape.hpp"
#include "crop.hpp"
#include <utility>

namespace ubu
{

// returns the window of tensor which begins at origin and ends where tensor does
// the window's shape is what is left of tensor's shape after origin
// an origin at or past the end of tensor in some dimension leaves a window with no elements
// precondition: no part of origin is negative
template<tensor T, congruent<tensor_shape_t<T&&>> O>
constexpr view auto drop(T&& tensor, const O& origin)
{
  // the window begins no further than tensor ends
  auto first = detail::coordinate_min(origin, shape(tensor));

  return crop(std::forward<T>(tensor), first, coordinate_difference(shape(tensor), first));
}

} // end ubu

#include "../../detail/epilogue.hpp"
