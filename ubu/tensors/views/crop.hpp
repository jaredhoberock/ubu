#pragma once

#include "../../detail/prologue.hpp"

#include "../../places/memory/data.hpp"
#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../coordinates/bound_coordinate.hpp"
#include "../coordinates/concepts/congruent.hpp"
#include "../shapes/shape.hpp"
#include "../traits/tensor_shape.hpp"
#include "../vectors/fancy_span.hpp"
#include "../vectors/span_like.hpp"
#include "compose.hpp"
#include "layouts/identity_layout.hpp"
#include "layouts/offset.hpp"
#include <type_traits>
#include <utility>

namespace ubu
{

// returns the window of tensor which begins at origin and has the given shape
// precondition: is_inside(coordinate_sum(origin, shape), ubu::shape(tensor))
template<tensor T, congruent<tensor_shape_t<T&&>> O, congruent<tensor_shape_t<T&&>> S>
constexpr view auto crop(T&& tensor, const O& origin, const S& shape)
{
  // a precondition on crop is that the window is inside tensor
  // this means we can use ubu::shape(tensor) as a bound for the shape of the window
  auto bounded_shape = bound_coordinate(shape, ubu::shape(tensor));

  if constexpr(span_like<std::remove_cvref_t<T>>)
  {
    // the window of a span is a span
    return fancy_span(data(std::forward<T>(tensor)) + origin, bounded_shape);
  }
  else
  {
    return compose(std::forward<T>(tensor), offset(identity_layout(bounded_shape), origin));
  }
}

} // end ubu

#include "../../detail/epilogue.hpp"
