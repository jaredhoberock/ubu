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
#include "../../utilities/integrals/smaller.hpp"
#include "../../utilities/integrals/to_integral.hpp"
#include "compose.hpp"
#include "layouts/identity_layout.hpp"
#include "layouts/offset.hpp"
#include <type_traits>
#include <utility>

namespace ubu
{

// returns the window of tensor which begins at origin and has the given shape
// the window may reach past the elements of tensor: its elements are the ones tensor has
// precondition: no part of origin or of shape is negative
template<tensor T, congruent<tensor_shape_t<T&&>> O, congruent<tensor_shape_t<T&&>> S>
constexpr view auto crop(T&& tensor, const O& origin, const S& shape)
{
  if constexpr(span_like<std::remove_cvref_t<T>>)
  {
    // the window of a span is a span of the window's elements which the span has
    // a window which begins past the span's last element has none
    auto size = to_integral(tensor.size());
    auto first = smaller(to_integral(origin), size);

    // the number of elements is no greater than shape, so it is an integer of shape's kind
    to_integral_t<S> count = smaller(to_integral(shape), size - first);

    // the number of elements is no greater than the window's shape or the span's
    // a window of constant shape keeps its shape, and its size is the number of its elements
    auto bounded_count = bound_coordinate(bound_coordinate(count, shape), ubu::shape(tensor));

    return fancy_span(data(std::forward<T>(tensor)) + first, bounded_count);
  }
  else
  {
    // no element of the window is at or past ubu::shape(tensor)
    // this means we can use ubu::shape(tensor) as a bound for the shape of the window
    auto bounded_shape = bound_coordinate(shape, ubu::shape(tensor));

    return compose(std::forward<T>(tensor), offset(identity_layout(bounded_shape), origin));
  }
}

} // end ubu

#include "../../detail/epilogue.hpp"
