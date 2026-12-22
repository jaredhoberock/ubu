#pragma once

#include "../../detail/prologue.hpp"

#include "../../places/memory/data.hpp"
#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../coordinates/bound_coordinate.hpp"
#include "../coordinates/concepts/congruent.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "../coordinates/coordinate_difference.hpp"
#include "../detail/coordinate_min.hpp"
#include "../shapes/shape.hpp"
#include "../traits/tensor_shape.hpp"
#include "../vectors/fancy_span.hpp"
#include "../vectors/span_like.hpp"
#include "../../utilities/constant_valued.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../../utilities/integrals/smaller.hpp"
#include "../../utilities/integrals/to_integral.hpp"
#include "../../utilities/tuples.hpp"
#include "compose.hpp"
#include "layouts/identity_layout.hpp"
#include "layouts/offset.hpp"
#include <type_traits>
#include <utility>

namespace ubu
{
namespace detail
{

// returns shape with each of its parts which is not a constant made no greater than the same part of limit
// a part of shape which is a constant stays as it is
template<coordinate S, congruent<S> L>
constexpr congruent<S> auto clamp_window_shape(const S& shape, const L& limit)
{
  if constexpr (integral_like<S>)
  {
    if constexpr (constant_valued<S>)
    {
      return shape;
    }
    else
    {
      // the result is no greater than shape, so it is an integer of shape's kind, and it keeps shape's bound
      to_integral_t<S> result = smaller(to_integral(shape), to_integral(limit));

      return bound_coordinate(result, shape);
    }
  }
  else
  {
    return tuples::zip_with(shape, limit, [](const auto& s, const auto& l)
    {
      return clamp_window_shape(s, l);
    });
  }
}

} // end detail

// returns the window of tensor which begins at origin and has the given shape
// the window ends no later than tensor does:
// a part of its shape which is not a constant is no greater than what is left of tensor after origin
// a part of shape which is a constant stays as it is, and the window's positions past the end of tensor have no element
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
    // what is left of tensor after origin: nothing, when origin is at or past the end of tensor
    auto remaining = coordinate_difference(ubu::shape(tensor), detail::coordinate_min(origin, ubu::shape(tensor)));

    // the window ends no later than tensor does
    auto window_shape = detail::clamp_window_shape(shape, remaining);

    // no element of the window is at or past ubu::shape(tensor)
    // this means we can use ubu::shape(tensor) as a bound for the shape of the window
    auto bounded_shape = bound_coordinate(window_shape, ubu::shape(tensor));

    return compose(std::forward<T>(tensor), offset(identity_layout(bounded_shape), origin));
  }
}

} // end ubu

#include "../../detail/epilogue.hpp"
