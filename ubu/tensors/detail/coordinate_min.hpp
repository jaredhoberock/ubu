#pragma once

#include "../../detail/prologue.hpp"
#include "../../utilities/integrals/smaller.hpp"
#include "../../utilities/tuples.hpp"
#include "../coordinates/concepts/congruent.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "../coordinates/detail/to_integral_like.hpp"

namespace ubu::detail
{

// returns the coordinate whose parts are the smaller of the parts of coord1 and coord2
template<coordinate C1, congruent<C1> C2>
constexpr congruent<C1> auto coordinate_min(const C1& coord1, const C2& coord2)
{
  if constexpr (unary_coordinate<C1>)
  {
    return smaller(to_integral_like(coord1), to_integral_like(coord2));
  }
  else
  {
    return tuples::zip_with(coord1, coord2, [](const auto& c1, const auto& c2)
    {
      return coordinate_min(c1, c2);
    });
  }
}

} // end ubu::detail

#include "../../detail/epilogue.hpp"
