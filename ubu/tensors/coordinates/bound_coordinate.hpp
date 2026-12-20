#pragma once

#include "../../detail/prologue.hpp"
#include "../../utilities/constant_valued.hpp"
#include "../../utilities/integrals/bounded.hpp"
#include "../../utilities/integrals/bounded_integral_like.hpp"
#include "../../utilities/integrals/smaller.hpp"
#include "../../utilities/integrals/to_integral.hpp"
#include "../../utilities/tuples.hpp"
#include "concepts/congruent.hpp"
#include "concepts/coordinate.hpp"

#include <limits>

namespace ubu
{


// attempts to introduce a static upper bound on a coordinate
// if upper_bound has no constant bound, then this function is the identity
// an upper bound which is a constant is its own constant bound, and an upper bound which is a bounded integer has its bound
// the result carries the bound, so its value is the smaller of coord and the bound
// XXX maybe this should be named try_bound_coordinate
template<coordinate C, congruent<C> U>
constexpr congruent<C> auto bound_coordinate(const C& coord, const U& upper_bound)
{
  if constexpr (integral_like<C>)
  {
    // if upper_bound has a constant bound and coord is not a constant
    if constexpr (bounded_integral_like<U> and (not constant_valued<C>))
    {
      // and if upper_bound's bound is smaller than the maximum possible value of coordinate
      if constexpr (std::numeric_limits<U>::max() < std::numeric_limits<C>::max())
      {
        // then upper_bound's bound is a tighter bound on coord

        // convert the bound to coord's integral type
        using integral_type = to_integral_t<C>;
        constexpr integral_type b = to_integral(std::numeric_limits<U>::max());

        return bounded<b>(smaller(to_integral(coord), b));
      }
      else
      {
        return coord;
      }
    }
    else
    {
      return coord;
    }
  }
  else
  {
    // coord and upper_bound are tuples, recurse
    return tuples::zip_with(coord, upper_bound, [](auto c, auto ub)
    {
      return bound_coordinate(c,ub);
    });
  }
}


} // end ubu

#include "../../detail/epilogue.hpp"

