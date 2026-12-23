#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/view.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "repeat.hpp"
#include <tuple>

namespace ubu
{

// discard(shape) returns a view of the given shape whose elements keep nothing:
// what is assigned to an element is discarded
//
// it is the destination of an algorithm whose caller wants what the algorithm returns, and not what it stores
template<coordinate S>
constexpr view auto discard(const S& shape)
{
  // std::ignore takes an assignment of anything and keeps nothing
  return repeat(std::ignore, shape);
}

} // end ubu

#include "../../detail/epilogue.hpp"

