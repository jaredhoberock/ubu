#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/view.hpp"
#include "../coordinates/concepts/coordinate.hpp"
#include "../coordinates/traits/default_coordinate.hpp"
#include "lattice.hpp"
#include "transform.hpp"
#include <concepts>

namespace ubu
{

// tabulate(shape, f) returns a view of the given shape whose element at coord is f(coord)
template<coordinate S, std::invocable<default_coordinate_t<S>> F>
constexpr view auto tabulate(const S& shape, F f)
{
  return transform(lattice(shape), f);
}

} // end ubu

#include "../../detail/epilogue.hpp"

