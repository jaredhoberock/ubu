#pragma once

#include "../../detail/prologue.hpp"
#include "../views/stack.hpp"
#include "vector_like.hpp"
#include <utility>

namespace ubu
{

// concat(a, b) returns a view of the elements of a followed by the elements of b
template<vector_like A, vector_like B>
constexpr vector_like auto concat(A&& a, B&& b)
{
  return stack<0>(std::forward<A>(a), std::forward<B>(b));
}

} // end ubu

#include "../../detail/epilogue.hpp"

