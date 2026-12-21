#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../traits/tensor_element.hpp"
#include "compose.hpp"
#include <concepts>
#include <utility>

namespace ubu
{
namespace detail
{

// the function which returns its argument, and has a result only for an argument which satisfies a predicate
template<class P>
struct identity_where
{
  P pred;

  template<class T>
  constexpr T operator()(T&& arg) const
  {
    return std::forward<T>(arg);
  }

  template<class T>
  constexpr bool element_exists(const T& arg) const
  {
    return pred(arg);
  }
};

} // end detail

// returns a view of the elements of tensor which satisfy pred
// each element is at the coordinate it has in tensor, and the coordinate of an element which does not satisfy pred is a hole
//
// asking whether an element of the view exists reads the element of tensor, because pred is asked of it
template<tensor T, class P>
  requires std::predicate<const P&, const tensor_element_t<T>&>
constexpr view auto filter(T&& tensor, P pred)
{
  return compose(detail::identity_where<P>{pred}, std::forward<T>(tensor));
}

} // end ubu

#include "../../detail/epilogue.hpp"

