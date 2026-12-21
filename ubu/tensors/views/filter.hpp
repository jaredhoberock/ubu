#pragma once

#include "../../detail/prologue.hpp"

#include "../concepts/tensor.hpp"
#include "../concepts/view.hpp"
#include "../load.hpp"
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

  // loads the elements of the tensor which view filters for the caller to hold, and keeps the ones which satisfy pred
  // each element of the tensor is read once and held once: pred is asked of the elements which were loaded
  template<class B>
    requires requires(B b, P pred)
    {
      ubu::load(b).filter(pred);
    }
  friend constexpr auto load(const composed_view<identity_where,B>& view)
  {
    return ubu::load(view.b()).filter(view.a().pred);
  }
};

} // end detail

// returns a view of the elements of tensor which satisfy pred
// each element is at the coordinate it has in tensor, and the coordinate of an element which does not satisfy pred is a hole
//
// asking whether an element of the view exists reads the element of tensor, because pred is asked of it
// load of the view reads each element of tensor once
template<tensor T, class P>
  requires std::predicate<const P&, const tensor_element_t<T>&>
constexpr view auto filter(T&& tensor, P pred)
{
  return compose(detail::identity_where<P>{pred}, std::forward<T>(tensor));
}

} // end ubu

#include "../../detail/epilogue.hpp"

