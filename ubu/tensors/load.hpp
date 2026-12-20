#pragma once

#include "../detail/prologue.hpp"

#include "shapes/shape.hpp"
#include "vectors/inplace_vector.hpp"
#include "vectors/vector_like.hpp"
#include <utility>

namespace ubu
{
namespace detail
{

template<class T>
concept has_load_member_function = requires(T tensor)
{
  std::forward<T>(tensor).load();

  // XXX need to require that the result has the same shape and element type as T
};

template<class T>
concept has_load_free_function = requires(T tensor)
{
  load(std::forward<T>(tensor));

  // XXX need to require that the result has the same shape and element type as T
};

template<class T>
concept has_load_customization = has_load_member_function<T> or has_load_free_function<T>;

template<class T>
concept can_load = has_load_customization<T> or (vector_like<T> and constant_shaped<T&&>);


struct dispatch_load
{
  template<can_load T>
  constexpr auto operator()(T&& tensor) const
  {
    if constexpr (has_load_member_function<T&&>)
    {
      return std::forward<T>(tensor).load();
    }
    else if constexpr (has_load_free_function<T&&>)
    {
      return load(std::forward<T>(tensor));
    }
    else
    {
      // this is just sugar for inplace_vector's ctor
      return inplace_vector(from_vector_like, std::forward<T>(tensor));
    }
  }
};

} // end detail


// load(tensor) returns a container of tensor's elements for the caller to hold
//
// a tensor customizes load with a member function or a free function
// by default, a vector of constant shape is loaded into an inplace_vector
//
// XXX TODO the default is wrong for a vector with a hole before an element
//          the elements of an inplace_vector are its first size() elements,
//          so the default is only correct when the vector's elements come first and its holes come last
//          a tensor with holes elsewhere needs to customize load,
//          but a view of such a tensor does not find the customization and receives the default
//          see the cases commented out in tests/ubu/tensors/load.hpp
inline constexpr detail::dispatch_load load;


} // end ubu

#include "../detail/epilogue.hpp"
