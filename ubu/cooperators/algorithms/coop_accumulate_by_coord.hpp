#pragma once

#include "../../detail/prologue.hpp"

#include "../../detail/atomic.hpp"
#include "../../tensors/coordinates/concepts/coordinate.hpp"
#include "../../tensors/coordinates/element.hpp"
#include "../../tensors/element_exists.hpp"
#include "../../tensors/shapes/shape.hpp"
#include "../../tensors/traits/tensor_element.hpp"
#include "../../tensors/vectors/span_like.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../concepts/cooperator.hpp"
#include "../primitives/synchronize.hpp"
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace ubu
{

// coop_accumulate_by_coord(self, values, coords, destination) adds each thread's values to the elements of destination
// each thread of self gives values and coords of its own
// for each i at which a thread's values and coords both have an element, values[i] is added to destination[coords[i]]
// when it returns, every thread of self has made its additions, and each thread of self may read destination
//
// what destination held before is kept: the values are added to it
// a coordinate which destination has no element at adds nothing
//
// self is the group whose threads share destination
//
// XXX on a device the additions are atomic among the threads of the GPU, whatever self is
//     they need only be atomic among the threads of thread_scope(self)
//
// XXX destination's elements are std::uint32_t because that is the one type detail::add_relaxed adds
//
// XXX TODO destination is required to be a span, so each coordinate is only an index into it
//          destination ought to be any tensor whose elements have addresses, and then a coordinate may have any rank
//          before that, in_domain needs to say that a negative index has no element:
//          element_exists says index -1 of a span whose size is a signed integer has an element
//          the conversion of each coordinate to std::size_t below is all that keeps such an index out of destination
//
// XXX values and coords are two tensors of one shape, and each may hold a copy of the same state, such as a layout
//     if that ever costs a kernel registers, another option is a single input of pairs of a value and its coordinate,
//     or a single input and a function which returns such a pair
//
// precondition:
//   * destination does not overlap any thread's values or coords
//   * every thread of self reaches the memory of destination
//   * no thread outside self adds to destination or reads it during the call
template<cooperator C, vector_like V, vector_like K, span_like D>
  requires (std::same_as<tensor_element_t<D>, std::uint32_t>
            and std::convertible_to<tensor_element_t<V>, std::uint32_t>
            and coordinate_for<tensor_element_t<K>, D>)
constexpr void coop_accumulate_by_coord(C self, V values, K coords, D destination)
{
  // this thread adds each of its values to the element of destination at the value's coordinate
  for(int i = 0; i < shape(values); ++i)
  {
    if(element_exists(values, i) and element_exists(coords, i))
    {
      std::size_t coord = element(coords, i);

      // a coordinate which destination has no element at adds nothing
      if(element_exists(destination, coord))
      {
        std::uint32_t value = element(values, i);

        detail::add_relaxed(&destination[coord], value);
      }
    }
  }

  // every thread's values are in destination once the group has met
  synchronize(self);
}

} // end ubu

#include "../../detail/epilogue.hpp"
