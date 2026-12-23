#pragma once

#include "../detail/prologue.hpp"
#include "../utilities/integrals/size.hpp"
#include "concepts/elemental_invocable.hpp"
#include "concepts/tensor.hpp"
#include "coordinates/element.hpp"
#include "element_exists.hpp"
#include "shapes/shape.hpp"
#include "shapes/shape_size.hpp"
#include "traits/tensor_element.hpp"
#include "traits/tensor_reference.hpp"
#include "vectors/sized_vector_like.hpp"
#include "vectors/vector_like.hpp"
#include <concepts>
#include <optional>
#include <type_traits>

namespace ubu
{


template<tensor T>
constexpr bool empty(T&& tensor)
{
  // XXX this function only makes sense for sized_tensor
  return ubu::shape_size(ubu::shape(tensor)) == 0;
}


// XXX TODO: to generalize this to tensor, we need to use bulk_execute + inline_executor
//           to generate coordinates in an efficient (i.e., loop-unrollable) way
// XXX TODO: receive an optional init parameter
// XXX TODO: require that elemental_invoke_result_t is convertible to tensor_element_t<V>
template<vector_like V, elemental_invocable<V,V> F>
constexpr std::optional<tensor_element_t<V>> reduce(V&& vector, F binary_op)
{
  std::optional<tensor_element_t<V>> result;

  bool found_first_element = false;

  for(int i = 0; i < shape(vector); ++i)
  {
    if(element_exists(vector, i))
    {
      if(found_first_element)
      {
        *result = binary_op(*result, element(vector, i));
      }
      else
      {
        result = element(vector, i);
        found_first_element = true;
      }
    }
  }

  return result;
}


// inplace_inclusive_scan(vec, f) scans vec in place
// when it returns, each element of vec is the combination of the elements up to and including it
//
// XXX this should be turned into a CPO that would call all(...) on a non-view
// XXX this needs to require that vec is writeable or something
template<sized_vector_like V, class BinaryFunction>
constexpr void inplace_inclusive_scan(V&& vec, BinaryFunction f)
{
  // XXX this loop isn't quite right because element_exists(vec, 0) could be false
  //     we would want to maintain a cumulative sum and check that each element exists before applying f
  //     or at least remember the index of the previous element
  // XXX alternatively, we should define sized_vector_like to mean that all elements [0, size()) exist

  #pragma unroll
  for(int i = 1; i != shape(vec); ++i)
  {
    if(element_exists(vec, i))
    {
      vec[i] = f(vec[i-1], vec[i]);
    }
  }
}


namespace detail
{

struct dispatch_inclusive_scan
{
  template<sized_vector_like S, vector_like D, class F, class T = tensor_element_t<S>>
    requires (std::convertible_to<std::invoke_result_t<F&,T,T>,T>
              and std::is_assignable_v<tensor_reference_t<D>, const T&>)
  constexpr T operator()(S&& source, D&& destination, tensor_element_t<S> init, F binary_op) const
  {
    T result = init;

    // each position of source's shape is visited, as reduce visits them, instead of counting up to size(source):
    // counting up to the size was measured to keep a source which a kernel holds in registers in its local memory
    for(int i = 0; i < shape(source); ++i)
    {
      if(element_exists(source, i))
      {
        // source[i] is read before destination[i] is written, so the two may be the same element
        result = binary_op(result, source[i]);
        destination[i] = result;
      }
    }

    return result;
  }
};

} // end detail


// inclusive_scan(source, destination, init, binary_op) scans source into destination
// when it returns, destination[i] is init combined with each element up to and including source[i]
//
// it returns init combined with every element of source, which is init when source is empty
// a scan which continues in another vector begins from this result
//
// source and destination may be the same vector
//
// inclusive_scan is an object instead of a function because a function of this name,
// called without ubu:: on vectors of namespace std, competes with std::inclusive_scan
//
// precondition:
//   * source has an element at each position before size(source)
//   * destination has an element at each position before size(source)
inline constexpr detail::dispatch_inclusive_scan inclusive_scan;


} // end ubu

#include "../detail/epilogue.hpp"

