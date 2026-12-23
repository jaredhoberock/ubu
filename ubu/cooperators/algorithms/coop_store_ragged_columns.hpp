#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/traits/tensor_reference.hpp"
#include "../../tensors/vectors/inplace_masked_vector.hpp"
#include "../../tensors/vectors/inplace_vector.hpp"
#include "../../tensors/vectors/span_like.hpp"
#include "../../tensors/vectors/vector_like.hpp"
#include "../../tensors/views/drop.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../../utilities/integrals/smaller.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../concepts/cooperator.hpp"
#include "../containers/uninitialized_coop_array.hpp"
#include "../primitives/synchronize.hpp"
#include "coop_copy.hpp"
#include <cstddef>
#include <type_traits>
#include <utility>

namespace ubu
{

// copies each thread's column into destination, one column after another, in the order of the threads
//
// the columns are "ragged": they need not have the same number of elements
// this_column_begin is the position in destination of the first element of this thread's column
//
// destination may have room for fewer elements than the columns have
// the elements without room are not copied
//
// a destination which is a contiguous span of memory is stored to through a stage of destination.size() elements
// in self's workspace, when self has one
// any other destination is stored to by each thread, which stores its own column
//
// each thread receives where the copy of its column stopped: the position in this_column of its first element
// which was not copied, or N when every element was copied; and the number of its elements copied
//
// precondition:
//   * this_column_begin is the sum of this_column.size() over the threads before this thread
//   * destination.size() is no more than the sum of all this_column.size()
//
// XXX TODO this function and the overload below have the same body
//          when store is a customization point, they ought to be one function which calls it
//
// XXX how should coop_store and coop_store_columns relate to this function?
//     coop_store is this function when each this_column_begin is N * id(self)
template<cooperator C, class T, std::size_t N, integral_like I, vector_like D>
  requires std::is_assignable_v<tensor_reference_t<D>, const T&>
constexpr std::pair<int,int> coop_store_ragged_columns(C self, const inplace_vector<T,N>& this_column, I this_column_begin, D destination)
{
  if constexpr (allocating_cooperator<C> and span_like<D>)
  {
    // in this special case, we can use the entire group to accelerate stores

    // cooperatively copy into a shared memory stage
    uninitialized_coop_array<T,C> stage(self, destination.size());

    // copy my column into the stage, beginning where my column begins
    // a column which begins past the end of the stage has no room
    std::pair result = this_column.store(stage.all().subspan(smaller(this_column_begin, stage.size())));
    synchronize(self);

    // coop_copy returns after every thread has copied its share of the stage
    coop_copy(self, stage.all(), destination);

    return result;
  }
  else
  {
    // just have each thread store its column into the destination, beginning where its column begins
    // a column which begins past the end of the destination has no room
    return this_column.store(drop(destination, this_column_begin));
  }
}

// this overload copies columns which may have holes before or between their elements
// the holes are not copied: a column's elements are adjacent in destination
//
// precondition:
//   * this_column_begin is the sum of this_column.element_count() over the threads before this thread
//   * destination.size() is no more than the sum of all this_column.element_count()
template<cooperator C, class T, std::size_t N, integral_like I, vector_like D>
  requires std::is_assignable_v<tensor_reference_t<D>, const T&>
constexpr std::pair<int,int> coop_store_ragged_columns(C self, const inplace_masked_vector<T,N>& this_column, I this_column_begin, D destination)
{
  if constexpr (allocating_cooperator<C> and span_like<D>)
  {
    // in this special case, we can use the entire group to accelerate stores

    // cooperatively copy into a shared memory stage
    uninitialized_coop_array<T,C> stage(self, destination.size());

    // copy my column's elements into the stage, beginning where my column begins
    // a column which begins past the end of the stage has no room
    std::pair result = this_column.store(stage.all().subspan(smaller(this_column_begin, stage.size())));
    synchronize(self);

    // coop_copy returns after every thread has copied its share of the stage
    coop_copy(self, stage.all(), destination);

    return result;
  }
  else
  {
    // just have each thread store its column's elements into the destination, beginning where its column begins
    // a column which begins past the end of the destination has no room
    return this_column.store(drop(destination, this_column_begin));
  }
}

} // end ubu

#include "../../detail/epilogue.hpp"

