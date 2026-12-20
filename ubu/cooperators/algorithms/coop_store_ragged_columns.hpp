#pragma once

#include "../../detail/prologue.hpp"

#include "../../tensors/traits/tensor_element.hpp"
#include "../../tensors/vectors/inplace_masked_vector.hpp"
#include "../../tensors/vectors/inplace_vector.hpp"
#include "../../tensors/vectors/span_like.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../concepts/allocating_cooperator.hpp"
#include "../containers/uninitialized_coop_array.hpp"
#include "../primitives/synchronize.hpp"
#include "coop_copy.hpp"
#include <concepts>
#include <cstddef>

namespace ubu
{

// copies each thread's column into destination, one column after another, in the order of the threads
//
// the columns are "ragged": they need not have the same number of elements
// this_column_begin is the position in destination of the first element of this thread's column
//
// the destination is required to be a contiguous span of memory because this
// operation is optimized for this case only
//
// precondition:
//   * this_column_begin is the sum of this_column.size() over the threads before this thread
//   * destination.size() is exactly the sum of all this_column.size()
//
// XXX TODO this function and the overload below have the same body
//          when store is a customization point, they ought to be one function which calls it
//
// XXX how should coop_store and coop_store_columns relate to this function?
//     coop_store is this function when each this_column_begin is N * id(self)
template<allocating_cooperator C, class T, std::size_t N, integral_like I, span_like D>
  requires std::convertible_to<T,tensor_element_t<D>>
constexpr void coop_store_ragged_columns(C self, const inplace_vector<T,N>& this_column, I this_column_begin, D destination)
{
  // cooperatively copy into a shared memory stage
  uninitialized_coop_array<T,C> stage(self, destination.size());

  // copy my column into the stage, beginning where my column begins
  this_column.store(stage.all().subspan(this_column_begin));
  synchronize(self);

  // coop_copy returns after every thread has copied its share of the stage
  coop_copy(self, stage.all(), destination);
}

// this overload copies columns which may have holes before or between their elements
// the holes are not copied: a column's elements are adjacent in destination
//
// precondition:
//   * this_column_begin is the sum of this_column.element_count() over the threads before this thread
//   * destination.size() is exactly the sum of all this_column.element_count()
template<allocating_cooperator C, class T, std::size_t N, integral_like I, span_like D>
  requires std::convertible_to<T,tensor_element_t<D>>
constexpr void coop_store_ragged_columns(C self, const inplace_masked_vector<T,N>& this_column, I this_column_begin, D destination)
{
  // cooperatively copy into a shared memory stage
  uninitialized_coop_array<T,C> stage(self, destination.size());

  // copy my column's elements into the stage, beginning where my column begins
  this_column.store(stage.all().subspan(this_column_begin));
  synchronize(self);

  // coop_copy returns after every thread has copied its share of the stage
  coop_copy(self, stage.all(), destination);
}

} // end ubu

#include "../../detail/epilogue.hpp"

