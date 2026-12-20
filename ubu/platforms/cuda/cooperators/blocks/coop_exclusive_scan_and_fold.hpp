#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/containers/uninitialized_coop_array.hpp"
#include "../../../../cooperators/primitives.hpp"
#include "../warps/coop_inclusive_scan.hpp"
#include "../warps/shuffle_up.hpp"
#include "block_like.hpp"
#include <concepts>
#include <type_traits>
#include <utility>

namespace ubu::cuda
{


// each thread of the block gives a value and receives a pair:
// 1. init combined with the values of the threads before it, and
// 2. init combined with the value of every thread
//
// no thread broadcasts the second result: every thread reads the sums the warps publish
//
// XXX TODO this body repeats coop_exclusive_scan's
//          one of the two should be written with the other
//
// XXX TODO the default coop_exclusive_scan_and_fold of optionals does not reach this function
//          it could call it with the optionals as its values and a function which combines two optionals
template<block_like B, class T, std::invocable<T,T> F>
  requires (std::is_trivially_copy_constructible_v<T> and std::convertible_to<std::invoke_result_t<F,T,T>,T>)
constexpr std::pair<T,T> coop_exclusive_scan_and_fold(B group, T init, T value, F binary_op)
{
  // each warp does an inclusive scan
  value = coop_inclusive_scan(subgroup(group), value, binary_op);

  // shuffle to get the warp's exclusive scan (except for each lane 0)
  T exclusive_value = shuffle_up(subgroup(group), 1, value);

  // the last lane of each warp publishes its warp's sum
  uninitialized_coop_array<T,B> warp_sums(group, subgroup_count(group));

  if(is_last_in_group(subgroup(group)))
  {
    warp_sums[subgroup_id(group)] = value;
  }

  synchronize(group);

  // each thread accumulates every warp's sum in order
  // what it has accumulated when it reaches its own warp is its warp's carry-in
  T fold = init;
  T carry_in = init;

  #pragma unroll
  for(int warp = 0; warp < subgroup_count(group); ++warp)
  {
    // this test is <= instead of == because == was measured to cost registers in a caller with a loop:
    // the compiler computes the value it compares before the loop and keeps it in a register until the loop ends
    if(warp <= subgroup_id(group))
    {
      carry_in = fold;
    }

    fold = binary_op(fold, warp_sums[warp]);
  }

  // XXX this is not necessary if uninitialized_coop_array's dtor synchronizes
  //     without it, the caller's next allocation may overwrite warp_sums while a thread of the block still reads it
  synchronize(group);

  // accumulate the carry-in into our exclusive scan result,
  // except for each lane 0, whose result is simply its warp's carry-in
  T exclusive_scan_result = is_leader(subgroup(group)) ? carry_in : binary_op(carry_in, exclusive_value);

  return {exclusive_scan_result, fold};
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"

