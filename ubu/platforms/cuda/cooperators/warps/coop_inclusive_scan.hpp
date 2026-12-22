#pragma once

#include "../../../../detail/prologue.hpp"

#include "coop_ballot.hpp"
#include "shuffle_up.hpp"
#include "warp_like.hpp"
#include <concepts>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace ubu::cuda
{


template<warp_like W, class T, std::invocable<T,T> F>
  requires (std::is_trivially_copy_constructible_v<T> and std::convertible_to<std::invoke_result_t<F,T,T>,T>)
constexpr T coop_inclusive_scan(W self, T value, F binary_op)
{
  for(int offset = 1; offset <= warp_size/2; offset *= 2)
  {
    // other combines the values of lanes that come before this lane's
    T other = shuffle_up(self, offset, value);
  
    if(id(self) >= offset)
    {
      value = binary_op(other, value);
    }
  }

  return value;
}


// each thread receives the combination of the values of the threads of the warp up to and including itself, in their order
// a thread receives nothing when none of those threads has a value
template<warp_like W, class T, std::invocable<T,T> F>
  requires (std::is_trivially_copy_constructible_v<T> and std::convertible_to<std::invoke_result_t<F,T,T>,T>)
constexpr std::optional<T> coop_inclusive_scan(W self, std::optional<T> value, F binary_op)
{
  // every thread learns which threads of the warp have a value, so that only the values need to be shuffled
  // the flags are shifted so that this thread's flag is the highest bit, the flag of the thread before it is the next bit, and so on
  // the flags of the threads after this one are shifted out
  std::uint32_t has_value = coop_ballot(self, value.has_value()) << (warp_size - 1 - id(self));

  union U
  {
    T value;
    constexpr U(){} // this ctor allows the T member w/o trivial ctor
  } sum;

  if(value)
  {
    sum.value = *value;
  }

  for(int offset = 1; offset <= warp_size/2; offset *= 2)
  {
    // sum combines the values of this thread and the offset-1 threads before it
    // other combines the values of the offset threads before those
    T other = shuffle_up(self, offset, sum.value);

    // whether any of the threads that sum combines has a value, and whether any of the threads that other combines does
    bool sum_exists = (has_value >> (warp_size - offset)) != 0;
    bool other_exists = ((has_value << offset) >> (warp_size - offset)) != 0;

    if(other_exists)
    {
      sum.value = sum_exists ? binary_op(other, sum.value) : other;
    }
  }

  return has_value ? std::make_optional(sum.value) : std::nullopt;
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"

