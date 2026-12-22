#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/concepts/allocating_cooperator.hpp"
#include "../../../../cooperators/concepts/hierarchical_cooperator.hpp"
#include "../../../../cooperators/containers/uninitialized_coop_array.hpp"
#include "../../../../cooperators/primitives/id.hpp"
#include "../../../../cooperators/primitives/is_leader.hpp"
#include "../../../../cooperators/primitives/subgroup_and_id.hpp"
#include "../../../../cooperators/primitives/subgroup_count.hpp"
#include "../../../../cooperators/primitives/synchronize.hpp"
#include "../warps/coop_reduce.hpp"
#include "block_like.hpp"
#include <concepts>
#include <optional>
#include <type_traits>

namespace ubu::cuda
{


// each thread of the block gives a value or nothing
// the block's leader receives the values combined in the order of their threads, and every other thread receives nothing
// the leader receives nothing when no thread gives a value
//
// a block has no more warps than a warp has threads, so each thread of warp 0 gathers the sum of one warp
//
// precondition:
//   * binary_op is associative
//   * the block's workspace has room for a std::optional<T> for each of its warps
template<allocating_cooperator B, class T, std::invocable<T,T> F>
  requires (hierarchical_cooperator<B>
            and block_like<B>
            and std::is_trivially_copy_constructible_v<T>
            and std::convertible_to<std::invoke_result_t<F,T,T>,T>)
constexpr std::optional<T> coop_reduce(B block, std::optional<T> value, F binary_op)
{
  auto [warp, warp_idx] = subgroup_and_id(block);

  // each warp reduces its values to their sum, and its leader stores the sum where warp 0 reads it
  // the sum has no value when no thread of the warp has one
  value = coop_reduce(warp, value, binary_op);

  uninitialized_coop_array<std::optional<T>,B> warp_sums(block, subgroup_count(block));

  if(is_leader(warp))
  {
    warp_sums[warp_idx] = value;
  }

  synchronize(block);

  std::optional<T> result;

  if(warp_idx == 0)
  {
    // each thread of warp 0 gathers the sum of the warp at its position
    if(id(block) < subgroup_count(block))
    {
      result = warp_sums[id(block)];
    }

    // warp 0 reduces the sums
    result = coop_reduce(warp, result, binary_op);
  }

  return result;
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"
