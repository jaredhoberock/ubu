#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/algorithms/coop_reduce.hpp"
#include "../../../../cooperators/concepts/allocating_cooperator.hpp"
#include "../../../../cooperators/concepts/hierarchical_cooperator.hpp"
#include "../../../../cooperators/containers/uninitialized_coop_array.hpp"
#include "../../../../cooperators/primitives/broadcast.hpp"
#include "../../../../cooperators/primitives/coop_alloca.hpp"
#include "../../../../cooperators/primitives/id.hpp"
#include "../../../../cooperators/primitives/size.hpp"
#include "../../../../cooperators/primitives/subgroup_and_id.hpp"
#include "../../../../cooperators/primitives/subgroup_count.hpp"
#include "../../../../cooperators/primitives/synchronize.hpp"
#include "../../../../utilities/integrals/ceil_div.hpp"
#include "../blocks/block_like.hpp"
#include "../blocks/coop_exclusive_scan.hpp"
#include "../grids.hpp"
#include "../warps/warp_like.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace ubu::cuda
{

// this function calculates the dynamic storage requirements of a grid's coop_exclusive_scan of values of type T
// outside of a kernel before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
template<class T>
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_exclusive_scan(std::size_t block_size, std::size_t num_blocks)
{
  // a block holds a value for each thread of a warp while it reduces, and a sum for each of its warps while it scans
  // the two are not allocated at once
  std::size_t num_warps = ceil_div(block_size, std::size_t(warp_size));
  std::size_t block_size_in_bytes = dynamic_size_in_bytes_of_coop_alloca(std::max(std::size_t(warp_size), num_warps) * sizeof(T));

  // the grid holds the sum of each block
  std::size_t grid_size_in_bytes = dynamic_size_in_bytes_of_coop_alloca(num_blocks * sizeof(T));

  return {block_size_in_bytes, grid_size_in_bytes};
}


// each thread of the grid gives a value and receives init combined with the values of the threads before it:
// the threads of the blocks before its own, and then the threads before it in its block
//
// each block reduces its values to their sum, reduces the sums of the blocks before it to its carry-in,
// and scans its values beginning from there
//
// XXX each block combines its values twice: once to reduce them and once to scan them
//     the scan needs the block's carry-in, which the block knows only after every block has reduced
//
// XXX a look-back over the blocks' sums with lookback_array was measured 1.4 to 1.8 times slower than this,
//     for sums of 32 bit numbers in grids of 64 and 128 blocks
//
// precondition:
//   * binary_op is associative
//   * the workspace of each block of grid and the workspace of grid have the numbers of bytes
//     dynamic_size_in_bytes_of_coop_exclusive_scan returns
template<cooperative_grid_like G, class T, std::invocable<T,T> F>
  requires (allocating_cooperator<G>
            and hierarchical_cooperator<G>
            and block_like<child_cooperator_t<G>>
            and allocating_cooperator<child_cooperator_t<G>>
            and std::is_trivially_copy_constructible_v<T>
            and std::convertible_to<std::invoke_result_t<F,T,T>,T>)
constexpr T coop_exclusive_scan(G grid, T init, T value, F binary_op)
{
  auto [block, block_idx] = subgroup_and_id(grid);

  // each block reduces its values to their sum, and its leader stores the sum where the whole grid reads it
  uninitialized_coop_array<T,G> block_sums(grid, subgroup_count(grid));

  if(std::optional block_sum = coop_reduce(block, std::make_optional(value), binary_op))
  {
    block_sums[block_idx] = *block_sum;
  }

  synchronize(grid);

  // each block reduces the sums of the blocks before it
  // each of its threads takes a run of consecutive sums, so that the sums are combined in the order of the blocks
  int run = ceil_div(int(subgroup_count(grid)), int(size(block)));
  int first = int(id(block)) * run;
  int last = std::min(first + run, int(block_idx));

  // the combination is written out instead of with maybe_add because maybe_add was measured to cost registers here:
  // a kernel which scans in a loop took 40 with it and takes 30 without
  std::optional<T> sum_before;
  for(int i = first; i < last; ++i)
  {
    sum_before = sum_before ? binary_op(*sum_before, block_sums[i]) : T(block_sums[i]);
  }

  sum_before = coop_reduce(block, sum_before, binary_op);

  // the block's leader tells the block its carry-in: init combined with the sums of the blocks before it
  T block_carry_in = broadcast(block, 0, sum_before ? binary_op(init, *sum_before) : init);

  // every block has read the sums before they are released
  synchronize(grid);

  // each block scans its values, beginning from its carry-in
  return coop_exclusive_scan(block, block_carry_in, value, binary_op);
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"
