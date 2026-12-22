#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/algorithms/coop_accumulate_by_coord.hpp"
#include "../../../../cooperators/algorithms/coop_fill.hpp"
#include "../../../../cooperators/algorithms/cyclic_share.hpp"
#include "../../../../cooperators/concepts/allocating_cooperator.hpp"
#include "../../../../cooperators/concepts/hierarchical_cooperator.hpp"
#include "../../../../cooperators/containers/coop_array.hpp"
#include "../../../../cooperators/primitives/coop_alloca.hpp"
#include "../../../../cooperators/primitives/subgroup.hpp"
#include "../../../../tensors/coordinates/concepts/coordinate.hpp"
#include "../../../../tensors/shapes/shape.hpp"
#include "../../../../tensors/traits/tensor_element.hpp"
#include "../../../../tensors/vectors/span_like.hpp"
#include "../../../../tensors/vectors/vector_like.hpp"
#include "../../../../tensors/views/domain.hpp"
#include "../../../../tensors/views/filter.hpp"
#include "../../../../tensors/views/repeat.hpp"
#include "../blocks/block_like.hpp"
#include "../grids.hpp"
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ubu::cuda
{

// this function calculates the dynamic storage requirements of a grid's coop_count_keys outside of a kernel
// before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_count_keys(std::size_t num_counts)
{
  // each block holds a table with a counter for each of counts' counters
  std::size_t block_size_in_bytes = dynamic_size_in_bytes_of_coop_alloca(num_counts * sizeof(std::uint32_t));

  // the grid holds nothing
  return {block_size_in_bytes, 0};
}


// a grid's coop_count_keys counts the keys which exist
// when it returns, counts[k] is the number of keys which equal k, and each thread of grid may read every count
//
// a grid counts in two steps, so that a key costs an atomic addition in its block's shared memory
// instead of one in the memory of counts:
// each thread adds one to its block's count of each key of its share, and then adds its share of its block's counts to counts
//
// precondition:
//   * counts does not overlap keys
//   * every thread of grid reaches the memory of counts
//   * the workspace of each block of grid has the number of bytes dynamic_size_in_bytes_of_coop_count_keys
//     returns for the size of counts
template<cooperative_grid_like G, vector_like K, span_like D>
  requires (hierarchical_cooperator<G>
            and block_like<child_cooperator_t<G>>
            and allocating_cooperator<child_cooperator_t<G>>
            and std::same_as<tensor_element_t<D>, std::uint32_t>
            and coordinate_for<tensor_element_t<K>, D>)
constexpr void coop_count_keys(G grid, K keys, D counts)
{
  auto block = subgroup(grid);

  // the counts begin at zero, and so does each block's table
  coop_fill(grid, counts, 0);
  coop_array<std::uint32_t, decltype(block)> block_counts(block, size(counts), 0);

  // each thread adds one to its block's count of each key of its share of the grid's keys
  auto my_keys = cyclic_share(grid, keys);
  coop_accumulate_by_coord(block, repeat(std::uint32_t(1), shape(my_keys)), my_keys, block_counts.all());

  // each thread adds its share of its block's counts to counts
  // a count of zero adds nothing, so it is left out
  auto nonzero_counts = filter(block_counts.all(), [](std::uint32_t count)
  {
    return count != 0;
  });

  coop_accumulate_by_coord(grid, cyclic_share(block, nonzero_counts), cyclic_share(block, domain(block_counts.all())), counts);
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"
