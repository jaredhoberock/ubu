#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/algorithms/coop_nth_key.hpp"
#include "../../../../cooperators/primitives/coop_alloca.hpp"
#include "coop_count_keys.hpp"
#include "coop_exclusive_scan.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ubu::cuda
{

// this function calculates the dynamic storage requirements of a grid's coop_nth_key outside of a kernel
// before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_nth_key(std::size_t num_counts, std::size_t block_size, std::size_t num_blocks)
{
  std::pair count = dynamic_size_in_bytes_of_coop_count_keys(num_counts);
  std::pair scan = dynamic_size_in_bytes_of_coop_exclusive_scan<std::uint32_t>(block_size, num_blocks);

  // a block counts and scans one after the other
  std::size_t block_size_in_bytes = std::max(count.first, scan.first);

  // the grid holds the counts and their cumulative counts, and beside them what its count or its scan takes
  std::size_t grid_size_in_bytes = 2 * dynamic_size_in_bytes_of_coop_alloca(num_counts * sizeof(std::uint32_t))
                                 + std::max(count.second, scan.second);

  return {block_size_in_bytes, grid_size_in_bytes};
}

} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"
