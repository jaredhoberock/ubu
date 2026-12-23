#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../cooperators/algorithms/coop_load_columns.hpp"
#include "../../../../cooperators/algorithms/coop_store_ragged_columns.hpp"
#include "../../../../cooperators/algorithms/invoke_in_subgroup_and_broadcast.hpp"
#include "../../../../cooperators/concepts/allocating_cooperator.hpp"
#include "../../../../cooperators/concepts/hierarchical_cooperator.hpp"
#include "../../../../cooperators/containers/uninitialized_coop_array.hpp"
#include "../../../../cooperators/primitives/coop_alloca.hpp"
#include "../../../../cooperators/primitives/id.hpp"
#include "../../../../cooperators/primitives/size.hpp"
#include "../../../../cooperators/primitives/subgroup_and_id.hpp"
#include "../../../../cooperators/primitives/subgroup_count.hpp"
#include "../../../../cooperators/primitives/synchronize.hpp"
#include "../../../../cooperators/primitives/synchronize_and_any.hpp"
#include "../../../../tensors/concepts/tensor_of_rank.hpp"
#include "../../../../tensors/matrices/matrix.hpp"
#include "../../../../tensors/shapes/shape.hpp"
#include "../../../../tensors/traits/tensor_element.hpp"
#include "../../../../tensors/traits/tensor_reference.hpp"
#include "../../../../tensors/vectors/inplace_masked_vector.hpp"
#include "../../../../tensors/vectors/sized_vector_like.hpp"
#include "../../../../tensors/vectors/vector_like.hpp"
#include "../../../../tensors/views/compose.hpp"
#include "../../../../tensors/views/crop.hpp"
#include "../../../../tensors/views/layouts/concepts/layout.hpp"
#include "../../../../tensors/views/layouts/strided_layout.hpp"
#include "../../../../tensors/views/slices/slice.hpp"
#include "../../../../tensors/views/slices/underscore.hpp"
#include "../../../../utilities/constant.hpp"
#include "../../../../utilities/integrals/ceil_div.hpp"
#include "../../../../utilities/integrals/smaller.hpp"
#include "../blocks/block_like.hpp"
#include "../blocks/coop_exclusive_scan_and_fold.hpp"
#include "../containers/lookback_array.hpp"
#include "../grids.hpp"
#include "../warps/warp_like.hpp"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ubu::cuda
{

// the default grainsize of a grid's coop_copy_if:
// the number of elements of type T each thread holds in registers while its block copies a tile
//
// it is the largest odd number of elements which fit in 72 bytes, and no more than 17
// that is 17 elements of 4 bytes and 9 elements of 8 bytes, where a larger grainsize was measured to stop paying
//
// XXX 16 elements of 4 bytes were measured 14% to 19% slower than 15 or 17, and the reason is not known
template<class T>
inline constexpr int default_coop_copy_if_grainsize_v = std::clamp((72 / int(sizeof(T)) - 1) | 1, 1, 17);


// this function calculates the dynamic storage requirements of a grid's coop_copy_if outside of a kernel
// before we have a cooperator
// it returns the number of bytes of each block's workspace, and the number of bytes of the grid's workspace
//
// XXX TODO block_size needs to be the size of each block of the grid, and nothing checks that it is
template<class T>
constexpr std::pair<std::size_t,std::size_t> dynamic_size_in_bytes_of_coop_copy_if(std::size_t num_elements, std::size_t block_size, int grainsize = default_coop_copy_if_grainsize_v<T>)
{
  std::size_t tile_size = grainsize * block_size;
  int num_tiles = ceil_div(num_elements, tile_size);

  // a block stages a tile of elements when it loads one, and again when it stores one
  // the sums of its warps and the carry-in it broadcasts are not allocated while a tile is staged, and take less
  std::size_t block_size_in_bytes = dynamic_size_in_bytes_of_coop_alloca(tile_size * sizeof(T));

  // the grid holds the position of the first element without room and the count of each tile
  std::size_t grid_size_in_bytes = dynamic_size_in_bytes_of_coop_alloca(sizeof(std::uint32_t))
                                 + dynamic_size_in_bytes_of_lookback_array<std::uint32_t>(num_tiles);

  return {block_size_in_bytes, grid_size_in_bytes};
}


// copies the elements of source which satisfy pred to the beginning of destination, in source's order,
// until destination is full
//
// each thread of grid receives where the copy stopped:
// 1. the number of elements of source which were read: the position of the first element which satisfies pred
//    and had no room, or the size of source when every such element had room, and
// 2. the number of elements which were copied
//
// the blocks of grid take tiles of source in turn: block b takes tiles b, b + subgroup_count(grid), and so on
// a tile has a column of grainsize consecutive elements for each thread of a block
//
// a destination which is a contiguous span of memory is stored to cooperatively, through a stage in each block's workspace
// any other destination is stored to by each thread, which stores the elements it holds
//
// precondition:
//   * every element of source exists
//   * source has fewer than 2^31 elements when its size is rounded up to a whole tile
//   * destination does not overlap source
//   * the size of each block of grid is a multiple of 32
//   * the workspace of each block of grid and the workspace of grid have the numbers of bytes
//     dynamic_size_in_bytes_of_coop_copy_if returns for the same grainsize
template<cooperative_grid_like G, vector_like S, sized_vector_like D, class P, int N = default_coop_copy_if_grainsize_v<tensor_element_t<S>>>
  requires (allocating_cooperator<G>
            and hierarchical_cooperator<G>
            and block_like<child_cooperator_t<G>>
            and allocating_cooperator<child_cooperator_t<G>>
            and hierarchical_cooperator<child_cooperator_t<G>>
            and warp_like<child_cooperator_t<child_cooperator_t<G>>>
            and std::predicate<const P&, const tensor_element_t<S>&>
            and std::is_trivially_copy_constructible_v<tensor_element_t<S>>
            and std::is_trivially_destructible_v<tensor_element_t<S>>
            and std::is_copy_assignable_v<tensor_element_t<S>>
            and std::is_assignable_v<tensor_reference_t<D>, const tensor_element_t<S>&>)
[[gnu::always_inline]] constexpr std::pair<std::size_t,std::size_t> coop_copy_if(G grid, S source, D destination, P pred, constant<N> grainsize = {})
{
  auto [block, block_idx] = subgroup_and_id(grid);
  int num_blocks = subgroup_count(grid);

  // arrange the input into tiles; the last tile may be incomplete
  std::size_t n = shape(source);
  int num_tiles = ceil_div(n, grainsize * size(block));
  layout_of_rank<3> auto layout = strided_layout(std::tuple(grainsize, size(block), num_tiles));
  tensor_of_rank<3> auto input_tiles = compose(source, layout);

  // destination has room for this many elements
  const std::uint32_t room = smaller(size(destination), 0xFFFFFFFF_c);

  // the position in source of the first element which satisfies pred and has no room, when there is one
  uninitialized_coop_array<std::uint32_t,G> first_without_room(grid, 1);

  // the number of elements kept in each tile, and in it and the tiles before it
  // a block takes no more tiles once it knows of more elements than room, so the last tiles may have no counts
  lookback_array<std::uint32_t,G,int> tile_counts(grid, num_tiles, std::uint32_t(0));

  // the number of elements kept in the last tile this block took and the tiles before it
  std::uint32_t cumulative_sum = 0;

  // a block leaves the loop once it knows of more elements than room:
  // the first element without room is in a tile which has been taken, and this block's later tiles have nothing to copy
  for(int tile = block_idx; tile < num_tiles and cumulative_sum <= room; tile += num_blocks)
  {
    // a tile of the input is two-dimensional
    matrix auto input_mtx = slice(input_tiles, std::tuple(_, _, tile));

    // cooperatively load each thread's column of the tile, with holes where an element does not satisfy pred
    inplace_masked_vector thread_values = coop_load_columns(block, input_mtx).filter(pred);

    // scan across the block to count the elements kept before each thread's, and in the tile
    std::uint32_t num_kept = thread_values.element_count();
    auto [thread_carry_in, tile_sum] = coop_exclusive_scan_and_fold(block, 0u, num_kept, std::plus{});

    // warp 0 stores the tile's count and loads the tile's carry-in: the number of elements kept in the tiles before it
    // the warp's leader receives the carry-in and broadcasts it to the block
    std::uint32_t tile_carry_in = invoke_in_subgroup_and_broadcast(block, 0, 0, [&](auto warp_0)
    {
      return tile_counts.coop_store_sum_and_load_carry_in(warp_0, tile, tile_sum, std::plus{}).value_or(0);
    });

    // the tile's part of destination begins after the elements of the tiles before it, and ends where destination does
    vector_like auto tile_destination = crop(destination, tile_carry_in, tile_sum);

    // cooperatively store each thread's column of the tile, after the columns of the threads before it
    // in is the position in the thread's column of its first element which was not stored
    auto [in, out] = coop_store_ragged_columns(block, thread_values, thread_carry_in, tile_destination);

    // the thread whose elements begin at or before room and were not all stored holds the first element without room
    if(in < grainsize and tile_carry_in + thread_carry_in <= room)
    {
      first_without_room[0] = layout[std::tuple(in, id(block), tile)];
    }

    cumulative_sum = tile_carry_in + tile_sum;
  }

  // every block has left the loop
  // destination overflowed when some block knows of more elements than room
  // one thread of each block says so because the grid counts its threads in 16 bits
  bool overflowed = synchronize_and_any(grid, id(block) == 0 and cumulative_sum > room);

  // when destination did not overflow, every tile was taken and the last tile has a cumulative sum
  std::size_t num_read = overflowed ? first_without_room[0] : n;
  std::size_t num_copied = overflowed ? room : *tile_counts.load_cumulative_sum(num_tiles - 1);

  // every thread has read the grid's workspace before it is released
  synchronize(grid);

  return {num_read, num_copied};
}


} // end ubu::cuda

#include "../../../../detail/epilogue.hpp"

